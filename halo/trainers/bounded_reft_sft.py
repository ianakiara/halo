"""BRICKS SFT trainer: completion-only norm-bounded residual adapters inside Halo's SFT spine."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers.trainer_utils import SaveStrategy, sort_checkpoints

from halo.hardware import free_disk_bytes
from halo.models import bounded_reft_adapter as bricks_adapter
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer

logger = logging.getLogger(__name__)


def wrap_sql_reply(sql: str) -> str:
    """Wrap raw SQL in the canonical fenced code block when not already fenced."""
    cleaned = sql.strip()
    if "```" in cleaned:
        return cleaned
    return f"```sql\n{cleaned}\n```"


def _extract_prompt_and_gold(row: dict[str, Any]) -> tuple[str, str]:
    msgs = row.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        user_parts = [str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        asst_parts = [str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
        if user_parts and asst_parts:
            return "\n".join(user_parts).strip(), asst_parts[-1].strip()
    prompt = str(row.get("prompt_bare") or row.get("prompt") or "").strip()
    gold = str(row.get("gold_sql") or row.get("chosen_clean_sql") or row.get("completion") or "").strip()
    if prompt and gold:
        return prompt, wrap_sql_reply(gold)
    raise ValueError(f"Row missing supported prompt/gold columns: keys={sorted(row.keys())}")


def _extract_buggy_reply(row: dict[str, Any]) -> str | None:
    raw = row.get("buggy_reply") or row.get("rejected_wc_flagged_sql") or row.get("buggy_sql")
    if raw is None:
        return None
    text = str(raw).strip()
    return wrap_sql_reply(text) if text else None


def load_wc_contrastive_rows(path: Path) -> list[dict[str, Any]]:
    """Load White Circle contrastive JSONL rows into canonical BRICKS `(messages, buggy_reply)` dicts."""
    out: list[dict[str, Any]] = []
    for raw_ln in path.read_text(encoding="utf-8").splitlines():
        if not raw_ln.strip():
            continue
        rec = json.loads(raw_ln)
        raw_prompt = rec.get("prompt")
        if isinstance(raw_prompt, list):
            prompt = "\n".join(str(m.get("content", "")) for m in raw_prompt if isinstance(m, dict)).strip()
        else:
            prompt = str(raw_prompt or "").strip()
        chosen = str(rec.get("chosen_clean_sql") or "").strip()
        rejected = str(rec.get("rejected_wc_flagged_sql") or "").strip()
        if not (prompt and chosen and rejected) or chosen == rejected:
            continue
        out.append(
            {
                "task_id": str(rec.get("task_id") or f"wc_{len(out)}"),
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": wrap_sql_reply(chosen)},
                ],
                "buggy_reply": wrap_sql_reply(rejected),
            }
        )
    return out


@dataclass(frozen=True)
class BricksEncodedExample:
    ids: tuple[int, ...]
    prompt_length: int
    buggy_ids: tuple[int, ...] | None = None


def encode_bricks_rows(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    max_seq_len: int,
    include_buggy: bool = True,
) -> tuple[list[BricksEncodedExample], dict[str, int]]:
    """Render `(prompt, gold)` and optional `(prompt, buggy)` using the tokenizer's non-thinking chat template."""
    examples: list[BricksEncodedExample] = []
    skipped_long = 0
    skipped_empty = 0
    buggy_attached = 0

    for row in rows:
        prompt, gold_reply = _extract_prompt_and_gold(row)
        prefix_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": gold_reply}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if len(full_ids) > max_seq_len:
            skipped_long += 1
            continue
        if len(full_ids) <= len(prefix_ids) or full_ids[: len(prefix_ids)] != prefix_ids:
            skipped_empty += 1
            continue

        buggy_ids: tuple[int, ...] | None = None
        if include_buggy:
            buggy_reply = _extract_buggy_reply(row)
            if buggy_reply and buggy_reply != gold_reply:
                b_text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": buggy_reply}],
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                b_enc = tokenizer.encode(b_text, add_special_tokens=False)
                if (
                    len(prefix_ids) < len(b_enc) <= max_seq_len
                    and b_enc[: len(prefix_ids)] == prefix_ids
                    and b_enc != full_ids
                ):
                    buggy_ids = tuple(b_enc)
                    buggy_attached += 1

        examples.append(
            BricksEncodedExample(
                ids=tuple(full_ids),
                prompt_length=len(prefix_ids),
                buggy_ids=buggy_ids,
            )
        )

    if not examples:
        raise ValueError(
            f"No BRICKS training examples survived encoding (total={len(rows)}, "
            f"skipped_long={skipped_long}, skipped_empty={skipped_empty})"
        )
    return examples, {
        "total_rows": len(rows),
        "encoded_rows": len(examples),
        "skipped_long": skipped_long,
        "skipped_empty": skipped_empty,
        "buggy_pairs": buggy_attached,
    }


class BricksEncodedDataset(Dataset):
    """Map-style dataset of single pre-encoded BRICKS examples (`per_device_train_batch_size=1`)."""

    def __init__(self, examples: list[BricksEncodedExample]) -> None:
        self._examples = examples

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        ex = self._examples[index]
        item: dict[str, Any] = {
            "input_ids": list(ex.ids),
            "prompt_length": ex.prompt_length,
        }
        if ex.buggy_ids is not None:
            item["buggy_input_ids"] = list(ex.buggy_ids)
        return item


def bricks_collate_fn(features: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate a single BRICKS example (batch size 1; scale effective batch via gradient_accumulation_steps)."""
    if len(features) != 1:
        raise ValueError(
            f"BricksSFTTrainer requires per_device_train_batch_size=1 (use gradient_accumulation_steps to "
            f"scale effective batch size); got batch of {len(features)}"
        )
    feat = features[0]
    ids = torch.tensor([feat["input_ids"]], dtype=torch.long)
    plen = int(feat["prompt_length"])
    labels = ids.clone()
    labels[:, :plen] = -100
    batch: dict[str, Any] = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": labels,
        "prompt_length": torch.tensor([plen], dtype=torch.long),
    }
    if "buggy_input_ids" in feat:
        batch["buggy_input_ids"] = torch.tensor([feat["buggy_input_ids"]], dtype=torch.long)
    return batch


def _completion_logits(model: torch.nn.Module, inputs: torch.Tensor, target_len: int) -> torch.Tensor:
    try:
        logits = model(input_ids=inputs, use_cache=False, logits_to_keep=target_len).logits
    except TypeError:
        logits = model(input_ids=inputs, use_cache=False).logits
    if logits.shape[1] != target_len:
        logits = logits[:, -target_len:, :]
    return logits


def _completion_kl_sum(
    adapted_logits: torch.Tensor, base_logits: torch.Tensor, *, chunk_size: int = 256
) -> torch.Tensor:
    total = adapted_logits.new_zeros((), dtype=torch.float32)
    seq_len = int(adapted_logits.shape[1])
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        a = adapted_logits[0, start:end].float()
        b = base_logits[0, start:end].float()
        log_p_a = F.log_softmax(a, dim=-1)
        log_p_b = F.log_softmax(b, dim=-1)
        p_b = log_p_b.exp()
        total = total + (p_b * (log_p_b - log_p_a)).sum(dim=-1).clamp_min(0.0).sum()
    return total


def _common_affix_lens(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int]:
    la, lb = int(a.numel()), int(b.numel())
    min_len = min(la, lb)
    if min_len <= 1:
        return 0, 0
    a_list = a.tolist()
    b_list = b.tolist()
    suf = 0
    while suf < min_len - 1 and a_list[la - 1 - suf] == b_list[lb - 1 - suf]:
        suf += 1
    max_pre = min_len - 1 - suf
    pre = 0
    while pre < max_pre and a_list[pre] == b_list[pre]:
        pre += 1
    return pre, suf


class BricksSFTTrainer(DistributedSFTTrainer):
    """Halo SFT trainer subclass for completion-only norm-bounded BRICKS adapters.

    Computes completion-only CE + live base-model forward KL anchor + optional affix-masked buggy margin,
    and saves compact fp32 ``brick.safetensors`` + ``brick_config.json`` checkpoints instead of full backbone weights.
    """

    SUPPORTS_CP = False
    SUPPORTS_HYBRID_CP = False
    LOSS_READS_LOGITS: ClassVar[bool] = True
    RECORDS_LOSS_METRICS: ClassVar[bool] = False

    def __init__(
        self,
        *args: Any,
        bricks_kl_beta: float = 0.18,
        bricks_buggy_margin_weight: float = 0.8,
        bricks_buggy_margin: float = 0.6,
        bricks_base_lora: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.bricks_kl_beta = float(bricks_kl_beta)
        self.bricks_buggy_margin_weight = float(bricks_buggy_margin_weight)
        self.bricks_buggy_margin = float(bricks_buggy_margin)
        self.bricks_base_lora = bricks_base_lora
        # Per-example loss: let HF Trainer divide cleanly by gradient_accumulation_steps.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ):
        del num_items_in_batch
        unwrapped = self.accelerator.unwrap_model(model)
        ids = inputs["input_ids"]
        plen = int(inputs["prompt_length"][0].item())
        inputs_seq = ids[:, :-1]
        targets = ids[:, plen:]
        target_len = int(targets.shape[1])

        device = ids.device
        positions = torch.arange(inputs_seq.shape[1], device=device)
        comp_mask = (positions >= plen).unsqueeze(0)

        base_logits: torch.Tensor | None = None
        if self.bricks_kl_beta > 0.0:
            with torch.no_grad():
                bricks_adapter.set_disabled(unwrapped)
                base_logits = _completion_logits(model, inputs_seq, target_len)

        bricks_adapter.set_completion_mask(unwrapped, comp_mask)
        adapted_logits = _completion_logits(model, inputs_seq, target_len)

        ce_per_tok = F.cross_entropy(adapted_logits[0].float(), targets[0], reduction="none")
        ce_mean = ce_per_tok.mean()
        loss = ce_mean

        kl_mean_val = 0.0
        if base_logits is not None and self.bricks_kl_beta > 0.0:
            kl_mean = _completion_kl_sum(adapted_logits, base_logits) / max(1, target_len)
            loss = loss + self.bricks_kl_beta * kl_mean
            kl_mean_val = float(kl_mean.detach().item())

        margin_val = 0.0
        buggy_ids = inputs.get("buggy_input_ids")
        if self.bricks_buggy_margin_weight > 0.0 and buggy_ids is not None:
            b_inputs = buggy_ids[:, :-1]
            b_targets = buggy_ids[:, plen:]
            b_target_len = int(b_targets.shape[1])
            b_positions = torch.arange(b_inputs.shape[1], device=device)
            b_mask = (b_positions >= plen).unsqueeze(0)
            bricks_adapter.set_completion_mask(unwrapped, b_mask)
            buggy_logits = _completion_logits(model, b_inputs, b_target_len)
            b_ce_per_tok = F.cross_entropy(buggy_logits[0].float(), b_targets[0], reduction="none")
            pre, suf = _common_affix_lens(targets[0], b_targets[0])
            g_end = max(pre + 1, target_len - suf)
            b_end = max(pre + 1, b_target_len - suf)
            nll_gold = ce_per_tok[pre:g_end].mean()
            nll_buggy = b_ce_per_tok[pre:b_end].mean()
            margin_loss = F.softplus(self.bricks_buggy_margin - (nll_buggy - nll_gold))
            loss = loss + self.bricks_buggy_margin_weight * margin_loss
            margin_val = float(margin_loss.detach().item())

        mode = "train" if model.training else "eval"
        self._metrics[mode]["bricks_ce"].append(float(ce_mean.detach().item()))
        if self.bricks_kl_beta > 0.0:
            self._metrics[mode]["bricks_kl"].append(kl_mean_val)
        if self.bricks_buggy_margin_weight > 0.0 and buggy_ids is not None:
            self._metrics[mode]["bricks_margin"].append(margin_val)

        if return_outputs:
            return loss, {"logits": adapted_logits}
        return loss

    def _verify_save_disk_space(self) -> None:
        """COLLECTIVE. Budget free disk space for compact fp32 BRICKS checkpoints instead of the frozen backbone."""
        if self.args.save_strategy == SaveStrategy.NO:
            return
        ctx = self._checkpoint_context()
        reason = None
        if ctx.is_save_rank:
            try:
                unwrapped = self.accelerator.unwrap_model(self.model)
                mount = bricks_adapter.get_mount(unwrapped)
                adapter_bytes = sum(p.numel() * p.element_size() for p in mount.parameters())
                # Add two Adam moments when optimizer state is saved plus 64 MiB for sidecars and trainer state.
                opt_bytes = 0 if self.args.save_only_model else 2 * adapter_bytes
                per_checkpoint = adapter_bytes + opt_bytes + 64 * 1024 * 1024
                save_total_limit = self.args.save_total_limit
                if save_total_limit is None:
                    copies = 1
                else:
                    copies = max(1, save_total_limit + 1 - len(sort_checkpoints(self.args.output_dir)))
                needed = copies * per_checkpoint
                free = free_disk_bytes(self.args.output_dir)
                summary = (
                    f"{copies} more BRICKS checkpoint(s) of ~{per_checkpoint / 1e6:.1f} MB need "
                    f"~{needed / 1e6:.1f} MB at the rotation peak, and the volume of {self.args.output_dir} "
                    f"has ~{free / 1e6:.1f} MB free"
                )
                if free < needed:
                    reason = (
                        f"{summary}: the save would fail with ENOSPC. "
                        "Lower save_total_limit or write to a larger volume."
                    )
                elif free < 1.1 * needed:
                    logger.warning("%s, under a 10%% margin.", summary)
            except OSError as exc:
                reason = f"Could not inspect free disk space for {self.args.output_dir}: {exc}"
        reject_across_ranks(reason, "Checking the free disk space for BRICKS checkpoints", exc_type=ValueError)

    def _write_model_payload(self, ctx: Any, output_dir: str, _internal_call: bool = False) -> None:
        """Persist only compact fp32 BRICKS adapter weights instead of 60GB frozen EP/backbone weights."""
        del ctx, _internal_call
        self._save(output_dir)

    def _save(self, output_dir: str | None = None, state_dict: Any = None) -> None:
        del state_dict
        if not is_global_main_process():
            return
        save_dir = Path(output_dir if output_dir is not None else self.args.output_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = self.accelerator.unwrap_model(self.model)
        out_path, sha = bricks_adapter.save_brick(
            unwrapped,
            save_dir / "brick.safetensors",
            metadata={
                "trainer": "halo.trainers.bounded_reft_sft.BricksSFTTrainer",
                "global_step": int(self.state.global_step),
                "base_lora": self.bricks_base_lora or "",
            },
        )
        mount = bricks_adapter.get_mount(unwrapped)
        learned_alphas = {idx_s: round(b.effective_alpha(), 6) for idx_s, b in mount.bricks.items()}
        config_payload = {
            "format": bricks_adapter.CHECKPOINT_FORMAT,
            "trainer": "halo.trainers.bounded_reft_sft.BricksSFTTrainer",
            "global_step": int(self.state.global_step),
            "sha256": sha,
            "layers": list(mount.layers),
            "rank": int(mount.rank),
            "scale_mode": mount.scale_mode,
            "scale_alpha": float(mount.scale_alpha),
            "learned_effective_alphas": learned_alphas,
            "trainable_parameters": sum(p.numel() for p in mount.parameters()),
            "bricks_kl_beta": self.bricks_kl_beta,
            "bricks_buggy_margin_weight": self.bricks_buggy_margin_weight,
            "bricks_buggy_margin": self.bricks_buggy_margin,
            "base_lora": self.bricks_base_lora,
        }
        (save_dir / "brick_config.json").write_text(
            json.dumps(config_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        logger.info(
            "Saved Halo BRICKS checkpoint -> %s (sha256=%s, step=%d)",
            out_path,
            sha[:12],
            int(self.state.global_step),
        )


def reject_unsupported_bricks_sft_options(
    args: Any,
    sft_config: Any,
    model_config: Any,
    dist_args: Any | None = None,
    *,
    token_run: bool,
) -> None:
    """Fail-closed validation for Halo SFT runs with `bricks_enabled=True`."""
    if not getattr(args, "bricks_enabled", False):
        return
    if token_run or args.tree_packing or sft_config.packing or model_config.use_peft:
        raise ValueError(
            "Halo SFT with bricks_enabled=True requires token_sources=None, tree_packing=False, "
            "packing=False, and use_peft=False (use bricks_base_lora for optional frozen base LoRA)."
        )
    if args.moe_balancing != "none":
        raise ValueError(
            f"Halo SFT with bricks_enabled=True requires moe_balancing='none' so MoE router bias buffers "
            f"stay bit-identical frozen with the base model; got moe_balancing={args.moe_balancing!r}."
        )
    if sft_config.per_device_train_batch_size != 1:
        raise ValueError(
            "Halo SFT with bricks_enabled=True requires per_device_train_batch_size=1 "
            "(scale effective batch size with gradient_accumulation_steps)."
        )
    if float(getattr(args, "mtp_loss_weight", 0.0) or 0.0) > 0.0:
        raise ValueError(
            "Halo SFT with bricks_enabled=True does not train MTP heads (backbone is frozen); "
            f"expected mtp_loss_weight=0.0, got {getattr(args, 'mtp_loss_weight', None)!r}."
        )
    if dist_args is not None and int(getattr(dist_args, "pipeline_parallel_size", 1) or 1) > 1:
        raise ValueError(
            "Halo SFT with bricks_enabled=True does not support pipeline_parallel_size > 1 "
            "(pipeline execution bypasses BricksSFTTrainer.compute_loss)."
        )
    if getattr(sft_config, "resume_from_checkpoint", None):
        raise ValueError(
            "Halo SFT with bricks_enabled=True does not support resume_from_checkpoint "
            "(standard checkpoint resume does not yet restore brick.safetensors)."
        )


def attach_bricks_to_policy(
    model: torch.nn.Module,
    *,
    layers: list[int],
    rank: int,
    scale_mode: str,
    scale_alpha: float,
    base_lora: str | None = None,
) -> tuple[torch.nn.Module, list[torch.nn.Parameter]]:
    """Freeze backbone (and optional synchronized frozen PEFT base_lora) and attach fp32 BRICKS adapters."""
    if base_lora:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, base_lora, is_trainable=False)
    model.requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    params = bricks_adapter.attach(
        model,
        layers=layers,
        rank=rank,
        scale_mode=scale_mode,
        scale_alpha=scale_alpha,
    )
    if is_global_main_process():
        n_params = sum(p.numel() for p in params)
        logger.info(
            "Attached Halo BRICKS: layers=%s rank=%d scale_mode=%s scale_alpha=%.4f trainable_params=%d base_lora=%s",
            layers,
            rank,
            scale_mode,
            scale_alpha,
            n_params,
            base_lora or "none",
        )
    return model, params
