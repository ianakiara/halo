"""Minimal calibrated Option-KL + JSON CE SFT script for Inkling-2-Mini System-1."""

import re
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

try:
    from trl import SFTConfig

    from halo.configs import parallelism_arguments, script_arguments
    from halo.configs import sft as sft_cfg
    from halo.data import chat_render, conversation, turn_markers
    from halo.data.collators.factory import select_data_collator
    from halo.data.pipeline import coordinated_map, text_rows
    from halo.data.sources.loading import load_datasets_auto
    from halo.entrypoints import data_setup, model_setup, script
    from halo.model_loading.parallel.peft_setup import configure_adapter_training
    from halo.runtime.collectives import barrier
    from halo.trainers.construction.training_args_overrides import disable_trl_liger, keep_all_dataset_columns
    from halo.trainers.sft import DistributedSFTTrainer, _record_loss_metrics

    _HALO_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:
    DistributedSFTTrainer, _record_loss_metrics, _HALO_IMPORT_ERROR = object, None, exc


def _fallback_teardown(fn):
    """Fallback no-op wrapper when imported outside Halo for CPU unit tests."""
    return fn


_TEARDOWN = _fallback_teardown if _HALO_IMPORT_ERROR is not None else script.with_distributed_teardown
LETTERS = "ABCDEFGH"
KL_BATCH_KEYS = ("kl_mask", "answer_pos", "n_options", "gold_probs", "option_token_ids")
_JSON_VALUE_RE = re.compile(r'"label":"([^"]+)"|"confidence":([0-9]+(?:\.[0-9]+)?)')


@dataclass
class OptionKLArguments:
    """Extra loss-weighting arguments for Arm B mixed Option-KL + value-weighted JSON CE."""

    json_loss_weight: float = 2.5
    json_value_weight: float = 4.0
    json_syntax_weight: float = 0.25


def build_json_value_mask(input_ids: list[int], answer_pos: int, assistant_text: str, tokenizer: Any) -> list[bool]:
    """Mark assistant token positions covering JSON ``label`` and ``confidence`` values."""
    mask = [False] * len(input_ids)
    spans: list[tuple[int, int]] = []
    for match in _JSON_VALUE_RE.finditer(assistant_text):
        grp = 1 if match.group(1) is not None else 2
        spans.append(match.span(grp))
    if not spans:
        return mask

    prev_len = 0
    target_len = len(assistant_text)
    for idx in range(answer_pos, len(input_ids)):
        decoded = tokenizer.decode(input_ids[answer_pos : idx + 1], skip_special_tokens=True)
        cur_len = len(decoded)
        if cur_len > prev_len and any(prev_len < end and cur_len > start for start, end in spans):
            mask[idx] = True
        prev_len = cur_len
        if prev_len >= target_len:
            break
    return mask


def resolve_option_token_pairs(tokenizer) -> list[list[int]]:
    """Return exact ``[[bare_id, spaced_id], ...]`` token IDs for ``A..H`` matching the evaluator."""
    pairs = []
    for ch in LETTERS:
        bare = tokenizer.encode(ch, add_special_tokens=False)
        spaced = tokenizer.encode(" " + ch, add_special_tokens=False)
        if len(bare) != 1 or len(spaced) != 1:
            raise ValueError(f"Expected single tokens for {ch!r}, got bare={bare}, spaced={spaced}")
        pairs.append([int(bare[0]), int(spaced[0])])
    return pairs


def locate_answer_position(input_ids: list[int], prefix_ids: list[int]) -> int:
    """Return index of the first completion token right after the final ``prefix_ids`` marker."""
    n, m = len(input_ids), len(prefix_ids)
    for idx in range(n - m, -1, -1):
        if input_ids[idx : idx + m] == prefix_ids and 1 <= idx + m < n:
            return idx + m
    raise ValueError(f"Could not locate valid answer position after marker {prefix_ids}")


def compute_option_kl_loss(
    logits: torch.Tensor,
    answer_pos: torch.Tensor,
    n_options: torch.Tensor,
    gold_probs: torch.Tensor,
    option_token_ids: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Exact FP32 ``KL(gold || softmax(logsumexp([bare, ' ' + letter])))`` at ``answer_pos - 1``."""
    bsz, k_max, _ = option_token_ids.shape
    row_logits = logits[torch.arange(bsz, device=logits.device), (answer_pos - 1).clamp(min=0), :]
    pair_logits = row_logits.gather(1, option_token_ids.reshape(bsz, -1)).view(bsz, k_max, 2).float()
    valid = torch.arange(k_max, device=logits.device).unsqueeze(0) < n_options.unsqueeze(1)
    pred_lp = F.log_softmax(torch.logsumexp(pair_logits, dim=-1).masked_fill(~valid, float("-inf")), dim=-1)
    gold = gold_probs.float()
    pos = gold > 0.0
    safe_gold = torch.where(pos, gold, torch.ones_like(gold))
    safe_pred = torch.where(pos, pred_lp, torch.zeros_like(pred_lp))
    kl = torch.where(pos, gold * (torch.log(safe_gold) - safe_pred), torch.zeros_like(gold)).sum(dim=-1)
    return kl if reduction == "none" else kl.mean()


def compute_mixed_batch_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    kl_mask: torch.Tensor,
    answer_pos: torch.Tensor,
    n_options: torch.Tensor,
    gold_probs: torch.Tensor,
    option_token_ids: torch.Tensor,
    value_mask: torch.Tensor | None = None,
    *,
    json_loss_weight: float = 1.0,
    json_value_weight: float = 1.0,
    json_syntax_weight: float = 1.0,
) -> torch.Tensor:
    """Average exact Option-KL over logprob rows and (value-weighted) masked FP32 CE over json_case rows."""
    bsz, total = logits.size(0), logits.new_zeros((), dtype=torch.float32)
    if kl_mask.any():
        idx = torch.nonzero(kl_mask, as_tuple=True)[0]
        total = (
            total
            + compute_option_kl_loss(
                logits[idx], answer_pos[idx], n_options[idx], gold_probs[idx], option_token_ids[idx], reduction="none"
            ).sum()
        )
    if (~kl_mask).any():
        idx = torch.nonzero(~kl_mask, as_tuple=True)[0]
        s_logits, s_labels = logits[idx, :-1, :], labels[idx, 1:]
        active = s_labels != -100
        r_idx, p_idx = torch.nonzero(active, as_tuple=True)
        if r_idx.numel() > 0:
            tok_ce = F.cross_entropy(s_logits[r_idx, p_idx].float(), s_labels[r_idx, p_idx], reduction="none")
            if value_mask is not None and (json_value_weight != 1.0 or json_syntax_weight != 1.0):
                is_val = value_mask[idx, 1:][r_idx, p_idx]
                tok_w = torch.where(
                    is_val,
                    tok_ce.new_full((), json_value_weight),
                    tok_ce.new_full((), json_syntax_weight),
                )
                row_num = logits.new_zeros(idx.numel(), dtype=torch.float32).index_add(0, r_idx, tok_ce * tok_w)
                row_den = logits.new_zeros(idx.numel(), dtype=torch.float32).index_add(0, r_idx, tok_w)
                row_loss = row_num / row_den.clamp(min=1e-6)
            else:
                row_sum = logits.new_zeros(idx.numel(), dtype=torch.float32).index_add(0, r_idx, tok_ce)
                row_loss = row_sum / active.sum(dim=-1).clamp(min=1).float()
            total = total + json_loss_weight * row_loss.sum()
        else:
            total = total + s_logits[:, 0, 0].float().sum() * 0.0
    return total / max(bsz, 1)


class OptionKLDataCollator:
    """Pops per-row KL metadata before padding, then reattaches stacked batch tensors."""

    def __init__(self, base_collator: Any) -> None:
        self.base_collator = base_collator

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        cleaned, meta = [], {k: [] for k in KL_BATCH_KEYS}
        raw_vmasks: list[list[bool]] = []
        has_any_vmask = False
        for feat in features:
            item = dict(feat)
            item.pop("length", None)
            for k in KL_BATCH_KEYS:
                meta[k].append(item.pop(k))
            vm = item.pop("value_mask", None)
            if vm is not None:
                has_any_vmask = True
                raw_vmasks.append([bool(v) for v in vm])
            else:
                raw_vmasks.append([False] * len(item["input_ids"]))
            cleaned.append(item)
        batch = self.base_collator(cleaned)
        dtypes = {"kl_mask": torch.bool, "gold_probs": torch.float32}
        for k in KL_BATCH_KEYS:
            batch[k] = torch.tensor(meta[k], dtype=dtypes.get(k, torch.long))
        if has_any_vmask:
            seq_len = int(batch["input_ids"].shape[1])
            padded_vmasks = [vm[:seq_len] + [False] * max(seq_len - len(vm), 0) for vm in raw_vmasks]
            batch["value_mask"] = torch.tensor(padded_vmasks, dtype=torch.bool)
        return batch


class OptionKLSFTTrainer(DistributedSFTTrainer):
    """DistributedSFTTrainer subclass using Option-KL on logprob rows and value-weighted CE on JSON rows."""

    LOSS_IS_OWN_MEAN: ClassVar[bool] = True
    LOSS_READS_LOGITS: ClassVar[bool] = True
    SUPPORTS_CP: ClassVar[bool] = False
    ROUTER_AUX_LOSS_ADDED_BY = None

    def __init__(self, *args, **kwargs):
        self.json_loss_weight = float(kwargs.pop("json_loss_weight", 1.0))
        self.json_value_weight = float(kwargs.pop("json_value_weight", 1.0))
        self.json_syntax_weight = float(kwargs.pop("json_syntax_weight", 1.0))
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Forward without labels and compute exact mixed Option-KL + weighted JSON CE loss."""
        del num_items_in_batch
        kl_inputs = {k: inputs.pop(k) for k in KL_BATCH_KEYS if k in inputs}
        value_mask = inputs.pop("value_mask", None)
        labels = inputs.pop("labels", None)
        inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        outputs = model(**inputs)
        loss = compute_mixed_batch_loss(
            outputs.logits,
            labels,
            **kl_inputs,
            value_mask=value_mask,
            json_loss_weight=getattr(self, "json_loss_weight", 1.0),
            json_value_weight=getattr(self, "json_value_weight", 1.0),
            json_syntax_weight=getattr(self, "json_syntax_weight", 1.0),
        )
        if hasattr(self, "_loss_metrics") and _record_loss_metrics is not None:
            mode = "train" if self.model.training else "eval"
            _record_loss_metrics(self._loss_metrics[mode], outputs, inputs, labels, None, training=self.model.training)
        return (loss, outputs) if return_outputs else loss


def _encode_arm_b_row(row, *, tokenizer, eos_token_ids, render_kwargs, prefix_ids, option_pairs):
    """Tokenize one Arm B row and compute exact answer position, value mask, and padded gold distribution."""
    conv = conversation.resolve_json_value(row[render_kwargs["conversation_field"]])
    encoded = chat_render.tokenize_training_conversation(tokenizer, conv, row, eos_token_ids, **render_kwargs)
    input_ids, is_kl = list(encoded["input_ids"]), row.get("row_kind") == "logprob"
    gold = [float(p) for p in (row.get("gold_probs") or [])]
    answer_pos = locate_answer_position(input_ids, prefix_ids)
    if is_kl:
        best_idx = max(range(len(gold)), key=gold.__getitem__)
        if input_ids[answer_pos] not in option_pairs[best_idx]:
            raise ValueError(f"Answer token {input_ids[answer_pos]} mismatch for option {LETTERS[best_idx]}")
        value_mask = [False] * len(input_ids)
    else:
        value_mask = build_json_value_mask(input_ids, answer_pos, str(conv[-1]["content"]), tokenizer)
    return {
        "input_ids": input_ids,
        "attention_mask": list(encoded["attention_mask"]),
        "length": len(input_ids),
        "kl_mask": is_kl,
        "answer_pos": answer_pos,
        "n_options": len(gold),
        "gold_probs": gold + [0.0] * (len(LETTERS) - len(gold)),
        "option_token_ids": option_pairs,
        "value_mask": value_mask,
    }


def main():
    """Run Arm B Option-KL + JSON CE training on top of stock Halo modules."""
    if _HALO_IMPORT_ERROR is not None:
        raise RuntimeError("Halo and TRL must be installed to run train_option_kl.py") from _HALO_IMPORT_ERROR
    args, sft_config, model_config, dist_args, kl_args = script.parse_script_args(
        sft_cfg.SFTScriptArguments,
        SFTConfig,
        script_arguments.ModelArguments,
        parallelism_arguments.ParallelismArguments,
        OptionKLArguments,
    )
    if kl_args.json_loss_weight <= 0.0 or kl_args.json_value_weight <= 0.0 or kl_args.json_syntax_weight <= 0.0:
        raise ValueError("Option-KL JSON loss/value/syntax weights must all be positive.")
    data_setup.reject_trl_dataset_prep_args(
        "Option-KL SFT", sft_config, render_remedy="Arm B renders its own dataset."
    )
    if sft_config.packing or sft_config.padding_free or args.tree_packing:
        raise ValueError(
            "Arm B Option-KL requires unpacked rows (packing=false, padding_free=false, tree_packing=false)."
        )
    disable_trl_liger(sft_config, reason="Option-KL SFT requires full model logits; disabling Liger fused CE.")
    keep_all_dataset_columns(sft_config, reason="Option-KL SFT forwards KL metadata tensors to compute_loss.")
    ctx = script.init_training_script(
        args, sft_config, model_config, dist_args, script_prefix="sft-option-kl", trainer_cls=OptionKLSFTTrainer
    )
    (ds, is_pre), presharded = data_setup.load_script_datasets(
        args, ctx.parallelism_config, loader=load_datasets_auto, conversation_field=args.conversation_field
    )
    if is_pre:
        raise ValueError("Option-KL SFT expects raw JSONL conversation rows, not a pre-processed dataset.")
    policy = model_setup.load_policy_model(
        ctx, sft_config, model_config, args, vlm_run=False, attn_default=model_config.attn_implementation or "eager"
    )
    tokenizer = model_setup.apply_max_length(sft_config, args, policy.model, policy.tokenizer)
    processing_class = model_setup.install_resolved_tokenizer(policy.processing_class, tokenizer)
    model_setup.apply_text_path_padding_side(tokenizer, False)
    peft_config = configure_adapter_training(args, policy.model, model_config, "CAUSAL_LM")
    model_setup.log_model_info(policy.model, tokenizer)
    eos_ids = turn_markers.resolve_eos_token_ids(tokenizer, policy.model.config, policy.model.generation_config)
    marker = args.assistant_message_template or ""
    if "<|content_text|>" in tokenizer.get_vocab() and "<|content_text|>" not in marker:
        marker += "<|content_text|>"
    mapper = partial(
        _encode_arm_b_row,
        tokenizer=tokenizer,
        eos_token_ids=eos_ids,
        render_kwargs=text_rows.text_render_kwargs(args),
        prefix_ids=tokenizer.encode(marker, add_special_tokens=False),
        option_pairs=resolve_option_token_pairs(tokenizer),
    )
    num_proc = coordinated_map.resolve_map_num_proc(sft_config.dataset_num_proc)
    splits = {
        sp: ds[sp]
        .map(mapper, remove_columns=ds[sp].column_names, num_proc=num_proc, desc=f"Option-KL {sp}")
        .filter(lambda r: r["length"] <= sft_config.max_length, num_proc=num_proc)
        for sp in ("train", "test")
    }
    data_setup.log_script_dataset_examples(splits, tokenizer, args, sft_config)
    collator = OptionKLDataCollator(
        select_data_collator(
            tokenizer,
            train_on_completions_only=args.train_on_completions_only,
            assistant_message_template=args.assistant_message_template,
            model_config=policy.model.config,
            generation_config=policy.model.generation_config,
            per_device_train_batch_size=sft_config.per_device_train_batch_size,
        )
    )
    callbacks = script.configure_balancing_and_build_callbacks(args, sft_config, policy.model, ctx)
    data_setup.disable_trl_dataset_prep(sft_config)
    barrier()
    trainer = OptionKLSFTTrainer(
        model=policy.model,
        args=sft_config,
        train_dataset=splits["train"],
        eval_dataset=splits["test"],
        processing_class=processing_class,
        peft_config=peft_config,
        data_collator=collator,
        callbacks=callbacks,
        json_loss_weight=kl_args.json_loss_weight,
        json_value_weight=kl_args.json_value_weight,
        json_syntax_weight=kl_args.json_syntax_weight,
        **script.distributed_trainer_kwargs(args, ctx.parallelism_config, dataset_presharded=presharded),
    )
    script.run_trainer(trainer, ctx, method_name="SFT-OptionKL")


if __name__ == "__main__":
    _TEARDOWN(main)()
