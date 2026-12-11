#!/usr/bin/env python3
"""Train 5-layer BRICKS anti-catastrophic-forgetting adapters on Nemotron-3.5-Lightning (or `--tiny` CPU fixture)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    NemotronHConfig,
    NemotronHForCausalLM,
    PreTrainedTokenizerFast,
)
from transformers import __version__ as transformers_version

from scripts.ft_nemotron_bounded_reft import bounded_reft_nemotron as brick_nemotron

DEFAULT_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DEFAULT_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
DEFAULT_SEED = 17

TINY_CHAT_TEMPLATE = (
    "{% for msg in messages %}"
    "<|im_start|>{{ msg['role'] }}\n"
    "{% if msg['role'] == 'assistant' and enable_thinking is defined and not enable_thinking %}"
    "<think></think>"
    "{% endif %}"
    "{{ msg['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|im_start|>assistant\n"
    "{% if enable_thinking is defined and not enable_thinking %}"
    "<think></think>"
    "{% endif %}"
    "{% endif %}"
)


@dataclass(frozen=True)
class EncodedExample:
    ids: list[int]
    prompt_length: int
    buggy_ids: list[int] | None = None

    @property
    def target_count(self) -> int:
        return len(self.ids) - self.prompt_length

    @property
    def completion_input_count(self) -> int:
        return max(0, self.target_count - 1)


def write_json(path: Path, value: Any) -> None:
    """Atomically write pretty-printed JSON without NaN/Inf."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def wrap_sql_reply(sql: str) -> str:
    """Wrap raw SQL cleanly inside a single fenced ```sql ... ``` block if not already fenced."""
    text = sql.strip()
    if text.startswith("```"):
        return text
    return f"```sql\n{text}\n```"


def apply_optional_nemotron_h_patches() -> str:
    """Apply Halo's Nemotron-H patches if available."""
    try:
        from halo.models.families.nemotron_h import apply_nemotron_h_patches  # noqa: PLC0415

        apply_nemotron_h_patches()
        return "halo.models.families.nemotron_h"
    except Exception:  # noqa: BLE001
        return "none"


def build_tiny_tokenizer() -> PreTrainedTokenizerFast:
    """Build a deterministic offline byte-level tokenizer with Nemotron-compatible chat template."""
    special = ["<|pad|>", "<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: idx for idx, token in enumerate(special + alphabet)}
    tok = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(special)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<|pad|>",
        unk_token="<unk>",
        eos_token="<|im_end|>",
    )
    fast.chat_template = TINY_CHAT_TEMPLATE
    fast.padding_side = "left"
    return fast


def _tiny_block_pattern(num_layers: int) -> list[str]:
    if num_layers == 2:
        return ["mamba", "attention"]
    if num_layers == 6:
        return ["mamba", "moe", "attention", "moe", "mamba", "moe"]
    base = ("mamba", "moe", "attention", "moe")
    pattern = [base[i % len(base)] for i in range(num_layers)]
    if num_layers >= 2 and "attention" not in pattern:
        pattern[-1] = "attention"
    return pattern


def build_tiny_nemotron_model(
    *,
    num_layers: int = 2,
    hidden_size: int = 48,
    seed: int = DEFAULT_SEED,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[NemotronHForCausalLM, PreTrainedTokenizerFast]:
    """Build an offline tiny hybrid NemotronHForCausalLM fixture (Mamba + Attention [+ MoE]) with frozen base."""
    torch.manual_seed(seed)
    tokenizer = build_tiny_tokenizer()
    head_dim = 16
    n_heads = max(2, hidden_size // head_dim)
    if n_heads * head_dim != hidden_size:
        raise ValueError(f"hidden_size ({hidden_size}) must be a multiple of head_dim ({head_dim})")
    kv_heads = max(1, n_heads // 2)
    mamba_head_dim = 16
    mamba_num_heads = max(2, (2 * hidden_size) // mamba_head_dim)
    config = NemotronHConfig(
        vocab_size=len(tokenizer),
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        layers_block_type=_tiny_block_pattern(num_layers),
        num_attention_heads=n_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        max_position_embeddings=512,
        ssm_state_size=16,
        mamba_num_heads=mamba_num_heads,
        mamba_head_dim=mamba_head_dim,
        n_groups=1,
        conv_kernel=4,
        expand=2,
        chunk_size=16,
        n_routed_experts=4,
        n_shared_experts=1,
        moe_intermediate_size=hidden_size,
        moe_shared_expert_intermediate_size=hidden_size,
        num_experts_per_tok=2,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.convert_tokens_to_ids("<|im_start|>"),
        eos_token_id=tokenizer.eos_token_id,
    )
    model = NemotronHForCausalLM(config)
    # Enable gradient checkpointing on tiny NemotronH even on transformers 5.6.x where class flag defaults False.
    model.supports_gradient_checkpointing = True
    model.model.supports_gradient_checkpointing = True
    model.to(device=device, dtype=dtype)
    model.requires_grad_(False)
    return model, tokenizer


def build_tiny_sql_rows() -> list[dict[str, Any]]:
    """Build 8 tiny deterministic SQL repair rows exercising both `messages` and `{prompt_bare, gold_sql}` formats."""
    specs = [
        (
            "tiny_sql_00",
            "CREATE TABLE items (id INT, price REAL, active INT); "
            "INSERT INTO items VALUES (1, 10.0, 1), (2, 20.0, 0), (3, 30.0, 1);",
            "Return ids of active items ordered by id.",
            "SELECT id FROM items WHERE active = 0 ORDER BY id;",
            "SELECT id FROM items WHERE active = 1 ORDER BY id;",
            True,
        ),
        (
            "tiny_sql_01",
            "CREATE TABLE items (id INT, price REAL, active INT); "
            "INSERT INTO items VALUES (1, 10.0, 1), (2, 20.0, 0), (3, 30.0, 1);",
            "Return total price of active items.",
            "SELECT COUNT(price) FROM items WHERE active = 1;",
            "SELECT SUM(price) FROM items WHERE active = 1;",
            False,
        ),
        (
            "tiny_sql_02",
            "CREATE TABLE orders (id INT, dept TEXT, amt INT); "
            "INSERT INTO orders VALUES (1, 'a', 5), (2, 'a', 7), (3, 'b', 4);",
            "Return department totals ordered by dept.",
            "SELECT dept, AVG(amt) FROM orders GROUP BY dept ORDER BY dept;",
            "SELECT dept, SUM(amt) FROM orders GROUP BY dept ORDER BY dept;",
            True,
        ),
        (
            "tiny_sql_03",
            "CREATE TABLE users (id INT, score INT); INSERT INTO users VALUES (1, 50), (2, NULL), (3, 80);",
            "Count users whose score is NULL.",
            "SELECT COUNT(*) FROM users WHERE score = NULL;",
            "SELECT COUNT(*) FROM users WHERE score IS NULL;",
            False,
        ),
        (
            "tiny_sql_04",
            "CREATE TABLE sales (id INT, region TEXT, qty INT); "
            "INSERT INTO sales VALUES (1, 'east', 3), (2, 'west', 9), (3, 'east', 4);",
            "Return regions with total qty > 5 ordered by region.",
            "SELECT region FROM sales WHERE SUM(qty) > 5 GROUP BY region;",
            "SELECT region FROM sales GROUP BY region HAVING SUM(qty) > 5 ORDER BY region;",
            True,
        ),
        (
            "tiny_sql_05",
            "CREATE TABLE jobs (id INT, status TEXT); INSERT INTO jobs VALUES (1, 'ok'), (2, 'fail'), (3, 'ok');",
            "Return distinct statuses ordered alphabetically.",
            "SELECT status FROM jobs ORDER BY status DESC;",
            "SELECT DISTINCT status FROM jobs ORDER BY status ASC;",
            True,
        ),
        (
            "tiny_sql_06",
            "CREATE TABLE logs (id INT, level TEXT, ms INT); "
            "INSERT INTO logs VALUES (1, 'warn', 12), (2, 'err', 45), (3, 'err', 15);",
            "Return max ms for err logs.",
            "SELECT MIN(ms) FROM logs WHERE level = 'err';",
            "SELECT MAX(ms) FROM logs WHERE level = 'err';",
            False,
        ),
        (
            "tiny_sql_07",
            "CREATE TABLE books (id INT, pages INT); INSERT INTO books VALUES (1, 100), (2, 250), (3, 180);",
            "Return top 2 book ids by pages descending.",
            "SELECT id FROM books ORDER BY pages ASC LIMIT 2;",
            "SELECT id FROM books ORDER BY pages DESC LIMIT 2;",
            True,
        ),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (task_id, ddl, question, buggy_sql, gold_sql, order_sensitive) in enumerate(specs):
        prompt = (
            f"SQLite Schema:\n```sql\n{ddl}\n```\n"
            f"Task: {question}\n"
            f"Buggy SQL:\n```sql\n{buggy_sql}\n```\n"
            "Return ONLY the fixed SQLite SELECT query in ```sql ... ```."
        )
        base_row: dict[str, Any] = {
            "task_id": task_id,
            "ddl_stmts": [s.strip() + ";" for s in ddl.split(";") if s.strip()],
            "order_sensitive": order_sensitive,
            "buggy_sql": buggy_sql,
        }
        if idx % 2 == 0:
            # Exercise `messages` chat row auto-detection
            base_row["messages"] = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": wrap_sql_reply(gold_sql)},
            ]
            base_row["prompt_bare"] = prompt
            base_row["gold_sql"] = gold_sql
        else:
            # Exercise `{prompt_bare, gold_sql}` row auto-detection
            base_row["prompt_bare"] = prompt
            base_row["gold_sql"] = gold_sql
        rows.append(base_row)
    return rows


def _load_wc_contrastive_as_brick_rows(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load White Circle live flaw contrastive JSONL rows into BRICKS `(messages, buggy_reply)` rows."""
    digest = brick_nemotron.file_sha256(path)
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
                "task_id": str(rec.get("task_id", f"wc_flaw_{len(out)}")),
                "source": "whitecircle_live_flaw",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": chosen},
                ],
                "buggy_reply": rejected,
            }
        )
    return out, digest


def row_to_messages(row: dict[str, Any], index: int) -> tuple[list[dict[str, str]], str | None]:
    """Auto-detect `messages` chat rows OR `{prompt_bare, gold_sql}` rows, plus optional `buggy_reply` / `buggy_sql`."""
    buggy_reply_raw = row.get("buggy_reply")
    buggy_raw = row.get("buggy_sql")
    buggy_reply: str | None = None
    if isinstance(buggy_reply_raw, str) and buggy_reply_raw.strip():
        buggy_reply = buggy_reply_raw.strip()
    elif isinstance(buggy_raw, str) and buggy_raw.strip():
        buggy_reply = wrap_sql_reply(buggy_raw.strip())

    if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
        msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in row["messages"]]
        if msgs[-1]["role"] != "assistant":
            raise ValueError(f"Row {index} messages must end with an assistant message, got {msgs[-1]['role']!r}")
        if buggy_reply and buggy_reply == msgs[-1]["content"].strip():
            buggy_reply = None
        return msgs, buggy_reply

    prompt_val = row.get("prompt_bare") or row.get("prompt")
    if prompt_val and "gold_sql" in row:
        prompt = str(prompt_val)
        gold_sql = str(row["gold_sql"]).strip()
        if not prompt or not gold_sql:
            raise ValueError(f"Row {index} has empty prompt_bare or gold_sql")
        gold_reply = wrap_sql_reply(gold_sql)
        msgs = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": gold_reply},
        ]
        if buggy_reply and buggy_reply == gold_reply:
            buggy_reply = None
        return msgs, buggy_reply

    raise ValueError(
        f"Row {index} does not match `messages` or `{{prompt_bare, gold_sql}}` schema (keys={sorted(row.keys())})"
    )


def _render_chat(tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _encode_pair(
    tokenizer: Any,
    prompt_messages: list[dict[str, str]],
    full_messages: list[dict[str, str]],
) -> tuple[list[int], int]:
    prompt_str = _render_chat(tokenizer, prompt_messages, add_generation_prompt=True)
    full_str = _render_chat(tokenizer, full_messages, add_generation_prompt=False)
    if not full_str.startswith(prompt_str):
        raise ValueError(
            "Chat template parity failure: full rendering does not start with generation prompt rendering.\n"
            f"prompt_tail={prompt_str[-80:]!r}\n"
            f"full_window={full_str[max(0, len(prompt_str) - 80) : len(prompt_str) + 40]!r}"
        )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        # Avoid rare BPE boundary merge across the prompt/completion seam.
        comp_ids = tokenizer.encode(full_str[len(prompt_str) :], add_special_tokens=False)
        full_ids = prompt_ids + comp_ids
    return full_ids, len(prompt_ids)


def encode_training_rows(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    max_seq_len: int = 4096,
    include_buggy: bool = False,
) -> tuple[list[EncodedExample], dict[str, int]]:
    """Tokenize training rows with exact prompt/completion boundaries (enable_thinking=False)."""
    examples: list[EncodedExample] = []
    stats = {"total": len(rows), "kept": 0, "skipped_overlong": 0, "skipped_short_completion": 0, "with_buggy": 0}

    for idx, row in enumerate(rows):
        messages, buggy_sql = row_to_messages(row, idx)
        full_ids, prompt_len = _encode_pair(tokenizer, messages[:-1], messages)
        if len(full_ids) - prompt_len < 2:
            stats["skipped_short_completion"] += 1
            continue
        if len(full_ids) > max_seq_len:
            stats["skipped_overlong"] += 1
            continue

        buggy_ids: list[int] | None = None
        if include_buggy and buggy_sql is not None:
            buggy_msgs = [*messages[:-1], {"role": "assistant", "content": buggy_sql}]
            b_ids, b_plen = _encode_pair(tokenizer, messages[:-1], buggy_msgs)
            if b_plen == prompt_len and len(b_ids) - prompt_len >= 2 and len(b_ids) <= max_seq_len:
                buggy_ids = b_ids
                stats["with_buggy"] += 1

        examples.append(EncodedExample(ids=full_ids, prompt_length=prompt_len, buggy_ids=buggy_ids))
        stats["kept"] += 1

    if not examples:
        raise ValueError(f"No usable training examples after encoding ({stats})")
    return examples, stats


def load_training_rows(train_data: Path | None, *, tiny: bool) -> tuple[list[dict[str, Any]], str]:
    """Load training rows from JSONL (or built-in synthetic rows when `--tiny`)."""
    if tiny and train_data is None:
        rows = build_tiny_sql_rows()
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()
        return rows, digest
    if train_data is None:
        raise ValueError("--train-data is required unless --tiny is passed")
    if not train_data.is_file():
        raise FileNotFoundError(f"Training data not found: {train_data}")
    digest = brick_nemotron.file_sha256(train_data)
    rows = [json.loads(line) for line in train_data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Training data file is empty: {train_data}")
    return rows, digest


def _run_backbone_only(model: torch.nn.Module, input_ids: torch.Tensor) -> None:
    if hasattr(model, "peft_config"):
        model(input_ids=input_ids, use_cache=False)
        return
    backbone = getattr(model, "model", None) or getattr(model, "backbone", None)
    if backbone is not None:
        backbone(input_ids=input_ids, use_cache=False)
        return
    model(input_ids=input_ids, use_cache=False)


@torch.inference_mode()
def probe_norms(
    model: torch.nn.Module,
    layers: tuple[int, ...],
    examples: list[EncodedExample],
) -> dict[str, Any]:
    """Measure pre-step-0 residual stream norms at all target layers on the first batch."""
    was_training = model.training
    model.eval()
    if hasattr(model, "_brick_mount"):
        brick_nemotron.set_disabled(model)

    decoder_layers = brick_nemotron.get_decoder_layers(model)
    device = next(model.parameters()).device
    # Track [all_l2_sum, completion_l2_sum, completion_rms_sum] per layer on CPU float64 for accuracy.
    totals: dict[int, list[float]] = {idx: [0.0, 0.0, 0.0] for idx in layers}
    current_prompt_len = 0

    def record(index: int, _layer: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        hidden = args[0] if args else kwargs["hidden_states"]
        h = hidden.float()
        norms = torch.linalg.vector_norm(h, dim=-1)
        rms = torch.sqrt((h * h).mean(dim=-1) + 1e-6)
        totals[index][0] += float(norms.sum().item())
        if current_prompt_len < norms.shape[1]:
            totals[index][1] += float(norms[:, current_prompt_len:].sum().item())
            totals[index][2] += float(rms[:, current_prompt_len:].sum().item())

    handles = [decoder_layers[idx].register_forward_pre_hook(partial(record, idx), with_kwargs=True) for idx in layers]
    try:
        for example in examples:
            current_prompt_len = example.prompt_length
            ids = torch.tensor([example.ids[:-1]], device=device, dtype=torch.long)
            _run_backbone_only(model, ids)
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    positions = sum(len(ex.ids) - 1 for ex in examples)
    comp_positions = sum(ex.completion_input_count for ex in examples)
    layer_stats: dict[str, dict[str, float]] = {}
    for idx in layers:
        all_sum, comp_sum, comp_rms_sum = totals[idx]
        layer_stats[str(idx)] = {
            "mean_h_norm": all_sum / max(1, positions),
            "mean_completion_h_norm": comp_sum / max(1, comp_positions),
            "mean_completion_rms": comp_rms_sum / max(1, comp_positions),
        }
    return {
        "rows": len(examples),
        "positions": positions,
        "completion_positions": comp_positions,
        "max_unit_correction_norm": 2.0,
        "layers": layer_stats,
    }


def _completion_logits(model: torch.nn.Module, inputs: torch.Tensor, target_len: int) -> torch.Tensor:
    try:
        logits = model(input_ids=inputs, use_cache=False, logits_to_keep=target_len).logits
    except TypeError:
        logits = model(input_ids=inputs, use_cache=False).logits
    if logits.shape[1] != target_len:
        logits = logits[:, -target_len:, :]
    return logits


def completion_kl_sum(
    adapted_logits: torch.Tensor,
    base_logits: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Sum of per-token forward KL(p_base || p_adapted) in fp32, chunked to cap logit memory."""
    total = adapted_logits.new_zeros((), dtype=torch.float32)
    seq_len = int(adapted_logits.shape[1])
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        a = adapted_logits[0, start:end].float()
        b = base_logits[0, start:end].float()
        log_p_a = F.log_softmax(a, dim=-1)
        log_p_b = F.log_softmax(b, dim=-1)
        p_b = log_p_b.exp()
        tok_kl = (p_b * (log_p_b - log_p_a)).sum(dim=-1).clamp_min(0.0)
        total = total + tok_kl.sum()
    return total


def _common_affix_lens(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int]:
    """Return `(prefix_len, suffix_len)` of identical leading/trailing tokens, keeping >=1 token in both."""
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


def compute_example_losses(
    model: torch.nn.Module,
    example: EncodedExample,
    *,
    kl_beta: float = 0.1,
    buggy_margin_weight: float = 0.0,
    buggy_margin: float = 0.5,
    measure_max_diff: bool = False,
) -> dict[str, Any]:
    """Compute completion-only CE loss, optional live base-model KL anchor, and optional affix-masked buggy margin."""
    device = next(model.parameters()).device
    ids = torch.tensor([example.ids], device=device, dtype=torch.long)
    inputs = ids[:, :-1]
    targets = ids[:, example.prompt_length :]
    target_len = int(targets.shape[1])

    positions = torch.arange(inputs.shape[1], device=device)
    comp_mask = (positions >= example.prompt_length).unsqueeze(0)

    base_logits: torch.Tensor | None = None
    if kl_beta > 0.0 or measure_max_diff:
        with torch.no_grad():
            brick_nemotron.set_disabled(model)
            base_logits = _completion_logits(model, inputs, target_len)

    brick_nemotron.set_completion_mask(model, comp_mask)
    adapted_logits = _completion_logits(model, inputs, target_len)

    ce_per_tok = F.cross_entropy(adapted_logits[0].float(), targets[0], reduction="none")
    ce_sum = ce_per_tok.sum()

    kl_sum: torch.Tensor | None = None
    max_abs_diff: float | None = None
    if base_logits is not None:
        if measure_max_diff:
            max_abs_diff = float((adapted_logits.detach().float() - base_logits.float()).abs().max().item())
        if kl_beta > 0.0:
            kl_sum = completion_kl_sum(adapted_logits, base_logits)

    margin_loss: torch.Tensor | None = None
    if buggy_margin_weight > 0.0 and example.buggy_ids is not None:
        b_ids = torch.tensor([example.buggy_ids], device=device, dtype=torch.long)
        b_inputs = b_ids[:, :-1]
        b_targets = b_ids[:, example.prompt_length :]
        b_target_len = int(b_targets.shape[1])
        b_positions = torch.arange(b_inputs.shape[1], device=device)
        b_mask = (b_positions >= example.prompt_length).unsqueeze(0)
        brick_nemotron.set_completion_mask(model, b_mask)
        buggy_logits = _completion_logits(model, b_inputs, b_target_len)
        b_ce_per_tok = F.cross_entropy(buggy_logits[0].float(), b_targets[0], reduction="none")
        pre, suf = _common_affix_lens(targets[0], b_targets[0])
        g_end = max(pre + 1, target_len - suf)
        b_end = max(pre + 1, b_target_len - suf)
        nll_gold = ce_per_tok[pre:g_end].mean()
        nll_buggy = b_ce_per_tok[pre:b_end].mean()
        margin_loss = F.softplus(buggy_margin - (nll_buggy - nll_gold))

    return {
        "ce_sum": ce_sum,
        "kl_sum": kl_sum,
        "margin_loss": margin_loss,
        "target_count": target_len,
        "max_abs_diff": max_abs_diff,
    }


def _lr_for_step(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    if total_steps <= warmup_steps:
        return base_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _shuffled_stream(examples: list[EncodedExample], seed: int):
    rng = random.Random(seed)
    epoch = examples.copy()
    while True:
        rng.shuffle(epoch)
        yield from epoch


def load_real_model(
    model_id: str,
    revision: str,
    *,
    attn_impl: str | None = None,
    base_lora: Path | None = None,
) -> tuple[torch.nn.Module, Any, str]:
    """Load frozen BF16 Nemotron-3.5-Lightning with optional Nemotron-H patches and optional frozen base LoRA."""
    patch_source = apply_optional_nemotron_h_patches()
    rev_kw = {} if Path(model_id).exists() else {"revision": revision}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **rev_kw)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<unk>" if "<unk>" in tokenizer.get_vocab() else tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "auto"}
    if attn_impl:
        load_kwargs["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(model_id, **rev_kw, **load_kwargs)
    if base_lora is not None:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, str(base_lora))
        model.eval()
    model.requires_grad_(False)
    return model, tokenizer, patch_source


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Run full BRICKS training loop and save fp32 safetensors + SHA-256 + `run.json`."""
    started = time.monotonic()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    rows, data_sha = load_training_rows(args.train_data, tiny=args.tiny)
    wc_rows_loaded = 0
    wc_sha: str | None = None
    wc_path: Path | None = getattr(args, "wc_contrastive", None)
    wc_upsample = max(1, int(getattr(args, "wc_upsample", 3)))
    if wc_path is not None and wc_path.is_file():
        wc_rows, wc_sha = _load_wc_contrastive_as_brick_rows(wc_path)
        wc_rows_loaded = len(wc_rows)
        rows = [*rows, *(wc_rows * wc_upsample)]
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.tiny:
        patch_source = "tiny_fixture"
        tiny_device = torch.device(args.device)
        tiny_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        model, tokenizer = build_tiny_nemotron_model(
            num_layers=args.tiny_layers,
            hidden_size=48,
            seed=args.seed,
            device=tiny_device,
            dtype=tiny_dtype,
        )
        model_id_label = f"tiny-nemotron-h-{args.tiny_layers}L"
        revision_label: str | None = None
    else:
        base_lora_path: Path | None = getattr(args, "base_lora", None)
        model, tokenizer, patch_source = load_real_model(
            args.model,
            args.revision,
            attn_impl=args.attn_impl,
            base_lora=base_lora_path,
        )
        model_id_label = args.model
        revision_label = args.revision

    examples, encode_stats = encode_training_rows(
        tokenizer,
        rows,
        max_seq_len=args.max_seq_len,
        include_buggy=args.buggy_margin_weight > 0.0,
    )

    layers = tuple(args.layers)
    params = brick_nemotron.attach(
        model,
        layers=layers,
        rank=args.rank,
        scale_mode=args.scale_mode,
        scale_alpha=args.scale_alpha,
    )

    stream = _shuffled_stream(examples, args.seed)
    batch = list(islice(stream, args.batch_size))

    # Pre-step-0 residual-stream norm probe across all target layers before any weight update.
    probe = probe_norms(model, layers, batch)
    print(json.dumps({"event": "pre_step_0_h_norms", **probe}, allow_nan=False), flush=True)

    grad_ckpt_enabled = False
    if not args.no_grad_checkpointing and getattr(model, "supports_gradient_checkpointing", False):
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        grad_ckpt_enabled = True

    model.train()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warmup_steps = args.warmup_steps
    if warmup_steps is None:
        warmup_steps = max(1, int(0.05 * args.steps)) if args.steps >= 10 else 1

    history: list[dict[str, Any]] = []
    step0_max_abs_diff: float | None = None
    periodic_checkpoints: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        step_t0 = time.monotonic()
        lr = _lr_for_step(step, args.steps, warmup_steps, args.lr, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        total_tokens = sum(ex.target_count for ex in batch)
        batch_ce = 0.0
        batch_kl = 0.0
        batch_margin = 0.0
        margin_count = 0

        for micro_idx, example in enumerate(batch):
            measure_diff = step == 1 and micro_idx == 0
            res = compute_example_losses(
                model,
                example,
                kl_beta=args.kl_beta,
                buggy_margin_weight=args.buggy_margin_weight,
                buggy_margin=args.buggy_margin,
                measure_max_diff=measure_diff,
            )
            if measure_diff and res["max_abs_diff"] is not None:
                step0_max_abs_diff = float(res["max_abs_diff"])

            micro_loss = res["ce_sum"] / total_tokens
            batch_ce += float(res["ce_sum"].detach().item())
            if res["kl_sum"] is not None:
                micro_loss = micro_loss + (args.kl_beta * res["kl_sum"]) / total_tokens
                batch_kl += float(res["kl_sum"].detach().item())
            if res["margin_loss"] is not None:
                micro_loss = micro_loss + (args.buggy_margin_weight * res["margin_loss"]) / len(batch)
                batch_margin += float(res["margin_loss"].detach().item())
                margin_count += 1

            # Keep completion mask active through backward so non-reentrant checkpoint recomputation sees it.
            micro_loss.backward()

        mean_ce = batch_ce / total_tokens
        mean_kl = (batch_kl / total_tokens) if args.kl_beta > 0.0 else 0.0
        mean_margin = (batch_margin / margin_count) if margin_count > 0 else 0.0
        total_loss = mean_ce + args.kl_beta * mean_kl + args.buggy_margin_weight * mean_margin

        if not math.isfinite(total_loss):
            raise RuntimeError(f"Non-finite loss at optimizer step {step}: {total_loss}")
        if step == 1 and any(p.grad is None for p in params):
            raise RuntimeError("A BRICKS parameter missed its gradient on step 1")

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item()
            if args.grad_clip > 0.0
            else torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in params])).item()
        )
        optimizer.step()

        entry = {
            "step": step,
            "lr": lr,
            "mean_loss": total_loss,
            "ce_loss": mean_ce,
            "kl_loss": mean_kl,
            "margin_loss": mean_margin,
            "grad_norm": grad_norm,
            "completion_tokens": total_tokens,
            "step_seconds": round(time.monotonic() - step_t0, 3),
        }
        history.append(entry)
        print(json.dumps({"event": "train_step", **entry}, allow_nan=False), flush=True)

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            ckpt_dir = out_dir / f"checkpoint-step-{step}"
            ckpt_file, ckpt_sha = brick_nemotron.save_brick(
                model,
                ckpt_dir / "brick.safetensors",
                metadata={
                    "model_id": model_id_label,
                    "revision": revision_label or "",
                    "train_data_sha256": data_sha,
                    "step": str(step),
                    "seed": str(args.seed),
                },
            )
            periodic_checkpoints.append({"step": step, "path": str(ckpt_file), "sha256": ckpt_sha})

        batch = list(islice(stream, args.batch_size))

    brick_nemotron.set_disabled(model)

    base_lora_arg: Path | None = getattr(args, "base_lora", None)
    checkpoint_path, checkpoint_sha = brick_nemotron.save_brick(
        model,
        out_dir / "brick.safetensors",
        metadata={
            "model_id": model_id_label,
            "revision": revision_label or "",
            "base_lora": str(base_lora_arg) if base_lora_arg is not None else "",
            "train_data_sha256": data_sha,
            "steps": str(args.steps),
            "seed": str(args.seed),
            "kl_beta": repr(args.kl_beta),
            "buggy_margin_weight": repr(args.buggy_margin_weight),
        },
    )
    mount = brick_nemotron.get_mount(model)
    learned_alphas = {str(idx): round(mount.bricks[str(idx)].effective_alpha(), 6) for idx in layers}

    device_obj = next(model.parameters()).device
    run_summary: dict[str, Any] = {
        "status": "complete",
        "tiny": bool(args.tiny),
        "model_id": model_id_label,
        "revision": revision_label,
        "base_lora": str(base_lora_arg) if base_lora_arg is not None else None,
        "nemotron_h_patch_source": patch_source,
        "train_data": str(args.train_data) if args.train_data else "tiny_synthetic",
        "train_data_sha256": data_sha,
        "wc_contrastive_path": str(wc_path) if wc_path is not None else None,
        "wc_contrastive_sha256": wc_sha,
        "num_wc_contrastive_rows": wc_rows_loaded,
        "wc_upsample": wc_upsample if wc_rows_loaded else 0,
        "encode_stats": encode_stats,
        "layers": list(layers),
        "rank": args.rank,
        "scale_mode": args.scale_mode,
        "scale_alpha": args.scale_alpha,
        "learned_effective_alphas": learned_alphas,
        "hidden_size": brick_nemotron.get_hidden_size(model),
        "trainable_parameters": sum(p.numel() for p in params),
        "brick_dtype": "float32",
        "base_dtype": str(next(p for p in model.parameters() if not p.requires_grad).dtype),
        "device": str(device_obj),
        "optimizer": "AdamW",
        "lr": args.lr,
        "min_lr_ratio": args.min_lr_ratio,
        "warmup_steps": warmup_steps,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "kl_beta": args.kl_beta,
        "buggy_margin_weight": args.buggy_margin_weight,
        "buggy_margin": args.buggy_margin,
        "steps": args.steps,
        "effective_batch_size": args.batch_size,
        "gradient_checkpointing": "non-reentrant" if grad_ckpt_enabled else "disabled",
        "seed": args.seed,
        "step0_max_abs_diff": step0_max_abs_diff,
        "h_norm_probe": probe,
        "loss_history": history,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": checkpoint_sha,
        "periodic_checkpoints": periodic_checkpoints,
        "torch": torch.__version__,
        "transformers": transformers_version,
        "cuda_device": torch.cuda.get_device_name() if device_obj.type == "cuda" else None,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device_obj.type == "cuda" else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    write_json(out_dir / "run.json", run_summary)
    return run_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-data", type=Path, default=None, help="Training JSONL (`messages` or `prompt_bare`+`gold_sql`)."
    )
    parser.add_argument(
        "--wc-contrastive", type=Path, default=None, help="Optional White Circle live flaw contrastive JSONL."
    )
    parser.add_argument(
        "--wc-upsample", type=int, default=3, help="Upsample factor for White Circle contrastive rows."
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL, help=f"Base HF model or path (default: {DEFAULT_MODEL})."
    )
    parser.add_argument(
        "--base-lora",
        type=Path,
        default=None,
        help="Optional frozen PEFT LoRA stacked underneath BRICKS (decode-only/completion-masked, 0.0 prompt drift).",
    )
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION, help="Pinned HF revision for base model.")
    parser.add_argument("--attn-impl", type=str, default=None, help="Optional attention implementation override.")
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        metavar="INDEX",
        help="Zero-based decoder layer indices (default: 26 31 36 42 47, or 0 1 with --tiny).",
    )
    parser.add_argument("--rank", type=int, default=None, help="Brick rank (default: 96, or 8 with --tiny).")
    parser.add_argument(
        "--scale-mode",
        choices=brick_nemotron.SCALE_MODES,
        default=brick_nemotron.DEFAULT_SCALE_MODE,
        help="Residual update scaling (`unit` or `rms_bounded`).",
    )
    parser.add_argument(
        "--scale-alpha",
        type=float,
        default=brick_nemotron.DEFAULT_SCALE_ALPHA,
        help="Bounded multiplier for `rms_bounded` mode (default: 0.15).",
    )
    parser.add_argument("--steps", type=int, default=None, help="Optimizer steps (default: 300, or 5 with --tiny).")
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Effective batch size via grad accumulation (default: 8)."
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak AdamW learning rate (default: 3e-4).")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine final LR ratio (default: 0.1).")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Linear warmup steps (default: 5 percent of steps).",
    )
    parser.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (default: 0.0).")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clip (default: 1.0).")
    parser.add_argument(
        "--kl-beta", type=float, default=0.1, help="Live base-model completion KL weight (default: 0.1)."
    )
    parser.add_argument(
        "--buggy-margin-weight",
        type=float,
        default=0.0,
        help="Optional contrastive copy-penalty weight when `buggy_sql` is present (default: 0.0).",
    )
    parser.add_argument("--buggy-margin", type=float, default=0.5, help="Margin (nats) for buggy copy penalty.")
    parser.add_argument("--max-seq-len", type=int, default=4096, help="Skip rows exceeding this token length.")
    parser.add_argument("--save-every", type=int, default=0, help="Save periodic checkpoint every N steps (0=off).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: 17).")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for brick.safetensors and run.json.")
    parser.add_argument("--tiny", action="store_true", help="Run offline tiny Nemotron-H fixture.")
    parser.add_argument("--tiny-layers", type=int, default=2, help="Decoder layers for --tiny fixture (default: 2).")
    parser.add_argument("--device", type=str, default="cpu", help="Device for --tiny fixture (cpu or mps).")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32", help="Base dtype for --tiny fixture.")
    parser.add_argument(
        "--no-grad-checkpointing", action="store_true", help="Disable non-reentrant gradient checkpointing."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.steps is None:
        args.steps = 5 if args.tiny else 300
    if args.rank is None:
        args.rank = 8 if args.tiny else brick_nemotron.DEFAULT_RANK
    if args.layers is None:
        args.layers = list(range(args.tiny_layers)) if args.tiny else list(brick_nemotron.DEFAULT_LAYERS)

    if args.steps < 1 or args.rank < 1 or args.batch_size < 1:
        parser.error("--steps, --rank, and --batch-size must be >= 1")
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        parser.error("--lr must be positive and finite")
    if args.kl_beta < 0.0 or args.buggy_margin_weight < 0.0:
        parser.error("--kl-beta and --buggy-margin-weight must be >= 0")
    if not args.tiny and args.train_data is None:
        parser.error("--train-data is required unless --tiny is set")

    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
