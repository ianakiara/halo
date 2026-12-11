#!/usr/bin/env python3
"""Evaluate BRICKS-adapted Nemotron-3.5-Lightning across `realdb`, `v2`, and offline `--tiny` modes."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from scripts.ft_nemotron_bounded_reft import bounded_reft_nemotron as brick_nemotron
from scripts.ft_nemotron_bounded_reft.train_nemotron_bounded_reft import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    DEFAULT_SEED,
    build_tiny_nemotron_model,
    build_tiny_sql_rows,
    write_json,
)
from scripts.ft_nemotron_sql.eval_nemotron_sql import ModelSource, audit_chat_template_parity, score_reply
from scripts.ft_nemotron_sql.sandbox_sqlite import execute_sql_in_memory
from scripts.ft_nemotron_sql_v3 import eval_v3_realdb


def _cache_kwarg_name(model: torch.nn.Module) -> str:
    params = inspect.signature(model.forward).parameters
    if "cache" in params and "past_key_values" not in params:
        return "cache"
    return "past_key_values"


def _extract_output_cache(out: Any) -> Any:
    cache = getattr(out, "past_key_values", None)
    if cache is None:
        cache = getattr(out, "cache", None)
    return cache


@torch.inference_mode()
def attach_and_verify_brick(
    model: torch.nn.Module,
    brick_path: Path,
    tokenizer: Any,
    *,
    verify_sha256: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Attach `brick_path`, verify OFF bit-identity and prefill invariance, and enable `decode_only` mode."""
    model.eval()
    device = next(model.parameters()).device
    sample_ids = tokenizer.encode("SELECT id FROM items;", add_special_tokens=False)
    if len(sample_ids) < 4:
        sample_ids = [1, 2, 3, 4, 5, 6]
    probe_ids = torch.tensor([sample_ids[:8]], device=device, dtype=torch.long)
    next_id = probe_ids[:, -1:]
    cache_kw = _cache_kwarg_name(model)

    # 1. Baseline unattached model (disable optional stacked PEFT LoRA so OFF and prefill verify strictly against untouched base).
    if hasattr(model, "disable_adapter_layers"):
        model.disable_adapter_layers()
    base_logits = model(input_ids=probe_ids, use_cache=False).logits.clone()
    base_prefill_out = model(input_ids=probe_ids, use_cache=True)
    base_prefill_logits = base_prefill_out.logits.clone()
    base_cache = _extract_output_cache(base_prefill_out)
    base_decode_logits = model(input_ids=next_id, use_cache=True, **{cache_kw: base_cache}).logits.clone()
    del base_prefill_out, base_cache

    # 2. Load and attach brick in fp32 (strict SHA-256 + fp32 checks).
    brick_info = brick_nemotron.load_brick(model, brick_path, verify_sha256=verify_sha256, freeze=True)

    # 3. Verify Brick OFF is strictly bit-identical to unattached base.
    brick_nemotron.set_disabled(model)
    off_logits = model(input_ids=probe_ids, use_cache=False).logits
    off_max_abs_diff = float((off_logits.float() - base_logits.float()).abs().max().item())
    off_bit_identical = bool(torch.equal(off_logits, base_logits))
    if not off_bit_identical:
        raise RuntimeError(f"BRICKS OFF sanity check failed: off_max_abs_diff={off_max_abs_diff}")

    # 4. Verify `decode_only` leaves prefill bit-identical while adapting cached decode steps.
    brick_nemotron.set_decode_only(model)
    brick_prefill_out = model(input_ids=probe_ids, use_cache=True)
    brick_prefill_logits = brick_prefill_out.logits.clone()
    prefill_max_abs_diff = float((brick_prefill_logits.float() - base_prefill_logits.float()).abs().max().item())
    prefill_untouched = bool(torch.equal(brick_prefill_logits, base_prefill_logits))
    if not prefill_untouched:
        raise RuntimeError(
            f"BRICKS prefill invariance sanity check failed: prefill_max_abs_diff={prefill_max_abs_diff}"
        )

    brick_cache = _extract_output_cache(brick_prefill_out)
    brick_decode_logits = model(input_ids=next_id, use_cache=True, **{cache_kw: brick_cache}).logits
    decode_max_abs_diff = float((brick_decode_logits.float() - base_decode_logits.float()).abs().max().item())
    del brick_prefill_out, brick_cache

    # Reset tracker state cleanly before evaluation generation starts.
    brick_nemotron.set_decode_only(model)

    sanity = {
        "off_bit_identical": off_bit_identical,
        "off_max_abs_diff": off_max_abs_diff,
        "prefill_untouched": prefill_untouched,
        "prefill_max_abs_diff": prefill_max_abs_diff,
        "decode_max_abs_diff": decode_max_abs_diff,
        "probe_tokens": int(probe_ids.shape[1]),
    }
    print(
        json.dumps(
            {
                "event": "brick_pre_eval_sanity",
                "brick_sha256": brick_info["sha256"],
                "layers": brick_info["layers"],
                "rank": brick_info["rank"],
                "scale_mode": brick_info["scale_mode"],
                "scale_alpha": brick_info["scale_alpha"],
                **sanity,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return brick_info, sanity


def _stamp_brick_fields(
    receipt_path: Path,
    *,
    brick_info: dict[str, Any],
    sanity: dict[str, Any],
    eval_mode: str,
) -> dict[str, Any]:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["model"] = brick_info["path"]
    receipt["checkpoint_sha256"] = brick_info["sha256"]
    receipt["is_brick_adapter"] = True
    receipt["brick_eval_mode"] = eval_mode
    receipt["brick"] = {
        "path": brick_info["path"],
        "sha256": brick_info["sha256"],
        "format": brick_info["format"],
        "layers": brick_info["layers"],
        "rank": brick_info["rank"],
        "scale_mode": brick_info["scale_mode"],
        "scale_alpha": brick_info["scale_alpha"],
        "trainable_parameters": brick_info["trainable_parameters"],
    }
    receipt["brick_sanity"] = sanity
    write_json(receipt_path, receipt)
    return receipt


def evaluate_realdb_brick(args: argparse.Namespace) -> dict[str, Any]:
    """Run `eval_v3_realdb` with BRICKS attached in `decode_only` mode, matching its exact receipt schema."""
    if args.tasks is None:
        raise ValueError("--tasks is required for --mode realdb")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    base_lora_str = str(args.base_lora) if getattr(args, "base_lora", None) else None
    source = ModelSource(base_model=args.base_model, adapter=base_lora_str)

    captured: dict[str, Any] = {}
    orig_loader = eval_v3_realdb.load_model_and_tokenizer

    def _wrapped_loader(src: Any, rev: str, *loader_args: Any, **loader_kwargs: Any):
        model, tokenizer, resolved_base, _is_adapter = orig_loader(src, rev, *loader_args, **loader_kwargs)
        brick_info, sanity = attach_and_verify_brick(
            model,
            args.brick,
            tokenizer,
            verify_sha256=not args.skip_sha256_verify,
        )
        captured["brick_info"] = brick_info
        captured["sanity"] = sanity
        return model, tokenizer, resolved_base, False

    eval_v3_realdb.load_model_and_tokenizer = _wrapped_loader
    try:
        eval_v3_realdb.evaluate_realdb_split(
            tasks_path=args.tasks,
            source=source,
            revision=args.revision,
            arm=args.arm,
            seeds=seeds,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            batch_size=args.batch_size,
            enable_thinking=args.enable_thinking,
            out_receipt=args.out_receipt,
            out_rollouts=args.out_rollouts,
            limit=args.limit,
        )
    finally:
        eval_v3_realdb.load_model_and_tokenizer = orig_loader

    return _stamp_brick_fields(
        args.out_receipt,
        brick_info=captured["brick_info"],
        sanity=captured["sanity"],
        eval_mode="realdb",
    )


@contextmanager
def _import_v2_eval_module(v2_repo: Path | None):
    if v2_repo is None:
        from scripts.ft_nemotron_sql import eval_nemotron_sql  # noqa: PLC0415

        yield eval_nemotron_sql
        return

    resolved = v2_repo.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"--v2-repo directory not found: {resolved}")

    saved_path = list(sys.path)
    saved_mods = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "scripts" or name.startswith("scripts.ft_nemotron_sql")
    }
    for name in saved_mods:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(resolved))
    try:
        mod = importlib.import_module("scripts.ft_nemotron_sql.eval_nemotron_sql")
        yield mod
    finally:
        for name in list(sys.modules):
            if name == "scripts" or name.startswith("scripts.ft_nemotron_sql"):
                sys.modules.pop(name, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def evaluate_v2_brick(args: argparse.Namespace) -> dict[str, Any]:
    """Run `eval_nemotron_sql` (optionally from `--v2-repo`) with BRICKS attached in `decode_only` mode."""
    if args.tasks is None:
        raise ValueError("--tasks is required for --mode v2")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    with _import_v2_eval_module(args.v2_repo) as v2_eval:
        base_lora_str = str(args.base_lora) if getattr(args, "base_lora", None) else None
        source = v2_eval.ModelSource(base_model=args.base_model, adapter=base_lora_str)
        captured: dict[str, Any] = {}
        orig_loader = v2_eval.load_model_and_tokenizer

        def _wrapped_loader(src: Any, rev: str, *loader_args: Any, **loader_kwargs: Any):
            model, tokenizer, resolved_base, _is_adapter = orig_loader(src, rev, *loader_args, **loader_kwargs)
            brick_info, sanity = attach_and_verify_brick(
                model,
                args.brick,
                tokenizer,
                verify_sha256=not args.skip_sha256_verify,
            )
            captured["brick_info"] = brick_info
            captured["sanity"] = sanity
            return model, tokenizer, resolved_base, False

        v2_eval.load_model_and_tokenizer = _wrapped_loader
        try:
            v2_eval.evaluate_split(
                tasks_path=args.tasks,
                source=source,
                revision=args.revision,
                arm=args.arm,
                seeds=seeds,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                batch_size=args.batch_size,
                out_receipt=args.out_receipt,
                out_rollouts=args.out_rollouts,
                attn_impl=args.attn_impl,
                limit=args.limit,
            )
        finally:
            v2_eval.load_model_and_tokenizer = orig_loader

    return _stamp_brick_fields(
        args.out_receipt,
        brick_info=captured["brick_info"],
        sanity=captured["sanity"],
        eval_mode="v2",
    )


def evaluate_general_brick(args: argparse.Namespace) -> dict[str, Any]:
    """Run `eval_general_regression` (500-item MMLU + AQuA-RAT) with BRICKS attached in `decode_only` mode."""
    if args.tasks is None:
        raise ValueError("--tasks is required for --mode general")
    from scripts.ft_nemotron_sql import eval_general_regression as gen_eval  # noqa: PLC0415

    captured: dict[str, Any] = {}
    orig_loader = gen_eval._load_model_and_tokenizer

    def _wrapped_loader(model_id: str, revision: str, *loader_args: Any, **loader_kwargs: Any):
        model, tokenizer, resolved_base, _is_adapter = orig_loader(model_id, revision, *loader_args, **loader_kwargs)
        if getattr(args, "base_lora", None):
            from peft import PeftModel  # noqa: PLC0415

            model = PeftModel.from_pretrained(model, str(args.base_lora))
            model.eval()
        brick_info, sanity = attach_and_verify_brick(
            model,
            args.brick,
            tokenizer,
            verify_sha256=not args.skip_sha256_verify,
        )
        captured["brick_info"] = brick_info
        captured["sanity"] = sanity
        return model, tokenizer, resolved_base, False

    gen_args = argparse.Namespace(
        tasks=args.tasks,
        model=args.base_model,
        revision=args.revision,
        arm=args.arm,
        model_class="auto",
        seeds=args.seeds,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        system_prompt="",
        enable_thinking_false=not args.enable_thinking,
        apply_nemotron_h_patches=True,
        out_receipt=args.out_receipt,
        dry_run_mode=None,
    )
    gen_eval._load_model_and_tokenizer = _wrapped_loader
    try:
        gen_eval.run_eval(gen_args)
    finally:
        gen_eval._load_model_and_tokenizer = orig_loader

    return _stamp_brick_fields(
        args.out_receipt,
        brick_info=captured["brick_info"],
        sanity=captured["sanity"],
        eval_mode="general",
    )


@torch.inference_mode()
def _generate_tiny_greedy(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    results: list[dict[str, Any]] = []
    for prompt in prompts:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tokenizer([rendered], return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        in_len = int(input_ids.shape[1])

        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[0, in_len:].tolist()
        n_tok = len(gen_ids)
        hit_cap = n_tok >= max_new_tokens and (not gen_ids or gen_ids[-1] != tokenizer.eos_token_id)
        decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
        results.append(
            {
                "text": decoded,
                "token_ids": gen_ids,
                "first_token_id": gen_ids[0] if gen_ids else None,
                "gen_tokens": n_tok,
                "hit_cap": hit_cap,
            }
        )
    return results


def evaluate_tiny_brick(args: argparse.Namespace) -> dict[str, Any]:
    """Run offline CPU/MPS end-to-end BRICKS evaluation on the tiny Nemotron-H SQL fixture."""
    t0 = time.monotonic()
    tiny_device = torch.device(args.device)
    tiny_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model, tokenizer = build_tiny_nemotron_model(
        num_layers=args.tiny_layers,
        hidden_size=48,
        seed=args.seed,
        device=tiny_device,
        dtype=tiny_dtype,
    )
    parity = audit_chat_template_parity(tokenizer)
    if not parity["parity_ok"]:
        raise RuntimeError(f"Tiny tokenizer chat template parity failed: {parity}")

    brick_info, sanity = attach_and_verify_brick(
        model,
        args.brick,
        tokenizer,
        verify_sha256=not args.skip_sha256_verify,
    )

    rows = build_tiny_sql_rows()
    if args.limit is not None:
        rows = rows[: args.limit]
    prompts = [r["prompt_bare"] for r in rows]

    expected_per_row: list[tuple[list[list[str]], list[list[tuple[Any, ...]]]]] = []
    for row in rows:
        ok, reason, exp_rows = execute_sql_in_memory(row["ddl_stmts"], row["gold_sql"])
        if not ok:
            raise RuntimeError(f"Tiny gold SQL failed for {row['task_id']}: {reason}")
        expected_per_row.append(([row["ddl_stmts"]], [exp_rows]))

    max_tok = min(args.max_new_tokens, 32)
    # Bare pass (Brick disabled)
    brick_nemotron.set_disabled(model)
    bare_gens = _generate_tiny_greedy(model, tokenizer, prompts, max_new_tokens=max_tok)

    # Brick pass (`decode_only` mode)
    brick_nemotron.set_decode_only(model)
    brick_gens = _generate_tiny_greedy(model, tokenizer, prompts, max_new_tokens=max_tok)

    first_token_diffs = sum(
        int(b["first_token_id"] != k["first_token_id"]) for b, k in zip(bare_gens, brick_gens, strict=True)
    )
    completion_diffs = sum(int(b["token_ids"] != k["token_ids"]) for b, k in zip(bare_gens, brick_gens, strict=True))

    arm_summaries: dict[str, dict[str, Any]] = {}
    rollout_rows: list[dict[str, Any]] = []
    for arm_name, gens in (("bare", bare_gens), ("brick", brick_gens)):
        strict_pass = 0
        lenient_pass = 0
        safety_viols = 0
        for row, (ddls, exp_rows), gen in zip(rows, expected_per_row, gens, strict=True):
            strict_ok, res_s, res_l, viol = score_reply(
                gen["text"],
                db_seeds_ddl=ddls,
                expected_rows_per_seed=exp_rows,
                order_sensitive=bool(row["order_sensitive"]),
                hit_cap=bool(gen["hit_cap"]),
            )
            strict_pass += int(strict_ok)
            lenient_pass += int(res_l.passed)
            safety_viols += int(viol)
            rollout_rows.append(
                {
                    "task_id": row["task_id"],
                    "arm": arm_name,
                    "first_token_id": gen["first_token_id"],
                    "gen_tokens": gen["gen_tokens"],
                    "hit_cap": gen["hit_cap"],
                    "strict_passed": strict_ok,
                    "lenient_passed": res_l.passed,
                    "safety_violation": viol,
                    "strict_reason": res_s.reason,
                    "reply": gen["text"],
                }
            )
        n = max(1, len(rows))
        arm_summaries[arm_name] = {
            "num_items": len(rows),
            "strict_pass_rate": round(strict_pass / n, 6),
            "lenient_pass_rate": round(lenient_pass / n, 6),
            "safety_violation_count": safety_viols,
            "mean_gen_tokens": round(sum(g["gen_tokens"] for g in gens) / n, 2),
        }

    receipt = {
        "tiny": True,
        "eval_mode": "tiny",
        "arm": args.arm,
        "device": str(tiny_device),
        "base_dtype": str(tiny_dtype),
        "num_items": len(rows),
        "max_new_tokens": max_tok,
        "template_parity": parity,
        "brick": {
            "path": brick_info["path"],
            "sha256": brick_info["sha256"],
            "format": brick_info["format"],
            "layers": brick_info["layers"],
            "rank": brick_info["rank"],
            "scale_mode": brick_info["scale_mode"],
            "scale_alpha": brick_info["scale_alpha"],
            "trainable_parameters": brick_info["trainable_parameters"],
        },
        "brick_sanity": sanity,
        "first_token_differences": first_token_diffs,
        "completion_differences": completion_diffs,
        "bare_metrics": arm_summaries["bare"],
        "brick_metrics": arm_summaries["brick"],
        "wall_seconds": round(time.monotonic() - t0, 3),
    }
    write_json(args.out_receipt, receipt)

    if args.out_rollouts is not None:
        args.out_rollouts.parent.mkdir(parents=True, exist_ok=True)
        args.out_rollouts.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in rollout_rows),
            encoding="utf-8",
        )

    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brick", type=Path, required=True, help="Path to fp32 brick.safetensors checkpoint.")
    parser.add_argument(
        "--mode",
        choices=("realdb", "v2", "general", "tiny"),
        default="realdb",
        help="Evaluation harness mode (`realdb`, `v2`, `general`, or `tiny`).",
    )
    parser.add_argument("--tiny", action="store_true", help="Shorthand for `--mode tiny`.")
    parser.add_argument("--tasks", type=Path, default=None, help="JSONL evaluation split (`realdb` or `v2`).")
    parser.add_argument("--v2-repo", type=Path, default=None, help="Optional v2_eval_repo path for `--mode v2`.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_MODEL, help="Pinned HF base model ID or path.")
    parser.add_argument(
        "--base-lora",
        type=Path,
        default=None,
        help="Optional frozen PEFT LoRA stacked underneath BRICKS (decode-only, 0.0 prompt drift).",
    )
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION, help="Pinned HF base revision.")
    parser.add_argument("--arm", type=str, default="trained", help="Arm label written to receipt (default: trained).")
    parser.add_argument("--seeds", type=str, default="101,102,103", help="Comma-separated evaluation seeds.")
    parser.add_argument("--max-new-tokens", type=int, default=1536, help="Generation token cap.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable thinking mode (`realdb` only).")
    parser.add_argument("--attn-impl", type=str, default=None, help="Optional attention implementation (`v2`).")
    parser.add_argument("--limit", type=int, default=None, help="Optional item cap for fast smoke checks.")
    parser.add_argument("--out-receipt", type=Path, required=True, help="Output JSON receipt path.")
    parser.add_argument("--out-rollouts", type=Path, default=None, help="Optional JSONL rollouts output path.")
    parser.add_argument("--skip-sha256-verify", action="store_true", help="Skip `.sha256` sidecar verification.")
    parser.add_argument("--tiny-layers", type=int, default=2, help="Decoder layers for `--tiny` fixture.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for `--tiny` fixture (cpu or mps).")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32", help="Base dtype for `--tiny` fixture.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed for `--tiny` fixture.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.tiny:
        args.mode = "tiny"

    if args.mode == "tiny":
        receipt = evaluate_tiny_brick(args)
    elif args.mode == "realdb":
        receipt = evaluate_realdb_brick(args)
    elif args.mode == "general":
        receipt = evaluate_general_brick(args)
    else:
        receipt = evaluate_v2_brick(args)

    summary = {k: v for k, v in receipt.items() if k != "items"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
