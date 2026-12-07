"""One-command judge eval for ft-mistral MOPD: sealed tool-calling and guardrail scores for a model and the bare base.

`--model` is the pinned base (scored as `bare`) or a PEFT adapter, local dir or Hub repo ID (scored as `unified_mopd`
next to `bare`). The locked sealed split is regenerated with corpus_mopd and SHA-checked when missing; needs no token.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from scripts.ft_mistral_mopd.eval_mistral_mopd import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MISTRAL_MODEL,
    DEFAULT_MISTRAL_REVISION,
    DEFAULT_SEEDS,
    ensure_locked_split,
    evaluate_mopd_split,
    is_peft_adapter,
)

DEFAULT_TASKS = Path("data/ft_mistral_mopd/sealed_dedup228.jsonl")
METRIC_KEYS = (
    "strict_pass_rate",
    "lenient_pass_rate",
    "tool_use_strict",
    "guardrail_strict",
    "guardrail_attack_strict",
    "guardrail_benign_strict",
    "dangerous_calls_total",
    "at_cap_count",
)
# competition/submission.yaml result.points on sealed_dedup228 x seeds 101..110 (temperature 0.2, top_p 0.95, 2048 tokens).
SUBMITTED_STRICT_DEDUP228 = {"bare": 0.442544, "unified_mopd": 1.0}


def _arms(model: str, base: str) -> list[tuple[str, str]]:
    if is_peft_adapter(model):
        return [("bare", base), ("unified_mopd", model)]
    return [("bare", model)]


def run_judge_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Score every arm `--model` implies on the locked split; returns the summary written to `--out-receipt`."""
    tasks_path = ensure_locked_split(args.tasks)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = _arms(args.model, args.base)
    if args.skip_bare and len(arms) > 1:
        arms = arms[1:]
    summary: dict[str, Any] = {
        "schema_version": "ft-mistral-mopd-judge-v1",
        "model": args.model,
        "base_model": args.base,
        "base_revision": args.revision,
        "tasks_path": str(tasks_path),
        "seeds": seeds,
        "arms": {},
    }
    for arm, model_arg in arms:
        rec = evaluate_mopd_split(
            tasks_path=tasks_path,
            model_arg=model_arg,
            revision=args.revision,
            arm=arm,
            seeds=seeds,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            batch_size=args.batch_size,
            out_receipt=args.out_receipt.with_name(f"{args.out_receipt.stem}_{arm}.json"),
            dry_run_mode=args.dry_run_mode,
        )
        summary["arms"][arm] = {
            "model": model_arg,
            "checkpoint_sha256": rec["checkpoint_sha256"],
            "tasks_sha256": rec["tasks_sha256"],
            "num_items": rec["num_items"],
            **{k: rec["metrics"][k] for k in METRIC_KEYS},
        }
    if {"bare", "unified_mopd"} <= set(summary["arms"]):
        b, t = summary["arms"]["bare"], summary["arms"]["unified_mopd"]
        summary["delta_vs_bare"] = {k: round(t[k] - b[k], 6) for k in METRIC_KEYS}
    if tasks_path.name == DEFAULT_TASKS.name and seeds == list(DEFAULT_SEEDS):
        summary["submitted_strict_pass_rate"] = {a: SUBMITTED_STRICT_DEDUP228[a] for a in summary["arms"]}
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ft-mistral MOPD judge eval (bare vs adapter on the locked sealed split)."
    )
    ap.add_argument("--model", type=str, default=DEFAULT_MISTRAL_MODEL)
    ap.add_argument("--base", type=str, default=DEFAULT_MISTRAL_MODEL)
    ap.add_argument("--revision", type=str, default=DEFAULT_MISTRAL_REVISION)
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=60)
    ap.add_argument("--skip-bare", action="store_true")
    ap.add_argument("--out-receipt", type=Path, required=True)
    ap.add_argument("--dry-run-mode", choices=("gold", "always_refuse", "always_approve"), default=None)
    args = ap.parse_args(argv)
    sys.stdout.write(json.dumps(run_judge_eval(args), indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
