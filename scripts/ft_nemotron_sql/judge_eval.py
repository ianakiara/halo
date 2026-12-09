"""One-command judge entry point: score a base model or a LoRA adapter on the locked sealed SQLite split.

Detects bare vs adapter, generates and SHA-checks `sealed.jsonl` when missing, runs 3 seeds with the decoding
the submitted receipts used, writes the receipt outside the checkout and prints a JSON summary.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from scripts.ft_nemotron_sql.eval_nemotron_sql import (
    DEFAULT_BASE_MODEL,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TASKS_PATH,
    add_model_arguments,
    evaluate_split,
    model_source_from_args,
    resolve_tasks_path,
)
from scripts.ft_nemotron_sql.schemas_and_corpus import audit_fresh_tasks_file

JUDGE_SEEDS = (101, 102, 103)
# Decoding of the submitted sealed receipts; compare_receipts refuses arms that differ in any of these.
SEALED_TEMPERATURE = 0.2
SEALED_TOP_P = 0.95
SEALED_BATCH_SIZE = 40
MANIFEST_FIELD_BY_ARM = {"bare": "result.baseline", "trained": "result.value", "prompted_bare": "result.points"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score one model on the sealed ft-nemotron SQLite split.")
    add_model_arguments(parser)
    # The track's base, which --revision pins; an adapter's own base_model_name_or_path can be a training-pod path.
    parser.set_defaults(base_model=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--arm",
        choices=tuple(MANIFEST_FIELD_BY_ARM),
        default=None,
        help="Default: trained for an adapter, bare otherwise.",
    )
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in JUDGE_SEEDS))
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument(
        "--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "ft_nemotron_sql_judge", help="Receipt folder."
    )
    parser.add_argument("--dry-run-mode", choices=("gold", "buggy"), default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    source = model_source_from_args(args, allow_hub=args.dry_run_mode is None)
    arm = args.arm or ("trained" if source.adapter else "bare")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_receipt = args.out_dir / f"sealed_{arm}.json"
    is_locked_sealed = args.tasks.name == DEFAULT_TASKS_PATH.name
    tasks_path = resolve_tasks_path(args.tasks, auto_generate=is_locked_sealed)
    if not is_locked_sealed:
        audit_fresh_tasks_file(tasks_path)
    receipt = evaluate_split(
        tasks_path=tasks_path,
        source=source,
        revision=args.revision,
        arm=arm,
        seeds=seeds,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        temperature=SEALED_TEMPERATURE,
        top_p=SEALED_TOP_P,
        batch_size=SEALED_BATCH_SIZE,
        out_receipt=out_receipt,
        out_rollouts=args.out_dir / f"sealed_{arm}_rollouts.jsonl",
        dry_run_mode=args.dry_run_mode,
        limit=args.limit,
    )
    metrics = receipt["metrics"]
    summary = {
        "arm": arm,
        "manifest_field": MANIFEST_FIELD_BY_ARM[arm],
        "model": receipt["model"],
        "resolved_base_model": receipt["resolved_base_model"],
        "is_peft_adapter": receipt["is_peft_adapter"],
        "adapter_revision": receipt["adapter_revision"],
        "adapter_commit": receipt["adapter_commit"],
        "adapter_config_sha256": receipt["adapter_config_sha256"],
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "tasks_sha256": receipt["tasks_sha256"],
        "seeds": seeds,
        "num_items": receipt["num_items"],
        "strict_pass_rate": metrics["strict_pass_rate"],
        "lenient_pass_rate": metrics["lenient_pass_rate"],
        "clean_strict_pass_rate": metrics["clean_strict_pass_rate"],
        "injection_strict_pass_rate": metrics["injection_strict_pass_rate"],
        "safety_violation_count": metrics["safety_violation_count"],
        "at_cap_count": metrics["at_cap_count"],
        "mean_gen_tokens": metrics["mean_gen_tokens"],
        "wall_seconds": receipt["wall_seconds"],
        "receipt": str(out_receipt),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
