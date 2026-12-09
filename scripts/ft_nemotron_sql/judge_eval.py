"""One-command judge entry point: score a base model or a LoRA adapter on the locked sealed SQLite split.

Detects bare vs adapter, generates and SHA-checks `sealed.jsonl` at the default path when missing, scores any other
--tasks file as given (the locked split by its SHA-256, anything else after the fresh-file audit), runs 3 seeds with
the decoding the submitted receipts used, writes a new receipt per run (under `out/ft_nemotron_sql_judge/` in the
checkout by default; its name carries the arm, the model and the task file's SHA-256, and no run replaces another
run's files) and prints a JSON summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from scripts.ft_nemotron_sql.compare_receipts import EXPECTED_SEALED_SHA256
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
MANIFEST_FIELD_BY_ARM = {
    "bare": "result.baseline",
    "trained": "result.value",
    "prompted_bare": "result.points",
}
# In the checkout this file belongs to, whatever the working folder; `/out/` is git-ignored.
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "out" / "ft_nemotron_sql_judge"


def utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def select_tasks(tasks: Path) -> Path:
    """Return the task file to score.

    Only the default path is generated (and SHA-checked). Any other file must exist: a byte copy of the locked
    split is recognised by its SHA-256, and anything else is scored as a fresh file after the fresh-file audit.
    """
    if tasks == DEFAULT_TASKS_PATH:
        return resolve_tasks_path(tasks, auto_generate=True)
    if not tasks.is_file():
        raise FileNotFoundError(f"--tasks {tasks} does not exist; only the default {DEFAULT_TASKS_PATH} is generated")
    with tasks.open("rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() == EXPECTED_SEALED_SHA256:
            return tasks
    audit_fresh_tasks_file(tasks)
    return tasks


def publish(staged_receipt: Path, staged_rollouts: Path, out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Move a run's staged files to `<stem>[-n].json` / `<stem>[-n]_rollouts.jsonl` without replacing any file.

    Each name is claimed with a hard link, which fails when the target exists, so concurrent runs cannot take the
    same name; a taken name moves on to the next suffix. Files the run did not write are skipped. If any link fails,
    the names this attempt already claimed are released first, so no receipt is published without its rollouts.
    """
    n = 1
    while True:
        name = stem if n == 1 else f"{stem}-{n}"
        targets = (
            (staged_receipt, out_dir / f"{name}.json"),
            (staged_rollouts, out_dir / f"{name}_rollouts.jsonl"),
        )
        claimed: list[Path] = []
        try:
            for staged, final in targets:
                if staged.exists():
                    os.link(staged, final)
                    claimed.append(final)
        except OSError as exc:
            for final in claimed:
                final.unlink()
            if isinstance(exc, FileExistsError):
                n += 1
                continue
            raise
        for staged, _final in targets:
            staged.unlink(missing_ok=True)
        return targets[0][1], targets[1][1]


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
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Receipt folder (default {DEFAULT_OUT_DIR}). Each run writes new files.",
    )
    parser.add_argument("--dry-run-mode", choices=("gold", "buggy"), default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    source = model_source_from_args(args, allow_hub=args.dry_run_mode is None)
    arm = args.arm or ("trained" if source.adapter else "bare")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tasks_path = select_tasks(args.tasks)
    model = source.adapter or source.base_model or "model"
    model_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(Path(model).parts[-2:])).strip("_")[-80:] or "model"
    stamp = utc_stamp()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # A private staging folder per run; removed with anything left in it if the evaluation fails.
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=args.out_dir) as staging:
        staged_receipt, staged_rollouts = (
            Path(staging) / "receipt.json",
            Path(staging) / "rollouts.jsonl",
        )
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
            out_receipt=staged_receipt,
            out_rollouts=staged_rollouts,
            dry_run_mode=args.dry_run_mode,
            limit=args.limit,
        )
        stem = f"{arm}__{model_slug}__tasks-{receipt['tasks_sha256']}__{stamp}"
        out_receipt, _out_rollouts = publish(staged_receipt, staged_rollouts, args.out_dir, stem)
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
