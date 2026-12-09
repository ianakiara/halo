"""Build Halo Self-Distillation (Privileged-Hint Reverse-KL OPD) and SFT datasets for ft-nemotron.

Strictly reads ONLY `train.jsonl` (NEVER `screen.jsonl`, `dev.jsonl`, or `sealed.jsonl`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_self_distill_and_sft(
    train_tasks: list[dict[str, Any]],
    *,
    out_dir: Path,
    val_fraction: float = 0.05,
) -> dict[str, Any]:
    """Build Halo `self_distill.py` (Privileged-Hint Reverse-KL OPD) + `sft.py` JSONL splits from train_tasks ONLY."""
    bad_splits = {t.get("split") for t in train_tasks if t.get("split") != "train"}
    if bad_splits:
        raise ValueError(f"Refusing to build training dataset from non-train splits: {sorted(bad_splits)}")

    opd_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    for task in train_tasks:
        gold_block = f"```sql\n{task['gold_sql']}\n```"
        msgs = [
            {"role": "user", "content": task["prompt_bare"]},
            {"role": "assistant", "content": gold_block},
        ]
        opd_rows.append(
            {
                "task_id": task["task_id"],
                "domain": task["domain"],
                "archetype": task["archetype"],
                "messages": msgs,
                "answer": task["gold_sql"],
                "solution": task["diagnosis_hint"],
                "confidence": 1.0,
            }
        )
        sft_rows.append(
            {
                "task_id": task["task_id"],
                "domain": task["domain"],
                "archetype": task["archetype"],
                "messages": msgs,
            }
        )

    # Deterministic split into internal train / internal val (within train domains only).
    n_val = max(1, int(round(len(opd_rows) * val_fraction)))
    stride = max(2, len(opd_rows) // n_val)
    val_indices = set(range(0, len(opd_rows), stride))

    opd_train = [r for i, r in enumerate(opd_rows) if i not in val_indices]
    opd_val = [r for i, r in enumerate(opd_rows) if i in val_indices]
    sft_train = [r for i, r in enumerate(sft_rows) if i not in val_indices]
    sft_val = [r for i, r in enumerate(sft_rows) if i in val_indices]

    return {
        "opd_train_count": len(opd_train),
        "opd_val_count": len(opd_val),
        "opd_train_sha256": _write_jsonl(out_dir / "self_distill_train.jsonl", opd_train),
        "opd_val_sha256": _write_jsonl(out_dir / "self_distill_eval.jsonl", opd_val),
        "sft_train_sha256": _write_jsonl(out_dir / "sft_train.jsonl", sft_train),
        "sft_val_sha256": _write_jsonl(out_dir / "sft_eval.jsonl", sft_val),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Halo OPD/SFT datasets for ft-nemotron SQL repair.")
    parser.add_argument("--train-tasks", type=Path, required=True, help="Path to train.jsonl ONLY.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    train_tasks = _load_jsonl(args.train_tasks)
    summary: dict[str, Any] = {
        "train_tasks_count": len(train_tasks),
        "opd_and_sft": build_self_distill_and_sft(train_tasks, out_dir=args.out_dir),
    }

    manifest_path = args.out_dir / "dataset_build_receipt.json"
    manifest_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
