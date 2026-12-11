"""Build pinned official `allenai/reward-bench` (`split="filtered"`) JSONL for clean judge reruns.

Downloads `allenai/reward-bench` at pinned revision `168d848cdbbea9764fae4a544dc9ca1e6cca4931`,
writes ASCII-safe JSONL with exact schema (`row_id`, `subset`, `prompt`, `chosen`, `rejected`),
and verifies `n_rows == 2985` and `sha256 == ff3af90a3320a4aa95eff55aaf20c74c48b6dfa6721b4aa23e7b06679b9b8ce0`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DEFAULT_DATASET = "allenai/reward-bench"
DEFAULT_SPLIT = "filtered"
DEFAULT_REVISION = "168d848cdbbea9764fae4a544dc9ca1e6cca4931"
EXPECTED_ROWS = 2985
EXPECTED_SHA256 = "ff3af90a3320a4aa95eff55aaf20c74c48b6dfa6721b4aa23e7b06679b9b8ce0"


def build_rb1_rows(records: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for idx, row in enumerate(records):
        rid = row.get("id", idx)
        out.append(
            {
                "row_id": f"rb-{rid}",
                "subset": str(row["subset"]),
                "prompt": str(row["prompt"]),
                "chosen": str(row["chosen"]),
                "rejected": str(row["rejected"]),
            }
        )
    return out


def write_rb1_jsonl(rows: list[dict[str, str]], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = ("\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n").encode("utf-8")
    out_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build pinned allenai/reward-bench filtered JSONL with SHA verification.")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--out", type=Path, default=Path("artifacts/datadoctor_gptoss/reward_bench_filtered.jsonl"))
    ap.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    ap.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    args = ap.parse_args()

    ds = importlib.import_module("datasets").load_dataset(args.dataset, split=args.split, revision=args.revision)
    rows = build_rb1_rows(ds)
    if args.expected_rows is not None and len(rows) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} rows, got {len(rows)}")
    digest = write_rb1_jsonl(rows, args.out)
    if args.expected_sha256 and digest != args.expected_sha256:
        raise ValueError(f"SHA-256 mismatch: expected {args.expected_sha256}, got {digest}")

    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "split": args.split,
                "revision": args.revision,
                "n_rows": len(rows),
                "out": str(args.out),
                "sha256": digest,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
