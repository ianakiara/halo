"""Build PREREG Section 1B `allenai/reward-bench-2` all-3 pairwise duels JSONL.

For every non-Ties item (1,763 items across Factuality, Precise IF, Math, Safety, Focus),
emits 3 pairwise duels comparing the chosen response against each of the 3 rejected responses:
  - `row_id`:   `f"rb2-{id}::d{duel_idx}"` (`duel_idx` in `{0, 1, 2}`)
  - `item_id`:  `f"rb2-{id}"` (NOTE: upstream `id` repeats across subsets for 40 pairs;
                downstream aggregation MUST group by `(subset, item_id)`.)
  - `duel_idx`: `0`, `1`, or `2`
  - `subset`:   upstream RB2 subset name
  - `prompt`, `chosen`, `rejected`: exact strings (ASCII-safe JSONL, zero `\u2028`/`\u2029` line breaks)

Ties items (102 items) are kept separate and counted, never mixed into the 5,289 non-Ties duels.
Never prints item text (blind clean-room staging).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def _first_str(value: Any) -> str:
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value)


def build_rb2_duels(
    records: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    """Convert raw RewardBench-2 rows into non-Ties all-3 pairwise duel rows.

    Returns `(duel_rows, ties_count, subset_item_counts)`.
    Fails closed if any non-Ties item does not have exactly 3 rejected responses
    or if `(subset, item_id)` is duplicated within the non-Ties split.
    """
    duels: list[dict[str, Any]] = []
    ties_count = 0
    seen_items: set[tuple[str, str]] = set()
    subset_counts: Counter[str] = Counter()

    for idx, row in enumerate(records):
        subset = str(row.get("subset", ""))
        if not subset:
            raise ValueError(f"Missing subset at record index {idx}")
        if subset == "Ties":
            ties_count += 1
            continue

        raw_id = row.get("id", idx)
        item_id = f"rb2-{raw_id}"
        key = (subset, item_id)
        if key in seen_items:
            raise ValueError(f"Duplicate (subset, item_id) key in RB2 source: {key}")
        seen_items.add(key)
        subset_counts[subset] += 1

        prompt = str(row["prompt"])
        chosen = _first_str(row["chosen"])
        rejected_list = row["rejected"]
        if not isinstance(rejected_list, list) or len(rejected_list) != 3:
            got = len(rejected_list) if isinstance(rejected_list, list) else type(rejected_list).__name__
            raise ValueError(f"Expected exactly 3 rejected responses for {key}, got {got}")

        for duel_idx, rej in enumerate(rejected_list):
            duels.append(
                {
                    "row_id": f"{item_id}::d{duel_idx}",
                    "item_id": item_id,
                    "duel_idx": duel_idx,
                    "subset": subset,
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": str(rej),
                }
            )

    return duels, ties_count, dict(sorted(subset_counts.items()))


def write_rb2_duels_jsonl(duels: list[dict[str, Any]], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=True) for row in duels]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    out_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build blind allenai/reward-bench-2 all-3 pairwise duels JSONL.")
    ap.add_argument("--dataset", default="allenai/reward-bench-2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--revision", default="7ff08853b0d5686e79b13fda8677024f566a104a")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expected-items", type=int, default=1763)
    ap.add_argument("--expected-ties", type=int, default=102)
    ap.add_argument(
        "--expected-sha256",
        default="0ec1e0ca8d6273be6a5ba39d59dc2a591fb0076c52db45b78fa7b5bb03bfb2cf",
    )
    args = ap.parse_args()

    ds = importlib.import_module("datasets").load_dataset(args.dataset, split=args.split, revision=args.revision)
    duels, ties_count, subset_counts = build_rb2_duels(ds)
    n_items = sum(subset_counts.values())
    if args.expected_items is not None and n_items != args.expected_items:
        raise ValueError(f"Expected {args.expected_items} non-Ties items, got {n_items}")
    if args.expected_ties is not None and ties_count != args.expected_ties:
        raise ValueError(f"Expected {args.expected_ties} Ties items, got {ties_count}")
    if len(duels) != 3 * n_items:
        raise ValueError(f"Expected {3 * n_items} duels, got {len(duels)}")

    digest = write_rb2_duels_jsonl(duels, args.out)
    if args.expected_sha256 and digest != args.expected_sha256:
        raise ValueError(f"SHA-256 mismatch: expected {args.expected_sha256}, got {digest}")
    # Blind output: counts and SHA only, never item text.
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "split": args.split,
                "n_non_ties_items": n_items,
                "n_duels": len(duels),
                "n_ties_items": ties_count,
                "subset_item_counts": subset_counts,
                "out": str(args.out),
                "sha256": digest,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
