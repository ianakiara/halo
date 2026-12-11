"""Blindly build the pre-declared 300-item stratified RB2 subset for secondary `G0_cot` comparison.

Reads ONLY `(subset, item_id)` from `reward_bench_2_all3_duels.jsonl` (`0ec1e0ca...`), draws
exactly 300 of 1,763 items proportionally across all 5 non-Ties subsets using deterministic
hash ordering (`sha256(f"rb2-cot300-20261208:{subset}|{item_id}")`), writes:
  - `rb2_cot300_manifest.json` (ordered `[{"subset", "item_id"}]` + `ids_sha256` + subset counts)
  - `reward_bench_2_cot300_duels.jsonl` (exact 900 duels = 300 items x 3 rejected, ASCII-safe)

Never prints any item text (strict clean-room blind staging).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

RB2_ALL3_SHA = "0ec1e0ca8d6273be6a5ba39d59dc2a591fb0076c52db45b78fa7b5bb03bfb2cf"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def proportional_quotas(counts: dict[str, int], target: int = 300) -> dict[str, int]:
    total = sum(counts.values())
    raw = {k: (counts[k] * target) / total for k in sorted(counts)}
    floors = {k: int(v) for k, v in raw.items()}
    rem = target - sum(floors.values())
    # Largest-remainder allocation (tie-break deterministically by subset name)
    order = sorted(counts.keys(), key=lambda k: (-(raw[k] - floors[k]), k))
    for k in order[:rem]:
        floors[k] += 1
    assert sum(floors.values()) == target
    return floors


def main() -> None:
    ap = argparse.ArgumentParser(description="Build blind stratified 300-item RB2 subset for secondary G0_cot.")
    ap.add_argument("--rb2-duels", type=Path, required=True)
    ap.add_argument("--out-manifest", type=Path, required=True)
    ap.add_argument("--out-duels", type=Path, required=True)
    ap.add_argument("--n-items", type=int, default=300)
    args = ap.parse_args()

    raw_bytes = args.rb2_duels.read_bytes()
    if _sha(raw_bytes) != RB2_ALL3_SHA:
        raise ValueError(f"RB2 all-3 duels SHA mismatch: expected {RB2_ALL3_SHA}")

    by_sub_items: dict[str, set[str]] = defaultdict(set)
    duels_by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        sub = str(obj["subset"])
        iid = str(obj["item_id"])
        by_sub_items[sub].add(iid)
        duels_by_key[(sub, iid)].append(line)

    counts = {sub: len(ids) for sub, ids in sorted(by_sub_items.items())}
    assert sum(counts.values()) == 1763, f"Expected 1763 items, got {sum(counts.values())}"
    quotas = proportional_quotas(counts, target=args.n_items)

    selected: list[dict[str, str]] = []
    out_lines: list[str] = []
    for sub in sorted(quotas):
        ranked = sorted(by_sub_items[sub], key=lambda iid: _sha(f"rb2-cot300-20261208:{sub}|{iid}".encode()))
        chosen_ids = ranked[: quotas[sub]]
        for iid in chosen_ids:
            duel_lines = duels_by_key[(sub, iid)]
            assert len(duel_lines) == 3
            selected.append({"subset": sub, "item_id": iid})
            out_lines.extend(duel_lines)

    ids_canon = "\n".join(f"{x['subset']}|{x['item_id']}" for x in selected).encode("utf-8")
    ids_sha = _sha(ids_canon)

    args.out_duels.parent.mkdir(parents=True, exist_ok=True)
    duels_bytes = ("\n".join(out_lines) + "\n").encode("utf-8")
    args.out_duels.write_bytes(duels_bytes)
    duels_sha = _sha(duels_bytes)

    manifest = {
        "schema": "rb2_cot300_manifest_v1",
        "source_rb2_all3_sha256": RB2_ALL3_SHA,
        "hash_salt": "rb2-cot300-20261208",
        "n_items": len(selected),
        "n_duels": len(out_lines),
        "subset_quotas": quotas,
        "ids_sha256": ids_sha,
        "duels_jsonl_sha256": duels_sha,
        "items": selected,
    }
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    args.out_manifest.write_bytes(manifest_bytes)
    manifest_sha = _sha(manifest_bytes)

    # Blind output: counts & SHAs only, never item text.
    print(
        json.dumps(
            {
                "n_items": len(selected),
                "n_duels": len(out_lines),
                "subset_quotas": quotas,
                "ids_sha256": ids_sha,
                "duels_jsonl_sha256": duels_sha,
                "manifest_sha256": manifest_sha,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
