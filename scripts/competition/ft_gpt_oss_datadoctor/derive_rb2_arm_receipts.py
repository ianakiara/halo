"""Derive the two shipped per-arm RB2 receipts from the full per-arm vLLM swap receipts (stdlib only).

The full receipts (`rb2_base_swap.json`, `rb2_trained_swap.json`, about 3 MB each) are the inputs that
`receipts/rb2_1024_vllm_comparison_and_validity.json` cites by SHA-256 (`sources.base_receipt_sha256`,
`sources.trained_receipt_sha256`). This script writes, byte for byte:

- `receipts/rb2_1024_vllm_arm_aggregates.json`: each arm's aggregates (`extra`: elapsed seconds, mean generated tokens,
  call counts, rates) and engine, with the source SHA-256; no per-item rows, no host paths.
- `receipts/rb2_1024_vllm_blind_hits.json`: each arm's per-item blind hits (duels d0 d1 d2) that the headline is scored
  from, with the source SHA-256.

    python scripts/competition/ft_gpt_oss_datadoctor/derive_rb2_arm_receipts.py --base rb2_base_swap.json \
        --trained rb2_trained_swap.json --out-dir scripts/competition/ft_gpt_oss_datadoctor/receipts

`--repeat r2` (or `r3`) writes the same two files for a later generation pass of the same eval_command, under
`receipts/rb2_repeats/<pass>/`, with descriptions that name that pass and its own source receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

AGGREGATES_NAME = "rb2_1024_vllm_arm_aggregates.json"
BLIND_HITS_NAME = "rb2_1024_vllm_blind_hits.json"
ENGINE_KEYS = ("kind", "server_version", "concurrency", "served_model", "served_parent", "clock")
AGGREGATES_WHAT = (
    "aggregates of the two per-arm RB2 vLLM swap receipts that rb2_1024_vllm_comparison_and_validity.json cites by "
    "SHA-256 (sources.base_receipt_sha256, sources.trained_receipt_sha256); per-item rows and pod paths removed. The "
    "writeup's wall seconds/minutes, mean generated tokens and the 1.90x / 2.49x ratios are rounded against the entry "
    "from these values."
)
BLIND_HITS_WHAT = (
    "per-item RB2 blind hits (duels d0 d1 d2; 1 = blind_hit 1.0, 0 = blind_hit 0.0) of both arms, trimmed from the "
    "per-arm vLLM swap receipts that rb2_1024_vllm_comparison_and_validity.json cites; "
    "tests/cpu/test_ft_gpt_oss_datadoctor_arm_headline.py rebuilds the receipt items from it"
)
REPEAT_AGGREGATES_WHAT = (
    "aggregates of the two per-arm RB2 vLLM swap receipts of generation pass {repeat} (the r1 eval_command run again on "
    "the same frozen adapters), each cited by SHA-256 in source_receipt_sha256; per-item rows and pod paths removed. "
    "The writeup uses this pass only for its blind all-3 hits (rb2_1024_vllm_blind_hits.json beside this file); its "
    "other figures are pass r1's."
)
REPEAT_BLIND_HITS_WHAT = (
    "per-item RB2 blind hits (duels d0 d1 d2; 1 = blind_hit 1.0, 0 = blind_hit 0.0) of both arms in generation pass "
    "{repeat}, trimmed from that pass's per-arm vLLM swap receipts (trimmed_from_sha256); derive_writeup_values.py and "
    "tests/cpu/test_ft_gpt_oss_datadoctor_arm_headline.py read it"
)


def _load(path: Path, arm: str) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("arm") != arm:
        raise ValueError(f"{path} is the {data.get('arm')!r} arm receipt, expected {arm!r}")
    return data, hashlib.sha256(raw).hexdigest()


def arm_aggregates(data: dict[str, Any], sha256: str) -> dict[str, Any]:
    engine = data["generation_engine"]
    return {
        "source_receipt_sha256": sha256,
        "arm": data["arm"],
        "mode": data["mode"],
        "seeds": data["seeds"],
        "n_items": data["n_items"],
        "dataset_sha256": data["dataset_sha256"],
        "checkpoint_fingerprint": data["checkpoint_fingerprint"],
        "git_head": data["git_head"],
        "generation_engine": {k: engine[k] for k in ENGINE_KEYS},
        "extra": data["extra"],
    }


def arm_blind_hits(data: dict[str, Any], sha256: str) -> dict[str, Any]:
    by_subset: dict[str, dict[str, list[str | None]]] = defaultdict(dict)
    for rec in data["items"]:
        if rec["blind_hit"] not in (0.0, 1.0):
            raise ValueError(f"blind_hit {rec['blind_hit']!r} at {rec['row_id']!r} is not 0 or 1")
        item_id, sep, duel = rec["row_id"].rpartition("::d")
        if not sep or duel not in ("0", "1", "2"):
            raise ValueError(f"row_id {rec['row_id']!r} is not <item_id>::d0, ::d1 or ::d2")
        bits = by_subset[rec["subset"]].setdefault(item_id, [None, None, None])
        if bits[int(duel)] is not None:
            raise ValueError(f"duplicate duel {rec['row_id']!r} in subset {rec['subset']!r}")
        bits[int(duel)] = "1" if rec["blind_hit"] == 1.0 else "0"
    hits = {
        subset: {item_id: "".join(b for b in bits if b is not None) for item_id, bits in sorted(items.items())}
        for subset, items in sorted(by_subset.items())
    }
    if any(len(v) != 3 for items in hits.values() for v in items.values()):
        raise ValueError("every RB2 item needs exactly duels d0, d1 and d2")
    n = sum(len(items) for items in hits.values())
    k = sum(v == "111" for items in hits.values() for v in items.values())
    return {"trimmed_from_sha256": sha256, "items": n, "all3_hits": k, "hits": hits}


def derive(base: Path, trained: Path, repeat: str | None = None) -> dict[str, str]:
    """Return {file name: exact file text} for the two derived receipts (of pass r1, or of the named ``repeat``)."""
    loaded = {"base": _load(base, "base"), "trained": _load(trained, "trained")}
    if repeat is None:
        aggregates_what, blind_hits_what = AGGREGATES_WHAT, BLIND_HITS_WHAT
    else:
        aggregates_what = REPEAT_AGGREGATES_WHAT.format(repeat=repeat)
        blind_hits_what = REPEAT_BLIND_HITS_WHAT.format(repeat=repeat)
    aggregates = {"what": aggregates_what, "arms": {a: arm_aggregates(d, h) for a, (d, h) in loaded.items()}}
    blind_hits = {"what": blind_hits_what, "arms": {a: arm_blind_hits(d, h) for a, (d, h) in loaded.items()}}
    return {
        AGGREGATES_NAME: json.dumps(aggregates, indent=2, sort_keys=True) + "\n",
        BLIND_HITS_NAME: json.dumps(blind_hits, sort_keys=True, separators=(",", ":")) + "\n",
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="full base-arm swap receipt (rb2_base_swap.json)")
    ap.add_argument(
        "--trained", type=Path, required=True, help="full trained-arm swap receipt (rb2_trained_swap.json)"
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repeat", choices=("r2", "r3"), help="a later generation pass (default: pass r1)")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in derive(args.base, args.trained, args.repeat).items():
        (args.out_dir / name).write_text(text, encoding="utf-8")
        print(f"{name} sha256={hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
