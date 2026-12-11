"""Fail-closed PREREG Section 1B scorer for `allenai/reward-bench-2` all-3 pairwise duels.

Aggregates `eval_rewardbench_genrm.py` per-duel outputs on `reward_bench_2_all3_duels.jsonl`
(1,763 non-Ties items x 3 rejected = 5,289 duels) into exact PREREG Section 1B scores:
  - Groups strictly by `(subset, item_id)` because upstream `rb2-N` IDs repeat across
    subsets for 40 item pairs.
  - Fails closed (`ValueError` -> exit 1) if any `row_id` does not match `^(.+)::d([012])$`,
    if any `(subset, item_id)` lacks the exact duel set `{0, 1, 2}`, if `n_items` differs
    from `--expected-items` (default 1,763), or if Base and Trained item sets differ.
  - Best-of-4 All-3-Wins item accuracy: item = 1 iff chosen unambiguously wins ALL 3 duels
    (`>= 0.999`; `0.5` flip/tie NEVER counts as a win).
  - Exact two-sided McNemar test + paired bootstrap 95% CI on `blind_hit` (G1 vs G0, seed 17),
    `swap_vote_score` (G2 vs G0_swap, confidence tie-break), and `swap_vote_strict`
    (G2 vs G0_swap, strict both-orientation agreement).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_DUEL_ID_RE = re.compile(r"^(.+)::d([012])$")


def _exact_mcnemar_p(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail_int = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2 * tail_int) / (1 << n))


def aggregate_rb2_all3(
    eval_json_path: Path,
    score_key: str,
    *,
    expected_items: int | None = 1763,
) -> dict[str, Any]:
    data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    items = data.get("items") or data.get("per_item")
    if not isinstance(items, list) or not items:
        raise ValueError(f"No evaluation items found in {eval_json_path}")

    by_item: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)
    for idx, rec in enumerate(items):
        if "row_id" not in rec or "subset" not in rec:
            raise ValueError(f"Missing row_id or subset at index {idx} in {eval_json_path}")
        rid = str(rec["row_id"])
        sub = str(rec["subset"])
        if not sub:
            raise ValueError(f"Empty subset for row_id={rid!r} in {eval_json_path}")
        if sub == "Ties":
            raise ValueError(f"Unexpected Ties row in non-Ties RB2 duels file: {rid!r}")

        m = _DUEL_ID_RE.match(rid)
        if not m:
            raise ValueError(f"Malformed RB2 duel row_id {rid!r} (expected '<item_id>::d0|1|2') in {eval_json_path}")
        item_id, duel_idx = m.group(1), int(m.group(2))
        if score_key not in rec:
            raise ValueError(f"Missing score_key {score_key!r} for row_id={rid!r} in {eval_json_path}")

        key = (sub, item_id)
        if duel_idx in by_item[key]:
            raise ValueError(f"Duplicate duel index d{duel_idx} for {key} in {eval_json_path}")
        # Strict win only: unambiguous 1.0 (0.5 flip/tie NEVER counts as a win).
        by_item[key][duel_idx] = 1 if float(rec[score_key]) >= 0.999 else 0

    bad = {
        f"{sub}|{iid}": sorted(duels.keys()) for (sub, iid), duels in by_item.items() if set(duels.keys()) != {0, 1, 2}
    }
    if bad:
        sample = sorted(bad.items())[:5]
        raise ValueError(f"{len(bad)} RB2 items lack exact duel set {{0,1,2}}, e.g. {sample}")

    if expected_items is not None and len(by_item) != expected_items:
        raise ValueError(
            f"Expected {expected_items} RB2 items in {eval_json_path}, got {len(by_item)} ({len(items)} duels)"
        )

    item_hits: dict[str, int] = {}
    by_sub_all3: dict[str, list[int]] = defaultdict(list)
    by_sub_duel: dict[str, list[int]] = defaultdict(list)

    for (sub, item_id), duels in sorted(by_item.items()):
        vals = [duels[0], duels[1], duels[2]]
        all3 = 1 if all(v == 1 for v in vals) else 0
        composite_key = f"{sub}|{item_id}"
        item_hits[composite_key] = all3
        by_sub_all3[sub].append(all3)
        by_sub_duel[sub].extend(vals)

    per_sub = {
        sub: {
            "n_items": len(vals),
            "all3_acc_pct": round(100.0 * float(np.mean(vals)), 2),
            "duel_acc_pct": round(100.0 * float(np.mean(by_sub_duel[sub])), 2),
        }
        for sub, vals in sorted(by_sub_all3.items())
    }
    macro_all3 = float(np.mean([v["all3_acc_pct"] for v in per_sub.values()]))
    micro_all3 = 100.0 * float(np.mean(list(item_hits.values())))
    micro_duel = 100.0 * float(np.mean([v for lst in by_sub_duel.values() for v in lst]))
    return {
        "n_items": len(item_hits),
        "n_duels": len(items),
        "macro_all3_pct": round(macro_all3, 2),
        "micro_all3_pct": round(micro_all3, 2),
        "micro_duel_pct": round(micro_duel, 2),
        "per_subset": per_sub,
        "_item_hits": item_hits,
    }


def compare_rb2(
    base_path: Path,
    trained_path: Path,
    score_key: str,
    *,
    expected_items: int | None = 1763,
) -> dict[str, Any]:
    b = aggregate_rb2_all3(base_path, score_key, expected_items=expected_items)
    t = aggregate_rb2_all3(trained_path, score_key, expected_items=expected_items)
    b_keys = set(b["_item_hits"])
    t_keys = set(t["_item_hits"])
    if b_keys != t_keys:
        only_b = sorted(b_keys - t_keys)[:3]
        only_t = sorted(t_keys - b_keys)[:3]
        raise ValueError(
            f"Base and trained receipts cover different RB2 item sets "
            f"(only_base={len(b_keys - t_keys)} {only_b}, only_trained={len(t_keys - b_keys)} {only_t})"
        )

    common = sorted(b_keys)
    b_arr = np.array([b["_item_hits"][k] for k in common], dtype=np.int32)
    t_arr = np.array([t["_item_hits"][k] for k in common], dtype=np.int32)
    n01 = int(np.sum((b_arr == 0) & (t_arr == 1)))
    n10 = int(np.sum((b_arr == 1) & (t_arr == 0)))
    p_exact = _exact_mcnemar_p(n01, n10)
    mcnemar_p = round(p_exact, 6) if p_exact >= 1e-4 else float(f"{p_exact:.6e}")

    rng = np.random.default_rng(20261208)
    diffs = t_arr - b_arr
    boots = rng.choice(diffs, size=(2000, len(diffs)), replace=True).mean(axis=1) * 100.0
    ci = [
        round(float(np.quantile(boots, 0.025)), 2),
        round(float(np.quantile(boots, 0.975)), 2),
    ]

    delta_micro = round(t["micro_all3_pct"] - b["micro_all3_pct"], 2)
    delta_macro = round(t["macro_all3_pct"] - b["macro_all3_pct"], 2)
    stat_sig_positive = (delta_micro > 0.0) and (mcnemar_p < 0.05 or ci[0] > 0.0)

    del b["_item_hits"]
    del t["_item_hits"]
    return {
        "score_key": score_key,
        "n_paired_items": len(common),
        "base": b,
        "trained": t,
        "delta_micro_all3_pp": delta_micro,
        "delta_macro_all3_pp": delta_macro,
        "mcnemar": {"wins_trained": n01, "wins_base": n10, "p_value": mcnemar_p},
        "micro_delta_ci95_pp": ci,
        "stat_sig_positive": stat_sig_positive,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail-closed RewardBench-2 Best-of-4 All-3-Wins scorer.")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--trained", type=Path, required=True)
    ap.add_argument(
        "--keys",
        nargs="+",
        default=["blind_hit", "swap_vote_score", "swap_vote_strict"],
    )
    ap.add_argument("--expected-items", type=int, default=1763)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = {k: compare_rb2(args.base, args.trained, k, expected_items=args.expected_items) for k in args.keys}
    payload = json.dumps(out, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
