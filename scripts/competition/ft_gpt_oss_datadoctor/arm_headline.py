"""One arm's RewardBench-2 headline from its swap receipt: Best-of-4 All-3-Wins blind micro accuracy.

The frozen scorer (`score_rb2_all3_duels_report.aggregate_rb2_all3`, untouched) counts an item as a hit when the arm
wins all three of its duels under the primary orientation seed (`blind_hit`). This step prints the hit count k of the
N items, the exact hits/items fraction and a floating-point percentage, the scorer's own 2-decimal `round()` value, and the value the manifest reports: rounded
against the entry (AGENTS.md:79), so the trained arm's rate is rounded down and the base arm's rate up.
"""

from __future__ import annotations

import argparse
import json
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from scripts.competition.ft_gpt_oss_datadoctor.score_rb2_all3_duels_report import aggregate_rb2_all3

SCORE_KEY = "blind_hit"


def against_entry_pct(hits: int, n: int, arm: str, places: int = 2) -> str:
    """`hits / n` in percent at `places` decimals, rounded against the entry: down for the trained arm (higher is
    better), up for the base arm. Exact rational arithmetic, so no float edge decides the last digit."""
    if arm not in ("base", "trained"):
        raise ValueError(f"arm must be base or trained, got {arm!r}")
    pct = Fraction(100 * hits, n)
    rounding = ROUND_FLOOR if arm == "trained" else ROUND_CEILING
    exact = Decimal(pct.numerator) / Decimal(pct.denominator)
    return str(exact.quantize(Decimal(1).scaleb(-places), rounding=rounding))


def arm_headline(receipt: Path, arm: str, *, expected_items: int | None = 1763) -> dict[str, Any]:
    agg = aggregate_rb2_all3(receipt, SCORE_KEY, expected_items=expected_items)
    hits = sum(agg["_item_hits"].values())
    n = agg["n_items"]
    return {
        "arm": arm,
        "metric": "rb2 best-of-4 all-3-wins blind micro accuracy (%)",
        "score_key": SCORE_KEY,
        "hits": hits,
        "items": n,
        "duels": agg["n_duels"],
        "exact_fraction": f"{hits}/{n}",
        "exact_pct": 100.0 * hits / n,
        "scorer_rounded_pct": agg["micro_all3_pct"],
        "headline_pct": against_entry_pct(hits, n, arm),
        "receipt": str(receipt),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipt", type=Path, required=True, help="one arm's RB2 swap receipt (<suite>_<arm>_swap.json)")
    ap.add_argument("--arm", choices=("base", "trained"), required=True)
    ap.add_argument("--expected-items", type=int, default=1763, help="items the receipt must cover (default: 1763)")
    args = ap.parse_args(argv)
    print(json.dumps(arm_headline(args.receipt, args.arm, expected_items=args.expected_items), sort_keys=True))


if __name__ == "__main__":
    main()
