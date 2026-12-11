"""Derive the writeup's headline and per-point figures from the kit's result.json, rounded against the entry (stdlib).

The writeup's own text rounds every measured value against the entry (AGENTS.md:79): throughputs and speedups, where
higher is better, the entry's down and the base's up; peak allocated GiB, where lower is better, the entry's up and the
base's down. The `result:` block in competition/submission.yaml is not touched here: it is the kit's printout
(`scripts/benchmarks/reference/judging.py` `build_result_block`), kept unchanged as README.md:181 requires.

Writes `receipts/headline_derived.json`:

- the geometric means of the base's and the head's throughputs over the points both sides fit, computed as the kit's
  `judging.geometric_mean` computes them (exp of the mean log), and the kit's gain (`verdict.gain`, the geometric mean
  of the per-point speedups), each exact and rounded;
- per measured point: both throughputs, the kit's speedup and both peak allocated GiB, rounded (head only where the
  base does not fit).

    python scripts/competition/opt_meta/derive_headline.py   # from the repo root
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any

RESULT = Path("results/muse-glimmer-30b-sft-lora-1gpu/result.json")
OUT = Path("scripts/competition/opt_meta/receipts/headline_derived.json")
SIDES = ("base", "head")


def against_entry(value: float | Decimal, places: int, *, round_up: bool) -> str:
    """``value`` (a float taken at its exact binary value) to ``places`` decimals, rounded up or down."""
    exact = value if isinstance(value, Decimal) else Decimal(value)
    return str(exact.quantize(Decimal(1).scaleb(-places), rounding=ROUND_CEILING if round_up else ROUND_FLOOR))


def geometric_mean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def rate(side: str, value: float) -> str:
    """Throughput, higher is better: the base's up, the head's down, to 1 decimal as the kit prints it."""
    return against_entry(value, 1, round_up=side == "base")


def peak_gib(side: str, value: float) -> str:
    """Peak allocated GiB, lower is better: the base's down, the head's up, to 1 decimal."""
    return against_entry(value, 1, round_up=side == "head")


def derive_values(result: dict[str, Any]) -> dict[str, Any]:
    measured = [p for p in result["points"] if p["base_fits"] and p["head_fits"]]
    if len(measured) != result["verdict"]["points_measured"]:
        raise ValueError(
            f"{len(measured)} points fit both sides, the verdict measured {result['verdict']['points_measured']}"
        )
    geomeans = {side: geometric_mean([p[f"{side}_rate"] for p in measured]) for side in SIDES}
    gain = result["verdict"]["gain"]
    headline = {
        "points_both_fit": len(measured),
        **{f"{side}_geomean": {"exact": geomeans[side], "rounded": rate(side, geomeans[side])} for side in SIDES},
        "gain": {
            "exact": gain,
            "rounded": against_entry(gain, 4, round_up=False),
            "percent_rounded": against_entry((Decimal(gain) - 1) * 100, 2, round_up=False),
        },
    }
    points: dict[str, dict[str, str]] = {}
    for p in result["points"]:
        sides = [side for side in SIDES if p[f"{side}_fits"]]
        entry = {f"{side}_rate": rate(side, p[f"{side}_rate"]) for side in sides}
        if len(sides) == 2:
            entry["speedup"] = against_entry(p["speedup"], 3, round_up=False)
        entry |= {f"{side}_peak_allocated_gib": peak_gib(side, p[f"{side}_peak_allocated_gib"]) for side in sides}
        points[p["key"]] = entry
    return {"headline": headline, "points": points}


def derive(root: Path) -> str:
    source = root / RESULT
    out = {
        "what": "the writeup's figures from the kit's result.json, rounded against the entry (AGENTS.md:79): "
        "throughputs and speedups the entry's down and the base's up, peak GiB the entry's up and the base's down; "
        "the yaml result: block stays the kit's printout (README.md:181). "
        "scripts/competition/opt_meta/derive_headline.py rebuilds this file byte for byte",
        "source": {str(RESULT): hashlib.sha256(source.read_bytes()).hexdigest()},
        **derive_values(json.loads(source.read_text(encoding="utf-8"))),
    }
    return json.dumps(out, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."), help="repo root (default: current directory)")
    args = ap.parse_args(argv)
    text = derive(args.root)
    (args.root / OUT).write_text(text, encoding="utf-8")
    print(f"{OUT.name} sha256={hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
