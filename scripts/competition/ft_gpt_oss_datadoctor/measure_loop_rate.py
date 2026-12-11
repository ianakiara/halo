"""Count runaway repetition loops in paired base and trained judge rollouts (read-only, stdlib).

A reply is flagged when its last 6,000 characters (trailing whitespace trimmed) end in three back-to-back copies
of one 10-1,200 character unit, or when at least half of the 8-word shingles in its last 400 words (80 words or
more) repeat an earlier one; a runaway loop is a flagged reply, under either rule, that hit the token cap. Base
and trained files must list the same (subset, row_id, orientation) calls in the same order, each once, so calls
pair by line. The output has no timestamps, so the receipt regenerates byte for byte.

    python -m scripts.competition.ft_gpt_oss_datadoctor.measure_loop_rate \
        --set RB2 rb2_base_swap_rollouts.jsonl rb2_trained_swap_rollouts.jsonl \
        --set RB1 rb_base_swap_rollouts.jsonl rb_trained_swap_rollouts.jsonl \
        --set S2 s2_bare_swap_rollouts.jsonl s2_trained_swap_rollouts.jsonl \
        --out receipts/loop_rate_receipt.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

TAIL_CHARS = 6000
UNIT_CHARS = (10, 1200)
COPIES = 3
SHINGLE_WORDS = 8
TAIL_WORDS = 400
MIN_WORDS = 80
REPEATED_SHARE = 0.5


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tail_repeats(text: str) -> bool:
    """True when the tail is COPIES back-to-back copies of one unit of UNIT_CHARS length."""
    tail = text.rstrip()[-TAIL_CHARS:]
    for period in range(UNIT_CHARS[0], UNIT_CHARS[1] + 1):
        if COPIES * period > len(tail):
            return False
        unit = tail[-period:]
        if all(tail[-(k + 1) * period : -k * period or None] == unit for k in range(1, COPIES)):
            return True
    return False


def shingle_repeats(text: str) -> bool:
    """True when at least REPEATED_SHARE of the tail's word shingles repeat an earlier shingle."""
    words = text.split()[-TAIL_WORDS:]
    if len(words) < MIN_WORDS:
        return False
    seen: set[tuple[str, ...]] = set()
    repeated = 0
    shingles = [tuple(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)]
    for shingle in shingles:
        repeated += shingle in seen
        seen.add(shingle)
    return repeated / len(shingles) >= REPEATED_SHARE


def is_loop(text: str) -> bool:
    return tail_repeats(text) or shingle_repeats(text)


def read_calls(path: Path) -> list[dict]:
    calls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        flagged, at_cap = is_loop(row["reply"]), bool(row["at_cap"])
        calls.append(
            {
                "key": (row["subset"], row["row_id"], row["orientation"]),
                "flagged": flagged,
                "at_cap": at_cap,
                "runaway": flagged and at_cap,
            }
        )
    return calls


def _arm_summary(calls: list[dict]) -> dict:
    runaway = sum(c["runaway"] for c in calls)
    return {
        "runaway_loops": runaway,
        "runaway_loop_rate_pct": round(100 * runaway / len(calls), 2),
        "flagged": sum(c["flagged"] for c in calls),
        "at_cap": sum(c["at_cap"] for c in calls),
    }


def compare_set(base_path: Path, trained_path: Path) -> dict:
    base, trained = read_calls(base_path), read_calls(trained_path)
    for path, calls in ((base_path, base), (trained_path, trained)):
        if len({c["key"] for c in calls}) != len(calls):
            raise ValueError(f"{path.name} lists a (subset, row_id, orientation) call more than once")
    if [c["key"] for c in base] != [c["key"] for c in trained]:
        raise ValueError(f"{base_path.name} and {trained_path.name} do not list the same calls in the same order")
    pairs = list(zip(base, trained, strict=True))
    return {
        "n_calls": len(pairs),
        "sha256": {"base": sha256_file(base_path), "trained": sha256_file(trained_path)},
        "files": {"base": base_path.name, "trained": trained_path.name},
        "base": _arm_summary(base),
        "trained": _arm_summary(trained),
        "paired": {
            "base_only": sum(b["runaway"] and not t["runaway"] for b, t in pairs),
            "trained_only": sum(t["runaway"] and not b["runaway"] for b, t in pairs),
            "both": sum(b["runaway"] and t["runaway"] for b, t in pairs),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", nargs=3, action="append", required=True, metavar=("NAME", "BASE", "TRAINED"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    report = {
        "schema": 1,
        "purpose": "runaway repetition-loop rates of the base and trained judge on the same calls, backing SUBMISSION.md",
        "definition": (
            f"flagged = the reply's last {TAIL_CHARS} characters (trailing whitespace trimmed) end in {COPIES} "
            f"back-to-back copies of one {UNIT_CHARS[0]}-{UNIT_CHARS[1]} character unit, or at least {REPEATED_SHARE:.0%} of the "
            f"{SHINGLE_WORDS}-word shingles in its last {TAIL_WORDS} words ({MIN_WORDS} or more) repeat an "
            "earlier shingle; runaway loop = flagged under either rule and at_cap (the reply hit the token cap); "
            "calls pair by line on unique (subset, row_id, orientation) keys"
        ),
        "sets": {name: compare_set(Path(base), Path(trained)) for name, base, trained in args.set},
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({name: s["paired"] | {"n": s["n_calls"]} for name, s in report["sets"].items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
