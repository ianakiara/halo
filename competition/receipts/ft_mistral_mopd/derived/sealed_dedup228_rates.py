"""Exact deduplicated sealed rates for ft-mistral, from the committed per-item receipts only.

Reads ../sealed_<arm>_10s.json (each item's strict_seeds and lenient_seeds over seeds 101..110) and the drop_ids of
../sealed_dedup_prompt_bare.json, keeps the 228 items that are not train duplicates, and prints, per arm, the passing
rollouts k out of the n = 228 x 10 kept rollouts, plus the shipped adapter's item-level strict wins and losses against
each other arm. Each rate is written as k/n and as a decimal rounded against the entry at 6 places: the shipped adapter
down, every other arm up. Standard library only; the output is deterministic (sorted keys)."""

import hashlib
import json
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

RECEIPTS = Path(__file__).resolve().parent.parent
ROOT = RECEIPTS.parents[2]
SHIPPED = "unified_mopd_bal"
ARMS = ("bare", "prompted_bare", SHIPPED)
N_KEPT = 228


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rate(k: int, n: int, *, entry: bool) -> str:
    return str(
        (Decimal(k) / Decimal(n)).quantize(Decimal("0.000001"), rounding=ROUND_FLOOR if entry else ROUND_CEILING)
    )


def main() -> None:
    audit = RECEIPTS / "sealed_dedup_prompt_bare.json"
    drop = sorted(str(d["id"]) for d in json.loads(audit.read_text(encoding="utf-8"))["drop_ids"])
    inputs = {audit.relative_to(ROOT).as_posix(): _sha256(audit)}
    items = {}
    for arm in ARMS:
        path = RECEIPTS / f"sealed_{arm}_10s.json"
        inputs[path.relative_to(ROOT).as_posix()] = _sha256(path)
        rows = json.loads(path.read_text(encoding="utf-8"))["items"]
        items[arm] = {r["task_id"]: r for r in rows if r["task_id"] not in drop}
    ids = sorted(items[SHIPPED])
    if len(ids) != N_KEPT or any(sorted(items[arm]) != ids for arm in ARMS):
        raise SystemExit(f"expected the same {N_KEPT} kept items in every arm")

    def passed(arm: str, task_id: str, kind: str) -> int:
        seeds = [int(v) for v in items[arm][task_id][f"{kind}_seeds"]]
        if len(seeds) != 10 or any(v not in (0, 1) for v in seeds):
            raise SystemExit(f"{arm} {task_id}: expected 10 pass/fail seeds")
        return sum(seeds)

    arms = {}
    for arm in ARMS:
        arms[arm] = {}
        for kind in ("strict", "lenient"):
            k, n = sum(passed(arm, i, kind) for i in ids), 10 * len(ids)
            arms[arm][kind] = {"k": k, "n": n, "exact": f"{k}/{n}", "rate": _rate(k, n, entry=arm == SHIPPED)}
    versus = {}
    for arm in ARMS[:-1]:
        diffs = [passed(SHIPPED, i, "strict") - passed(arm, i, "strict") for i in ids]
        versus[arm] = {
            "strict_item_wins": sum(d > 0 for d in diffs),
            "strict_item_losses": sum(d < 0 for d in diffs),
            "strict_item_ties": sum(d == 0 for d in diffs),
        }
    out = {
        "what": "deduplicated sealed split: 228 items x 10 seeds per arm, the 12 drop_ids removed",
        "inputs": inputs,
        "dropped_ids": drop,
        "n_items": len(ids),
        "arms": arms,
        "shipped_vs": versus,
        "rounding": "rate = k/n at 6 places, against the entry: shipped adapter down, other arms up",
    }
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
