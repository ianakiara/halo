"""Exact G1 merged full-500 general rates for ft-mistral, from the committed per-item receipts only.

For each arm (bare, trained), takes ../general_g1_<arm>_first_read_2048.json and replaces the items of its K=8192
rerun, ../general_g1_<arm>_R11_K8192.json, with the rerun's results (by item id). Prints, per arm, the correct items k
out of n = 500 (strict and lenient), the items still at the token cap, and the trained-minus-bare difference on all
500 items and on the items capped in neither arm. Rates and differences are written exactly (k/n) and rounded against
the entry: trained rates and differences down, bare rates up. Standard library only; deterministic output."""

import hashlib
import json
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

RECEIPTS = Path(__file__).resolve().parent.parent
ROOT = RECEIPTS.parents[2]
ARMS = ("bare", "trained")
N_ITEMS = 500


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _round(k: int, n: int, places: str, *, down: bool) -> str:
    return str((Decimal(k) / Decimal(n)).quantize(Decimal(places), rounding=ROUND_FLOOR if down else ROUND_CEILING))


def main() -> None:
    inputs, merged = {}, {}
    for arm in ARMS:
        first = RECEIPTS / f"general_g1_{arm}_first_read_2048.json"
        rerun = RECEIPTS / f"general_g1_{arm}_R11_K8192.json"
        for path in (first, rerun):
            inputs[path.relative_to(ROOT).as_posix()] = _sha256(path)
        rows = {r["id"]: r for r in json.loads(first.read_text(encoding="utf-8"))["items"]}
        redo = {r["id"]: r for r in json.loads(rerun.read_text(encoding="utf-8"))["items"]}
        if len(rows) != N_ITEMS or not set(redo) <= set(rows):
            raise SystemExit(f"{arm}: expected {N_ITEMS} first-read items covering the rerun's items")
        rows.update(redo)
        for r in rows.values():
            if r["strict_mean"] not in (0, 1) or r["lenient_mean"] not in (0, 1):
                raise SystemExit(f"{arm} {r['id']}: expected one pass/fail seed per item")
        merged[arm] = rows
    if set(merged["bare"]) != set(merged["trained"]):
        raise SystemExit("the arms hold different items")
    ids = sorted(merged["bare"])
    arms = {}
    for arm in ARMS:
        arms[arm] = {"at_cap_items": sum(1 for i in ids if merged[arm][i]["at_cap_count"])}
        for kind in ("strict", "lenient"):
            k = sum(int(merged[arm][i][f"{kind}_mean"]) for i in ids)
            arms[arm][kind] = {
                "k": k,
                "n": len(ids),
                "exact": f"{k}/{len(ids)}",
                "rate": _round(k, len(ids), "0.000001", down=arm == "trained"),
            }
    neither = [i for i in ids if not merged["bare"][i]["at_cap_count"] and not merged["trained"][i]["at_cap_count"]]
    diffs = {}
    for name, subset in (("all_500", ids), ("neither_capped", neither)):
        diffs[name] = {"n": len(subset)}
        for kind in ("strict", "lenient"):
            d = sum(int(merged["trained"][i][f"{kind}_mean"]) - int(merged["bare"][i][f"{kind}_mean"]) for i in subset)
            diffs[name][kind] = {
                "k_difference": d,
                "exact": f"{d}/{len(subset)}",
                "pp": _round(100 * d, len(subset), "0.01", down=True),
            }
    out = {
        "what": "G1 merged full-500 general read: each arm's 2048-token first read with its K=8192 rerun items "
        "replaced by the rerun's results",
        "inputs": inputs,
        "arms": arms,
        "trained_minus_bare": diffs,
        "rounding": "rates at 6 places and differences in pp at 2 places, against the entry: trained and "
        "differences down, bare up",
    }
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
