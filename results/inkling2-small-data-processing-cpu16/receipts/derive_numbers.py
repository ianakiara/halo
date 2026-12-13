#!/usr/bin/env python3
"""Recompute the values competition/SUBMISSION.md, SUBMISSION_DETAILS.md and the manifest prose state, from the
receipts committed beside this script, and print them as JSON (the committed derived_numbers.json is this output).

usage: python3 derive_numbers.py <results/row dir> <entry>
Inputs (all committed): result.json (vs db5cca3f), ab_vs_lock_33d4e983.json (vs the parent lock),
receipts/ni_vs_w2_result.json (vs the prior wave-2 head), receipts/cold_pinned_summary.json (run.minutes) and, when
present, receipts/first_vs_db5cca3f_result.json and receipts/superseded_*_result.json (earlier runs vs db5cca3f). Text values round against the entry (AGENTS.md:79): this branch's
rates and ratios down, the base's rates up, noise margins up; launch seconds to hundredths, the base's down
and this branch's up.
"""

import hashlib
import json
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path


def down(x, nd):
    return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-nd), ROUND_FLOOR))


def secs(x, rounding):
    """Seconds at 2 decimals against the entry (base down, this branch up), trailing zeros dropped (45.00 -> 45)."""
    return format(Decimal(repr(x)).quantize(Decimal("0.01"), rounding).normalize(), "f")


def up(x, nd):
    return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-nd), ROUND_CEILING))


def main(d, entry):
    d = Path(d)
    names = {
        "result": "result.json",
        "lock": "ab_vs_lock_33d4e983.json",
        "w2": "receipts/ni_vs_w2_result.json",
        "cold": "receipts/cold_pinned_summary.json",
        "first": "receipts/first_vs_db5cca3f_result.json",
        "x3": "receipts/final_tree_x3_result.json",
    }
    raw = {k: (d / v).read_bytes() for k, v in names.items() if (d / v).exists()}
    res, lock, w2 = (json.loads(raw[k]) for k in ("result", "lock", "w2"))
    cs = json.loads(raw["cold"])
    cold = next(r for r in (cs.get("cold_rows") or cs["rows"]) if r["entry"] == entry)
    pin = cold.get("pin") or f"taskset -c {cold['cpu_affinity']}"
    p, lp, wp = res["points"][0], lock["points"][0], w2["points"][0]
    gain = res["verdict"]["gain"]
    lr, ni = lp["head_rate"] / lp["base_rate"], wp["head_rate"] / wp["base_rate"]
    minutes = -(-int(Decimal(repr(cold["wall_seconds"])) * 1000) // 60000)
    text = {
        "B": up(p["base_rate"], 1),
        "H": down(p["head_rate"], 1),
        "G": down(gain, 4),
        "PCT": down((gain - 1) * 100, 2),
        "NZ": up(p["noise_margin"] * 100, 2),
        "BW": secs(p["base_launch_seconds"], ROUND_FLOOR),
        "HW": secs(p["head_launch_seconds"], ROUND_CEILING),
        "LB": up(lp["base_rate"], 1),
        "LH": down(lp["head_rate"], 1),
        "LR": down(lr, 4),
        "LP": down((lr - 1) * 100, 2),
        "LN": up(lp["noise_margin"] * 100, 2),
        "NI": down(ni, 4),
        "NIN": up(wp["noise_margin"] * 100, 2),
        "CW": repr(cold["wall_seconds"]),
        "MIN": str(minutes),
    }
    out = {
        "what": "values the text states, computed by derive_numbers.py from the receipts beside it; text rounds "
        "against the entry (AGENTS.md:79): this branch's rates and ratios down, the base's rates up, noise "
        "margins up, the base's launch seconds down and this branch's up",
        "sources_sha256": {names[k]: hashlib.sha256(v).hexdigest() for k, v in sorted(raw.items())},
        "vs_db5cca3f": {
            "head_commit": res["head_commit"],
            "base_rate": p["base_rate"],
            "head_rate": p["head_rate"],
            "gain": gain,
            "gain_pct": (gain - 1) * 100,
            "noise_pct": p["noise_margin"] * 100,
            "base_launch_seconds": p["base_launch_seconds"],
            "head_launch_seconds": p["head_launch_seconds"],
        },
        "vs_lock": {
            "base_commit": lock["base_commit"],
            "base_rate": lp["base_rate"],
            "head_rate": lp["head_rate"],
            "ratio": lr,
            "ratio_pct": (lr - 1) * 100,
            "noise_pct": lp["noise_margin"] * 100,
        },
        "vs_prior_wave2_head": {
            "base_commit": w2["base_commit"],
            "base_rate": wp["base_rate"],
            "head_rate": wp["head_rate"],
            "ratio": ni,
            "noise_pct": wp["noise_margin"] * 100,
            "within_noise": wp["within_noise"],
        },
        "run_minutes": {
            "wall_seconds": cold["wall_seconds"],
            "minutes": minutes,
            "rule": "ceil(wall_seconds / 60)",
            "halo_tree": cold["halo_tree"],
            "pin": pin,
        },
        "text": text,
    }
    if "x3" in raw:
        x3 = json.loads(raw["x3"])
        xp = x3["points"][0]
        xr = xp["head_rate"] / xp["base_rate"]
        out["final_tree_x3"] = {
            "base_commit": x3["base_commit"],
            "head_commit": x3["head_commit"],
            "repeats": x3["repeats"],
            "base_rate": xp["base_rate"],
            "head_rate": xp["head_rate"],
            "ratio": xr,
            "noise_pct": xp["noise_margin"] * 100,
            "verdict_pass": x3["verdict"]["pass"],
        }
        text.update({"XR": down(xr, 4), "XN": up(xp["noise_margin"] * 100, 2)})
    rec = d / "receipts"
    runs = [("result.json", raw["result"])] + [
        (f"receipts/{f.name}", f.read_bytes())
        for f in sorted([*rec.glob("*_vs_db5cca3f_result.json"), *rec.glob("superseded_*_result.json")])
        if f.read_bytes() != raw["result"]  # result.json is a byte copy of one receipt: count that run once
    ]
    if len(runs) > 1:
        js = sorted(((n, json.loads(b)) for n, b in runs), key=lambda t: t[1]["verdict"]["gain"])
        out["vs_db5cca3f_runs"] = []
        for k, (n, j) in enumerate(js, 1):
            q = j["points"][0]
            out["vs_db5cca3f_runs"].append(
                {
                    "receipt": n,
                    "gain": j["verdict"]["gain"],
                    "base_rate": q["base_rate"],
                    "head_rate": q["head_rate"],
                    "noise_pct": q["noise_margin"] * 100,
                    "head_commit": j["head_commit"],
                }
            )
            out["sources_sha256"][n] = hashlib.sha256(dict(runs)[n]).hexdigest()
            text.update(
                {
                    f"R{k}G": down(j["verdict"]["gain"], 4),
                    f"R{k}N": up(q["noise_margin"] * 100, 2),
                    f"R{k}B": up(q["base_rate"], 1),
                    f"R{k}H": down(q["head_rate"], 1),
                }
            )
        landing = sorted(rec.glob("landing_tree_*_vs_db5cca3f_result.json"))
        assert any(f.read_bytes() == raw["result"] for f in landing), "result.json is not the landing-tree run"
    if "first" in raw:
        fp = json.loads(raw["first"])["points"][0]
        out["first_vs_db5cca3f"] = {
            "base_rate": fp["base_rate"],
            "head_rate": fp["head_rate"],
            "noise_pct": fp["noise_margin"] * 100,
        }
        text.update(
            {"FB": up(fp["base_rate"], 1), "FH": down(fp["head_rate"], 1), "FN": up(fp["noise_margin"] * 100, 2)}
        )
    return out


if __name__ == "__main__":
    sys.stdout.write(json.dumps(main(sys.argv[1], sys.argv[2]), indent=1) + "\n")
