"""Recompute conservatively rounded numbers for opt-gemma V3.1 prose from committed receipts."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES_DIR = HERE.parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _floor(val: float, decimals: int) -> str:
    scale = 10**decimals
    return f"{math.floor(val * scale) / scale:.{decimals}f}"


def _ceil(val: float, decimals: int) -> str:
    scale = 10**decimals
    return f"{math.ceil(val * scale) / scale:.{decimals}f}"


def _parse_kv_txt(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def main() -> None:
    result_path = RES_DIR / "result.json"
    ab_path = HERE / "same_host_ab_v3_vs_daf09725.json"
    ab_env_path = HERE / "same_host_ab_env.txt"

    res = json.loads(result_path.read_text(encoding="utf-8"))
    pt = res["points"][0]
    cold = pt["checks"]["cold_launches"]
    whole = pt["checks"]["whole_launch"]

    base_rate = float(pt["base_rate"])
    head_rate = float(pt["head_rate"])
    gain = float(res["verdict"]["gain"])
    gain_pct = (gain - 1.0) * 100.0
    noise_pct = float(pt["noise_margin"]) * 100.0
    base_prep_s = float(cold["base"]["measured_median_s"])
    head_prep_s = float(cold["head"]["measured_median_s"])
    head_prep_wu_s = float(cold["head"]["warm_up_s"])
    head_prep_cold_ratio_exact = head_prep_wu_s / head_prep_s
    head_prep_cold_ratio_kit = float(cold["head"]["ratio"])
    base_launch_s = float(pt["base_launch_seconds"])
    head_launch_s = float(pt["head_launch_seconds"])
    launch_ratio = base_launch_s / head_launch_s
    warm_up_launch_s = float(cold["head"]["warm_up_launch_s"])
    head_launch_cold_ratio = warm_up_launch_s / head_launch_s

    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    ab_env = _parse_kv_txt(ab_env_path)
    ab_base_rate = statistics.median(float(r["input_rows_per_second"]) for r in ab["base"])
    ab_head_rate = statistics.median(float(r["input_rows_per_second"]) for r in ab["head"])
    ab_base_tot = statistics.median(float(r["total_s"]) for r in ab["base"])
    ab_head_tot = statistics.median(float(r["total_s"]) for r in ab["head"])
    ab_base_map = statistics.median(float(r["stage_seconds"]["map operation (tokenizing train)"]) for r in ab["base"])
    ab_head_map = statistics.median(float(r["stage_seconds"]["map operation (tokenizing train)"]) for r in ab["head"])
    ab_ratio = float(ab["ratio"])
    ab_pct = (ab_ratio - 1.0) * 100.0

    derived = {
        "what": (
            "Conservatively rounded values computed by derive_numbers.py directly from committed receipts "
            "(head rates/ratios/time saved rounded down; base rates/noise margins/head seconds/warm-up ratios rounded up; "
            "base seconds rounded down)."
        ),
        "sources_sha256": {
            "result.json": _sha256(result_path),
            "receipts/same_host_ab_v3_vs_daf09725.json": _sha256(ab_path),
            "receipts/same_host_ab_env.txt": _sha256(ab_env_path),
        },
        "vs_db5cca3f": {
            "head_commit": res["head_commit"],
            "base_commit": res["base_commit"],
            "base_rate": base_rate,
            "head_rate": head_rate,
            "gain": gain,
            "gain_pct": gain_pct,
            "noise_pct": noise_pct,
            "base_prep_median_s": base_prep_s,
            "head_prep_median_s": head_prep_s,
            "head_prep_warm_up_s": head_prep_wu_s,
            "head_prep_cold_ratio": head_prep_cold_ratio_exact,
            "head_prep_cold_ratio_kit_rounded": head_prep_cold_ratio_kit,
            "base_launch_seconds": base_launch_s,
            "head_launch_seconds": head_launch_s,
            "head_warm_up_launch_s": warm_up_launch_s,
            "head_launch_cold_ratio": head_launch_cold_ratio,
            "launch_to_exit_ratio": launch_ratio,
            "clock_saved_s": float(whole["clock_saved_s"]),
            "launch_saved_s": float(whole["launch_saved_s"]),
        },
        "same_host_ab_vs_daf09725_xeon_8cpu": {
            "base_commit": ab["base_commit"],
            "head_commit": ab["head"][0]["halo_commit"],
            "head_source_trees": {
                "halo": "6bade07b01a96a7d18cc4c176df8ad0e2835277d",
                "halo/data/pipeline/native_bpe": "84658ac1ece1241f345881eba05d17ef40eac139",
                "halo/data/pipeline/native_bpe/csrc": "1ed037ad5131ff28c7acd99c4f7dc7b1bd6f41d8",
                "tests": "8cf37aab72fb3bbe0e22f273fb6f49b57d550d1c",
            },
            "relation_to_final_head": (
                "Same-host A/B measured pre-fix V3 commit 3c32261c (trees above) vs daf09725 on 8 pinned Xeon vCPUs. "
                "Final measured commit c177bbc139d1efc4f2ab900bfef51de1287045d1 adds the load-time aliased-vocab-ID "
                "guard and isolated-byte ordering fix in hbpe_json_build.c plus a regression test, and was re-measured "
                "directly by the official 10-repeat 16-CPU compare.py run."
            ),
            "host": {
                "uname": ab_env.get("uname", ""),
                "cpu": ab_env.get("cpu", ""),
                "gcc": ab_env.get("gcc", ""),
                "nproc": int(ab_env.get("nproc", ab["head"][0]["cpu_count"])),
                "cpus_pinned": ab["head"][0]["cpus_pinned"],
            },
            "workers": ab["head"][0]["workers"],
            "repeats": len(ab["head"]),
            "base_rate": ab_base_rate,
            "head_rate": ab_head_rate,
            "ratio": ab_ratio,
            "ratio_pct": ab_pct,
            "base_tot_s": ab_base_tot,
            "head_tot_s": ab_head_tot,
            "base_map_s": ab_base_map,
            "head_map_s": ab_head_map,
            "map_ratio": ab_base_map / ab_head_map,
            "digest_exact": bool(ab["digest_exact"]),
        },
        "historical_epyc_7b13_reference": {
            "measured_commit": "c0bc3baac9cdb0cf3ae68d03e9a4a733711ef322",
            "prior_lock_commit": "daf09725267c2b6aa58e8b4ee131ad1c978b5134",
            "host_cpu": "AMD EPYC 7B13",
            "gain_conservative": 31.263,
            "note": (
                "Historical 31.2630x on AMD EPYC 7B13 was measured on c0bc3baa (per daf09725 "
                "competition/SUBMISSION.md:43-52) before daf09725 Python hardening."
            ),
        },
        "run_minutes": {
            "warm_up_launch_s": warm_up_launch_s,
            "median_launch_s": head_launch_s,
            "minutes_cached": math.ceil(warm_up_launch_s / 60.0),
            "minutes_conservative_with_download": 2,
            "pin": "taskset -c 0-15",
        },
        "text": {
            "B": _ceil(base_rate, 1),
            "H": _floor(head_rate, 1),
            "G": _floor(gain, 4),
            "PCT": _floor(gain_pct, 2),
            "NZ": _ceil(noise_pct, 2),
            "BP": _floor(base_prep_s, 3),
            "HP": _ceil(head_prep_s, 4),
            "WU_P": _ceil(head_prep_wu_s, 3),
            "WU_PREP_R": _ceil(head_prep_cold_ratio_exact, 3),
            "BW": _floor(base_launch_s, 1),
            "HW": _ceil(head_launch_s, 1),
            "LR_E2E": _floor(launch_ratio, 2),
            "WU_L": _ceil(warm_up_launch_s, 1),
            "WU_LAUNCH_R": _ceil(head_launch_cold_ratio, 3),
            "CLK_SAVED": _floor(float(whole["clock_saved_s"]), 2),
            "LCH_SAVED": _floor(float(whole["launch_saved_s"]), 2),
            "AB_B": _ceil(ab_base_rate, 1),
            "AB_H": _floor(ab_head_rate, 1),
            "AB_R": _floor(ab_ratio, 4),
            "AB_PCT": _floor(ab_pct, 2),
            "AB_MAP_R": _floor(ab_base_map / ab_head_map, 2),
        },
    }

    out_path = HERE / "derived_numbers.json"
    rendered = json.dumps(derived, indent=1) + "\n"
    if "--check" in sys.argv:
        existing = out_path.read_text(encoding="utf-8")
        if existing != rendered:
            raise SystemExit("derived_numbers.json is stale; re-run derive_numbers.py")
        sys.stdout.write("derived_numbers.json matches receipts.\n")
    else:
        out_path.write_text(rendered, encoding="utf-8")
        sys.stdout.write(f"Wrote {out_path}\n")


if __name__ == "__main__":
    main()
