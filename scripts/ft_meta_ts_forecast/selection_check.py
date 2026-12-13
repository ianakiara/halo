"""Bound the effect of the observed development overlap, using only aggregate checkpoint scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.ft_meta_ts_forecast.decontamination import parse_ts_record
from scripts.ft_meta_ts_forecast.pinned_data import load_manifest, resolve


def _linked(train: list[dict], dev: list[dict]) -> tuple[int, list[dict]]:
    """Recheck the specific M3/M1 three-month shift. The full audit covers other shifts."""

    def histories(rows, domain):
        for idx, row in enumerate(rows):
            if row is not None and row["domain"] == domain:
                values = np.asarray(row["input_series"], dtype=float)
                if values.shape == (48,) and np.isfinite(values).all():
                    yield idx, values

    def normalized(x):
        x = x - x.mean(axis=1, keepdims=True)
        return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))

    x = np.stack([v for _, v in histories(train, "monash_m3_monthly")])
    idx, y = zip(*histories(dev, "monash_m1_monthly"), strict=True)
    y = np.stack(y)
    match = (normalized(x[:, 3:]) @ normalized(y[:, :-3]).T > 0.99999) | (
        normalized(x[:, :-3]) @ normalized(y[:, 3:]).T > 0.99999
    )
    matched = [dev[idx[i]] for i in np.flatnonzero(match.any(axis=0))]
    sources = {(r["domain"], r["series_id"]) for r in matched}
    return len(matched), [r for r in dev if (r["domain"], r["series_id"]) in sources]


def matching_series(train: list[dict], dev: list[dict]) -> tuple[int, int]:
    exact, links = _linked(train, dev)
    return exact, len(links)


def bound_after_exclusion(score: int, stats: dict, dev: list[dict], removed: list[dict]) -> tuple[int, int]:
    """Bounds using only known group totals. An abstention on a trap is a task pass."""
    if len(stats) != 1 or stats[0]["n_total"] != len(dev):
        raise ValueError("Expected the recorded single development pass")
    row = stats[0]
    if not np.isclose(row["calibrated_forecast_pass_rate"] * len(dev), score, atol=1e-8, rtol=0):
        raise ValueError("Development score disagrees with aggregate")
    kind = "insufficient_history"

    def is_short(r):
        return r["gold_decision"] == "abstain" and r["trap_type"] == kind

    n = sum(map(is_short, dev))
    k = sum(map(is_short, removed))
    group = row["by_trap"][kind]
    passes = group["abstention_recall"] * n
    if group["n_total"] != n or not 0 <= k <= n or not 0 <= passes <= n or abs(passes - round(passes)) > 1e-8:
        raise ValueError("Invalid short-history group counts")
    # Out of k removed, at most all k can pass and at most n-passes can fail.
    known_min = max(0, k - (n - round(passes)))
    known_max = min(k, round(passes))
    return score - known_max - (len(removed) - k), score - known_min


def sensitivity(manifest: dict, data_dir: Path | None, receipts: Path, *, linked_bounds: bool = False) -> dict:
    train = [
        parse_ts_record(json.loads(s))
        for s in resolve(manifest, "train_anchored.jsonl", data_dir).read_text().splitlines()
    ]
    dev = [json.loads(s) for s in resolve(manifest, "dev_eval.jsonl", data_dir).read_text().splitlines()]
    exact, linked_rows = _linked(train, dev)
    linked = len(linked_rows)
    stats = {}
    scores = {}
    probes = {}
    for path in sorted((receipts / "dev").glob("dev_arm_*_ckpt*.json")):
        arm, step = path.stem.removeprefix("dev_arm_").split("_ckpt")
        key = arm + step
        receipt = json.loads(path.read_text())
        if receipt["n_items"] != len(dev) or receipt["eval_jsonl_sha256"] != manifest["extra"]["dev_eval_sha256"]:
            raise ValueError("Development file differs from recorded input")
        aggregate = receipt["arms"]["trained"]["aggregate"]
        stats[key] = receipt["arms"]["trained"]["per_seed"]
        scores[key] = round(aggregate["calibrated_forecast_pass_rate"] * len(dev))
        probe = path.with_name("g1_probe_" + key + ".json")
        if probe.exists():
            probe_data = json.loads(probe.read_text())
            if probe_data["n_tasks"] != 100 or probe_data["pack_sha256"] != manifest["extra"]["g1_pack_sha256"]:
                raise ValueError("Unexpected selection probe")
            probes[key] = probe_data["verdict"]
    eligible = sorted((k for k, v in probes.items() if v == "NON_REGRESSION_PASS"), key=scores.get, reverse=True)
    first, second = eligible[:2]
    if linked_bounds:
        bounds = {k: bound_after_exclusion(scores[k], stats[k], dev, linked_rows) for k in eligible}
        return {
            "scope": "Sensitivity of recorded passes after removing the linked M1 pair. Only checkpoints with a recorded passing 100-question probe. No new inference or checkpoint selection.",
            "dev_before": len(dev),
            "dev_after": len(dev) - linked,
            "shifted_windows": exact,
            "removed_types": sorted(r["trap_type"] for r in linked_rows),
            "observed_pass_counts": {k: scores[k] for k in eligible},
            "short_history_pass_counts": {
                k: round(
                    stats[k][0]["by_trap"]["insufficient_history"]["abstention_recall"]
                    * stats[k][0]["by_trap"]["insufficient_history"]["n_total"]
                )
                for k in eligible
            },
            "short_history_total": sum(r["trap_type"] == "insufficient_history" for r in dev),
            "possible_pass_counts_after": bounds,
            "observed_leader": first,
            "minimum_lead": bounds[first][0] - max(bounds[k][1] for k in eligible[1:]),
            "checks_without_probe": sorted(set(scores) - set(probes)),
        }
    gap = scores[first] - scores[second]
    return {
        "scope": "Legacy DEV on candidates with a recorded passing 100-question probe. Count bounds, no re-scoring.",
        "dev_size": len(dev),
        "passes": scores,
        "probes": probes,
        "missing_probe": sorted(set(scores) - set(probes)),
        "observed_leader": first,
        "runner_up": second,
        "lead": gap,
        "matched_dev_windows": exact,
        "linked_dev_rows_including_traps": linked,
        "lead_lower_bound_drop_windows": gap - exact,
        "lead_lower_bound_drop_linked_rows": gap - linked,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--submission", type=Path, default=Path("competition/submission.yaml"))
    p.add_argument("--linked-bounds", action="store_true")
    args = p.parse_args()
    directory = args.submission.parent / "receipts" / "ft_meta_ts_forecast"
    print(
        json.dumps(
            sensitivity(load_manifest(args.submission), args.data_dir, directory, linked_bounds=args.linked_bounds),
            indent=2,
            sort_keys=True,
        )
    )
