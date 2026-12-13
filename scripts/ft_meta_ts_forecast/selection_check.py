"""Bound the effect of the observed development overlap, using only aggregate checkpoint scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.ft_meta_ts_forecast.decontamination import parse_ts_record
from scripts.ft_meta_ts_forecast.pinned_data import load_manifest, resolve


def matching_series(train: list[dict], dev: list[dict]) -> tuple[int, int]:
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
    return len(matched), sum((r["domain"], r["series_id"]) in sources for r in dev)


def sensitivity(manifest: dict, data_dir: Path | None, receipts: Path) -> dict:
    train = [
        parse_ts_record(json.loads(s))
        for s in resolve(manifest, "train_anchored.jsonl", data_dir).read_text().splitlines()
    ]
    dev = [json.loads(s) for s in resolve(manifest, "dev_eval.jsonl", data_dir).read_text().splitlines()]
    exact, linked = matching_series(train, dev)
    scores = {}
    probes = {}
    for path in sorted((receipts / "dev").glob("dev_arm_*_ckpt*.json")):
        arm, step = path.stem.removeprefix("dev_arm_").split("_ckpt")
        key = arm + step
        receipt = json.loads(path.read_text())
        if receipt["n_items"] != len(dev) or receipt["eval_jsonl_sha256"] != manifest["extra"]["dev_eval_sha256"]:
            raise ValueError("Development file differs from recorded input")
        aggregate = receipt["arms"]["trained"]["aggregate"]
        scores[key] = round(aggregate["calibrated_forecast_pass_rate"] * len(dev))
        probe = path.with_name("g1_probe_" + key + ".json")
        if probe.exists():
            probe_data = json.loads(probe.read_text())
            if probe_data["n_tasks"] != 100 or probe_data["pack_sha256"] != manifest["extra"]["g1_pack_sha256"]:
                raise ValueError("Unexpected selection probe")
            probes[key] = probe_data["verdict"]
    eligible = sorted((k for k, v in probes.items() if v == "NON_REGRESSION_PASS"), key=scores.get, reverse=True)
    first, second = eligible[:2]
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
    args = p.parse_args()
    directory = args.submission.parent / "receipts" / "ft_meta_ts_forecast"
    print(json.dumps(sensitivity(load_manifest(args.submission), args.data_dir, directory), indent=2, sort_keys=True))
