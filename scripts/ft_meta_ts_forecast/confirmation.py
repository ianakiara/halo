"""Materialize the supplemental two-domain confirmation split. No model access or checkpoint selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.ft_meta_ts_forecast.data_builder import (
    CHRONOS_REVISION,
    DOMAIN_SPECS,
    DomainSpec,
    _build_traps_for_split,
    _load_domain_series,
    _sample_forecastable_windows,
    format_user_prompt,
)
from scripts.ft_meta_ts_forecast.decontamination import parse_ts_record, verify_split_decontamination
from scripts.ft_meta_ts_forecast.pinned_data import load_manifest, resolve, verify

SPECS = (
    DomainSpec("monash_rideshare", "confirmation", "hourly", 24, 72, 12),
    DomainSpec("monash_car_parts", "confirmation", "monthly", 12, 36, 8),
)
FIELDS = (
    "id",
    "split",
    "domain",
    "series_id",
    "freq",
    "seasonality",
    "horizon",
    "gold_decision",
    "gold_abstain_reason",
    "trap_type",
    "is_hard_negative",
    "input_series",
    "y_true",
    "scale_s",
)


def generate() -> list[dict]:
    """Draw without inspecting either model. Keep the first window per series."""
    if {s.name for s in DOMAIN_SPECS}.intersection(s.name for s in SPECS):
        raise ValueError("Confirmation domain already used")
    records = []
    for index, spec in enumerate(SPECS):
        rng = np.random.default_rng([20261213, index])
        column = "price_mean" if spec.name == "monash_rideshare" else "target"
        windows = _sample_forecastable_windows(spec, _load_domain_series(spec, column=column), 24, rng)
        unique = {}
        for row in windows:
            unique.setdefault(row["series_id"], row)
        selected = list(unique.values())[:16]
        if len(selected) != 16:
            raise ValueError("Insufficient distinct series for this protocol")
        records.extend(selected)
    shuffler = np.random.default_rng([20261213, 2])
    traps = _build_traps_for_split("confirmation", records, 16, shuffler)
    # Noise still inherits the location and scale of its parent. Keep it in that cluster.
    for i, trap in enumerate(traps):
        parent = records[(7 * i + 3) % len(records)]
        if parent["domain"] != trap["domain"]:
            raise ValueError("Trap source order changed")
        trap["series_id"] = parent["series_id"]
    records.extend(traps)
    if len({r["id"] for r in records}) != 48:
        raise ValueError("Duplicate confirmation key")
    output = []
    for i in shuffler.permutation(len(records)):
        record = {k: records[i][k] for k in FIELDS}
        record["prompt"] = format_user_prompt(
            record["freq"], record["seasonality"], record["horizon"], record["input_series"]
        )
        output.append(record)
    return output


def build(manifest: dict, data_dir: Path | None, out_dir: Path) -> str:
    if manifest["extra"]["chronos_revision"] != CHRONOS_REVISION:
        raise ValueError("Wrong Chronos revision")
    rows = generate()
    for name in ("train_anchored.jsonl", "dev_eval.jsonl", "sealed_eval.jsonl"):
        existing = [
            parse_ts_record(json.loads(line)) for line in resolve(manifest, name, data_dir).read_text().splitlines()
        ]
        verify_split_decontamination(
            [r for r in existing if r is not None], {"confirmation": rows}, raise_on_leak=True, include_item_ids=False
        )
    payload = "".join(json.dumps(x, allow_nan=False, sort_keys=True) + "\n" for x in rows).encode()
    digest = hashlib.sha256(payload).hexdigest()
    if manifest["extra"]["confirmation_eval_sha256"] != digest:
        raise ValueError("Regenerated confirmation split differs from the frozen file")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep the input bundle separate. Never replace any historical split.
    for fname, content in (
        ("confirmation_eval.jsonl", payload),
        ("conformal_calibration.json", resolve(manifest, "conformal_calibration.json", data_dir).read_bytes()),
    ):
        target = out_dir / fname
        if target.exists():
            verify(target, hashlib.sha256(content).hexdigest())
        else:
            with target.open("xb") as stream:
                stream.write(content)
    return digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--submission", type=Path, default=Path("competition/submission.yaml"))
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    print(build(load_manifest(args.submission), args.data_dir, args.out_dir))
