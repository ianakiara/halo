"""Restore the original scoring order locally from 378 shared cases and a pinned upstream source.

The two PCG64 states are the seed-42 historical stream immediately before sampling
exchange_rate and before building the sealed traps. No source values are embedded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.ft_meta_ts_forecast import data_builder as builder
from scripts.ft_meta_ts_forecast.pinned_data import locate, verify

DOMAIN = "exchange_rate"
RECIPE = Path(__file__).with_name("replay.json")


def scoring_file(manifest: dict, directory: Path | None, replay_dir: Path) -> Path:
    """Only the original 450-case digest can reach scoring, regardless of the source."""
    pins = manifest["extra"]
    name = "sealed_eval.jsonl"
    source = locate(manifest, name, directory)
    if hashlib.sha256(source.read_bytes()).hexdigest() == pins.get("published_sealed_sha256"):
        return reconstruct(source, replay_dir / name, pins, offline=directory is not None)
    return verify(source, pins["sealed_eval_sha256"])


def reconstruct(source: Path, dest: Path, pins: dict, *, offline: bool) -> Path:
    recipe = json.loads(RECIPE.read_text())
    if (
        recipe["revision"] != pins["chronos_revision"]
        or recipe["revision"] != builder.CHRONOS_REVISION
        or recipe["source"] != builder.CHRONOS_REPO_ID
        or recipe["sealed_450_sha256"] != pins["sealed_eval_sha256"]
        or recipe["sealed_378_sha256"] != pins["published_sealed_sha256"]
    ):
        raise ValueError("Replay recipe differs from the submitted pins")
    verify(source, recipe["sealed_378_sha256"])
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if len(rows) != 378 or any(r["domain"] == DOMAIN for r in rows):
        raise ValueError("Expected 378 shared cases without exchange_rate")

    specs = [s for s in builder.DOMAIN_SPECS if s.split == "sealed"]
    rate = next(s for s in specs if s.name == DOMAIN)
    rng = np.random.Generator(np.random.PCG64(recipe["seed"]))
    rng.bit_generator.state = recipe["states"]["sample"]
    data = builder._load_domain_series(rate, local_files_only=offline)
    quota = builder.SPLIT_QUOTAS["sealed"]
    extra = builder._sample_forecastable_windows(rate, data, quota["per_domain"], rng)
    by_id = {r["id"]: r for r in rows + extra}
    forecasts = [by_id[f"sealed__{s.name}__{i:04d}"] for s in specs for i in range(quota["per_domain"])]

    # Replay all draws but use the stored rows for every non-currency case.
    rng.bit_generator.state = recipe["states"]["traps"]
    traps = builder._build_traps_for_split("sealed", forecasts, quota["traps"], rng)
    combined = forecasts + traps
    ordered = [combined[int(i)] for i in rng.permutation(len(combined))]
    columns = tuple(rows[0])
    final = []
    for r in ordered:
        if r["domain"] != DOMAIN:
            final.append(by_id[r["id"]])
        else:
            r["prompt"] = builder.format_user_prompt(r["freq"], r["seasonality"], r["horizon"], r["input_series"])
            final.append({k: r[k] for k in columns})
    if [r for r in final if r["domain"] != DOMAIN] != rows:
        raise ValueError("Stored cases are out of order")
    # Fail closed before inference. Scratch files live only inside the judge command.
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        for r in final:
            f.write(json.dumps(r) + "\n")
    return verify(dest, recipe["sealed_450_sha256"])
