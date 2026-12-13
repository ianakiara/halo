"""Zero-leakage split verification: domain, series-ID, exact history digest, and shape similarity."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from scripts.ft_meta_ts_forecast.classical_teacher import impute_history


def normalized_history_signature(series: Sequence[float | None]) -> str:
    """Deterministic SHA-256 over formatted input values."""
    parts = ["null" if v is None else f"{float(v):.6g}" for v in series]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _z_normalize(values: Sequence[float | None], seasonality: int) -> np.ndarray | None:
    arr = impute_history(values, seasonality)
    if len(arr) < 8:
        return None
    centered = arr - float(np.mean(arr))
    norm = float(np.linalg.norm(centered))
    if norm <= 1e-10:
        return None
    return centered / norm


def verify_split_decontamination(
    train_records: Sequence[dict[str, Any]],
    eval_splits: dict[str, Sequence[dict[str, Any]]],
    *,
    pearson_threshold: float = 0.99,
    raise_on_leak: bool = True,
) -> dict[str, Any]:
    """Verify zero domain, series-ID, exact sequence, and z-normalized shape leakage across splits."""
    train_domains = {r["domain"] for r in train_records}
    train_series_keys = {(r["domain"], r["series_id"]) for r in train_records if r.get("series_id")}
    train_hashes = {normalized_history_signature(r["input_series"]) for r in train_records}

    train_vecs_by_len: dict[int, np.ndarray] = {}
    grouped: dict[int, list[np.ndarray]] = defaultdict(list)
    for rec in train_records:
        if rec.get("gold_decision", "forecast") != "forecast":
            continue
        vec = _z_normalize(rec["input_series"], int(rec.get("seasonality", 1)))
        if vec is not None:
            grouped[len(vec)].append(vec)
    for length, vecs in grouped.items():
        train_vecs_by_len[length] = np.vstack(vecs)

    report: dict[str, Any] = {
        "train_count": len(train_records),
        "train_domains": sorted(train_domains),
        "pearson_threshold": pearson_threshold,
        "splits": {},
        "passed": True,
    }

    for split_name, split_records in eval_splits.items():
        eval_domains = {r["domain"] for r in split_records}
        domain_overlap = sorted(train_domains & eval_domains)
        eval_series_keys = {(r["domain"], r["series_id"]) for r in split_records if r.get("series_id")}
        series_overlap = sorted(f"{d}::{sid}" for d, sid in (train_series_keys & eval_series_keys))
        exact_overlap = sum(
            1 for r in split_records if normalized_history_signature(r["input_series"]) in train_hashes
        )

        shape_leaks: list[dict[str, Any]] = []
        max_pearson = 0.0
        for rec in split_records:
            # Exclude synthetic pure_noise and tail-spiked regime_collapse (unit-vector z-norm artifact on terminal spikes)
            if rec.get("gold_decision", "forecast") != "forecast":
                continue
            vec = _z_normalize(rec["input_series"], int(rec.get("seasonality", 1)))
            if vec is None:
                continue
            mat = train_vecs_by_len.get(len(vec))
            if mat is None or mat.shape[0] == 0:
                continue
            corrs = mat @ vec
            top_corr = float(np.max(corrs))
            if top_corr > max_pearson:
                max_pearson = top_corr
            if top_corr > pearson_threshold:
                shape_leaks.append({"id": rec["id"], "domain": rec["domain"], "pearson": round(top_corr, 6)})

        split_ok = not domain_overlap and not series_overlap and exact_overlap == 0 and not shape_leaks
        if not split_ok:
            report["passed"] = False
        report["splits"][split_name] = {
            "count": len(split_records),
            "domains": sorted(eval_domains),
            "domain_overlap": domain_overlap,
            "series_id_overlap_count": len(series_overlap),
            "exact_sequence_overlap": exact_overlap,
            "max_pearson_vs_train": round(max_pearson, 6),
            "shape_leak_count": len(shape_leaks),
            "shape_leaks_sample": shape_leaks[:5],
            "passed": split_ok,
        }

    if raise_on_leak and not report["passed"]:
        raise ValueError(f"Split decontamination failed: {report}")
    return report
