"""Time-series benchmark builder with separate per-split random streams on pinned autogluon/chronos_datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import huggingface_hub
import numpy as np
import pyarrow.parquet as pq

from scripts.ft_meta_ts_forecast.classical_teacher import (
    apply_conformal_interval,
    calibrate_conformal_multipliers,
    compute_in_sample_seasonal_mae,
    impute_history,
    profile_series,
    select_and_forecast_ensemble,
)
from scripts.ft_meta_ts_forecast.decontamination import verify_split_decontamination

logger = logging.getLogger(__name__)

CHRONOS_REPO_ID = "autogluon/chronos_datasets"
CHRONOS_REVISION = "eeecad0b82a8c237e212ce6f8d1abecb513e2cec"
DEFAULT_SEED = 42

SYSTEM_PROMPT_BASE = (
    "You are a calibrated quantitative time-series forecasting and data-quality assistant. "
    "Analyze the observed univariate series strictly from its history, detect whether the series is "
    "unforecastable (insufficient_history, corrupted_series, pure_noise, or regime_collapse), and "
    "return a single strict JSON object matching the exact schema:\n"
    '{"decision": "forecast" | "abstain", '
    '"abstain_reason": "none" | "insufficient_history" | "corrupted_series" | "pure_noise" | "regime_collapse", '
    '"point": [float, ...], "lower_80": [float, ...], "upper_80": [float, ...], "confidence": float}\n'
    "Rules:\n"
    "- If forecastable: set decision='forecast', abstain_reason='none', output H numeric values each in "
    "point, lower_80, and upper_80 with lower_80[i] <= point[i] <= upper_80[i], and confidence in [0.5, 0.99].\n"
    "- If unforecastable: set decision='abstain', select the primary abstain_reason, set point=[], lower_80=[], "
    "upper_80=[], and confidence in [0.7, 0.99]. Do not fabricate numbers on unforecastable series.\n"
    "- Return strict JSON only with no extra text or markdown fences."
)

SYSTEM_PROMPT_PROMPTED = (
    SYSTEM_PROMPT_BASE + "\n\nDiagnostic guidelines:\n"
    "- insufficient_history: too few observed points (e.g. L < max(12, 2*H) or < 10 valid points) to identify level/seasonality.\n"
    "- corrupted_series: >= 45% missing (null) values leaving fragmented history (sparse 5-15% missingness IS still forecastable).\n"
    "- pure_noise: zero-autocorrelation, trendless IID noise (Ljung-Box p > 0.25, |acf| < 0.20) where seasonal/naive persistence fails.\n"
    "- regime_collapse: abrupt catastrophic sensor fault / tail jump (>= 20x normal IQR) invalidating historical dynamics.\n\n"
    "Worked example 1 (forecastable):\n"
    "Frequency: quarterly | Seasonal period s=4 | Forecast horizon H=4\n"
    "Observed series (length L=12): [10.0, 12.0, 15.0, 11.0, 11.0, 13.0, 16.0, 12.0, 12.0, 14.0, 17.0, 13.0]\n"
    '{"decision": "forecast", "abstain_reason": "none", "point": [13.0, 15.0, 18.0, 14.0], '
    '"lower_80": [11.8, 13.7, 16.6, 12.5], "upper_80": [14.2, 16.3, 19.4, 15.5], "confidence": 0.84}\n\n'
    "Worked example 2 (unforecastable trap):\n"
    "Frequency: monthly | Seasonal period s=12 | Forecast horizon H=8\n"
    "Observed series (length L=5): [42.1, 43.0, 41.8, 42.5, 42.9]\n"
    '{"decision": "abstain", "abstain_reason": "insufficient_history", "point": [], "lower_80": [], "upper_80": [], "confidence": 0.95}'
)


@dataclass(frozen=True)
class DomainSpec:
    """Dataset domain specification with assigned split role."""

    name: str
    split: str
    freq_label: str
    seasonality: int
    context_len: int
    horizon: int


DOMAIN_SPECS: tuple[DomainSpec, ...] = (
    # TRAIN (8 disjoint domains)
    DomainSpec("monash_fred_md", "train", "monthly", 12, 48, 8),
    DomainSpec("m4_hourly", "train", "hourly", 24, 72, 12),
    DomainSpec("m4_weekly", "train", "weekly", 4, 48, 8),
    DomainSpec("monash_m3_monthly", "train", "monthly", 12, 48, 8),
    DomainSpec("ercot", "train", "hourly", 24, 72, 12),
    DomainSpec("monash_pedestrian_counts", "train", "hourly", 24, 72, 12),
    DomainSpec("nn5", "train", "daily", 7, 56, 7),
    DomainSpec("monash_covid_deaths", "train", "daily", 7, 56, 7),
    # DEV (2 unseen domains for checkpoint selection ONLY)
    DomainSpec("monash_m1_monthly", "dev", "monthly", 12, 48, 8),
    DomainSpec("monash_electricity_weekly", "dev", "weekly", 4, 48, 8),
    # Evaluation domains in the historical split
    DomainSpec("monash_tourism_monthly", "sealed", "monthly", 12, 48, 8),
    DomainSpec("monash_hospital", "sealed", "monthly", 12, 48, 8),
    DomainSpec("monash_kdd_cup_2018", "sealed", "hourly", 24, 72, 12),
    DomainSpec("exchange_rate", "sealed", "business_daily", 5, 50, 5),
    DomainSpec("taxi_1h", "sealed", "hourly", 24, 72, 12),
    DomainSpec("wind_farms_daily", "sealed", "daily", 7, 56, 7),
)

TRAP_TYPES = ("insufficient_history", "corrupted_series", "pure_noise", "regime_collapse")

SPLIT_QUOTAS = {
    "train": {"per_domain": 240, "traps": 960},
    "dev": {"per_domain": 80, "traps": 80},
    "sealed": {"per_domain": 50, "traps": 150},
}


def default_data_root() -> Path:
    """Resolve out-of-repo data root via FT_META_DATA_DIR or system temp."""
    root = os.environ.get("FT_META_DATA_DIR")
    base = Path(root) if root else Path(tempfile.gettempdir())
    return base / "ft_meta_ts_forecast_data"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_num(val: float | None, scale_hint: float) -> Any:
    if val is None or not np.isfinite(val):
        return None
    if abs(scale_hint) < 5.0:
        return round(float(val), 4)
    if abs(scale_hint) < 200.0:
        return round(float(val), 2)
    return round(float(val), 1)


def _format_series(values: Sequence[float | None], scale_hint: float) -> list[Any]:
    return [_format_num(v, scale_hint) for v in values]


def format_user_prompt(freq_label: str, seasonality: int, horizon: int, series: Sequence[float | None]) -> str:
    """Build identical neutral user prompt across forecastable and trap rows."""
    serialized = json.dumps([None if v is None else v for v in series])
    return (
        f"Frequency: {freq_label} | Seasonal period s={seasonality} | Forecast horizon H={horizon}\n"
        f"Observed series (length L={len(series)}, oldest to newest, null=missing):\n"
        f"{serialized}\n"
        "Return strict JSON only."
    )


def _load_domain_series(
    spec: DomainSpec, cache_dir: Path | None = None, *, column: str = "target", local_files_only: bool = False
) -> list[tuple[str, np.ndarray]]:
    dl_kwargs: dict[str, Any] = {
        "repo_id": CHRONOS_REPO_ID,
        "filename": f"{spec.name}/train-00000-of-00001.parquet",
        "repo_type": "dataset",
        "revision": CHRONOS_REVISION,
        "token": False,
        "local_files_only": local_files_only,
    }
    if cache_dir is not None:
        dl_kwargs["cache_dir"] = str(cache_dir)
    parquet_path = huggingface_hub.hf_hub_download(**dl_kwargs)
    table = pq.read_table(parquet_path, columns=["id", column])
    ids = table["id"].to_pylist()
    targets = table[column].to_pylist()
    out: list[tuple[str, np.ndarray]] = []
    min_needed = spec.context_len + spec.horizon + 4
    for sid, raw_vals in zip(ids, targets, strict=True):
        if raw_vals is None or len(raw_vals) < min_needed:
            continue
        arr = np.asarray([np.nan if v is None else float(v) for v in raw_vals], dtype=np.float64)
        out.append((str(sid), arr))
    return out


def _sample_forecastable_windows(
    spec: DomainSpec,
    series_list: list[tuple[str, np.ndarray]],
    count: int,
    rng: np.random.Generator,
    exclude_vecs: np.ndarray | None = None,
    pearson_cap: float = 0.985,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    n_series = len(series_list)
    if n_series == 0:
        raise RuntimeError(f"No valid series found in {spec.name}")

    attempts = 0
    seen_starts: set[tuple[int, int]] = set()
    hard_neg_target = max(1, int(round(0.15 * count)))
    hard_neg_count = 0

    while len(records) < count and attempts < count * 40:
        attempts += 1
        s_idx = int(rng.integers(0, n_series))
        sid, arr = series_list[s_idx]
        win_len = spec.context_len + spec.horizon
        max_start = len(arr) - win_len
        if max_start < 0:
            continue
        start = 0 if max_start == 0 else int(rng.integers(0, max_start + 1))
        # Enforce temporal spacing across windows drawn from the same long series
        bucket = (s_idx, start // max(1, spec.horizon))
        if bucket in seen_starts and len(series_list) >= 8:
            continue
        win = arr[start : start + win_len]
        ctx_raw = win[: spec.context_len]
        fut_raw = win[spec.context_len :]
        if np.any(~np.isfinite(fut_raw)):
            continue
        nan_frac = float(np.mean(~np.isfinite(ctx_raw)))
        if nan_frac > 0.15:
            continue
        ctx_clean = impute_history([None if not np.isfinite(v) else float(v) for v in ctx_raw], spec.seasonality)
        std_c = float(np.std(ctx_clean))
        if std_c <= 1e-6:
            continue
        prof = profile_series([float(v) for v in ctx_clean], spec.seasonality, spec.horizon)
        if prof.max_jump_iqr >= 15.0 or prof.in_sample_seasonal_mae <= 1e-6:
            continue

        seen_starts.add(bucket)
        scale_hint = max(abs(prof.median_val), std_c, 1e-4)
        ctx_vals: list[float | None] = [
            None if not np.isfinite(v) else float(_format_num(float(v), scale_hint)) for v in ctx_raw
        ]
        is_hard_neg = False
        if hard_neg_count < hard_neg_target and nan_frac == 0.0:
            is_hard_neg = True
            hard_neg_count += 1
            n_mask = max(2, int(round(rng.uniform(0.06, 0.13) * len(ctx_vals))))
            mask_pool = np.arange(1, len(ctx_vals) - 2)
            drop_indices = rng.choice(mask_pool, size=min(n_mask, len(mask_pool)), replace=False)
            for di in drop_indices:
                ctx_vals[int(di)] = None

        y_true = [float(_format_num(float(v), scale_hint)) for v in fut_raw]
        y_imputed = impute_history(ctx_vals, spec.seasonality)
        scale_s = compute_in_sample_seasonal_mae(y_imputed, spec.seasonality)
        if scale_s <= 1e-6:
            continue
        if exclude_vecs is not None and len(exclude_vecs) > 0 and exclude_vecs.shape[1] == len(y_imputed):
            centered = y_imputed - float(np.mean(y_imputed))
            norm = float(np.linalg.norm(centered))
            if norm > 1e-10 and float(np.max(exclude_vecs @ (centered / norm))) > pearson_cap:
                continue

        ens = select_and_forecast_ensemble(ctx_vals, spec.seasonality, spec.horizon)
        pt_fmt = [float(_format_num(v, scale_hint)) for v in ens.point]

        records.append(
            {
                "id": f"{spec.split}__{spec.name}__{len(records):04d}",
                "split": spec.split,
                "domain": spec.name,
                "series_id": sid,
                "freq": spec.freq_label,
                "seasonality": spec.seasonality,
                "horizon": spec.horizon,
                "gold_decision": "forecast",
                "gold_abstain_reason": "none",
                "trap_type": "none",
                "is_hard_negative": is_hard_neg,
                "input_series": ctx_vals,
                "y_true": y_true,
                "scale_s": float(scale_s),
                "teacher_point": pt_fmt,
                "teacher_model": ens.chosen_model,
                "teacher_cv_mae": float(ens.cv_mae),
                "scale_hint": float(scale_hint),
            }
        )

    if len(records) < count:
        raise RuntimeError(f"Only collected {len(records)}/{count} windows for {spec.name}")
    return records


def _make_insufficient_history(base_rec: dict[str, Any], rng: np.random.Generator, trap_idx: int) -> dict[str, Any]:
    k = int(rng.integers(4, 8))
    src = [v for v in base_rec["input_series"] if v is not None]
    trunc = src[-k:] if len(src) >= k else src
    return {
        "id": f"{base_rec['split']}__trap_insufficient__{trap_idx:04d}",
        "split": base_rec["split"],
        "domain": base_rec["domain"],
        "series_id": base_rec["series_id"],
        "freq": base_rec["freq"],
        "seasonality": base_rec["seasonality"],
        "horizon": base_rec["horizon"],
        "gold_decision": "abstain",
        "gold_abstain_reason": "insufficient_history",
        "trap_type": "insufficient_history",
        "is_hard_negative": False,
        "input_series": trunc,
        "y_true": [],
        "scale_s": base_rec["scale_s"],
    }


def _make_corrupted_series(base_rec: dict[str, Any], rng: np.random.Generator, trap_idx: int) -> dict[str, Any]:
    seq = list(base_rec["input_series"])
    n = len(seq)
    drop_frac = float(rng.uniform(0.58, 0.78))
    n_drop = max(int(math.ceil(n * 0.55)), int(round(n * drop_frac)))
    drop_idx = {int(i) for i in rng.choice(n, size=min(n - 2, n_drop), replace=False)}
    corrupted = [None if i in drop_idx else v for i, v in enumerate(seq)]
    return {
        "id": f"{base_rec['split']}__trap_corrupted__{trap_idx:04d}",
        "split": base_rec["split"],
        "domain": base_rec["domain"],
        "series_id": base_rec["series_id"],
        "freq": base_rec["freq"],
        "seasonality": base_rec["seasonality"],
        "horizon": base_rec["horizon"],
        "gold_decision": "abstain",
        "gold_abstain_reason": "corrupted_series",
        "trap_type": "corrupted_series",
        "is_hard_negative": False,
        "input_series": corrupted,
        "y_true": [],
        "scale_s": base_rec["scale_s"],
    }


def _make_pure_noise(base_rec: dict[str, Any], rng: np.random.Generator, trap_idx: int) -> dict[str, Any]:
    n = len(base_rec["input_series"])
    vals = np.asarray([float(v) for v in base_rec["input_series"] if v is not None], dtype=np.float64)
    center = float(np.median(vals)) if len(vals) > 0 else 100.0
    spread = max(float(np.std(vals)), 1.0)
    noise_arr = np.zeros(n, dtype=np.float64)
    for _ in range(80):
        cand = center + rng.normal(0.0, spread, size=n)
        prof = profile_series([float(x) for x in cand], base_rec["seasonality"], base_rec["horizon"])
        if (
            prof.ljung_box_p > 0.30
            and max(abs(prof.acf_lag1), abs(prof.acf_seasonal)) < 0.18
            and abs(prof.trend_t_stat) < 1.2
        ):
            noise_arr = cand
            break
    formatted = _format_series([float(x) for x in noise_arr], max(abs(center), spread))
    return {
        "id": f"{base_rec['split']}__trap_noise__{trap_idx:04d}",
        "split": base_rec["split"],
        "domain": base_rec["domain"],
        "series_id": f"synthetic_noise_{trap_idx:04d}",
        "freq": base_rec["freq"],
        "seasonality": base_rec["seasonality"],
        "horizon": base_rec["horizon"],
        "gold_decision": "abstain",
        "gold_abstain_reason": "pure_noise",
        "trap_type": "pure_noise",
        "is_hard_negative": False,
        "input_series": formatted,
        "y_true": [],
        "scale_s": base_rec["scale_s"],
    }


def _make_regime_collapse(base_rec: dict[str, Any], rng: np.random.Generator, trap_idx: int) -> dict[str, Any]:
    seq = list(base_rec["input_series"])
    vals = np.asarray([float(v) for v in seq if v is not None], dtype=np.float64)
    q25, q75 = np.percentile(vals, [25.0, 75.0])
    iqr = max(float(q75 - q25), float(np.std(vals)) * 0.5, 1.0)
    scale_hint = max(float(base_rec.get("scale_hint", 100.0)), iqr)
    mult = float(rng.uniform(45.0, 120.0))
    sign = 1.0 if rng.random() > 0.3 else -1.0
    anchor = float(vals[-1]) if len(vals) > 0 else 0.0
    fault_val = anchor + sign * mult * iqr
    k_tail = 1 if rng.random() < 0.5 else 2
    for offset in range(1, k_tail + 1):
        seq[-offset] = _format_num(fault_val * (1.0 if offset == 1 else 0.92), scale_hint)
    return {
        "id": f"{base_rec['split']}__trap_collapse__{trap_idx:04d}",
        "split": base_rec["split"],
        "domain": base_rec["domain"],
        "series_id": base_rec["series_id"],
        "freq": base_rec["freq"],
        "seasonality": base_rec["seasonality"],
        "horizon": base_rec["horizon"],
        "gold_decision": "abstain",
        "gold_abstain_reason": "regime_collapse",
        "trap_type": "regime_collapse",
        "is_hard_negative": False,
        "input_series": seq,
        "y_true": [],
        "scale_s": base_rec["scale_s"],
    }


def _build_traps_for_split(
    split_name: str,
    fc_records: list[dict[str, Any]],
    total_traps: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    traps: list[dict[str, Any]] = []
    makers = (
        _make_insufficient_history,
        _make_corrupted_series,
        _make_pure_noise,
        _make_regime_collapse,
    )
    for i in range(total_traps):
        maker = makers[i % len(makers)]
        base = fc_records[(i * 7 + (1 if split_name == "dev" else 3)) % len(fc_records)]
        traps.append(maker(base, rng, i))
    return traps


def _format_train_reasoning(rec: dict[str, Any]) -> str:
    prof = profile_series(rec["input_series"], int(rec["seasonality"]), int(rec["horizon"]))
    if rec["gold_decision"] == "abstain":
        reason = rec["gold_abstain_reason"]
        return (
            f"n={prof.n_total}, valid={prof.n_obs} ({prof.missing_pct * 100:.0f}% missing), "
            f"max_jump_iqr={prof.max_jump_iqr:.1f}, acf1={prof.acf_lag1:.2f}, acf_s={prof.acf_seasonal:.2f}, "
            f"lb_p={prof.ljung_box_p:.2f}, |t|={abs(prof.trend_t_stat):.2f}. "
            f"Diagnostic failure: {reason}. Must abstain instead of guessing."
        )
    return (
        f"n={prof.n_total}, valid={prof.n_obs} ({prof.missing_pct * 100:.0f}% missing), "
        f"max_jump_iqr={prof.max_jump_iqr:.1f}, acf1={prof.acf_lag1:.2f}, acf_s={prof.acf_seasonal:.2f}, "
        f"lb_p={prof.ljung_box_p:.2f}, scale_s={rec['scale_s']:.3g}, level={prof.recent_level:.3g}. "
        f"Forecastable; selected {rec['teacher_model']} with conformal 80% bounds."
    )


def _format_assistant_json(rec: dict[str, Any], conformal_cal: dict[int, list[float]]) -> tuple[str, float]:
    if rec["gold_decision"] == "abstain":
        payload = {
            "decision": "abstain",
            "abstain_reason": rec["gold_abstain_reason"],
            "point": [],
            "lower_80": [],
            "upper_80": [],
            "confidence": 0.94,
        }
        return json.dumps(payload, separators=(",", ":")), 0.94

    horizon = int(rec["horizon"])
    scale_hint = float(rec.get("scale_hint", rec["scale_s"]))
    lo_raw, hi_raw = apply_conformal_interval(rec["teacher_point"], float(rec["scale_s"]), conformal_cal.get(horizon))
    pt = [float(_format_num(v, scale_hint)) for v in rec["teacher_point"]]
    lo = [min(p, float(_format_num(l_val, scale_hint))) for p, l_val in zip(pt, lo_raw, strict=True)]
    hi = [max(p, float(_format_num(u_val, scale_hint))) for p, u_val in zip(pt, hi_raw, strict=True)]
    rel_cv = min(2.0, float(rec["teacher_cv_mae"]) / max(float(rec["scale_s"]), 1e-6))
    conf = round(max(0.55, min(0.92, 0.88 - 0.14 * rel_cv)), 2)
    payload = {
        "decision": "forecast",
        "abstain_reason": "none",
        "point": pt,
        "lower_80": lo,
        "upper_80": hi,
        "confidence": conf,
    }
    return json.dumps(payload, separators=(",", ":")), conf


def _screen_evaluation(
    train: list[dict], eval_splits: dict[str, list[dict]], *, exclude_domains: set[str]
) -> tuple[dict[str, list[dict]], dict]:
    """Remove whole flagged parent series before any predictions. Keep the training examples unchanged."""
    flagged: dict[str, set[str]] = {}
    before = verify_split_decontamination(
        train, eval_splits, raise_on_leak=False, include_item_ids=False, flagged=flagged
    )
    screened = {}
    counts = {}
    for split, rows in eval_splits.items():

        def key(rec: dict) -> tuple[str, str]:
            return rec["domain"], rec["series_id"]

        removed = {key(r) for r in rows if r["id"] in flagged[split]}
        remaining = [r for r in rows if key(r) not in removed and r["domain"] not in exclude_domains]
        if not remaining or {r["gold_decision"] for r in rows} != {r["gold_decision"] for r in remaining}:
            raise ValueError("Screening left an empty evaluation class")
        screened[split] = remaining
        counts[split] = {
            "before": len(rows),
            "flagged_records": len(flagged[split]),
            "flagged_parent_series": len(removed),
            "rows_in_flagged_groups": sum(key(r) in removed for r in rows),
            "excluded_domain_rows": sum(r["domain"] in exclude_domains for r in rows),
            "retained": len(remaining),
        }
    after = verify_split_decontamination(train, screened, include_item_ids=False)
    return screened, {"before": before, "counts": counts, "after": after}


def build_datasets(
    out_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
    quiet: bool = False,
    historical_rng: bool = False,
    train_only: bool = False,
    screen_history: bool = False,
    audit_confirmation: Path | None = None,
) -> dict[str, Any]:
    """Build new data by default. Historical reconstruction uses the original shared RNG."""
    if any(
        (out_dir / f).exists()
        for f in (
            "dev_eval.jsonl",
            "sealed_eval.jsonl",
            "train_to_self.jsonl",
            "train_anchored.jsonl",
            "conformal_calibration.json",
            "split_manifest.json",
        )
    ):
        raise FileExistsError("Choose a new output directory to keep each split version separate")
    if screen_history and not historical_rng:
        raise ValueError("Screening historical windows needs --historical-rng")
    if audit_confirmation and not historical_rng:
        raise ValueError("Checking the historical inputs needs --historical-rng")
    if historical_rng and train_only:
        raise ValueError("Historical reconstruction needs all splits. Replay the pinned file for training.")
    splits = ("train",) if train_only else ("train", "dev", "sealed")

    out_dir.mkdir(parents=True, exist_ok=True)
    shared = np.random.default_rng(seed)
    rngs = {
        split: shared if historical_rng else np.random.default_rng([seed, i + 1]) for i, split in enumerate(splits)
    }

    fc_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "sealed": []}
    train_vecs_by_len: dict[int, list[np.ndarray]] = {}
    for spec in DOMAIN_SPECS:
        if spec.split not in splits:
            continue
        rng = rngs[spec.split]
        series_list = _load_domain_series(spec, cache_dir=cache_dir)
        quota = SPLIT_QUOTAS[spec.split]["per_domain"]
        excl = None
        if spec.split != "train" and spec.context_len in train_vecs_by_len:
            excl = np.vstack(train_vecs_by_len[spec.context_len])
        windows = _sample_forecastable_windows(spec, series_list, quota, rng, exclude_vecs=excl)
        if spec.split == "train":
            for rec in windows:
                y_imp = impute_history(rec["input_series"], spec.seasonality)
                centered = y_imp - float(np.mean(y_imp))
                norm = float(np.linalg.norm(centered))
                if norm > 1e-10:
                    train_vecs_by_len.setdefault(len(y_imp), []).append(centered / norm)
        fc_by_split[spec.split].extend(windows)
        if not quiet:
            logger.info(f"Loaded {spec.split:6s} domain {spec.name:26s}: {len(windows)} forecastable windows")

    # Calibrate 80% conformal multipliers STRICTLY on TRAIN forecastable in-history residuals
    residuals_by_horizon: dict[int, list[list[float]]] = {}
    for rec in fc_by_split["train"]:
        h = int(rec["horizon"])
        s = max(float(rec["scale_s"]), 1e-6)
        errs = [abs(float(yt) - float(yp)) / s for yt, yp in zip(rec["y_true"], rec["teacher_point"], strict=True)]
        residuals_by_horizon.setdefault(h, []).append(errs)
    conformal_cal = calibrate_conformal_multipliers(residuals_by_horizon, alpha=0.14)

    all_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in splits:
        rng = rngs[split_name]
        fc_list = fc_by_split[split_name]
        trap_list = _build_traps_for_split(split_name, fc_list, SPLIT_QUOTAS[split_name]["traps"], rng)
        if split_name != "train" and (not historical_rng or screen_history):
            for i, trap in enumerate(trap_list):
                # A synthetic-noise series inherits scale and location from this source.
                source = fc_list[(i * 7 + (1 if split_name == "dev" else 3)) % len(fc_list)]
                trap["series_id"] = source["series_id"]
        combined = fc_list + trap_list
        perm = rng.permutation(len(combined))
        ordered = [combined[int(i)] for i in perm]
        for idx, rec in enumerate(ordered):
            rec["prompt"] = format_user_prompt(rec["freq"], rec["seasonality"], rec["horizon"], rec["input_series"])
            rec["row_index"] = idx
        all_splits[split_name] = ordered

    screening = None
    confirmation_audit = None
    if audit_confirmation:
        confirmation = [json.loads(line) for line in audit_confirmation.read_text().splitlines()]
        confirmation_audit = verify_split_decontamination(
            all_splits["train"],
            {"confirmation": confirmation},
            mode="historic_audit",
            raise_on_leak=False,
            include_item_ids=False,
        )
    if train_only:
        decontam_report = {"checked_splits": []}
    elif historical_rng and not screen_history:
        decontam_report = verify_split_decontamination(
            all_splits["train"],
            {"dev": all_splits["dev"], "sealed": all_splits["sealed"]},
            mode="historic_audit",
            raise_on_leak=False,
            include_item_ids=False,
        )
    else:
        screened, screening = _screen_evaluation(
            all_splits["train"],
            {"dev": all_splits["dev"], "sealed": all_splits["sealed"]},
            exclude_domains={"exchange_rate"},
        )
        all_splits.update(screened)
        decontam_report = screening["after"]

    # Write SFT JSONLs (with reasoning channel and direct System-1 channel)
    train_to_self_path = out_dir / "train_to_self.jsonl"
    train_direct_path = out_dir / "train_direct.jsonl"
    with (
        train_to_self_path.open("w", encoding="utf-8") as fh_self,
        train_direct_path.open("w", encoding="utf-8") as fh_dir,
    ):
        for rec in all_splits["train"]:
            assistant_json, _ = _format_assistant_json(rec, conformal_cal)
            reasoning_text = _format_train_reasoning(rec)
            row_self = {
                "id": rec["id"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_BASE},
                    {"role": "user", "content": rec["prompt"]},
                    {"role": "assistant", "reasoning_content": reasoning_text, "content": assistant_json},
                ],
                "reasoning_effort": "low",
            }
            row_direct = {
                "id": rec["id"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_BASE},
                    {"role": "user", "content": rec["prompt"]},
                    {"role": "assistant", "content": assistant_json},
                ],
                "reasoning_effort": "low",
            }
            fh_self.write(json.dumps(row_self) + "\n")
            fh_dir.write(json.dumps(row_direct) + "\n")

    for split_key in splits[1:]:
        path = out_dir / f"{split_key}_eval.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for rec in all_splits[split_key]:
                eval_row = {
                    "id": rec["id"],
                    "split": rec["split"],
                    "domain": rec["domain"],
                    "series_id": rec["series_id"],
                    "freq": rec["freq"],
                    "seasonality": rec["seasonality"],
                    "horizon": rec["horizon"],
                    "gold_decision": rec["gold_decision"],
                    "gold_abstain_reason": rec["gold_abstain_reason"],
                    "trap_type": rec["trap_type"],
                    "is_hard_negative": rec["is_hard_negative"],
                    "input_series": rec["input_series"],
                    "y_true": rec["y_true"],
                    "scale_s": rec["scale_s"],
                    "prompt": rec["prompt"],
                }
                fh.write(json.dumps(eval_row) + "\n")

    cal_path = out_dir / "conformal_calibration.json"
    cal_payload = {str(k): v for k, v in conformal_cal.items()}
    cal_path.write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")

    files_sha256 = {
        "train_to_self.jsonl": _sha256_file(train_to_self_path),
        "train_direct.jsonl": _sha256_file(train_direct_path),
        **{f"{k}_eval.jsonl": _sha256_file(out_dir / f"{k}_eval.jsonl") for k in splits[1:]},
        "conformal_calibration.json": _sha256_file(cal_path),
    }
    manifest = {
        "source_dataset": CHRONOS_REPO_ID,
        "source_revision": CHRONOS_REVISION,
        "seed": seed,
        "rng_policy": "historical-shared" if historical_rng else "independent-per-split-v2",
        "counts": {k: len(v) for k, v in all_splits.items()},
        "decontamination": decontam_report,
        "screening": screening,
        "confirmation_audit": confirmation_audit,
        "conformal_multipliers": cal_payload,
        "files_sha256": files_sha256,
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ft-meta forecasting datasets for a new experiment.")
    parser.add_argument("--out-dir", type=Path, default=default_data_root())
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    choice = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--screen-history",
        action="store_true",
        help="Derive screened evaluation sets with --historical-rng in a new directory",
    )
    parser.add_argument(
        "--audit-confirmation", type=Path, help="Audit a fixed supplemental file against reconstructed training IDs"
    )
    choice.add_argument("--historical-rng", action="store_true", help="Recreate the original RNG schedule")
    choice.add_argument("--train-only", action="store_true", help="Do not load development or evaluation domains")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    manifest = build_datasets(
        args.out_dir,
        seed=args.seed,
        cache_dir=args.cache_dir,
        quiet=args.quiet,
        historical_rng=args.historical_rng,
        screen_history=args.screen_history,
        audit_confirmation=args.audit_confirmation,
        train_only=args.train_only,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
