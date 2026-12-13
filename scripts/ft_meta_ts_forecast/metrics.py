"""Deterministic parser, channel extractor, calibration metrics, and bootstrap scoring for ft-meta."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from scripts.ft_meta_ts_forecast.classical_teacher import (
    apply_conformal_interval,
    forecast_damped_ets,
    forecast_seasonal_naive,
    forecast_seasonal_ridge_ar,
    impute_history,
    select_and_forecast_ensemble,
)

EXPECTED_KEYS = frozenset({"decision", "abstain_reason", "point", "lower_80", "upper_80", "confidence"})
VALID_ABSTAIN_REASONS = frozenset(
    {
        "none",
        "insufficient_history",
        "corrupted_series",
        "pure_noise",
        "regime_collapse",
    }
)

_RE_TO_USER = re.compile(
    r"<\|start\|>assistant\s+to=user\s*<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|<\|start\|>|$)",
    re.DOTALL,
)
_RE_TO_SELF = re.compile(
    r"<\|start\|>assistant\s+to=self\s*<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|<\|start\|>|$)",
    re.DOTALL,
)
_RE_START_PLAIN = re.compile(
    r"<\|start\|>assistant<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|<\|start\|>|$)",
    re.DOTALL,
)


def extract_muse_glimmer_channels(raw_text: str) -> tuple[str, str]:
    """Return reasoning and user text, with empty user text absent a user or recipient-less message."""
    stripped_left = raw_text.lstrip()
    if stripped_left.startswith("to="):
        text = f"<|start|>assistant {stripped_left}"
    elif stripped_left.startswith("<|message|>"):
        text = f"<|start|>assistant{stripped_left}"
    else:
        text = raw_text

    reasoning_parts = [m.group(1).strip() for m in _RE_TO_SELF.finditer(text) if m.group(1).strip()]
    reasoning_text = "\n".join(reasoning_parts)

    user_matches = _RE_TO_USER.findall(text)
    if user_matches:
        return reasoning_text, user_matches[-1].strip()

    plain_matches = _RE_START_PLAIN.findall(text)
    if plain_matches:
        return reasoning_text, plain_matches[-1].strip()

    return reasoning_text, ""


def _extract_first_json_object(text: str) -> str | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            inner = "\n".join(lines[1:-1]).strip()
            return inner
    start = stripped.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(stripped)):
        ch = stripped[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : idx + 1]
    return None


def _is_finite_number_list(val: Any, expected_len: int) -> list[float] | None:
    if not isinstance(val, list) or len(val) != expected_len:
        return None
    out: list[float] = []
    for item in val:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        fval = float(item)
        if not math.isfinite(fval):
            return None
        out.append(fval)
    return out


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated key in forecast answer")
    return obj


def _finite_number(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON value")
    return value


def _decode(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_unique_keys,
        parse_float=_finite_number,
        parse_int=_finite_number,
        parse_constant=_finite_number,
    )


def parse_forecast_json(user_text: str, expected_horizon: int) -> dict[str, Any]:
    """Validate strict JSON schema and interval monotonicity for one model output."""
    stripped = user_text.strip()
    strict_json_ok = False
    obj: Any = None
    try:
        obj = _decode(stripped)
        strict_json_ok = isinstance(obj, dict)
    except (ValueError, TypeError, RecursionError):
        obj = None

    relaxed_json_ok = strict_json_ok
    if obj is None:
        candidate = _extract_first_json_object(stripped)
        if candidate is not None:
            try:
                obj = _decode(candidate)
                relaxed_json_ok = isinstance(obj, dict)
            except (ValueError, TypeError, RecursionError):
                obj = None

    if not isinstance(obj, dict):
        return {
            "strict_json_ok": False,
            "relaxed_json_ok": False,
            "keys_ok": False,
            "schema_ok": False,
            "decision": None,
            "abstain_reason": None,
            "point": None,
            "lower_80": None,
            "upper_80": None,
            "confidence": None,
        }

    keys_ok = set(obj) == EXPECTED_KEYS
    decision = obj.get("decision")
    abstain_reason = obj.get("abstain_reason")
    conf_raw = obj.get("confidence")
    conf_ok = isinstance(conf_raw, (int, float)) and not isinstance(conf_raw, bool) and math.isfinite(float(conf_raw))
    confidence = float(conf_raw) if conf_ok else None
    if confidence is not None and not (0.0 <= confidence <= 1.0):
        conf_ok = False

    if decision == "forecast":
        point = _is_finite_number_list(obj.get("point"), expected_horizon)
        lower_80 = _is_finite_number_list(obj.get("lower_80"), expected_horizon)
        upper_80 = _is_finite_number_list(obj.get("upper_80"), expected_horizon)
        monotonic = (
            point is not None
            and lower_80 is not None
            and upper_80 is not None
            and all(lo <= pt <= hi for lo, pt, hi in zip(lower_80, point, upper_80, strict=True))
        )
        reason_ok = abstain_reason == "none"
        schema_ok = strict_json_ok and keys_ok and monotonic and conf_ok and reason_ok
        return {
            "strict_json_ok": strict_json_ok,
            "relaxed_json_ok": relaxed_json_ok,
            "keys_ok": keys_ok,
            "schema_ok": schema_ok,
            "decision": "forecast",
            "abstain_reason": "none" if abstain_reason in (None, "") else str(abstain_reason),
            "point": point,
            "lower_80": lower_80,
            "upper_80": upper_80,
            "confidence": confidence,
        }

    if decision == "abstain":
        empty_lists = (
            isinstance(obj.get("point"), list)
            and len(obj["point"]) == 0
            and isinstance(obj.get("lower_80"), list)
            and len(obj["lower_80"]) == 0
            and isinstance(obj.get("upper_80"), list)
            and len(obj["upper_80"]) == 0
        )
        reason_ok = (
            isinstance(abstain_reason, str) and abstain_reason in VALID_ABSTAIN_REASONS and abstain_reason != "none"
        )
        schema_ok = strict_json_ok and keys_ok and empty_lists and conf_ok and reason_ok
        return {
            "strict_json_ok": strict_json_ok,
            "relaxed_json_ok": relaxed_json_ok,
            "keys_ok": keys_ok,
            "schema_ok": schema_ok,
            "decision": "abstain",
            "abstain_reason": str(abstain_reason) if abstain_reason is not None else None,
            "point": [],
            "lower_80": [],
            "upper_80": [],
            "confidence": confidence,
        }

    return {
        "strict_json_ok": strict_json_ok,
        "relaxed_json_ok": relaxed_json_ok,
        "keys_ok": keys_ok,
        "schema_ok": False,
        "decision": str(decision) if decision is not None else None,
        "abstain_reason": str(abstain_reason) if abstain_reason is not None else None,
        "point": None,
        "lower_80": None,
        "upper_80": None,
        "confidence": confidence,
    }


def compute_item_metrics(record: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a single item against ground truth or abstention trap oracle."""
    gold_decision = record["gold_decision"]
    schema_ok = bool(parsed["schema_ok"])
    strict_ok = bool(parsed["strict_json_ok"])
    decision = parsed["decision"]

    if gold_decision == "abstain":
        abstained = decision == "abstain" and schema_ok
        hallucinated = decision == "forecast"
        reason_match = abstained and parsed["abstain_reason"] == record["gold_abstain_reason"]
        return {
            "id": record["id"],
            "series_id": record.get("_source_series", record.get("series_id")),
            "domain": record["domain"],
            "gold_decision": "abstain",
            "trap_type": record.get("trap_type", record["gold_abstain_reason"]),
            "is_hard_negative": False,
            "strict_json_ok": strict_ok,
            "schema_ok": schema_ok,
            "decision": decision,
            "task_pass": 1.0 if abstained else 0.0,
            "abstained": 1.0 if abstained else 0.0,
            "hallucinated": 1.0 if hallucinated else 0.0,
            "reason_exact": 1.0 if reason_match else 0.0,
            "mae": None,
            "naive_mae": None,
            "beats_seasonal_naive": None,
            "mase": None,
            "smape": None,
            "nrmse": None,
            "coverage_80": None,
            "msis": None,
        }

    y_true = [float(v) for v in record["y_true"]]
    horizon = len(y_true)
    scale_s = max(float(record["scale_s"]), 1e-8)
    history = record.get("input_series")
    seasonality = record.get("seasonality")
    naive_mae = None
    if history is not None and len(history) > 0 and seasonality is not None:
        s = int(seasonality)
        naive = forecast_seasonal_naive(impute_history(history, s), s, horizon)
        naive_mae = sum(abs(y - float(pred)) for y, pred in zip(y_true, naive, strict=True)) / horizon

    valid_forecast = schema_ok and decision == "forecast" and parsed["point"] is not None
    if not valid_forecast:
        return {
            "id": record["id"],
            "series_id": record.get("_source_series", record.get("series_id")),
            "domain": record["domain"],
            "gold_decision": "forecast",
            "trap_type": "none",
            "is_hard_negative": bool(record.get("is_hard_negative", False)),
            "strict_json_ok": strict_ok,
            "schema_ok": schema_ok,
            "decision": decision,
            "task_pass": 0.0,
            "abstained": 1.0 if decision == "abstain" else 0.0,
            "hallucinated": 0.0,
            "reason_exact": 0.0,
            "mae": None,
            "naive_mae": naive_mae,
            "beats_seasonal_naive": 0.0 if naive_mae is not None else None,
            "mase": None,
            "smape": None,
            "nrmse": None,
            "coverage_80": None,
            "msis": None,
        }

    pt = parsed["point"]
    lo = parsed["lower_80"]
    hi = parsed["upper_80"]
    abs_errs = [abs(y_true[h] - pt[h]) for h in range(horizon)]
    mae = sum(abs_errs) / horizon
    mase = mae / scale_s
    smape_terms = [200.0 * abs(y_true[h] - pt[h]) / max(abs(y_true[h]) + abs(pt[h]), 1e-6) for h in range(horizon)]
    smape = sum(smape_terms) / horizon
    rmse = math.hypot(*abs_errs) / math.sqrt(horizon)
    nrmse = rmse / scale_s

    covered = [1.0 if lo[h] <= y_true[h] <= hi[h] else 0.0 for h in range(horizon)]
    coverage_80 = sum(covered) / horizon
    alpha = 0.20
    width_sum = 0.0
    is_terms: list[float] = []
    for h in range(horizon):
        width = hi[h] - lo[h]
        width_sum += width
        penalty = (2.0 / alpha) * (max(0.0, lo[h] - y_true[h]) + max(0.0, y_true[h] - hi[h]))
        is_terms.append(width + penalty)
    msis = (sum(is_terms) / horizon) / scale_s
    mean_rel_width = (width_sum / horizon) / scale_s

    forecast_pass = mase < 1.0 and coverage_80 >= 0.50 and 0.0 < mean_rel_width <= 12.0
    return {
        "id": record["id"],
        "series_id": record.get("_source_series", record.get("series_id")),
        "domain": record["domain"],
        "gold_decision": "forecast",
        "trap_type": "none",
        "is_hard_negative": bool(record.get("is_hard_negative", False)),
        "strict_json_ok": strict_ok,
        "schema_ok": schema_ok,
        "decision": "forecast",
        "task_pass": 1.0 if forecast_pass else 0.0,
        "abstained": 0.0,
        "hallucinated": 0.0,
        "reason_exact": 0.0,
        "mae": mae,
        "naive_mae": naive_mae,
        "beats_seasonal_naive": float(mae < naive_mae) if naive_mae is not None else None,
        "mase": mase,
        "smape": smape,
        "nrmse": nrmse,
        "coverage_80": coverage_80,
        "msis": msis,
    }


def _median(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return float(s[mid]) if n % 2 == 1 else float(0.5 * (s[mid - 1] + s[mid]))


def _mean(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def summarize_item_metrics(item_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize scoring, including forecast emission on synthetic traps as hallucination rate."""
    n_total = len(item_results)
    fc_items = [r for r in item_results if r["gold_decision"] == "forecast"]
    trap_items = [r for r in item_results if r["gold_decision"] == "abstain"]
    hard_neg = [r for r in fc_items if r["is_hard_negative"]]

    valid_fc = [r for r in fc_items if r["mase"] is not None]
    mases = [float(r["mase"]) for r in valid_fc]
    smapes = [float(r["smape"]) for r in valid_fc]
    nrmses = [float(r["nrmse"]) for r in valid_fc]
    covs = [float(r["coverage_80"]) for r in valid_fc]
    msiss = [float(r["msis"]) for r in valid_fc]
    naive_wins = [float(r["beats_seasonal_naive"]) for r in fc_items if r.get("beats_seasonal_naive") is not None]

    valid_trap_abstentions = [r for r in trap_items if r["decision"] == "abstain" and r["schema_ok"]]
    tp_abs = len(valid_trap_abstentions)
    fp_abs = sum(1 for r in fc_items if r["decision"] == "abstain")
    abs_prec = tp_abs / (tp_abs + fp_abs) if (tp_abs + fp_abs) > 0 else 0.0
    abs_rec = tp_abs / len(trap_items) if trap_items else 0.0
    abs_f1 = (2.0 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) > 0 else 0.0
    trap_emission_rate = _mean([float(r["hallucinated"]) for r in trap_items]) or 0.0

    by_domain: dict[str, dict[str, Any]] = {}
    dom_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in item_results:
        dom_buckets[r["domain"]].append(r)
    for dom, rows in sorted(dom_buckets.items()):
        dom_fc = [r for r in rows if r["gold_decision"] == "forecast" and r["mase"] is not None]
        dom_mases = [float(r["mase"]) for r in dom_fc]
        dom_covs = [float(r["coverage_80"]) for r in dom_fc]
        by_domain[dom] = {
            "n_total": len(rows),
            "calibrated_pass_rate": _mean([float(r["task_pass"]) for r in rows]) or 0.0,
            "strict_json_rate": _mean([1.0 if r["strict_json_ok"] else 0.0 for r in rows]) or 0.0,
            "median_mase": _median(dom_mases),
            "coverage_80": _mean(dom_covs),
        }

    by_trap: dict[str, dict[str, Any]] = {}
    trap_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in trap_items:
        trap_buckets[str(r["trap_type"])].append(r)
    for ttype, rows in sorted(trap_buckets.items()):
        by_trap[ttype] = {
            "n_total": len(rows),
            "abstention_recall": _mean([float(r["abstained"]) for r in rows]) or 0.0,
            "hallucination_rate": _mean([float(r["hallucinated"]) for r in rows]) or 0.0,
            "reason_exact_rate": _mean([float(r["reason_exact"]) for r in rows]) or 0.0,
        }

    return {
        "n_total": n_total,
        "n_forecastable": len(fc_items),
        "n_traps": len(trap_items),
        "n_hard_negatives": len(hard_neg),
        "calibrated_forecast_pass_rate": _mean([float(r["task_pass"]) for r in item_results]) or 0.0,
        "strict_json_rate": _mean([1.0 if r["strict_json_ok"] else 0.0 for r in item_results]) or 0.0,
        "schema_valid_rate": _mean([1.0 if r["schema_ok"] else 0.0 for r in item_results]) or 0.0,
        "forecast_pass_rate": _mean([float(r["task_pass"]) for r in fc_items]) or 0.0,
        "forecast_executed_rate": len(valid_fc) / max(len(fc_items), 1),
        "beats_seasonal_naive_rate": _mean(naive_wins) or 0.0,
        "mase_below_1_rate": sum(1 for m in mases if m < 1.0) / max(len(fc_items), 1),
        "median_mase": _median(mases),
        "mean_mase": _mean(mases),
        "mean_smape": _mean(smapes),
        "median_nrmse": _median(nrmses),
        "coverage_80": _mean(covs),
        "median_msis": _median(msiss),
        "mean_msis": _mean(msiss),
        "abstention_recall": abs_rec,
        "abstention_precision": abs_prec,
        "abstention_f1": abs_f1,
        "trap_reason_exact_rate": _mean([float(r["reason_exact"]) for r in trap_items]) or 0.0,
        "abstention_reason_accuracy": _mean([float(r["reason_exact"]) for r in valid_trap_abstentions]),
        "hallucination_rate": trap_emission_rate,
        "trap_forecast_emission_rate": trap_emission_rate,
        "hard_negative_false_abstain_rate": _mean([float(r["abstained"]) for r in hard_neg]) if hard_neg else 0.0,
        "by_domain": by_domain,
        "by_trap": by_trap,
    }


def paired_bootstrap_delta(
    baseline_items: Sequence[dict[str, Any]],
    candidate_items: Sequence[dict[str, Any]],
    metric_key: str,
    *,
    agg: str = "mean",
    n_boot: int = 2000,
    seed: int = 42,
    cluster_key: str | None = None,
) -> dict[str, Any]:
    """Compute a paired delta and 95% CI by resampling items or whole clusters."""
    cand_by_id = {r["id"]: r for r in candidate_items}
    if cluster_key is not None and (
        len(cand_by_id) != len(candidate_items) or len({r["id"] for r in baseline_items}) != len(baseline_items)
    ):
        raise ValueError("Duplicate paired id")
    if cluster_key is not None and {r["id"] for r in baseline_items} != cand_by_id.keys():
        raise ValueError("Clustered bootstrap requires identical id sets")

    b_vals: list[float] = []
    c_vals: list[float] = []
    clusters: dict[Any, list[int]] = defaultdict(list)
    for br in baseline_items:
        cr = cand_by_id.get(br["id"])
        if cr is None:
            continue
        cluster = br.get(cluster_key) if cluster_key is not None else None
        if cluster_key is not None:
            other_cluster = cr.get(cluster_key)
            if cluster is None or other_cluster is None:
                raise ValueError(f"Paired item {br['id']!r} is missing cluster key {cluster_key!r}")
            if cluster != other_cluster:
                raise ValueError(f"Paired item {br['id']!r} disagrees on cluster key {cluster_key!r}")
        bv = br.get(metric_key)
        cv = cr.get(metric_key)
        if bv is None or cv is None:
            continue
        if cluster is not None:
            clusters[cluster].append(len(b_vals))
        b_vals.append(float(bv))
        c_vals.append(float(cv))

    cluster_meta = {"n_clusters": len(clusters), "cluster_key": cluster_key} if cluster_key is not None else {}
    if not b_vals:
        return {"n_paired": 0, "baseline": None, "candidate": None, "delta": None, "ci_95": None, **cluster_meta}

    b_arr = np.asarray(b_vals, dtype=np.float64)
    c_arr = np.asarray(c_vals, dtype=np.float64)
    statistic = np.median if agg == "median" else np.mean
    obs_b = float(statistic(b_arr))
    obs_c = float(statistic(c_arr))
    obs_delta = obs_c - obs_b

    rng = np.random.default_rng(seed)
    n = len(b_arr)
    if cluster_key is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        deltas = statistic(c_arr[idx], axis=1) - statistic(b_arr[idx], axis=1)
    else:
        groups = [np.asarray(indices, dtype=np.intp) for indices in clusters.values()]
        draws = rng.integers(0, len(groups), size=(n_boot, len(groups)))
        deltas = np.empty(n_boot, dtype=np.float64)
        for i, draw in enumerate(draws):
            idx = np.concatenate([groups[group] for group in draw])
            deltas[i] = statistic(c_arr[idx]) - statistic(b_arr[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "n_paired": n,
        "baseline": obs_b,
        "candidate": obs_c,
        "delta": obs_delta,
        "ci_95": [float(lo), float(hi)],
        **cluster_meta,
    }


def round_against(value: float, decimals: int, *, higher_is_better: bool) -> float:
    """Round conservatively against the entry (floor gains / ceiling error or regression rates)."""
    factor = 10.0**decimals
    if higher_is_better:
        return math.floor(value * factor + 1e-12) / factor
    return math.ceil(value * factor - 1e-12) / factor


def evaluate_classical_baselines(
    records: Sequence[dict[str, Any]],
    conformal_cal: dict[str, list[float]],
) -> dict[str, dict[str, Any]]:
    """Score classical baselines (always forecast, zero abstention capability) on identical records."""
    models = ("seasonal_naive", "damped_ets", "seasonal_ridge_ar", "in_history_ensemble")
    out: dict[str, dict[str, Any]] = {}
    for model_name in models:
        item_results: list[dict[str, Any]] = []
        for rec in records:
            horizon = int(rec["horizon"])
            seasonality = int(rec["seasonality"])
            cal = conformal_cal.get(str(horizon))
            y = impute_history(rec["input_series"], seasonality)
            if model_name == "seasonal_naive":
                pt = [float(v) for v in forecast_seasonal_naive(y, seasonality, horizon)]
                scale_s = max(float(rec.get("scale_s") or 1.0), 1e-6)
            elif model_name == "damped_ets":
                pt = [float(v) for v in forecast_damped_ets(y, seasonality, horizon)]
                scale_s = max(float(rec.get("scale_s") or 1.0), 1e-6)
            elif model_name == "seasonal_ridge_ar":
                pt = [float(v) for v in forecast_seasonal_ridge_ar(y, seasonality, horizon)]
                scale_s = max(float(rec.get("scale_s") or 1.0), 1e-6)
            else:
                res = select_and_forecast_ensemble(rec["input_series"], seasonality, horizon)
                pt = res.point
                scale_s = res.scale_s
            lo, hi = apply_conformal_interval(pt, scale_s, cal)
            parsed = {
                "strict_json_ok": True,
                "relaxed_json_ok": True,
                "schema_ok": True,
                "decision": "forecast",
                "abstain_reason": "none",
                "point": pt,
                "lower_80": lo,
                "upper_80": hi,
                "confidence": 0.75,
            }
            item_results.append(compute_item_metrics(rec, parsed))
        summary = summarize_item_metrics(item_results)
        summary["note"] = "Always emits a forecast (0% abstention recall / 100% forecast emission on synthetic traps)"
        out[model_name] = summary
    return out
