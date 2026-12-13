"""Strictly-in-history time-series profiling, classical ensemble forecasting, and conformal calibration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SeriesProfile:
    """Summary diagnostics computed strictly from observed historical points."""

    n_total: int
    n_obs: int
    n_missing: int
    missing_pct: float
    min_val: float
    max_val: float
    median_val: float
    iqr_val: float
    max_jump_iqr: float
    acf_lag1: float
    acf_seasonal: float
    ljung_box_q: float
    ljung_box_p: float
    trend_t_stat: float
    recent_level: float
    recent_slope: float
    in_sample_seasonal_mae: float


@dataclass(frozen=True)
class ForecastResult:
    """Output from selecting and fitting the strictly-in-history classical ensemble."""

    point: list[float]
    chosen_model: str
    cv_mae: float
    scale_s: float
    cv_scores: dict[str, float]


def _gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x) for chi-square survival."""
    if x <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0
    log_gamma_a = math.lgamma(a)
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(200):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-12:
                break
        p_val = total * math.exp(-x + a * math.log(x) - log_gamma_a)
        return max(0.0, min(1.0, 1.0 - p_val))
    b = x + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / max(b, 1e-30)
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-12:
            break
    q_val = math.exp(-x + a * math.log(x) - log_gamma_a) * h
    return max(0.0, min(1.0, q_val))


def chi2_sf(stat: float, df: int) -> float:
    """Upper tail probability P(Chi2_df >= stat)."""
    if df <= 0 or stat <= 0.0:
        return 1.0
    return _gammaincc(0.5 * df, 0.5 * stat)


def _to_clean_float_array(values: Sequence[float | None]) -> np.ndarray:
    arr = np.empty(len(values), dtype=np.float64)
    for i, val in enumerate(values):
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            arr[i] = np.nan
        else:
            fval = float(val)
            arr[i] = fval if math.isfinite(fval) else np.nan
    return arr


def impute_history(values: Sequence[float | None], seasonality: int) -> np.ndarray:
    """Impute interior and boundary NaNs using seasonal lag then linear interpolation within history."""
    arr = _to_clean_float_array(values)
    n = len(arr)
    if n == 0:
        return arr
    valid_mask = np.isfinite(arr)
    if not np.any(valid_mask):
        return np.zeros(n, dtype=np.float64)
    if np.all(valid_mask):
        return arr
    out = arr.copy()
    if seasonality >= 2:
        for i in range(n):
            if not np.isfinite(out[i]):
                back = i - seasonality
                if back >= 0 and np.isfinite(out[back]):
                    out[i] = out[back]
    still_valid = np.isfinite(out)
    if not np.all(still_valid):
        idx = np.arange(n, dtype=np.float64)
        out[~still_valid] = np.interp(idx[~still_valid], idx[still_valid], out[still_valid])
    return out


def compute_in_sample_seasonal_mae(y: np.ndarray, seasonality: int) -> float:
    """Compute standard MASE denominator (mean |y_t - y_{t-m}|), falling back cleanly on flat series."""
    m = seasonality if len(y) > seasonality + 1 and seasonality >= 1 else 1
    diffs = np.abs(y[m:] - y[:-m])
    mae = float(np.mean(diffs)) if len(diffs) > 0 else 0.0
    if mae > 1e-8 and math.isfinite(mae):
        return mae
    if len(y) > 1:
        lag1 = float(np.mean(np.abs(np.diff(y))))
        if lag1 > 1e-8 and math.isfinite(lag1):
            return lag1
    std = float(np.std(y)) if len(y) > 0 else 0.0
    if std > 1e-8 and math.isfinite(std):
        return std
    med_scale = abs(float(np.median(y))) * 0.01 if len(y) > 0 else 1.0
    return max(med_scale, 1e-3)


def _autocorrelation(y: np.ndarray, lag: int) -> float:
    if lag <= 0 or lag >= len(y):
        return 0.0
    centered = y - float(np.mean(y))
    denom = float(np.dot(centered, centered))
    if denom <= 1e-12:
        return 0.0
    num = float(np.dot(centered[lag:], centered[:-lag]))
    return max(-1.0, min(1.0, num / denom))


def profile_series(values: Sequence[float | None], seasonality: int, horizon: int) -> SeriesProfile:
    """Profile observed history for missingness, jumps, autocorrelation, noise, trend, and MASE scale."""
    del horizon
    raw = _to_clean_float_array(values)
    n_total = len(raw)
    valid = raw[np.isfinite(raw)]
    n_obs = len(valid)
    n_missing = n_total - n_obs
    missing_pct = float(n_missing / max(n_total, 1))
    if n_obs == 0:
        return SeriesProfile(
            n_total=n_total,
            n_obs=0,
            n_missing=n_missing,
            missing_pct=missing_pct,
            min_val=0.0,
            max_val=0.0,
            median_val=0.0,
            iqr_val=0.0,
            max_jump_iqr=0.0,
            acf_lag1=0.0,
            acf_seasonal=0.0,
            ljung_box_q=0.0,
            ljung_box_p=1.0,
            trend_t_stat=0.0,
            recent_level=0.0,
            recent_slope=0.0,
            in_sample_seasonal_mae=1.0,
        )
    y = impute_history(values, seasonality)
    q25, med, q75 = np.percentile(valid, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    mad = float(np.median(np.abs(valid - med))) * 1.4826
    robust_scale = max(iqr, mad, float(np.std(valid)) * 0.25, 1e-8)
    diffs = np.abs(np.diff(y))
    max_jump_iqr = float(np.max(diffs) / robust_scale) if len(diffs) > 0 else 0.0
    acf_1 = _autocorrelation(y, 1)
    acf_s = _autocorrelation(y, seasonality) if seasonality > 1 and len(y) > seasonality + 2 else acf_1
    max_lag = min(10, max(1, len(y) // 4))
    lb_q = 0.0
    for lag in range(1, max_lag + 1):
        rk = _autocorrelation(y, lag)
        lb_q += (rk * rk) / max(1, len(y) - lag)
    lb_q *= float(len(y) * (len(y) + 2))
    lb_p = chi2_sf(lb_q, max_lag)

    x = np.arange(len(y), dtype=np.float64)
    x_c = x - float(np.mean(x))
    y_c = y - float(np.mean(y))
    xx = float(np.dot(x_c, x_c))
    if xx > 1e-12 and len(y) >= 4:
        slope = float(np.dot(x_c, y_c) / xx)
        resid = y - (float(np.mean(y)) + slope * (x - float(np.mean(x))))
        sse = float(np.dot(resid, resid))
        se_slope = math.sqrt(max(1e-18, sse / max(1, len(y) - 2) / xx))
        t_stat = slope / max(se_slope, 1e-9)
    else:
        t_stat = 0.0

    k_recent = min(len(y), max(3, seasonality if seasonality >= 2 else 4))
    recent_level = float(np.mean(y[-k_recent:]))
    prior_level = float(np.mean(y[-2 * k_recent : -k_recent])) if len(y) >= 2 * k_recent else recent_level
    recent_slope = (recent_level - prior_level) / max(k_recent, 1)
    scale_s = compute_in_sample_seasonal_mae(y, seasonality)
    return SeriesProfile(
        n_total=n_total,
        n_obs=n_obs,
        n_missing=n_missing,
        missing_pct=missing_pct,
        min_val=float(np.min(valid)),
        max_val=float(np.max(valid)),
        median_val=float(med),
        iqr_val=iqr,
        max_jump_iqr=max_jump_iqr,
        acf_lag1=acf_1,
        acf_seasonal=acf_s,
        ljung_box_q=lb_q,
        ljung_box_p=lb_p,
        trend_t_stat=t_stat,
        recent_level=recent_level,
        recent_slope=recent_slope,
        in_sample_seasonal_mae=scale_s,
    )


def forecast_seasonal_naive(y: np.ndarray, seasonality: int, horizon: int) -> np.ndarray:
    """Repeat the last observed seasonal cycle forward by horizon steps."""
    m = seasonality if seasonality >= 1 and len(y) >= seasonality else 1
    tail = y[-m:]
    reps = (horizon + m - 1) // m
    return np.tile(tail, reps)[:horizon].astype(np.float64)


def _ets_rollout(
    y: np.ndarray,
    seasonality: int,
    horizon: int,
    alpha: float,
    beta: float,
    phi: float,
    gamma: float,
    use_seasonal: bool,
) -> tuple[float, np.ndarray]:
    n = len(y)
    m = seasonality if use_seasonal and seasonality >= 2 and n >= 2 * seasonality else 1
    if m > 1:
        first_season = y[:m]
        level = float(np.mean(first_season))
        second_season = y[m : 2 * m]
        trend = float((np.mean(second_season) - level) / m)
        seasonal = list((first_season - level).astype(np.float64))
    else:
        level = float(y[0])
        trend = float(y[1] - y[0]) if n >= 2 else 0.0
        seasonal = [0.0]

    sse = 0.0
    for t in range(n):
        s_idx = t % m
        s_prev = seasonal[s_idx] if m > 1 else 0.0
        pred = level + phi * trend + s_prev
        err = float(y[t]) - pred
        sse += err * err
        new_level = alpha * (float(y[t]) - s_prev) + (1.0 - alpha) * (level + phi * trend)
        new_trend = beta * (new_level - level) + (1.0 - beta) * phi * trend
        if m > 1:
            seasonal[s_idx] = gamma * (float(y[t]) - new_level) + (1.0 - gamma) * s_prev
        level, trend = new_level, new_trend

    preds = np.empty(horizon, dtype=np.float64)
    damp_acc = 0.0
    for h in range(1, horizon + 1):
        damp_acc += phi**h
        s_h = seasonal[(n + h - 1) % m] if m > 1 else 0.0
        preds[h - 1] = level + damp_acc * trend + s_h
    return sse / max(n, 1), preds


def forecast_damped_ets(y: np.ndarray, seasonality: int, horizon: int) -> np.ndarray:
    """Fit additive damped-trend Holt-Winters ETS by minimizing in-sample one-step MSE."""
    use_seasonal = seasonality >= 2 and len(y) >= 2 * seasonality
    best_mse = float("inf")
    best_preds = forecast_seasonal_naive(y, seasonality, horizon)
    gammas = (0.15, 0.35) if use_seasonal else (0.0,)
    for alpha in (0.2, 0.45, 0.7):
        for beta in (0.05, 0.2):
            for phi in (0.80, 0.92, 0.98):
                for gamma in gammas:
                    mse, preds = _ets_rollout(y, seasonality, horizon, alpha, beta, phi, gamma, use_seasonal)
                    if mse < best_mse and np.all(np.isfinite(preds)):
                        best_mse = mse
                        best_preds = preds
    return best_preds


def forecast_seasonal_ridge_ar(y: np.ndarray, seasonality: int, horizon: int, reg: float = 2.0) -> np.ndarray:
    """Fit regularized multi-lag AR + trend and recursively forecast horizon steps."""
    n = len(y)
    cand_lags = [1, 2, 3]
    if seasonality > 3:
        cand_lags.extend([seasonality - 1, seasonality, seasonality + 1])
    if seasonality >= 2 and n > 2 * seasonality + 12:
        cand_lags.append(2 * seasonality)
    lags = sorted({lag for lag in cand_lags if 1 <= lag < n - 6})
    if not lags:
        return forecast_seasonal_naive(y, seasonality, horizon)

    max_lag = max(lags)
    rows = n - max_lag
    if rows < max(8, len(lags) + 3):
        return forecast_seasonal_naive(y, seasonality, horizon)

    mean_y = float(np.mean(y))
    std_y = max(float(np.std(y)), 1e-8)
    y_norm = (y - mean_y) / std_y

    x_mat = np.empty((rows, len(lags) + 2), dtype=np.float64)
    y_vec = np.empty(rows, dtype=np.float64)
    for idx, t in enumerate(range(max_lag, n)):
        for j, lag in enumerate(lags):
            x_mat[idx, j] = y_norm[t - lag]
        x_mat[idx, -2] = (t / max(n, 1)) - 0.5
        x_mat[idx, -1] = 1.0
        y_vec[idx] = y_norm[t]

    ridge_diag = np.eye(x_mat.shape[1], dtype=np.float64) * reg
    ridge_diag[-1, -1] = 1e-6
    xtx = x_mat.T @ x_mat + ridge_diag
    weights = np.linalg.solve(xtx, x_mat.T @ y_vec)

    buf = list(y_norm.astype(np.float64))
    preds = np.empty(horizon, dtype=np.float64)
    lo_bound = float(np.min(y_norm)) - 3.0
    hi_bound = float(np.max(y_norm)) + 3.0
    for h in range(horizon):
        t = n + h
        feat = np.empty(len(lags) + 2, dtype=np.float64)
        for j, lag in enumerate(lags):
            feat[j] = buf[-lag]
        feat[-2] = (t / max(n, 1)) - 0.5
        feat[-1] = 1.0
        nxt = float(np.dot(feat, weights))
        nxt = max(lo_bound, min(hi_bound, nxt))
        buf.append(nxt)
        preds[h] = nxt * std_y + mean_y
    return preds


def select_and_forecast_ensemble(values: Sequence[float | None], seasonality: int, horizon: int) -> ForecastResult:
    """Compute a 0.60*DampedETS + 0.40*SeasonalRidgeAR ensemble with rolling CV diagnostics."""
    y = impute_history(values, seasonality)
    scale_s = compute_in_sample_seasonal_mae(y, seasonality)
    if len(y) < horizon + 10:
        sn = forecast_seasonal_naive(y, seasonality, horizon)
        return ForecastResult(
            point=[float(v) for v in sn],
            chosen_model="seasonal_naive",
            cv_mae=scale_s,
            scale_s=scale_s,
            cv_scores={"seasonal_naive": scale_s},
        )

    cv_train = y[:-horizon]
    cv_val = y[-horizon:]
    ets_cv = forecast_damped_ets(cv_train, seasonality, horizon)
    ar_cv = forecast_seasonal_ridge_ar(cv_train, seasonality, horizon)
    sn_cv = forecast_seasonal_naive(cv_train, seasonality, horizon)
    blend_cv = 0.60 * ets_cv + 0.40 * ar_cv
    cv_scores = {
        "seasonal_naive": float(np.mean(np.abs(cv_val - sn_cv))),
        "damped_ets": float(np.mean(np.abs(cv_val - ets_cv))),
        "seasonal_ridge_ar": float(np.mean(np.abs(cv_val - ar_cv))),
        "ets_ar_blend_60_40": float(np.mean(np.abs(cv_val - blend_cv))),
    }

    ets_full = forecast_damped_ets(y, seasonality, horizon)
    ar_full = forecast_seasonal_ridge_ar(y, seasonality, horizon)
    final_pred = 0.60 * ets_full + 0.40 * ar_full
    return ForecastResult(
        point=[float(v) for v in final_pred],
        chosen_model="ets_ar_blend_60_40",
        cv_mae=cv_scores["ets_ar_blend_60_40"],
        scale_s=scale_s,
        cv_scores=cv_scores,
    )


def calibrate_conformal_multipliers(
    residuals_by_horizon: dict[int, list[list[float]]],
    alpha: float = 0.14,
) -> dict[int, list[float]]:
    """Compute horizon-step empirical (1 - alpha) conformal half-width multipliers in units of scale_s."""
    calibrated: dict[int, list[float]] = {}
    for horizon, errs_list in sorted(residuals_by_horizon.items()):
        if not errs_list:
            calibrated[horizon] = [1.28 + 0.08 * h for h in range(horizon)]
            continue
        arr = np.asarray(errs_list, dtype=np.float64)
        n = arr.shape[0]
        q_level = min(0.99, math.ceil((n + 1) * (1.0 - alpha)) / n)
        step_qs: list[float] = []
        for h in range(horizon):
            col = arr[:, h]
            col = col[np.isfinite(col)]
            q_val = float(np.quantile(col, q_level)) if len(col) > 0 else 1.5
            step_qs.append(max(0.50, min(4.50, q_val)))
        calibrated[horizon] = step_qs
    return calibrated


def apply_conformal_interval(
    point: Sequence[float],
    scale_s: float,
    multipliers: Sequence[float] | None,
) -> tuple[list[float], list[float]]:
    """Construct monotonic lower_80 and upper_80 bounds around point forecasts."""
    lower: list[float] = []
    upper: list[float] = []
    horizon = len(point)
    for h in range(horizon):
        mult = multipliers[h] if multipliers is not None and h < len(multipliers) else (1.28 + 0.08 * h)
        half_w = max(1e-6, float(mult) * max(scale_s, 1e-6))
        p_val = float(point[h])
        lower.append(p_val - half_w)
        upper.append(p_val + half_w)
    return lower, upper
