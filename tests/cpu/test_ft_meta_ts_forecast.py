"""CPU unit tests for ft-meta time-series forecasting, abstention, decontamination, and contracts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.ft_meta_ts_forecast.classical_teacher import (
    apply_conformal_interval,
    calibrate_conformal_multipliers,
    chi2_sf,
    forecast_damped_ets,
    forecast_seasonal_naive,
    forecast_seasonal_ridge_ar,
    impute_history,
    profile_series,
    select_and_forecast_ensemble,
)
from scripts.ft_meta_ts_forecast.decontamination import verify_split_decontamination
from scripts.ft_meta_ts_forecast.eval_general_500 import LOCKED_PACK_SHA256, extract_mcq_letter
from scripts.ft_meta_ts_forecast.judge_eval import ModelResolveError, resolve_model
from scripts.ft_meta_ts_forecast.metrics import (
    compute_item_metrics,
    evaluate_classical_baselines,
    extract_muse_glimmer_channels,
    paired_bootstrap_delta,
    parse_forecast_json,
    round_against,
    summarize_item_metrics,
)
from tests.common.repo import REPO_ROOT


def _sine_wave(n: int = 60, period: int = 12, trend: float = 0.25) -> list[float]:
    return [100.0 + trend * i + 15.0 * float(np.sin(2.0 * np.pi * i / period)) for i in range(n)]


def test_classical_forecasters_beat_naive_on_clean_seasonal_trend():
    full = _sine_wave(68, period=12, trend=0.4)
    hist, future = full[:60], np.asarray(full[60:])
    y = impute_history(hist, seasonality=12)

    sn = forecast_seasonal_naive(y, 12, 8)
    ets = forecast_damped_ets(y, 12, 8)
    ar = forecast_seasonal_ridge_ar(y, 12, 8)
    ens = select_and_forecast_ensemble(hist, 12, 8)

    mae_sn = float(np.mean(np.abs(future - sn)))
    mae_ets = float(np.mean(np.abs(future - ets)))
    mae_ar = float(np.mean(np.abs(future - ar)))
    mae_ens = float(np.mean(np.abs(future - np.asarray(ens.point))))

    assert mae_ets < mae_sn
    assert mae_ar < mae_sn
    assert mae_ens < mae_sn
    assert ens.scale_s > 0.0


def test_profile_distinguishes_noise_and_regime_collapse():
    rng = np.random.default_rng(7)
    noise = [float(x) for x in rng.normal(50.0, 5.0, size=60)]
    p_noise = profile_series(noise, seasonality=12, horizon=8)
    assert chi2_sf(0.0, 5) == 1.0
    assert p_noise.ljung_box_p > 0.15

    collapsed = _sine_wave(58) + [900.0, 950.0]
    p_col = profile_series(collapsed, seasonality=12, horizon=8)
    assert p_col.max_jump_iqr > 20.0


def test_conformal_multipliers_and_intervals():
    cal = calibrate_conformal_multipliers({4: [[0.5, 1.0, 1.5, 2.0], [1.0, 1.2, 1.8, 2.5]]}, alpha=0.20)
    assert len(cal[4]) == 4
    lo, hi = apply_conformal_interval([10.0, 11.0, 12.0, 13.0], scale_s=2.0, multipliers=cal[4])
    assert all(l_v < p_v < u_v for l_v, p_v, u_v in zip(lo, [10.0, 11.0, 12.0, 13.0], hi, strict=True))


def test_extract_muse_glimmer_channels_splits_reasoning_and_user():
    raw = (
        "<|start|>assistant to=self<|message|>series periodic; choosing ets<|eom|>"
        '<|start|>assistant to=user<|message|>{"decision":"abstain","abstain_reason":"pure_noise",'
        '"point":[],"lower_80":[],"upper_80":[],"confidence":0.95}<|eot|>'
    )
    reasoning, user = extract_muse_glimmer_channels(raw)
    assert "choosing ets" in reasoning
    assert user.startswith('{"decision":"abstain"')

    parsed = parse_forecast_json(user, expected_horizon=8)
    assert parsed["strict_json_ok"] is True
    assert parsed["schema_ok"] is True
    assert parsed["decision"] == "abstain"
    assert parsed["abstain_reason"] == "pure_noise"

    post_prompt_self = (
        " to=self<|message|>plan<|eom|>"
        '<|start|>assistant to=user<|message|>{"decision":"abstain","abstain_reason":"pure_noise",'
        '"point":[],"lower_80":[],"upper_80":[],"confidence":0.95}<|eot|>'
    )
    r2, u2 = extract_muse_glimmer_channels(post_prompt_self)
    assert r2 == "plan"
    assert parse_forecast_json(u2, expected_horizon=8)["schema_ok"] is True

    post_prompt_direct = (
        ' to=user<|message|>{"decision":"forecast","abstain_reason":"none",'
        '"point":[1.0,2.0],"lower_80":[0.5,1.5],"upper_80":[1.5,2.5],"confidence":0.8}<|eot|>'
    )
    r3, u3 = extract_muse_glimmer_channels(post_prompt_direct)
    assert r3 == ""
    assert parse_forecast_json(u3, expected_horizon=2)["schema_ok"] is True


def test_parse_forecast_json_rejects_prose_and_non_monotonic_bounds():
    prose_wrapped = 'Sure! {"decision":"forecast","abstain_reason":"none","point":[1,2],"lower_80":[0,1],"upper_80":[2,3],"confidence":0.8}'
    p1 = parse_forecast_json(prose_wrapped, expected_horizon=2)
    assert p1["strict_json_ok"] is False
    assert p1["relaxed_json_ok"] is True
    assert p1["schema_ok"] is False

    non_mono = json.dumps(
        {
            "decision": "forecast",
            "abstain_reason": "none",
            "point": [10.0, 11.0],
            "lower_80": [11.0, 9.0],
            "upper_80": [12.0, 13.0],
            "confidence": 0.8,
        }
    )
    p2 = parse_forecast_json(non_mono, expected_horizon=2)
    assert p2["strict_json_ok"] is True
    assert p2["schema_ok"] is False


def test_metrics_and_bootstrap_and_conservative_rounding():
    fc_rec = {
        "id": "dev__1",
        "domain": "d1",
        "seasonality": 4,
        "horizon": 4,
        "gold_decision": "forecast",
        "gold_abstain_reason": "none",
        "is_hard_negative": False,
        "input_series": _sine_wave(24, period=4),
        "y_true": [10.0, 12.0, 14.0, 16.0],
        "scale_s": 5.0,
    }
    trap_rec = {
        "id": "dev__2",
        "domain": "d2",
        "seasonality": 4,
        "horizon": 4,
        "gold_decision": "abstain",
        "gold_abstain_reason": "pure_noise",
        "trap_type": "pure_noise",
        "is_hard_negative": False,
        "input_series": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "y_true": [],
        "scale_s": 1.0,
    }

    cand_fc = parse_forecast_json(
        json.dumps(
            {
                "decision": "forecast",
                "abstain_reason": "none",
                "point": [10.5, 11.5, 14.5, 15.5],
                "lower_80": [8.0, 9.0, 12.0, 13.0],
                "upper_80": [13.0, 14.0, 17.0, 18.0],
                "confidence": 0.85,
            }
        ),
        4,
    )
    cand_trap = parse_forecast_json(
        json.dumps(
            {
                "decision": "abstain",
                "abstain_reason": "pure_noise",
                "point": [],
                "lower_80": [],
                "upper_80": [],
                "confidence": 0.92,
            }
        ),
        4,
    )
    cand_items = [compute_item_metrics(fc_rec, cand_fc), compute_item_metrics(trap_rec, cand_trap)]
    summary = summarize_item_metrics(cand_items)
    assert summary["calibrated_forecast_pass_rate"] == 1.0
    assert summary["median_mase"] == pytest.approx(0.1)
    assert summary["coverage_80"] == pytest.approx(1.0)
    assert summary["abstention_f1"] == pytest.approx(1.0)
    assert summary["hallucination_rate"] == pytest.approx(0.0)

    base_items = [
        compute_item_metrics(fc_rec, parse_forecast_json("bad", 4)),
        compute_item_metrics(trap_rec, cand_fc),
    ]
    boot = paired_bootstrap_delta(base_items, cand_items, "task_pass")
    assert boot["delta"] == pytest.approx(1.0)

    assert round_against(0.81239, 4, higher_is_better=True) == 0.8123
    assert round_against(0.81231, 4, higher_is_better=False) == 0.8124

    cls = evaluate_classical_baselines([fc_rec, trap_rec], {"4": [1.0, 1.0, 1.0, 1.0]})
    assert cls["seasonal_naive"]["abstention_recall"] == 0.0


def test_decontamination_detects_exact_and_pearson_leaks():
    wave = _sine_wave(40, period=12)
    train = [{"id": "tr1", "domain": "domA", "series_id": "s1", "seasonality": 12, "input_series": wave}]
    clean_eval = [
        {
            "id": "ev1",
            "domain": "domB",
            "series_id": "s2",
            "seasonality": 12,
            "input_series": [float(np.cos(i * 0.7)) for i in range(40)],
        }
    ]
    rep = verify_split_decontamination(train, {"dev": clean_eval}, raise_on_leak=True)
    assert rep["passed"] is True

    scaled_shifted = [2.0 * v + 50.0 for v in wave]
    leaky_eval = [
        {"id": "ev_leak", "domain": "domB", "series_id": "s3", "seasonality": 12, "input_series": scaled_shifted}
    ]
    with pytest.raises(ValueError, match="decontamination failed"):
        verify_split_decontamination(train, {"sealed": leaky_eval}, raise_on_leak=True)


def test_g1_pack_integrity_and_mcq_extractor():
    g1_path = REPO_ROOT / "configs/ft_meta_ts_forecast/general_regression_500.jsonl"
    assert g1_path.is_file()
    assert hashlib.sha256(g1_path.read_bytes()).hexdigest() == LOCKED_PACK_SHA256
    assert extract_mcq_letter("Step by step\nAnswer: C", ["A", "B", "C", "D"]) == ("C", "strict")
    assert extract_mcq_letter(r"Result is \boxed{B}", ["A", "B", "C", "D"]) == ("B", "boxed")


def test_resolve_model_and_reproduce_contract(tmp_path: Path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert resolve_model(str(adapter_dir)) == (str(adapter_dir.resolve()), "trained")

    with pytest.raises(ModelResolveError, match="40-char commit sha"):
        resolve_model("org/repo", adapter_revision="not-a-sha")

    repro = REPO_ROOT / "scripts/ft_meta_ts_forecast/reproduce.sh"
    res = subprocess.run(["bash", "-n", str(repro)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr

    # Verify CLI --help works cleanly without GPU
    judge_help = subprocess.run(
        [sys.executable, "-m", "scripts.ft_meta_ts_forecast.judge_eval", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert judge_help.returncode == 0, judge_help.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
