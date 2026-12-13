"""CPU regression tests for ft-meta scoring and prediction receipts."""

import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.ft_meta_ts_forecast import eval_ts_forecast
from scripts.ft_meta_ts_forecast.metrics import (
    compute_item_metrics,
    extract_muse_glimmer_channels,
    paired_bootstrap_delta,
    parse_forecast_json,
    summarize_item_metrics,
)


@pytest.fixture
def forecast_record() -> dict[str, Any]:
    return {
        "id": "item-a",
        "series_id": "series-a",
        "domain": "test",
        "prompt": "Forecast the next two values.",
        "seasonality": 2,
        "horizon": 2,
        "gold_decision": "forecast",
        "gold_abstain_reason": "none",
        "input_series": [1.0, 3.0, 5.0, 7.0],
        "y_true": [6.0, 8.0],
        "scale_s": 4.0,
    }


def _forecast(point: list[float]) -> dict[str, Any]:
    return {
        "decision": "forecast",
        "abstain_reason": "none",
        "point": point,
        "lower_80": [p - 2.0 for p in point],
        "upper_80": [p + 2.0 for p in point],
        "confidence": 0.8,
    }


def _write_jsonl(path: Path, *rows: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_extract_channels_requires_a_user_message():
    forecast = json.dumps(_forecast([6.0, 8.0]))
    raw_self = f"<|start|>assistant to=self<|message|>{forecast}<|eom|>"
    reasoning, user = extract_muse_glimmer_channels(raw_self)
    assert reasoning == forecast
    assert user == ""
    assert parse_forecast_json(user, 2)["schema_ok"] is False
    assert extract_muse_glimmer_channels(forecast) == ("", "")
    assert extract_muse_glimmer_channels(f"<|start|>assistant to=user<|message|>{raw_self}") == (forecast, "")

    for prefix in ("<|start|>assistant<|message|>", " <|message|>"):
        reasoning, user = extract_muse_glimmer_channels(f"{prefix}{forecast}<|eot|>")
        assert reasoning == ""
        assert parse_forecast_json(user, 2)["schema_ok"] is True


def test_forecast_schema_requires_exact_keys_and_none_reason():
    forecast = _forecast([6.0, 8.0])
    missing_reason = {key: val for key, val in forecast.items() if key != "abstain_reason"}
    for obj, keys_ok in (
        ({**forecast, "extra": True}, False),
        (missing_reason, False),
        ({**forecast, "abstain_reason": None}, True),
        ({**forecast, "abstain_reason": ""}, True),
    ):
        parsed = parse_forecast_json(json.dumps(obj), 2)
        assert parsed["schema_ok"] is False
        assert parsed["keys_ok"] is keys_ok
        assert parsed["decision"] == "forecast"

    parsed = parse_forecast_json(json.dumps(forecast), 2)
    assert parsed["keys_ok"] is True
    assert parsed["schema_ok"] is True
    assert parse_forecast_json("[]", 2)["keys_ok"] is False


def test_beats_seasonal_naive_uses_held_out_errors(forecast_record):
    naive = parse_forecast_json(json.dumps(_forecast([5.0, 7.0])), 2)
    perfect = parse_forecast_json(json.dumps(_forecast(forecast_record["y_true"])), 2)
    tied = compute_item_metrics(forecast_record, naive)
    win = compute_item_metrics(forecast_record, perfect)
    invalid = compute_item_metrics(forecast_record, parse_forecast_json("", 2))
    no_history = compute_item_metrics({**forecast_record, "input_series": []}, perfect)

    assert tied["series_id"] == forecast_record["series_id"]
    assert tied["mae"] == tied["naive_mae"] == 1.0
    assert tied["beats_seasonal_naive"] == 0.0
    assert tied["mase"] == 0.25
    assert tied["task_pass"] == 1.0
    assert win["mae"] == 0.0
    assert win["beats_seasonal_naive"] == 1.0
    assert invalid["mae"] is None
    assert invalid["naive_mae"] == 1.0
    assert invalid["beats_seasonal_naive"] == 0.0
    assert no_history["naive_mae"] is None
    assert no_history["beats_seasonal_naive"] is None
    summary = summarize_item_metrics([tied, win, invalid, no_history])
    assert summary["beats_seasonal_naive_rate"] == pytest.approx(1 / 3)
    assert summary["mase_below_1_rate"] == 0.75


def test_trap_emission_and_valid_abstention_reason_accuracy():
    record = {
        "id": "trap",
        "series_id": "series-a",
        "domain": "test",
        "gold_decision": "abstain",
        "gold_abstain_reason": "pure_noise",
    }
    abstain = {
        "decision": "abstain",
        "abstain_reason": "pure_noise",
        "point": [],
        "lower_80": [],
        "upper_80": [],
        "confidence": 0.8,
    }
    texts = [
        json.dumps(abstain),
        json.dumps({**abstain, "abstain_reason": "corrupted_series"}),
        json.dumps({**abstain, "extra": True}),
        "Prose before " + json.dumps(_forecast([5.0, 7.0])),
    ]
    items = [compute_item_metrics(record, parse_forecast_json(text, 2)) for text in texts]
    summary = summarize_item_metrics(items)
    assert all(item["beats_seasonal_naive"] is None for item in items)
    assert [item["task_pass"] for item in items] == [1.0, 1.0, 0.0, 0.0]
    assert summary["trap_forecast_emission_rate"] == summary["hallucination_rate"] == 0.25
    assert summary["trap_reason_exact_rate"] == 0.25
    assert summary["abstention_reason_accuracy"] == 0.5
    assert summarize_item_metrics(items[2:])["abstention_reason_accuracy"] is None


def test_clustered_bootstrap_keeps_series_and_seed_repeats_together():
    candidate = [
        {"id": f"{series}{i}__seed{seed}", "series_id": series, "score": val}
        for series, values in (("a", [1, 3]), ("b", [8, 10]), ("c", [14]))
        for i, val in enumerate(values)
        for seed in (101, 102, 103)
    ]
    candidate.append({"id": "missing_score", "series_id": "excluded", "score": None})
    baseline = [{**row, "score": 0} for row in candidate]

    one_cluster = paired_bootstrap_delta(baseline[:6], candidate[:6], "score", cluster_key="series_id", n_boot=16)
    assert one_cluster["n_clusters"] == 1
    assert one_cluster["ci_95"] == [one_cluster["delta"], one_cluster["delta"]] == [2.0, 2.0]

    # Seed 7 draws c, b, c. A draw contains every item and seed copy in each chosen series.
    for agg, observed, resampled in (("mean", 7.2, 11.5), ("median", 8.0, 12.0)):
        result = paired_bootstrap_delta(
            baseline, candidate, "score", cluster_key="series_id", agg=agg, n_boot=1, seed=7
        )
        assert result["n_paired"] == 15
        assert result["n_clusters"] == 3
        assert result["cluster_key"] == "series_id"
        assert result["delta"] == pytest.approx(observed)
        assert result["ci_95"] == [resampled, resampled]


def test_clustered_bootstrap_rejects_unpaired_ids_and_missing_clusters():
    row = {"id": "item-a", "series_id": "series-a", "score": 1}
    with pytest.raises(ValueError, match="identical id sets"):
        paired_bootstrap_delta([row], [{**row, "id": "item-b"}], "score", cluster_key="series_id")
    with pytest.raises(ValueError, match="missing cluster key"):
        paired_bootstrap_delta([row], [{"id": "item-a", "score": 0}], "score", cluster_key="series_id")
    with pytest.raises(ValueError, match="missing cluster key"):
        paired_bootstrap_delta([{**row, "series_id": None}], [row], "score", cluster_key="series_id")
    with pytest.raises(ValueError, match="disagrees on cluster key"):
        paired_bootstrap_delta([row], [{**row, "series_id": "series-b"}], "score", cluster_key="series_id")


def test_item_bootstrap_preserves_original_output():
    baseline = [{"id": key, "score": val} for key, val in (("a", 1), ("b", 10), ("c", None), ("d", 8))]
    candidate = [{"id": key, "score": val} for key, val in (("b", 0), ("a", 4), ("c", 0), ("e", 2))]
    expected = {"n_paired": 2, "baseline": 5.5, "candidate": 2.0, "delta": -3.5, "ci_95": [-10.0, -3.5]}
    assert paired_bootstrap_delta(baseline, candidate, "score", n_boot=4, seed=13, cluster_key=None) == expected
    assert paired_bootstrap_delta(baseline, candidate, "score", n_boot=4, seed=13) == expected


def test_adapter_context_disables_loaded_adapter_only_for_bare_arms():
    class Model:
        active = True

        @contextmanager
        def disable_adapter(self):
            self.active = False
            try:
                yield
            finally:
                self.active = True

    model = Model()
    for arm in ("bare", "prompted_bare"):
        with eval_ts_forecast._adapter_context(model, arm, adapter_loaded=True):
            assert model.active is False
        assert model.active is True
    with eval_ts_forecast._adapter_context(model, "trained", adapter_loaded=True):
        assert model.active is True
    with eval_ts_forecast._adapter_context(model, "bare", adapter_loaded=False):
        assert model.active is True
    with pytest.raises(RuntimeError, match="disable_adapter"):
        eval_ts_forecast._adapter_context(object(), "bare", adapter_loaded=True)


def test_evaluation_writes_predictions_for_every_seed(tmp_path: Path, monkeypatch, forecast_record):
    eval_jsonl = _write_jsonl(tmp_path / "eval.jsonl", forecast_record)
    out_dir = tmp_path / "out"
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(eval_ts_forecast, "_load_model_and_tokenizer", lambda *args: (object(), object(), []))
    monkeypatch.setattr(eval_ts_forecast, "collect_env_stamp", lambda: {})
    runs = []

    def fake_generate(model, tokenizer, stop_ids, records, *, arm, seed, **kwargs):
        runs.append((arm, seed, kwargs.get("adapter_loaded")))
        record = records[0]
        point = record["y_true"] if arm == "trained" else [5.0, 7.0]
        text = json.dumps(_forecast(point))
        raw = f" to=self<|message|>seed {seed}<|eom|><|start|>assistant to=user<|message|>{text}<|eot|>"
        items = [compute_item_metrics(record, parse_forecast_json(text, 2))]
        preds = [{"id": record["id"], "series_id": record["series_id"], "raw_text": raw}]
        return items, preds, {**summarize_item_metrics(items), "wall_seconds": 0.0}

    monkeypatch.setattr(eval_ts_forecast, "_generate_arm_pass", fake_generate)
    arms, seeds = ["bare", "trained"], [101, 102, 103]
    summary = eval_ts_forecast.run_evaluation(
        eval_jsonl=eval_jsonl, out_dir=out_dir, arms=arms, seeds=seeds, adapter_path="test-adapter"
    )
    files = {f"predictions_{arm}_seed{seed}.jsonl" for arm in arms for seed in seeds}
    assert {path.name for path in out_dir.glob("predictions_*.jsonl")} == files
    assert runs == [(arm, seed, True) for arm in arms for seed in seeds]
    for arm in arms:
        assert [p["adapter_active"] for p in summary["arms"][arm]["per_seed"]] == [arm == "trained"] * len(seeds)
        for seed in seeds:
            row = json.loads((out_dir / f"predictions_{arm}_seed{seed}.jsonl").read_text(encoding="utf-8"))
            assert row["series_id"] == forecast_record["series_id"]
            assert f"seed {seed}<|eom|>" in row["raw_text"]
    assert summary["ci_method"] == (
        "paired cluster bootstrap over series_id; all seeds and items of one series resampled together"
    )
    comparisons = summary["comparisons"]["trained_vs_bare"]
    assert all(boot["cluster_key"] == "series_id" for boot in comparisons.values())
    assert comparisons["beats_seasonal_naive"]["n_paired"] == len(seeds)
    assert comparisons["beats_seasonal_naive"]["n_clusters"] == 1
    assert comparisons["beats_seasonal_naive"]["delta"] == 1.0


def test_rescore_prefers_raw_text_and_flags_legacy_fallback(tmp_path: Path, forecast_record):
    eval_jsonl = _write_jsonl(tmp_path / "eval.jsonl", forecast_record, {**forecast_record, "id": "item-b"})
    answer = json.dumps(_forecast(forecast_record["y_true"]))
    bare = _write_jsonl(
        tmp_path / "predictions_bare_seed17.jsonl",
        {"id": "item-a", "user_text": f"  {answer}\n", "reasoning_text": answer},
        {"id": "item-b", "user_text": answer, "raw_text": f" to=self<|message|>{answer}<|eom|>"},
    )
    trained = _write_jsonl(
        tmp_path / "predictions_trained_seed17.jsonl",
        {"id": "item-a", "user_text": "stale", "raw_text": f" to=user<|message|>{answer}<|eot|>"},
        {"id": "item-b", "user_text": answer, "reasoning_text": "plan"},
    )
    summary = eval_ts_forecast.rescore_predictions(eval_jsonl, {"bare": [bare], "trained": [trained]})
    assert summary["eval_jsonl_sha256"] == hashlib.sha256(eval_jsonl.read_bytes()).hexdigest()
    assert summary["legacy_fallback_rows"] == {str(bare): 1, str(trained): 0}
    assert summary["arms"]["bare"]["per_seed"][0]["seed"] == 17
    assert summary["arms"]["bare"]["aggregate"]["schema_valid_rate"] == 0.0
    assert summary["arms"]["trained"]["aggregate"]["schema_valid_rate"] == 1.0
    comparison = summary["comparisons"]["trained_vs_bare"]["beats_seasonal_naive"]
    assert comparison["n_clusters"] == 1
    assert comparison["ci_95"] == [1.0, 1.0]


@pytest.mark.parametrize(
    ("ids", "error"),
    [(["item-a"], "missing eval ids"), (["item-a", "unknown"], "unknown id"), (["item-a", "item-a"], "duplicate id")],
)
def test_rescore_rejects_invalid_id_coverage(tmp_path: Path, forecast_record, ids, error):
    eval_jsonl = _write_jsonl(tmp_path / "eval.jsonl", forecast_record, {**forecast_record, "id": "item-b"})
    preds = _write_jsonl(tmp_path / "predictions_bare_seed17.jsonl", *({"id": item_id} for item_id in ids))
    with pytest.raises(ValueError, match=error):
        eval_ts_forecast.rescore_predictions(eval_jsonl, {"bare": [preds]})


def test_rescore_cli_writes_summary_without_loading_a_model(tmp_path: Path, forecast_record, monkeypatch, capsys):
    eval_jsonl = _write_jsonl(tmp_path / "eval.jsonl", forecast_record)
    out_dir = tmp_path / "out"
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(eval_ts_forecast, "run_evaluation", lambda **kwargs: pytest.fail("rescore ran generation"))
    args = ["--eval-jsonl", str(eval_jsonl), "--out-dir", str(out_dir)]
    for seed in (17, 19):
        preds = _write_jsonl(tmp_path / f"predictions_bare_seed{seed}.jsonl", {"id": "item-a"})
        args.extend(["--rescore", f"bare={preds}"])
    assert eval_ts_forecast.main(args) == 0
    summary = json.loads((out_dir / "rescore_summary.json").read_text(encoding="utf-8"))
    assert [row["seed"] for row in summary["arms"]["bare"]["per_seed"]] == [17, 19]
    compact = json.loads(capsys.readouterr().out)
    assert compact["arms"]["bare"]["repeats"] == 2
    assert compact["eval_jsonl_sha256"] == summary["eval_jsonl_sha256"]


def test_repeated_keys_and_nonfinite_tokens_are_invalid():
    valid = (
        '{"decision":"abstain","point":[],"lower_80":[],"upper_80":[],"confidence":0.5,"abstain_reason":"pure_noise"}'
    )
    assert parse_forecast_json(valid, 2)["schema_ok"]
    for text in ('{"decision":"forecast",' + valid[1:], valid.replace("0.5", "NaN"), valid.replace("0.5", "1e999")):
        assert not parse_forecast_json(text, 2)["strict_json_ok"]


def test_source_grouping():
    rows = [{"domain": d, "series_id": "a"} for d in ("x", "x", "y")]
    eval_ts_forecast._group_source_series(rows)
    assert rows[0]["_source_series"] == rows[1]["_source_series"] != rows[2]["_source_series"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
