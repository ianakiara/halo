"""Probe the frozen boundaries on tiny offline data."""

import hashlib
import json

import pytest

from scripts.ft_meta_ts_forecast import pinned_data, restore_eval, selection_check
from tests.common.repo import REPO_ROOT


def test_removal_bounds_do_not_assume_a_perfect_trap_rate():
    short = {"gold_decision": "abstain", "trap_type": "insufficient_history"}
    regular = {"gold_decision": "forecast", "trap_type": "none"}
    dev = [short, short, regular, regular]
    group = {"n_total": 2, "abstention_recall": 1.0}
    stats = [{"n_total": 4, "calibrated_forecast_pass_rate": 0.75, "by_trap": {"insufficient_history": group}}]
    assert selection_check.bound_after_exclusion(3, stats, dev, [short, regular]) == (1, 2)
    group["abstention_recall"] = 0.5
    assert selection_check.bound_after_exclusion(3, stats, dev, [short, regular]) == (1, 3)
    group["n_total"] = 3
    with pytest.raises(ValueError, match="counts"):
        selection_check.bound_after_exclusion(3, stats, dev, [short, regular])


def test_malformed_subset_fails_before_source_read(tmp_path, monkeypatch):
    d = pinned_data.load_manifest(REPO_ROOT / "competition/submission.yaml")
    x = tmp_path / "sealed_eval.jsonl"
    x.write_text("{}\n")
    monkeypatch.setattr(
        restore_eval.builder, "_load_domain_series", lambda *a, **kw: pytest.fail("unexpected source read")
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        restore_eval.scoring_file(d, tmp_path, tmp_path / "work")
    recipe = json.loads(restore_eval.RECIPE.read_text())
    d["extra"]["published_sealed_sha256"] = hashlib.sha256(x.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="differs"):
        restore_eval.scoring_file(d, tmp_path, tmp_path / "work")
    recipe["sealed_378_sha256"] = d["extra"]["published_sealed_sha256"]
    monkeypatch.setattr(restore_eval, "RECIPE", tmp_path / "temporary.json")
    restore_eval.RECIPE.write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="378 shared"):
        restore_eval.scoring_file(d, tmp_path, tmp_path / "work")


def test_source_pins_match():
    pins = pinned_data.load_manifest(REPO_ROOT / "competition/submission.yaml")["extra"]
    recipe = json.loads(restore_eval.RECIPE.read_text())
    assert pins["sealed_eval_sha256"] == recipe["sealed_450_sha256"]
    assert pins["published_sealed_sha256"] == recipe["sealed_378_sha256"]
    assert pins["chronos_revision"] == recipe["revision"] == restore_eval.builder.CHRONOS_REVISION
    assert recipe["seed"] == 42


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
