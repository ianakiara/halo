"""Offline contracts for pinned training, matched evaluation and future split isolation."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.ft_meta_ts_forecast import data_builder as builder
from scripts.ft_meta_ts_forecast import judge_eval, pinned_data
from scripts.ft_meta_ts_forecast.selection_check import matching_series
from tests.common.repo import REPO_ROOT


def _fixture(tmp_path):
    d = pinned_data.load_manifest(REPO_ROOT / "competition/submission.yaml")
    for name in ("train_anchored.jsonl", "sealed_eval.jsonl", "conformal_calibration.json"):
        f = tmp_path / name
        f.write_bytes(b"{}\n")
        d["extra"][f.stem + "_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    return d


def test_hub_snapshot_and_tampering(tmp_path, monkeypatch):
    d = _fixture(tmp_path)
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / kwargs["filename"])

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake)
    for name in ("train_anchored.jsonl", "sealed_eval.jsonl", "conformal_calibration.json"):
        p = pinned_data.resolve(d, name)
        request = calls[-1]
        is_train = name.startswith("train")
        assert request["revision"] == d["extra"]["train_dataset_revision" if is_train else "eval_dataset_revision"]
        assert request["repo_id"] == d["finetune"]["dataset" if is_train else "eval_data"]
        assert request["token"] is False and request["repo_type"] == "dataset"
        p.write_bytes(b"{}\n{}\n")
        with pytest.raises(ValueError, match="sha256 mismatch"):
            pinned_data.resolve(d, name, tmp_path)
    assert len(calls) == 3
    d["extra"]["train_dataset_revision"] = "main"
    with pytest.raises(ValueError, match="full dataset commit"):
        pinned_data.resolve(d, "train_anchored.jsonl")


def test_replay_cli_preserves_jsonl_extension(tmp_path):
    # A cache snapshot symlinks a plain hash. Halo needs the .jsonl snapshot path.
    d = _fixture(tmp_path)
    inp = tmp_path / "train_anchored.jsonl"
    blob = tmp_path / "abcd"
    inp.rename(blob)
    inp.symlink_to(blob)
    manifest = tmp_path / "mini.yaml"
    manifest.write_text(yaml.safe_dump(d))
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "scripts.ft_meta_ts_forecast.pinned_data",
        "--data-dir",
        str(tmp_path),
        "--submission",
        str(manifest),
    ]
    got = subprocess.check_output(cmd, cwd=REPO_ROOT, text=True).strip()
    assert Path(got) == inp.absolute()


def test_paired_launcher_and_pin_guards(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    d = _fixture(tmp_path)
    monkeypatch.setattr(judge_eval, "load_manifest", lambda path: d)
    d["extra"].update(
        {"adapter_config_sha256": "a", "adapter_weights_sha256": "b", "checkpoint_fingerprint_sha256": "c"}
    )
    monkeypatch.setattr(judge_eval, "resolve_model", lambda *args: ("demo", "trained"))
    fp = {
        key: d["extra"][key]
        for key in ("adapter_config_sha256", "adapter_weights_sha256", "checkpoint_fingerprint_sha256")
    }
    monkeypatch.setattr(judge_eval, "adapter_fingerprint", lambda path: fp)
    captured = []

    def generate(**kwargs):
        captured.append(kwargs)
        return {"eval_jsonl_sha256": "test", "arms": {a: {"aggregate": {}} for a in kwargs["arms"]}}

    monkeypatch.setattr(judge_eval, "run_evaluation", generate)
    cmd = ["--model", d["finetune"]["checkpoint"], "--paired", "--data-dir", str(tmp_path), "--out-dir", str(tmp_path)]
    assert judge_eval.main(cmd) == 0
    got = captured[0]
    assert got["arms"] == ["bare", "trained"] and got["seeds"] == [101, 102, 103]
    assert got["batch_size"] == 64 and got["temperature"] == 0.0 and got["max_new_tokens"] == 1024
    assert json.loads((tmp_path / "judge_report.json").read_text())["verified_submission_adapter"]
    with pytest.raises(ValueError, match="entire split"):
        judge_eval.main(cmd + ["--limit", "1"])
    with pytest.raises(ValueError, match="revision mismatch"):
        judge_eval.main(cmd + ["--adapter-revision", "0" * 40])
    fp["adapter_weights_sha256"] = "bad"
    with pytest.raises(ValueError, match="weights_sha256 mismatch"):
        judge_eval.main(cmd)
    (tmp_path / "conformal_calibration.json").write_text("[]")
    with pytest.raises(ValueError, match="calibration.json sha256 mismatch"):
        judge_eval.main(cmd)
    assert len(captured) == 1


def test_split_streams_do_not_change_training(monkeypatch, tmp_path):
    specs = [builder.DomainSpec("domain-" + s, s, "monthly", 12, 48, 8) for s in ("train", "dev", "sealed")]
    monkeypatch.setattr(builder, "DOMAIN_SPECS", tuple(specs))
    monkeypatch.setattr(builder, "SPLIT_QUOTAS", {s.split: {"per_domain": 8, "traps": 4} for s in specs})
    loaded = []

    def load(spec, **kwargs):
        loaded.append(spec.split)
        rng = np.random.default_rng(100 + specs.index(spec))
        return [(spec.name + str(i), 100.0 + rng.normal(size=140).cumsum()) for i in range(12)]

    monkeypatch.setattr(builder, "_load_domain_series", load)
    first = builder.build_datasets(tmp_path / "only", train_only=True, quiet=True)
    assert loaded == ["train"] and not (tmp_path / "only" / "sealed_eval.jsonl").exists()
    full = builder.build_datasets(tmp_path / "full", quiet=True)
    assert first["files_sha256"]["train_to_self.jsonl"] == full["files_sha256"]["train_to_self.jsonl"]
    assert first["files_sha256"]["conformal_calibration.json"] == full["files_sha256"]["conformal_calibration.json"]
    with pytest.raises(ValueError, match="Historical"):
        builder.build_datasets(tmp_path / "bad", train_only=True, historical_rng=True)


def test_confirmation_protocol_is_separate(tmp_path):
    cmd = ["--split", "confirmation", "--paired", "--data-dir", str(tmp_path), "--check-inputs"]
    with pytest.raises(ValueError, match="Confirmation needs"):
        judge_eval.main(cmd)
    (tmp_path / "confirmation_eval.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="confirmation_eval.jsonl sha256 mismatch"):
        judge_eval.main([*cmd, "--seeds", "101", "--batch-size", "32"])


def test_shifted_window_and_related_trap_count_as_one_group():
    rng = np.random.default_rng(729)
    x = rng.normal(size=51)
    train = [{"domain": "monash_m3_monthly", "input_series": x[:48]}]
    row = {"domain": "monash_m1_monthly", "series_id": "first", "input_series": x[3:] * 12 + 2}
    dev = [row, dict(row, input_series=[2, 5, 1, 6]), dict(row, series_id="second", input_series=rng.normal(size=48))]
    assert matching_series(train, dev) == (1, 2)


def test_screened_inputs_do_not_accept_original_data(tmp_path):
    # Even with the same filename, the archived input must fail the screened digest.
    d = _fixture(tmp_path)
    p = tmp_path / "submission.yaml"
    p.write_text(yaml.safe_dump(d))
    cmd = ["--submission", str(p), "--data-dir", str(tmp_path), "--paired", "--split", "screened", "--check-inputs"]
    with pytest.raises(ValueError, match="sealed_eval.jsonl sha256 mismatch"):
        judge_eval.main(cmd)
    with pytest.raises(FileExistsError, match="separate"):
        builder.build_datasets(tmp_path, seed=42, historical_rng=True, screen_history=True)


def test_filter_excludes_all_members_of_a_flagged_series_and_a_withheld_source(monkeypatch):
    calls = []

    def audit(train, splits, *, include_item_ids, flagged=None, **kwargs):
        assert not include_item_ids
        calls.append({r["id"] for r in splits["dev"]})
        if flagged is not None:
            flagged["dev"] = {"bad"}
        return {"passed": flagged is None}

    monkeypatch.setattr(builder, "verify_split_decontamination", audit)
    rows = [
        {"id": i, "domain": domain, "series_id": sid, "gold_decision": decision}
        for i, domain, sid, decision in (
            ("bad", "dom", "1", "forecast"),
            ("trap", "dom", "1", "abstain"),
            ("ok", "other", "1", "forecast"),
            ("retained", "other", "1", "abstain"),
            ("withhold", "exchange_rate", "3", "forecast"),
        )
    ]
    screened, report = builder._screen_evaluation([], {"dev": rows}, exclude_domains={"exchange_rate"})
    assert calls[1] == {"ok", "retained"} and len(calls[0]) == 5
    assert [r["id"] for r in screened["dev"]] == ["ok", "retained"]
    assert report["counts"]["dev"]["rows_in_flagged_groups"] == 2
    assert report["after"]["passed"] and len(rows) == 5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
