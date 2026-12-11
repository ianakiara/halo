"""Unit tests for fail-closed HF corpus & LoRA adapter fetch helper."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts import (
    ADAPTER_CONFIG_FILENAME,
    ADAPTER_WEIGHTS_FILENAME,
    NOTICE_FILENAME,
    NOTICE_SOURCE,
    fetch_adapter,
    fetch_corpus,
    main,
    sha256_file,
)


def test_fetch_corpus_from_dir_verifies_and_fails_closed(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    train_bytes = b'{"messages": []}\n'
    val_bytes = b'{"messages": [{"role": "user", "content": "x"}]}\n'
    (src / "sft_train.jsonl").write_bytes(train_bytes)
    (src / "sft_val.jsonl").write_bytes(val_bytes)
    pins = {
        "sft_train.jsonl": hashlib.sha256(train_bytes).hexdigest(),
        "sft_val.jsonl": hashlib.sha256(val_bytes).hexdigest(),
    }

    out = tmp_path / "out"
    got = fetch_corpus(repo_id=None, out_dir=out, from_dir=src, expected_shas=pins)
    assert got == pins
    assert (out / "sft_train.jsonl").read_bytes() == train_bytes
    assert (out / "sft_val.jsonl").read_bytes() == val_bytes
    repo_notice = Path(__file__).resolve().parents[2] / "configs" / "ft_gpt_oss_datadoctor" / NOTICE_FILENAME
    assert repo_notice == NOTICE_SOURCE
    assert (out / NOTICE_FILENAME).read_bytes() == repo_notice.read_bytes()
    assert b"Copyright (c) 2022 Anthropic" in repo_notice.read_bytes()

    bad_out = tmp_path / "bad_out"
    bad_pins = dict(pins, **{"sft_train.jsonl": "0" * 64})
    with pytest.raises(ValueError, match="sft_train.jsonl SHA-256 mismatch"):
        fetch_corpus(repo_id=None, out_dir=bad_out, from_dir=src, expected_shas=bad_pins)
    assert not (bad_out / "sft_train.jsonl").exists()
    assert not (bad_out / NOTICE_FILENAME).exists()
    assert list(bad_out.iterdir()) == []

    bad2_out = tmp_path / "bad2_out"
    bad2_pins = dict(pins, **{"sft_val.jsonl": "0" * 64})
    with pytest.raises(ValueError, match="sft_val.jsonl SHA-256 mismatch"):
        fetch_corpus(repo_id=None, out_dir=bad2_out, from_dir=src, expected_shas=bad2_pins)
    assert list(bad2_out.iterdir()) == []

    # A retry whose first file passes and second fails must leave the published set as it was.
    src2 = tmp_path / "src2"
    src2.mkdir()
    train2_bytes = b'{"messages": [{"role": "system", "content": "y"}]}\n'
    (src2 / "sft_train.jsonl").write_bytes(train2_bytes)
    (src2 / "sft_val.jsonl").write_bytes(val_bytes)
    retry_pins = {"sft_train.jsonl": hashlib.sha256(train2_bytes).hexdigest(), "sft_val.jsonl": "0" * 64}
    with pytest.raises(ValueError, match="sft_val.jsonl SHA-256 mismatch"):
        fetch_corpus(repo_id=None, out_dir=out, from_dir=src2, expected_shas=retry_pins)
    assert sorted(p.name for p in out.iterdir()) == sorted([NOTICE_FILENAME, "sft_train.jsonl", "sft_val.jsonl"])
    assert (out / "sft_train.jsonl").read_bytes() == train_bytes
    assert (out / "sft_val.jsonl").read_bytes() == val_bytes
    assert (out / NOTICE_FILENAME).read_bytes() == repo_notice.read_bytes()


def test_fetch_corpus_requires_repo_id_without_from_dir(tmp_path: Path):
    with pytest.raises(ValueError, match="DATASET_REPO"):
        fetch_corpus(repo_id="", out_dir=tmp_path / "out")


def test_fetch_adapter_from_dir_verifies_config_and_weights(tmp_path: Path):
    src = tmp_path / "adapter_src"
    src.mkdir()
    cfg = {"base_model_name_or_path": "unsloth/gpt-oss-20b-BF16", "peft_type": "LORA"}
    weights = b"fake-safetensors-payload"
    (src / ADAPTER_CONFIG_FILENAME).write_text(json.dumps(cfg), encoding="utf-8")
    (src / ADAPTER_WEIGHTS_FILENAME).write_bytes(weights)
    w_sha = hashlib.sha256(weights).hexdigest()

    out = tmp_path / "adapter_out"
    got = fetch_adapter(repo_id=None, out_dir=out, from_dir=src, expected_weights_sha256=w_sha)
    assert got[ADAPTER_WEIGHTS_FILENAME] == w_sha
    assert sha256_file(out / ADAPTER_WEIGHTS_FILENAME) == w_sha

    bad_out = tmp_path / "adapter_bad"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_adapter(repo_id=None, out_dir=bad_out, from_dir=src, expected_weights_sha256="f" * 64)
    assert not (bad_out / ADAPTER_WEIGHTS_FILENAME).exists()


def test_fetch_adapter_rejects_invalid_config(tmp_path: Path):
    src = tmp_path / "bad_cfg"
    src.mkdir()
    (src / ADAPTER_CONFIG_FILENAME).write_text("{}", encoding="utf-8")
    (src / ADAPTER_WEIGHTS_FILENAME).write_bytes(b"x")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        fetch_adapter(repo_id=None, out_dir=out, from_dir=src, expected_weights_sha256=None)
    assert not (out / ADAPTER_CONFIG_FILENAME).exists()


def test_fetch_via_mocked_hf_hub_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    cache = tmp_path / "hf_cache"
    cache.mkdir()
    (cache / ADAPTER_CONFIG_FILENAME).write_text(
        json.dumps({"base_model_name_or_path": "unsloth/gpt-oss-20b-BF16"}), encoding="utf-8"
    )
    w_bytes = b"mock-weights"
    (cache / ADAPTER_WEIGHTS_FILENAME).write_bytes(w_bytes)
    w_sha = hashlib.sha256(w_bytes).hexdigest()

    calls: list[tuple[str, str, str, str | None]] = []

    def fake_download(*, repo_id: str, filename: str, repo_type: str, revision: str | None = None) -> str:
        calls.append((repo_id, filename, repo_type, revision))
        return str(cache / filename)

    fake_mod = types.SimpleNamespace(hf_hub_download=fake_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    out = tmp_path / "cli_adapter"
    main(
        [
            "adapter",
            "--repo-id",
            "example/datadoctor-gpt-oss-20b",
            "--revision",
            "abc123",
            "--out-dir",
            str(out),
            "--expected-weights-sha256",
            w_sha,
        ]
    )
    assert calls == [
        ("example/datadoctor-gpt-oss-20b", ADAPTER_CONFIG_FILENAME, "model", "abc123"),
        ("example/datadoctor-gpt-oss-20b", ADAPTER_WEIGHTS_FILENAME, "model", "abc123"),
    ]
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["kind"] == "adapter"
    assert parsed["files"][ADAPTER_WEIGHTS_FILENAME] == w_sha


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
