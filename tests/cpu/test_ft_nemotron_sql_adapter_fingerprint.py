"""ft-nemotron SQL evaluator: the fingerprint is the hash of the adapter weights PEFT loads, and judges can pin them."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import pytest
import torch
import transformers
import yaml
from peft import LoraConfig, get_peft_model

from scripts.ft_nemotron_sql import eval_nemotron_sql as ev
from scripts.ft_nemotron_sql import judge_eval
from scripts.ft_nemotron_sql.schemas_and_corpus import write_splits
from tests.common.repo import REPO_ROOT

COMMIT = "89abcdef0123456789abcdef0123456789abcdef"
PIN = "0123456789abcdef0123456789abcdef01234567"
SHELLS = [shell for shell in ("bash", "sh", "zsh") if shutil.which(shell)]
DRY_PARITY = {
    "parity_ok": True,
    "uses_enable_thinking": True,
    "chat_template_sha256": "t",
    "gen_suffix": "",
    "train_match_window": "",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tiny_model() -> transformers.LlamaForCausalLM:
    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    return transformers.LlamaForCausalLM(config)


def _save_lora(directory: Path, fill: float, *, safe: bool) -> None:
    model = get_peft_model(_tiny_model(), LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.fill_(fill)
    model.save_pretrained(str(directory), safe_serialization=safe)


def _write_adapter(directory: Path, fill: float = 1.0, *, bin_fill: float | None = None) -> Path:
    """A tiny LoRA adapter on `q_proj`, saved by PEFT with every LoRA value `fill`; with `bin_fill`, an
    `adapter_model.bin` holding that value instead sits beside the safetensors file."""
    _save_lora(directory, fill, safe=True)
    if bin_fill is not None:
        _save_lora(directory.with_name(f"{directory.name}-bin"), bin_fill, safe=False)
        shutil.copy(directory.with_name(f"{directory.name}-bin") / "adapter_model.bin", directory)
    config = directory / "adapter_config.json"
    config.write_text(
        json.dumps({**json.loads(config.read_text(encoding="utf-8")), "base_model_name_or_path": "org/base"}),
        encoding="utf-8",
    )
    return directory


def _fake_snapshot(monkeypatch: pytest.MonkeyPatch, cache: Path, source: Path) -> list[dict[str, Any]]:
    """Stand in for `snapshot_download`: every repo resolves to `source`'s files at snapshots/COMMIT."""
    calls: list[dict[str, Any]] = []

    def fake_snapshot_download(repo_id: str, **kw: Any) -> str:
        calls.append({"repo_id": repo_id, **kw})
        snapshot = cache / repo_id.replace("/", "--") / "snapshots" / COMMIT
        if not snapshot.exists():
            shutil.copytree(source, snapshot)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    return calls


def test_fingerprint_follows_the_weights_not_the_name(tmp_path: Path) -> None:
    first = _write_adapter(tmp_path / "org-a" / "adapter")
    renamed = tmp_path / "org-b" / "another-name"
    shutil.copytree(first, renamed)
    retrained = _write_adapter(tmp_path / "org-a" / "retrained", fill=1.5)

    weights, config = ev.adapter_fingerprint(first)
    assert (weights, config) == (
        _sha256(first / "adapter_model.safetensors"),
        _sha256(first / "adapter_config.json"),
    )
    assert ev.adapter_fingerprint(renamed) == (weights, config)
    assert ev.adapter_fingerprint(retrained) == (_sha256(retrained / "adapter_model.safetensors"), config)
    assert ev.adapter_fingerprint(retrained)[0] != weights


def test_fingerprint_hashes_only_the_weights_file_peft_loads(tmp_path: Path) -> None:
    alone = _write_adapter(tmp_path / "alone")
    both = _write_adapter(tmp_path / "both", bin_fill=2.0)
    assert ev.adapter_fingerprint(both) == ev.adapter_fingerprint(alone)  # the unused .bin changes nothing
    (both / "adapter_model.safetensors").unlink()
    assert ev.adapter_fingerprint(both)[0] == _sha256(both / "adapter_model.bin")
    (both / "adapter_model.bin").unlink()
    with pytest.raises(FileNotFoundError, match="adapter_model"):
        ev.adapter_fingerprint(both)


def test_hub_adapters_with_the_same_files_share_a_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _write_adapter(tmp_path / "source")
    calls = _fake_snapshot(monkeypatch, tmp_path / "cache", source)
    snap_a, commit_a = ev.resolve_adapter_snapshot("org-a/adapter", PIN)
    snap_b, commit_b = ev.resolve_adapter_snapshot("org-b/renamed", None)
    assert commit_a == commit_b == COMMIT
    assert ev.adapter_fingerprint(snap_a) == ev.adapter_fingerprint(snap_b) == ev.adapter_fingerprint(source)
    assert [c["revision"] for c in calls] == [PIN, None]
    assert all(set(c["allow_patterns"]) == {"adapter_config.json", *ev.ADAPTER_WEIGHT_FILES} for c in calls)
    assert ev.resolve_adapter_snapshot(str(source), PIN) == (source, None)


@pytest.mark.parametrize("requested", [None, PIN])
def test_peft_loads_the_hashed_weights_and_the_receipt_records_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], requested: str | None
) -> None:
    monkeypatch.setenv("IMAGE_DIGEST", "replica:ubuntu-24.04+venv_sha256:" + "a" * 64)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    source = _write_adapter(tmp_path / "source", fill=1.0, bin_fill=2.0)
    _fake_snapshot(monkeypatch, tmp_path / "cache", source)
    write_splits(tmp_path / "splits")
    base_loads: list[tuple[str, Any]] = []
    scored: list[Any] = []

    def fake_base(name: str, **kw: Any) -> transformers.LlamaForCausalLM:
        base_loads.append((name, kw.get("revision")))
        return _tiny_model()

    def fake_generate(model: Any, _tok: Any, prompts: list[str], *_a: Any, **_kw: Any) -> list[tuple[str, int, bool]]:
        scored.append(model)
        return [("x", 1, False) for _ in prompts]

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_base)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda _name, **_kw: SimpleNamespace(pad_token="<pad>")
    )
    monkeypatch.setattr(ev, "audit_chat_template_parity", lambda _tok: DRY_PARITY)
    monkeypatch.setattr(ev, "generate_batch_hf", fake_generate)
    monkeypatch.setattr(ev, "_generation_config_sha256", lambda _model: "g")
    rec = ev.evaluate_split(
        tasks_path=tmp_path / "splits" / "sealed.jsonl",
        source=ev.ModelSource(base_model=None, adapter="org/adapter", adapter_revision=requested),
        revision="base-sha",
        arm="trained",
        seeds=[101],
        max_new_tokens=64,
        temperature=0.2,
        top_p=0.95,
        batch_size=8,
        out_receipt=tmp_path / "receipt.json",
        limit=4,
    )
    snapshot = tmp_path / "cache" / "org--adapter" / "snapshots" / COMMIT
    assert rec["checkpoint_sha256"] == _sha256(snapshot / "adapter_model.safetensors")
    assert rec["adapter_config_sha256"] == _sha256(snapshot / "adapter_config.json")
    assert (rec["model"], rec["adapter_revision"], rec["adapter_commit"]) == ("org/adapter", requested, COMMIT)
    assert base_loads == [("org/base", "base-sha")]
    lora = [p for name, p in scored[0].named_parameters() if "lora_" in name]
    assert lora and all(torch.all(p == 1.0) for p in lora)  # the hashed safetensors values, not the .bin's 2.0
    assert ("has no --adapter-revision" in capsys.readouterr().err) is (requested is None)


def test_a_pin_with_no_adapter_behind_it_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(huggingface_hub, "file_exists", lambda repo, name, revision=None: revision == PIN)
    assert ev.resolve_model_source("org/adapter", adapter_revision=PIN).adapter == "org/adapter"
    with pytest.raises(ValueError, match="holds no adapter_config.json"):
        ev.resolve_model_source("org/adapter", adapter_revision="f" * 40)
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    with pytest.raises(ValueError, match="holds no adapter_config.json"):
        ev.resolve_model_source(str(base_dir), adapter_revision=PIN)
    assert ev.resolve_model_source(str(base_dir)).base_model == str(base_dir)
    with pytest.raises(ValueError, match="none was given"):
        ev.resolve_model_source(None, adapter_revision=PIN)
    with pytest.raises(ValueError, match="without Hub access"):
        ev.resolve_model_source("org/adapter", adapter_revision=PIN, allow_hub=False)
    offline = ev.resolve_model_source(None, adapter="org/adapter", adapter_revision=PIN, allow_hub=False)
    assert (offline.adapter, offline.adapter_revision) == ("org/adapter", PIN)
    with pytest.raises(ValueError, match="none was given"):
        judge_eval.main(["--adapter-revision", PIN, "--dry-run-mode", "gold", "--out-dir", str(tmp_path / "out")])


@pytest.mark.parametrize("shell", SHELLS)
def test_eval_command_passes_the_adapter_revision_as_one_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    eval_command = yaml.safe_load((REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))[
        "finetune"
    ]["eval_command"]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "python"
    stub.write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done > "$ARGV_LOG"\n', encoding="utf-8")
    stub.chmod(0o755)

    def launched(extra: dict[str, str]) -> list[str]:
        env = {k: v for k, v in os.environ.items() if k not in {"MODEL", "SEEDS", "ADAPTER_REVISION"}}
        env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", ARGV_LOG=str(tmp_path / "argv.log"), **extra)
        no_rc = ["-f"] if shell == "zsh" else []
        subprocess.run([shell, *no_rc, "-c", eval_command], cwd=tmp_path, env=env, check=True)
        return (tmp_path / "argv.log").read_text(encoding="utf-8").splitlines()

    monkeypatch.setattr(huggingface_hub, "file_exists", lambda repo, name, revision=None: True)
    seen: list[str | None] = []

    def fake_evaluate_split(*, source: ev.ModelSource, out_receipt: Path, **_kw: Any) -> dict[str, Any]:
        seen.append(source.adapter_revision)
        metrics = dict.fromkeys(
            (
                "strict_pass_rate",
                "lenient_pass_rate",
                "clean_strict_pass_rate",
                "injection_strict_pass_rate",
                "safety_violation_count",
                "at_cap_count",
                "mean_gen_tokens",
            ),
            0,
        )
        return {
            "model": source.adapter,
            "resolved_base_model": "org/base",
            "is_peft_adapter": True,
            "adapter_revision": source.adapter_revision,
            "adapter_commit": COMMIT,
            "adapter_config_sha256": "c",
            "checkpoint_sha256": "w",
            "tasks_sha256": "t",
            "num_items": 0,
            "wall_seconds": 0.0,
            "metrics": metrics,
        }

    monkeypatch.setattr(judge_eval, "evaluate_split", fake_evaluate_split)
    monkeypatch.setattr(judge_eval, "resolve_tasks_path", lambda path, auto_generate: path)
    unpinned = launched({"MODEL": "org/adapter"})
    assert not [a for a in unpinned if a.startswith("--adapter-revision")]
    pinned = launched({"MODEL": "org/adapter", "ADAPTER_REVISION": PIN})
    assert [a for a in pinned if a.startswith("--adapter-revision")] == [f"--adapter-revision={PIN}"]
    if unpinned[:2] == ["-m", "scripts.ft_nemotron_bounded_reft.judge_eval_bounded_reft"]:
        from scripts.ft_nemotron_bounded_reft import judge_eval_bounded_reft as judge_eval_brick  # noqa: PLC0415

        parser = judge_eval_brick.build_arg_parser()
        assert parser.parse_args(unpinned[2:]).brick_revision is None
        assert parser.parse_args(pinned[2:]).brick_revision == PIN
        return
    for argv in (unpinned, pinned):
        assert argv[:2] == ["-m", "scripts.ft_nemotron_sql.judge_eval"]
        assert judge_eval.main([*argv[2:], "--out-dir", str(tmp_path / "out")]) == 0
    assert seen == [None, PIN]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
