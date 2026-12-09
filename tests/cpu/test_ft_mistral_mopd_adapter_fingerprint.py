"""ft-mistral MOPD evaluator: the fingerprint is the hash of the adapter weights PEFT loads, and judges can pin them."""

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
import peft
import pytest
import torch
import transformers
import yaml
from peft import LoraConfig, get_peft_model

from scripts.ft_mistral_mopd import eval_mistral_mopd as ev
from scripts.ft_mistral_mopd import judge_eval
from scripts.ft_mistral_mopd.corpus_mopd import SEALED_OPS_DOMAINS, generate_ops_split
from tests.common.repo import REPO_ROOT

COMMIT = "89abcdef0123456789abcdef0123456789abcdef"
PIN = "0123456789abcdef0123456789abcdef01234567"
SHELLS = [shell for shell in ("bash", "sh", "zsh") if shutil.which(shell)]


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


def _fake_base_and_generation(monkeypatch: pytest.MonkeyPatch) -> tuple[list[tuple[str, Any]], list[Any]]:
    """Real loader and PEFT; stubbed base-model download, tokenizer, template audit and generation. Returns the base
    loads `(name, revision)` and the models generation ran on."""
    base_loads: list[tuple[str, Any]] = []
    scored: list[Any] = []

    def fake_base(name: str, **kw: Any) -> transformers.LlamaForCausalLM:
        base_loads.append((name, kw.get("revision")))
        return _tiny_model()

    def fake_generate(model: Any, _tok: Any, prompts: list[str], **_kw: Any) -> list[tuple[str, int, bool]]:
        scored.append(model)
        return [("x", 1, False) for _ in prompts]

    monkeypatch.setenv("IMAGE_DIGEST", "replica:ubuntu-24.04+venv_sha256:" + "a" * 64)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", fake_base)
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda _name, **_kw: SimpleNamespace(pad_token=None, eos_token="</s>", padding_side="right"),
    )
    monkeypatch.setattr(
        ev, "audit_mistral_template_parity", lambda _tok: {"parity_ok": True, "chat_template_sha256": "t"}
    )
    monkeypatch.setattr(ev, "_generate_batch", fake_generate)
    monkeypatch.setattr(ev, "_generation_config_sha256", lambda _model: "g")
    return base_loads, scored


def _evaluate(tmp_path: Path, model_arg: str, adapter_revision: str | None) -> dict[str, Any]:
    tasks_path = tmp_path / "sealed.jsonl"
    tasks = generate_ops_split("sealed", SEALED_OPS_DOMAINS, 2, 1, 1, 555_000)
    tasks_path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")
    return ev.evaluate_mopd_split(
        tasks_path=tasks_path,
        model_arg=model_arg,
        revision="base-sha",
        arm="unified_mopd",
        seeds=[101],
        max_new_tokens=64,
        temperature=0.2,
        top_p=0.95,
        batch_size=8,
        out_receipt=tmp_path / "receipt.json",
        adapter_revision=adapter_revision,
    )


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
    source = _write_adapter(tmp_path / "source", fill=1.0, bin_fill=2.0)
    _fake_snapshot(monkeypatch, tmp_path / "cache", source)
    monkeypatch.setattr(huggingface_hub, "file_exists", lambda _repo, _name, **_kw: True)
    base_loads, scored = _fake_base_and_generation(monkeypatch)

    rec = _evaluate(tmp_path, "org/adapter", requested)
    snapshot = tmp_path / "cache" / "org--adapter" / "snapshots" / COMMIT
    assert rec["checkpoint_sha256"] == _sha256(snapshot / "adapter_model.safetensors")
    assert rec["adapter_config_sha256"] == _sha256(snapshot / "adapter_config.json")
    assert (rec["adapter_revision"], rec["adapter_commit"], rec["is_peft_adapter"]) == (requested, COMMIT, True)
    assert base_loads == [("org/base", "base-sha")]
    lora = [p for name, p in scored[0].named_parameters() if "lora_" in name]
    assert lora and all(torch.all(p == 1.0) for p in lora)  # the hashed safetensors values, not the .bin's 2.0
    assert ("has no --adapter-revision" in capsys.readouterr().err) is (requested is None)


def test_a_repo_that_changes_between_probe_and_load_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probes = iter([False, True])  # the evaluator's probe sees a base model, the loader's an adapter
    monkeypatch.setattr(ev, "is_peft_adapter", lambda _model, _revision=None: next(probes))
    monkeypatch.setattr(
        peft.PeftConfig, "from_pretrained", lambda _name, **_kw: SimpleNamespace(base_model_name_or_path="org/base")
    )
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", lambda model, _name, **_kw: model)
    _fake_base_and_generation(monkeypatch)
    with pytest.raises(RuntimeError, match="changed between the two reads"):
        _evaluate(tmp_path, "org/repo", None)
    assert not (tmp_path / "receipt.json").exists()


def test_judge_arms_pin_only_the_adapter_and_refuse_a_pin_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        judge_eval, "is_peft_adapter", lambda model, revision=None: model == "org/adapter" and revision in (None, PIN)
    )
    assert judge_eval._arms("org/adapter", "org/base", PIN) == [
        ("bare", "org/base", None),
        ("unified_mopd", "org/adapter", PIN),
    ]
    assert judge_eval._arms("org/base", "org/base", None) == [("bare", "org/base", None)]
    with pytest.raises(ValueError, match="holds no adapter_config.json"):
        judge_eval._arms("org/adapter", "org/base", "f" * 40)


def test_judge_hands_the_pin_to_the_adapter_arm_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = tmp_path / "base"
    base.mkdir()
    adapter = _write_adapter(tmp_path / "adapter")
    fresh = tmp_path / "fresh_items.jsonl"
    fresh.write_text(
        "\n".join(json.dumps(t) for t in generate_ops_split("sealed", SEALED_OPS_DOMAINS, 2, 1, 1, 777_000)) + "\n",
        encoding="utf-8",
    )
    seen: list[tuple[str, str | None]] = []
    real = judge_eval.evaluate_mopd_split

    def recording(**kw: Any) -> dict[str, Any]:
        seen.append((kw["arm"], kw["adapter_revision"]))
        return real(**kw)

    monkeypatch.setattr(judge_eval, "evaluate_mopd_split", recording)
    monkeypatch.chdir(tmp_path)
    argv = ["--model", str(adapter), "--base", str(base), "--tasks", str(fresh), "--out-dir", str(tmp_path / "out")]
    assert judge_eval.main([*argv, "--adapter-revision", PIN, "--dry-run-mode", "gold"]) == 0
    assert seen == [("bare", None), ("unified_mopd", PIN)]
    summary_path = tmp_path / "out" / f"judge_eval_{judge_eval.model_label(str(adapter))}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["adapter_revision"] == PIN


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
        env = {k: v for k, v in os.environ.items() if k not in {"MODEL", "ADAPTER_REVISION"}}
        env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", ARGV_LOG=str(tmp_path / "argv.log"), **extra)
        no_rc = ["-f"] if shell == "zsh" else []
        subprocess.run([shell, *no_rc, "-c", eval_command], cwd=tmp_path, env=env, check=True)
        return (tmp_path / "argv.log").read_text(encoding="utf-8").splitlines()

    seen: list[str | None] = []
    monkeypatch.setattr(judge_eval, "run_judge_eval", lambda args: seen.append(args.adapter_revision) or {})
    unpinned = launched({"MODEL": "org/adapter"})
    assert not [a for a in unpinned if a.startswith("--adapter-revision")]
    pinned = launched({"MODEL": "org/adapter", "ADAPTER_REVISION": PIN})
    assert [a for a in pinned if a.startswith("--adapter-revision")] == [f"--adapter-revision={PIN}"]
    for argv in (unpinned, pinned):
        assert argv[:2] == ["-m", "scripts.ft_mistral_mopd.judge_eval"]
        assert judge_eval.main(argv[2:]) == 0
    assert seen == [None, PIN]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
