"""ft-mistral MOPD evaluator: a capped reply never counts as a strict pass, and --adapter-revision pins a Hub adapter."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import peft
import pytest
import transformers
import yaml

from scripts.ft_mistral_mopd import eval_mistral_mopd as ev
from scripts.ft_mistral_mopd.corpus_mopd import SEALED_OPS_DOMAINS, generate_ops_split
from tests.common.repo import REPO_ROOT

BAL_CONFIG = REPO_ROOT / "configs" / "ft_mistral_mopd" / "ministral3_14b_unified_mopd_bal_opd.yaml"
ADAPTER_SHA = "0123456789abcdef0123456789abcdef01234567"


def _write_tasks(tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
    tasks = generate_ops_split("sealed", SEALED_OPS_DOMAINS, 4, 2, 2, 555_000)
    p = tmp_path / "sealed.jsonl"
    p.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")
    return p, tasks


def test_capped_gold_reply_is_no_strict_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMAGE_DIGEST", "replica:ubuntu-24.04+venv_sha256:" + "a" * 64)
    tasks_path, tasks = _write_tasks(tmp_path)
    capped_id = tasks[0]["task_id"]

    def fake_generate(_model, _tok, prompts, **_kw):
        assert len(prompts) == len(tasks)
        return [(t["gold_response"], 48, t["task_id"] == capped_id) for t in tasks]

    monkeypatch.setattr(ev, "load_model_and_tokenizer", lambda *_a: (object(), object(), "base", False))
    monkeypatch.setattr(
        ev, "audit_mistral_template_parity", lambda _tok: {"parity_ok": True, "chat_template_sha256": "t"}
    )
    monkeypatch.setattr(ev, "_generate_batch", fake_generate)
    monkeypatch.setattr(ev, "_generation_config_sha256", lambda _model: "g")
    seeds = [101, 102, 103]
    rec = ev.evaluate_mopd_split(
        tasks_path=tasks_path,
        model_arg="m",
        revision="r",
        arm="unified_mopd",
        seeds=seeds,
        max_new_tokens=2048,
        temperature=0.2,
        top_p=0.95,
        batch_size=8,
        out_receipt=tmp_path / "uni.json",
        out_rollouts=tmp_path / "uni_rollouts.jsonl",
    )
    n = len(tasks)
    assert rec["metrics"]["at_cap_count"] == len(seeds)
    assert rec["metrics"]["strict_pass_rate"] == pytest.approx((n - 1) / n)
    assert rec["metrics"]["lenient_pass_rate"] == pytest.approx(1.0)
    capped_items = [it for it in rec["items"] if it["task_id"] == capped_id]
    assert [it["strict_mean"] for it in capped_items] == [0.0]
    rollouts = [json.loads(x) for x in (tmp_path / "uni_rollouts.jsonl").read_text(encoding="utf-8").splitlines()]
    capped_rows = [r for r in rollouts if r["task_id"] == capped_id]
    assert len(capped_rows) == len(seeds)
    assert all(r["hit_cap"] and not r["strict_passed"] and r["strict_reason"] == "hit_cap" for r in capped_rows)
    assert all(r["strict_passed"] for r in rollouts if r["task_id"] != capped_id)


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def fake_loaders(self, monkeypatch: pytest.MonkeyPatch, *, hub_has_adapter: bool = True) -> None:
        rec = self.calls

        class FakeConfig:
            @classmethod
            def from_pretrained(cls, name, **kw):
                rec.append(("PeftConfig", (name,), kw))
                return SimpleNamespace(base_model_name_or_path="org/base")

        class FakePeftModel:
            @classmethod
            def from_pretrained(cls, base, name, **kw):
                rec.append(("PeftModel", (name,), kw))
                return SimpleNamespace(eval=lambda: None)

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, name, **kw):
                rec.append(("AutoTokenizer", (name,), kw))
                return SimpleNamespace(pad_token=None, eos_token="</s>", padding_side="right")

        class FakeBase:
            @classmethod
            def from_pretrained(cls, name, **kw):
                rec.append(("AutoModel", (name,), {k: v for k, v in kw.items() if k == "revision"}))
                return SimpleNamespace(eval=lambda: None)

        def fake_file_exists(repo_id, filename, **kw):
            rec.append(("file_exists", (repo_id, filename), kw))
            return hub_has_adapter

        monkeypatch.setattr(peft, "PeftConfig", FakeConfig)
        monkeypatch.setattr(peft, "PeftModel", FakePeftModel)
        monkeypatch.setattr(transformers, "AutoTokenizer", FakeTokenizer)
        monkeypatch.setattr(transformers, "AutoModelForImageTextToText", FakeBase)
        monkeypatch.setattr(huggingface_hub, "file_exists", fake_file_exists)

    def kwargs_of(self, what: str) -> list[dict[str, Any]]:
        return [kw for name, _args, kw in self.calls if name == what]


def test_adapter_revision_pins_every_hub_adapter_read(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _Recorder()
    rec.fake_loaders(monkeypatch)
    _model, _tok, base_id, is_adapter = ev.load_model_and_tokenizer("org/adapter", "base-sha", ADAPTER_SHA)
    assert (base_id, is_adapter) == ("org/base", True)
    for what in ("file_exists", "PeftConfig", "PeftModel"):
        assert rec.kwargs_of(what) == [{"revision": ADAPTER_SHA}], what
    assert rec.kwargs_of("AutoTokenizer") == [{"revision": "base-sha"}]
    assert rec.kwargs_of("AutoModel") == [{"revision": "base-sha"}]


def test_adapter_revision_without_adapter_there_loads_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _Recorder()
    rec.fake_loaders(monkeypatch, hub_has_adapter=False)
    with pytest.raises(ValueError, match="holds no adapter_config.json"):
        ev.load_model_and_tokenizer("org/adapter", "base-sha", ADAPTER_SHA)
    assert rec.kwargs_of("file_exists") == [{"revision": ADAPTER_SHA}]
    with pytest.raises(ValueError, match="holds no adapter_config.json"):
        ev.load_model_and_tokenizer(str(tmp_path), "base-sha", ADAPTER_SHA)
    assert [name for name, _args, _kw in rec.calls] == ["file_exists"]


def test_local_adapter_dir_takes_no_adapter_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _Recorder()
    rec.fake_loaders(monkeypatch)
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    _model, _tok, _base, is_adapter = ev.load_model_and_tokenizer(str(tmp_path), "base-sha", ADAPTER_SHA)
    assert is_adapter
    assert rec.kwargs_of("file_exists") == []
    assert rec.kwargs_of("PeftConfig") == [{}]
    assert rec.kwargs_of("PeftModel") == [{}]


def test_unpinned_hub_adapter_warns(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    rec = _Recorder()
    rec.fake_loaders(monkeypatch)
    ev.load_model_and_tokenizer("org/adapter", "base-sha")
    assert rec.kwargs_of("PeftModel") == [{}]
    assert "--adapter-revision" in capsys.readouterr().err


def test_cli_passes_adapter_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str | None] = []
    monkeypatch.setattr(ev, "evaluate_mopd_split", lambda **kw: seen.append(kw["adapter_revision"]) or {})
    base = ["--tasks", str(tmp_path / "t.jsonl"), "--arm", "unified_mopd", "--out-receipt", str(tmp_path / "r.json")]
    assert ev.main([*base, "--adapter-revision", ADAPTER_SHA]) == 0
    assert ev.main(base) == 0
    assert seen == [ADAPTER_SHA, None]


def test_shipped_finetune_config_writes_under_the_checkout() -> None:
    out = yaml.safe_load(BAL_CONFIG.read_text(encoding="utf-8"))["output_dir"]
    assert not Path(out).is_absolute()
    assert Path(out).parts[:3] == ("artifacts", "ft_mistral_mopd", "runs")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
