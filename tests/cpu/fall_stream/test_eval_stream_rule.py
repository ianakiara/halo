"""Fall-stream eval: which frozen alert rule a run applies (scripts/fall_stream/eval_stream.py rule_key / write_rule).

PICK.md gives every arm its own dev-tuned rule. finetune.eval_command runs the same command on the base model (ADAPTER
empty) and on the adapter, so the shipped pick carries both: "rule" (the trained arm) and "rule_base" (the base model).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
ENTRY = ROOT / "scripts" / "fall_stream"
PICK = ENTRY / "configs" / "pick.json"

# The frozen rules, verbatim from the Linux-decoded dev re-read (PICK.md).
TRAINED_RULE = {
    "clear_s": 10.0,
    "k": 1,
    "n": 1,
    "startup": "full",
    "stride": 0.25,
    "strong": None,
    "thr": -1.125,
    "tol_s": 2.0,
}
BASE_RULE = {
    "clear_s": 10.0,
    "k": 3,
    "n": 5,
    "startup": "full",
    "stride": 0.5,
    "strong": None,
    "thr": 0.875,
    "tol_s": 2.0,
}


@pytest.fixture(scope="module")
def eval_stream():
    spec = importlib.util.spec_from_file_location("fall_stream_eval_stream", ENTRY / "eval_stream.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pick() -> dict:
    return json.loads(PICK.read_text(encoding="utf-8"))


def old_rule_bytes(pick: dict) -> bytes:
    """What eval_stream wrote before rule_base existed: pick["rule"] for every run."""
    return (json.dumps(pick["rule"], indent=1, sort_keys=True) + "\n").encode("utf-8")


def rule_bytes(rule: dict) -> bytes:
    return (json.dumps(rule, indent=1, sort_keys=True) + "\n").encode("utf-8")


def test_shipped_pick_holds_both_frozen_rules(pick):
    assert pick["rule"] == TRAINED_RULE
    assert pick["rule_base"] == BASE_RULE


def test_adapter_run_writes_the_trained_rule_unchanged(eval_stream, pick, tmp_path):
    out = tmp_path / "rule.json"
    assert eval_stream.write_rule(pick, "/some/adapter", out) == "rule"
    assert out.read_bytes() == old_rule_bytes(pick) == rule_bytes(TRAINED_RULE)


def test_base_run_writes_rule_base(eval_stream, pick, tmp_path):
    out = tmp_path / "rule.json"
    assert eval_stream.write_rule(pick, "", out) == "rule_base"
    assert out.read_bytes() == rule_bytes(BASE_RULE)
    assert out.read_bytes() != old_rule_bytes(pick)


def test_pick_without_rule_base_keeps_rule_for_every_run(eval_stream, pick, tmp_path):
    legacy = {k: v for k, v in pick.items() if k != "rule_base"}
    for adapter in ("", "/some/adapter"):
        out = tmp_path / f"rule_{bool(adapter)}.json"
        assert eval_stream.write_rule(legacy, adapter, out) == "rule"
        assert out.read_bytes() == old_rule_bytes(legacy)


@pytest.mark.parametrize(
    ("adapter", "key", "rule"), [("/some/adapter", "rule", TRAINED_RULE), ("", "rule_base", BASE_RULE)]
)
def test_rule_stage_applies_the_file_it_wrote(eval_stream, pick, tmp_path, monkeypatch, adapter, key, rule):
    """apply_rule hands tune_rule apply the very file write_rule wrote, with this run's margins and nothing else."""
    seen = {}

    def fake_run(cmd, log, env=None):
        assert cmd[1].endswith("tune_rule.py") and cmd[2] == "apply"
        rule_path = Path(cmd[cmd.index("--rule") + 1])
        seen["rule_path"], seen["rule_bytes"] = rule_path, rule_path.read_bytes()
        seen["margins"] = cmd[cmd.index("--margins") + 1 : cmd.index("--clips")]
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps({"rule": json.loads(seen["rule_bytes"])}), "utf-8")

    monkeypatch.setattr(eval_stream, "run", fake_run)
    out = tmp_path / "out"
    out.mkdir()
    margins = [tmp_path / "margins_a_dev.jsonl", tmp_path / "margins_a_screen.jsonl"]
    rk, res = eval_stream.apply_rule("py", pick, adapter, tmp_path / "data", tmp_path / "clips.jsonl", margins, out)
    assert rk == key
    assert seen["rule_path"] == out / "rule.json"
    assert seen["rule_bytes"] == rule_bytes(rule)
    assert seen["margins"] == [str(m) for m in margins]
    assert res["rule"] == rule


CLIPS = [
    {"clip_id": "d1", "split": "dev", "duration": 3.0, "n_frames": 24, "video": "d1.mp4", "fall_spans": [[1.0, 2.0]]},
    {"clip_id": "s1", "split": "screen", "duration": 3.0, "n_frames": 24, "video": "s1.mp4"},
]


class InlinePool:
    """ProcessPoolExecutor stand-in: map in this process."""

    def __init__(self, *_args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def map(self, fn, *iterables):
        return list(map(fn, *iterables))


def stub_stages(eval_stream, monkeypatch, tmp_path, model_files) -> list[tuple[str, list[str]]]:
    """Every subprocess stage of main() stubbed; returns the list of (script, argv) calls it records. The model dir that
    gemma_input budget-dir stages holds MODEL_FILES, each file's text = its name."""
    frames = {c["clip_id"]: c["n_frames"] for c in CLIPS}
    monkeypatch.setattr(eval_stream, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(eval_stream, "extract", lambda _video, outdir: (frames[Path(outdir).name], 0))
    snap = tmp_path / "hf_snapshot"
    snap.mkdir(exist_ok=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    calls = []

    def fake_subprocess_run(cmd, **_kw):
        if "snapshot_download" in " ".join(map(str, cmd)):
            calls.append(("snapshot", list(cmd)))
            return SimpleNamespace(stdout=f"{snap}\n", returncode=0)
        raise OSError("no git here")  # git_head() -> None

    def fake_run(cmd, log, env=None):
        script = Path(next(x for x in cmd[1:] if x.endswith(".py"))).name
        calls.append((script, list(cmd)))
        if script == "pin.py":
            Path(cmd[-1]).write_text(json.dumps({"ok": True, "pins": {}}), encoding="utf-8")
        elif script == "gemma_input.py":  # budget-dir --src TMPL --dst MD
            md = Path(cmd[cmd.index("--dst") + 1])
            md.mkdir(parents=True)
            for name in model_files:
                (md / name).write_text(name, encoding="utf-8")
        elif script == "score_stream.py":  # one margins file per windows file, named as score_stream names them
            out_dir, arm = Path(cmd[cmd.index("--out-dir") + 1]), cmd[cmd.index("--arm") + 1]
            out_dir.mkdir(parents=True, exist_ok=True)
            for w in cmd[cmd.index("--windows") + 1 : cmd.index("--frames-root")]:
                (out_dir / f"margins_{arm}_{Path(w).name.removeprefix('windows_')}").write_text("", encoding="utf-8")
        elif script == "tune_rule.py":
            rule = json.loads(Path(cmd[cmd.index("--rule") + 1]).read_bytes())
            res = {"rule": rule, "metrics": {"f1": 0.5}, "ci95": {}, "looks": 2, "per_clip": {}, "label_source": None}
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(res), encoding="utf-8")

    monkeypatch.setattr(eval_stream, "run", fake_run)
    monkeypatch.setattr(eval_stream.subprocess, "run", fake_subprocess_run)
    return calls


def test_main_runs_cold_and_applies_its_own_rule_once(eval_stream, pick, tmp_path, monkeypatch):
    """main(), base model then adapter, each in its own new OUT (work = OUT/work): every stage runs anew (pose pin, model
    dir staging), one tune_rule apply per run with that run's frozen rule bytes and exactly the margins its own scoring
    wrote."""
    calls = stub_stages(eval_stream, monkeypatch, tmp_path, list(pick["model_dir_sha256"]))
    data, adapter = tmp_path / "data", tmp_path / "adapter"
    data.mkdir()
    (data / "clips.jsonl").write_text("".join(json.dumps(c) + "\n" for c in CLIPS), encoding="utf-8")
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"lora")
    test_pick = dict(
        pick, model_dir_sha256={k: hashlib.sha256(k.encode()).hexdigest() for k in pick["model_dir_sha256"]}
    )
    pick_path = tmp_path / "pick.json"
    pick_path.write_text(json.dumps(test_pick), encoding="utf-8")
    for arm_adapter, key, rule in (("", "rule_base", BASE_RULE), (str(adapter), "rule", TRAINED_RULE)):
        calls.clear()
        out = tmp_path / f"out_{key}"
        argv = ["eval_stream.py", "--data", str(data), "--pick", str(pick_path), "--out", str(out)]
        monkeypatch.setattr(sys, "argv", [*argv, "--adapter", arm_adapter, "--seed", "42"])
        assert eval_stream.main() == 0
        by_script = [script for script, _ in calls]
        assert by_script.count("pin.py") == by_script.count("snapshot") == by_script.count("gemma_input.py") == 1
        pin_cmd = next(cmd for script, cmd in calls if script == "pin.py")
        assert Path(pin_cmd[-2]).is_relative_to(out / "work")
        applies = [cmd for script, cmd in calls if script == "tune_rule.py"]
        assert len(applies) == 1
        cmd = applies[0]
        assert Path(cmd[cmd.index("--rule") + 1]).read_bytes() == rule_bytes(rule)
        written = sorted(str(p) for p in (out / "margins").iterdir())
        assert len(written) == 2
        assert cmd[cmd.index("--margins") + 1 : cmd.index("--clips")] == written
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        assert report["rule_key"] == key
        assert report["rule"] == rule


@pytest.mark.parametrize("used", ["out", "work"])
def test_main_refuses_a_used_out_or_work_dir(eval_stream, pick, tmp_path, monkeypatch, used):
    """Nothing comes from another run: a non-empty OUT or work dir stops main() before any stage."""
    calls = stub_stages(eval_stream, monkeypatch, tmp_path, list(pick["model_dir_sha256"]))
    out, work = tmp_path / "out", tmp_path / "work"
    old = (out if used == "out" else work) / "margins"
    old.mkdir(parents=True)
    (old / "margins_old_W2_F4_dense_dev.jsonl").write_text("", encoding="utf-8")
    argv = ["eval_stream.py", "--data", str(tmp_path / "data"), "--out", str(out), "--work", str(work)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="not empty"):
        eval_stream.main()
    assert calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
