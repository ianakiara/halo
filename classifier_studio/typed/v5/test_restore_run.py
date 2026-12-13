"""Local-only restoration checks with tiny, synthetic safetensors receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest
from safetensors.numpy import save_file

import project_train as train
import restore_run as restore

JOB = "a" * 32
TOPICS = ["account", "billing", "delivery", "refund", "technical"]


@pytest.fixture
def home():
    (restore.HERE / "work").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="restore-test-", dir=restore.HERE / "work"
    ) as tmp:
        yield Path(tmp)


def fixture(root, *, word=False, job=JOB, prefix="example"):
    folder = (root / "word-projects" if word else root) / job
    adapter = folder / "adapter"
    adapter.mkdir(parents=True)
    rows = [{"text": f"{prefix} {i}", "label": label} for i, label in enumerate(TOPICS)]
    fingerprint = train._sha(train._bytes([[r["text"], r["label"]] for r in rows]))
    project = train._validate(rows, fingerprint)
    train._write(folder / "project.json", project)
    state = dict(
        id=job, status="finished", labels=TOPICS, n=len(rows), fingerprint=fingerprint
    )
    train._write(folder / "status.json", state)
    config = dict(
        peft_type="LORA", base_model_name_or_path=train.BASE, revision=train.REV
    )
    if word:
        config.update(task_type="CAUSAL_LM", r=16, lora_alpha=32)
        tensors = {
            k: np.zeros((1, 1), dtype=np.float32)
            for k in ("lora_A.weight", "lora_B.weight")
        }
    else:
        config.update(task_type="SEQ_CLS", modules_to_save=["score"])
        tensors = {"model.score.weight": np.zeros((len(TOPICS), 1), dtype=np.float32)}
    train._write(adapter / "adapter_config.json", config)
    save_file(tensors, adapter / "adapter_model.safetensors")
    if word:
        words = pytest.importorskip("word_project")
        receipt = words._receipt(project, adapter)
    else:
        receipt = dict(
            labels=TOPICS,
            n=len(rows),
            fingerprint=fingerprint,
            halo=train.PIN,
            stock=train.STOCK,
            model=train.BASE,
            revision=train.REV,
            recipe=train.FIXED["recipe.yaml"],
            steps=train.STEPS,
            seed=17,
            files={
                name: hashlib.sha256((adapter / name).read_bytes()).hexdigest()
                for name in train.ADAPTER
            },
        )
    train._write(folder / "receipt.json", receipt)
    (folder / "training.log").write_text("private fixture")
    (folder / "project_train.py").write_text(
        "raise RuntimeError('never run this file')"
    )
    return folder, fingerprint


@pytest.mark.parametrize("word", [False, True])
def test_verified_restore_is_private_and_repeatable(home, word):
    source, fingerprint = fixture(home / "runs", word=word)
    root = home / "project-runs"
    target = (root / "word-projects" if word else root) / JOB
    model = restore.restore(source, root)
    assert model["id"] == ("word-" if word else "") + JOB
    assert model["recipe"] == ("words" if word else "classifier")
    assert model["labels"] == TOPICS and model["fingerprint"] == fingerprint
    assert "5 chats" in model["title"]
    assert {
        str(f.relative_to(target)) for f in target.rglob("*") if f.is_file()
    } == set(restore.FILES)
    for name in restore.FILES:
        copied = target / name
        assert copied.read_bytes() == (source / name).read_bytes()
        assert not copied.is_symlink() and not copied.samefile(source / name)
        assert copied.stat().st_mode & 0o077 == 0
    before = [(target / name).stat().st_ino for name in restore.FILES]
    assert restore.restore(source, root) == model
    assert [(target / name).stat().st_ino for name in restore.FILES] == before
    (source / "adapter/adapter_model.safetensors").write_bytes(b"changed on GPU")
    assert restore.matched(root, fingerprint) == [model]
    (target / "adapter/adapter_model.safetensors").write_bytes(b"changed locally")
    assert restore.matched(root, fingerprint) == []


def test_discover_personal_runs_and_prefilter_before_resolve(home, monkeypatch):
    root = home / "personal"
    _, fp = fixture(root)
    fixture(root, word=True)
    fixture(root, job="b" * 32, prefix="unrelated")
    broken, _ = fixture(root, job="c" * 32)
    (broken / "receipt.json").write_text("{}")
    calls = []
    resolve = train.ProjectTraining.resolve

    def checked(self, job):
        calls.append(job)
        return resolve(self, job)

    monkeypatch.setattr(train.ProjectTraining, "resolve", checked)
    found = restore.matched(root, fp)
    assert [m["id"] for m in found] == [JOB, "word-" + JOB]
    assert [m["recipe"] for m in found] == ["classifier", "words"]
    assert restore.matched(root, fp[:10]) == restore.matched(root, "f" * 64) == []
    assert "b" * 32 not in calls


def test_cli_prints_only_model_metadata(home, monkeypatch, capsys):
    source, fp = fixture(home / "runs")
    root = home / "project-runs"
    monkeypatch.setattr(restore, "ROOT", root)
    restore.main([str(source)])
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {"id", "fingerprint", "labels", "title"}
    assert data["fingerprint"] == fp


@pytest.mark.parametrize(
    "kind", ["unfinished", "receipt", "project", "adapter", "wrong-id"]
)
def test_bad_run_cannot_be_installed(home, kind):
    source, _ = fixture(home / "runs")
    if kind == "unfinished":
        state = train._read(source / "status.json")
        train._write(source / "status.json", dict(state, status="training"))
    elif kind == "receipt":
        receipt = train._read(source / "receipt.json")
        train._write(source / "receipt.json", dict(receipt, seed=99))
    elif kind == "project":
        (source / "project.json").write_text("{}")
    elif kind == "adapter":
        (source / "adapter/extra.bin").write_bytes(b"unexpected")
    else:
        source = source.rename(source.parent / ("b" * 32))
    with pytest.raises(ValueError):
        restore.restore(source, home / "local")
    assert not (home / "local").exists()


@pytest.mark.parametrize("name", ["runs", "job", "adapter", *restore.FILES])
def test_no_source_links(home, name):
    source, _ = fixture(home / "runs")
    path = {"runs": source.parent, "job": source}.get(name, source / name)
    moved = path.rename(home / "moved")
    path.symlink_to(moved, target_is_directory=moved.is_dir())
    with pytest.raises(ValueError):
        restore.restore(source, home / "local")
    assert not (home / "local").exists()


def test_existing_target_and_destination_link_are_never_replaced(home):
    source, fp = fixture(home / "runs")
    root = home / "project-runs"
    existing, other = fixture(root, prefix="different")
    with pytest.raises(ValueError, match="different"):
        restore.restore(source, root)
    assert restore.matched(root, other)[0]["fingerprint"] == other
    assert restore.matched(root, fp) == []
    alias = home / "link"
    alias.symlink_to(root, target_is_directory=True)
    assert restore.matched(alias, other) == []
    with pytest.raises(ValueError):
        restore.restore(source, alias)
    assert existing.is_dir()
    empty = home / "empty"
    (empty / JOB).mkdir(parents=True)
    with pytest.raises(ValueError):
        restore.restore(source, empty)
    assert not list((empty / JOB).iterdir())


@pytest.mark.parametrize("when", ["staging", "publishing"])
def test_interruption_leaves_no_partial_run(home, monkeypatch, when):
    source, _ = fixture(home / "runs")
    root = home / "project-runs"
    if when == "staging":
        copy = restore._copy

        def damage(src, dst):
            copy(src, dst)
            if dst.name == "adapter_model.safetensors":
                dst.write_bytes(b"interrupted")

        monkeypatch.setattr(restore, "_copy", damage)
    else:
        link = restore.os.link

        def interrupted(src, dst, **kw):
            if dst.name == "status.json":
                raise OSError("interrupted")
            return link(src, dst, **kw)

        monkeypatch.setattr(restore.os, "link", interrupted)
    with pytest.raises((ValueError, OSError)):
        restore.restore(source, root)
    assert not list(root.iterdir())
