"""Offline acceptance tests. Neither stock training nor a GPU is invoked."""

from copy import deepcopy
import hashlib
import io
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import zipfile

import pytest
import yaml

import project_train as train

ROWS = [
    {"text": "Where is my package?", "label": "Shipping"},
    {"text": "Résumé\nI need an invoice.", "label": "Account queries"},
]


def fingerprint(rows):
    pairs = [[r["text"], r["label"]] for r in rows]
    return hashlib.sha256(
        json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


@pytest.fixture
def home(monkeypatch):
    work = Path(__file__).resolve().parent / "work"
    work.mkdir(exist_ok=True)
    private = Path(tempfile.mkdtemp(prefix="project-offline-", dir=work))
    monkeypatch.setenv("HOME", str(private))
    monkeypatch.setenv("TMPDIR", str(private))
    monkeypatch.setenv("XDG_CACHE_HOME", str(private / "cache"))
    return private


def test_no_local_gpu_or_side_effects_on_mac(home, monkeypatch):
    monkeypatch.setattr(train, "sys", SimpleNamespace(platform="darwin"))

    def reject(*args, **kw):
        pytest.fail("Unexpected subprocess on Mac")

    monkeypatch.setattr(subprocess, "check_output", reject)
    monkeypatch.setattr(subprocess, "run", reject)
    for repo in (None, home):
        train_local = train.ProjectTraining(home / "runs", repo)
        assert not train_local.ready
        with pytest.raises(ValueError, match="Linux CUDA"):
            train_local.start(ROWS, fingerprint(ROWS))
    assert not (home / "runs").exists()


def test_readonly_reproducible_portable_kit(home):
    svc = train.ProjectTraining(home / "runs")
    kit = svc.kit(ROWS, fingerprint(ROWS))
    assert kit == svc.kit(ROWS, fingerprint(ROWS))
    with zipfile.ZipFile(io.BytesIO(kit)) as z:
        assert set(z.namelist()) == {
            "README.md",
            "project.json",
            "project_train.py",
            "pilot/predict.py",
            "pilot/recipe.yaml",
        }
        assert all((item.external_attr >> 16) & 0o077 == 0 for item in z.infolist())
        project = json.loads(z.read("project.json"))
        assert project == dict(
            rows=ROWS,
            fingerprint=fingerprint(ROWS),
            labels=["Account queries", "Shipping"],
        )
        cfg = yaml.safe_load(z.read("pilot/recipe.yaml"))
        assert (cfg["model_name_or_path"], cfg["model_revision"]) == (
            train.BASE,
            train.REV,
        )
        assert (
            cfg["max_steps"] == 70
            and cfg["seed"] == 17
            and cfg["eval_strategy"] == "no"
        )
        assert cfg["use_peft"] and cfg["report_to"] == "none"
        z.extractall(home)

    def check():
        return subprocess.run(
            [sys.executable, "-I", "-B", str(home / "project_train.py"), "--check"],
            cwd=home,
            stdin=subprocess.DEVNULL,
            env={"HOME": str(home), "LANG": "C.UTF-8"},
            capture_output=True,
            text=True,
            timeout=10,
        )

    parsed = check()
    assert (
        parsed.returncode == 0
        and "Verified 2 training examples, 2 labels" in parsed.stdout
    )
    project["rows"][0]["text"] = "New data"
    (home / "project.json").write_text(json.dumps(project))
    assert check().returncode != 0
    (home / "project.json").write_text(json.dumps(dict(project, rows=ROWS)))
    (home / "pilot/recipe.yaml").write_text("max_steps: 500")
    assert check().returncode != 0
    assert not (home / "runs").exists()


def test_validation_no_extra_fields_or_duplicates(home):
    svc = train.ProjectTraining(home / "runs", None)
    for rows in (
        [],
        [ROWS[0]],
        [ROWS[0], dict(ROWS[1], label=ROWS[0]["label"])],
        [dict(ROWS[0], text=" "), ROWS[1]],
        [dict(ROWS[0], label=" hi "), ROWS[1]],
        [dict(ROWS[0], label="a" * 65), ROWS[1]],
        [dict(ROWS[0], text="x" * 16385), ROWS[1]],
        [ROWS[0], dict(ROWS[1], text="  WHERE is my  package?")],
        [dict(ROWS[0], label=True), ROWS[1]],
        [dict(text=str(i), label=str(i)) for i in range(13)],
        [dict(text=str(i), label=str(i % 2)) for i in range(1001)],
        *(
            [dict(ROWS[0], **{key: "unrelated"}), ROWS[1]]
            for key in (
                "split",
                "check",
                "group",
                "pending",
                "model",
                "script",
                "path",
                "repo",
                "status",
                "excluded",
            )
        ),
    ):
        for fn in [svc.start, svc.kit]:
            with pytest.raises(ValueError):
                fn(rows, fingerprint(rows))
    with pytest.raises(ValueError, match="changed"):
        svc.kit(ROWS[::-1], fingerprint(ROWS))
    largest = [dict(text=str(i), label=str(i % 12)) for i in range(1000)]
    assert svc.kit(largest, fingerprint(largest))
    assert not (home / "runs").exists()


def test_ids_and_symlinks(home):
    svc = train.ProjectTraining(home)
    (home / ("f" * 32)).symlink_to(home, target_is_directory=True)
    for name in (None, "f" * 32, "f" * 31, "../outside", "/etc", "A" * 32, "a" * 32):
        for fn in [svc.resolve, svc.status]:
            with pytest.raises(ValueError):
                fn(name)


def test_repo_pin_stock_and_no_inherited_provider_config(home, monkeypatch):
    monkeypatch.setenv("UNRELATED_PRIVATE_VALUE", "do-not-forward")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    env = train._environment(home)
    assert "UNRELATED_PRIVATE_VALUE" not in env
    assert all(
        env[k] == "1"
        for k in [
            "HF_HUB_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        ]
    )
    monkeypatch.setattr(train, "_git", lambda *args: b"wrong tree")
    with pytest.raises(ValueError, match="pinned"):
        train._verify_repo(home)
    monkeypatch.setattr(
        train,
        "_git",
        lambda repo, cmd, *args: train.TREE.encode()
        if cmd == "rev-parse"
        else b"wrong classification",
    )
    with pytest.raises(ValueError, match="pinned"):
        train._verify_repo(home)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="one CUDA"):
        train._environment(home)


def test_fake_failure_concurrent_lock_and_no_log_disclosure(home, monkeypatch):
    svc = train.ProjectTraining(home / "runs", home)
    svc.ready = True
    monkeypatch.setattr(
        train, "sys", SimpleNamespace(platform="linux", executable=sys.executable)
    )
    release = threading.Event()
    started = threading.Event()
    sent = []

    def fake(cmd, **kw):
        sent.append((cmd, kw["env"]))
        started.set()
        assert release.wait(timeout=5)
        raise RuntimeError("private log text")

    monkeypatch.setattr(subprocess, "run", fake)
    rows = deepcopy(ROWS)
    item = svc.start(rows, fingerprint(rows))
    assert started.wait(timeout=5)
    try:
        scratch = Path(sent[0][1]["TMPDIR"])
        assert scratch.is_dir() and scratch.stat().st_mode & 0o077 == 0
        assert len(os.fsencode(scratch / "pymp-01234567/listener-01234567")) < 104
        rows[0]["text"] = "changed after click"
        assert svc.status(item["id"])["status"] == "training"
        with pytest.raises(ValueError, match="running"):
            svc.start(ROWS, fingerprint(ROWS))
        with pytest.raises(ValueError, match="finished"):
            svc.resolve(item["id"])
    finally:
        release.set()
        svc._workers[item["id"]].join(10)
    assert not scratch.exists()
    state = svc.status(item["id"])
    assert state["status"] == "failed" and "private log text" not in state["error"]
    assert len(sent) == 1 and sent[0][1]["HF_HUB_OFFLINE"] == "1"
    folder = svc.root / item["id"]
    assert (
        folder.stat().st_mode & 0o077 == 0
        and train._project(folder / "project.json")["rows"] == ROWS
    )


def test_resolve_uses_stock_predictor_and_detects_changed_files(home):
    import numpy as np
    from safetensors.numpy import save_file

    svc = train.ProjectTraining(home)
    job = "a" * 32
    folder = home / job
    adapter = folder / "adapter"
    adapter.mkdir(parents=True)
    project = train._validate(ROWS, fingerprint(ROWS))
    train._write(folder / "project.json", project)
    state = dict(
        id=job,
        status="finished",
        labels=project["labels"],
        n=2,
        fingerprint=fingerprint(ROWS),
    )
    train._write(folder / "status.json", state)
    train._write(
        adapter / "adapter_config.json",
        dict(
            task_type="SEQ_CLS",
            peft_type="LORA",
            base_model_name_or_path=train.BASE,
            modules_to_save=["score"],
            revision=train.REV,
        ),
    )
    save_file(
        {"model.score.weight": np.zeros((2, 1), dtype=np.float32)},
        adapter / "adapter_model.safetensors",
    )
    train._write(
        folder / "receipt.json",
        dict(
            labels=project["labels"],
            n=2,
            fingerprint=fingerprint(ROWS),
            halo=train.PIN,
            stock=train.STOCK,
            model=train.BASE,
            revision=train.REV,
            recipe=train.FIXED["recipe.yaml"],
            steps=70,
            seed=17,
            files={
                name: hashlib.sha256((adapter / name).read_bytes()).hexdigest()
                for name in train.ADAPTER
            },
        ),
    )
    assert svc.resolve(job) == (adapter, project["labels"], fingerprint(ROWS))
    train._write(folder / "status.json", dict(state, n=12))
    with pytest.raises(ValueError, match="receipt"):
        svc.resolve(job)
    train._write(folder / "status.json", state)
    (adapter / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="receipt"):
        svc.resolve(job)
