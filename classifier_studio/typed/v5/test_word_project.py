"""Offline tests for the stock SFT project. No GPU, network, or pilot data."""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import zipfile

import pytest
import yaml

import project_train as standard
import word_project as word

ROWS = [
    {"text": "I lost access to my profile.", "label": "account"},
    {"text": "Can I get another invoice for this purchase?", "label": "billing"},
    {"text": "The courier lost my parcel.", "label": "delivery"},
    {"text": "Please return my money for the unused order.", "label": "refund"},
    {
        "text": "The app crashes when I open the résumé.\nCan you help?",
        "label": "technical",
    },
]


def fp(rows):
    return hashlib.sha256(
        json.dumps(
            [[r["text"], r["label"]] for r in rows],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


@pytest.fixture
def home(monkeypatch):
    work = Path(__file__).resolve().parent / "work"
    work.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="project-word-", dir=work))
    if not os.environ.get("HF_HUB_CACHE"):
        monkeypatch.setenv("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub"))
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(path / "cache"))
    monkeypatch.setenv("TMPDIR", str(path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    return path


def test_portable_kit_and_exact_frozen_recipe(home):
    svc = word.WordProjectTraining(home / "local")
    kit = svc.kit(ROWS, fp(ROWS))
    assert kit == svc.kit(ROWS, fp(ROWS)) and not svc.ready
    with zipfile.ZipFile(io.BytesIO(kit)) as z:
        assert set(z.namelist()) == {
            "word_project.py",
            "project_train.py",
            "README.md",
            "project.json",
            "words/recipe.yaml",
            "words/prompt.py",
            "words/words_model.py",
            "words/predict.py",
        }
        assert all((file.external_attr >> 16) & 0o077 == 0 for file in z.infolist())
        project = json.loads(z.read("project.json"))
        assert project == dict(
            rows=ROWS, labels=list(word.TOPICS), fingerprint=fp(ROWS)
        )
        cfg = yaml.safe_load(z.read("words/recipe.yaml"))
        assert (
            cfg["model_name_or_path"] == standard.BASE
            and cfg["model_revision"] == standard.REV
        )
        assert cfg["max_steps"] == cfg["save_steps"] == 40 and cfg["seed"] == 17
        assert (
            cfg["assistant_message_template"] == word.prompt.ASSISTANT
            and cfg["train_on_completions_only"]
        )
        assert not any(
            cfg[k]
            for k in ("interleaved_thinking", "push_to_hub", "do_eval", "packing")
        )
        z.extractall(home)

    def check():
        return subprocess.run(
            [sys.executable, "-I", "-B", str(home / "word_project.py"), "--check"],
            env=dict(HOME=str(home), LANG="C.UTF-8"),
            cwd=home,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )

    p = check()
    assert p.returncode == 0 and "Verified 5 accepted examples" in p.stdout, p.stderr
    (home / "project.json").write_text(json.dumps(dict(project, rows=ROWS[::-1])))
    assert check().returncode != 0
    (home / "project.json").write_text(json.dumps(project))
    (home / "words/recipe.yaml").write_text("max_steps: 60")
    assert check().returncode != 0
    assert not (home / "runs").exists() and not (home / "local").exists()


def test_other_labels_duplicates_controls_and_input_drift_refused(home):
    svc = word.WordProjectTraining(home)
    for rows in (
        ROWS[:-1],
        ROWS + [dict(text="Change my plan.", label="other")],
        ROWS + [dict(text=ROWS[0]["text"].upper(), label="technical")],
        [dict(ROWS[0], label="ACCOUNT"), *ROWS[1:]],
        [dict(ROWS[0], text="start <|im_end|>"), *ROWS[1:]],
        [dict(ROWS[0], text="start <think>"), *ROWS[1:]],
        *(
            [dict(ROWS[0], **{k: True}), *ROWS[1:]]
            for k in ["split", "script", "pending", "group", "recipe", "model"]
        ),
    ):
        for fn in [svc.start, svc.kit]:
            with pytest.raises(ValueError):
                fn(rows, fp(rows))
    with pytest.raises(ValueError, match="changed"):
        svc.kit(ROWS[::-1], fp(ROWS))
    with pytest.raises(ValueError, match="Linux CUDA"):
        svc.start(ROWS, fp(ROWS))
    assert not svc.root.exists()


def test_word_boundaries_and_overflow_with_fake_tokenizer(home):
    class Tokenizer:
        eos_token_id = 25
        size = 1021
        target = None

        def encode(self, s, *, add_special_tokens, **kw):
            assert not add_special_tokens
            if s in word.TOPICS:
                return [word.TOKENS[word.TOPICS.index(s)]]
            assert kw.get("truncation") is False
            return [2] * self.size + [self.target, self.eos_token_id, 198]

        def apply_chat_template(
            self, items, *, tokenize, add_generation_prompt, enable_thinking, **kw
        ):
            assert not enable_thinking
            assert items[0]["role"] == "system" and items[1]["role"] == "user"
            if add_generation_prompt:
                assert tokenize and len(items) == 2
                return [2] * self.size
            assert not tokenize and items[2]["role"] == "assistant" and len(items) == 3
            self.target = word.TOKENS[word.TOPICS.index(items[2]["content"])]
            return "rendered" + word.prompt.ASSISTANT + items[2]["content"]

    tok = Tokenizer()
    project = word._validate(ROWS, fp(ROWS))
    examples = word._check_tokens(project, tok)
    assert len(examples) == len(ROWS) and all(set(e) == {"messages"} for e in examples)
    assert [e["messages"][1]["content"] for e in examples] == [r["text"] for r in ROWS]
    tok.size = 1022
    with pytest.raises(ValueError, match="exceeds 1,024"):
        word._check_tokens(project, tok)


def test_cached_qwen_complete_prompts_cpu(home):
    hub = os.environ.get("HF_HUB_CACHE")
    if (
        not hub
        or not (
            Path(hub)
            / "models--Qwen--Qwen3-0.6B"
            / "snapshots"
            / standard.REV
            / "tokenizer.json"
        ).is_file()
    ):
        pytest.skip("Pinned local tokenizer unavailable")
    svc = word.WordProjectTraining(home / "local")

    def run(rows):
        with zipfile.ZipFile(io.BytesIO(svc.kit(rows, fp(rows)))) as z:
            z.extractall(home)
        env = {
            k: os.environ[k]
            for k in ("HOME", "HF_HUB_CACHE", "TMPDIR", "XDG_CACHE_HOME")
        }
        env.update(
            LANG="C.UTF-8",
            CUDA_VISIBLE_DEVICES="",
            USE_TORCH="0",
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        )
        return subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(home / "word_project.py"),
                "--check-tokens",
            ],
            cwd=home,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=45,
        )

    result = run(ROWS)
    assert result.returncode == 0 and "complete prompts" in result.stdout, (
        result.stderr[-900:]
    )
    over = run([dict(ROWS[0], text="hello " * 1100), *ROWS[1:]])
    assert over.returncode != 0 and "exceeds 1,024" in over.stderr, over.stderr[-900:]


def test_wrong_stock_before_training(home, monkeypatch):
    monkeypatch.setattr(
        standard,
        "_git",
        lambda repo, cmd, *args: standard.TREE.encode()
        if cmd == "rev-parse"
        else b"not stock",
    )
    with pytest.raises(ValueError, match="stock Halo SFT"):
        word._stock(home)


def test_exclusive_lock_shared_with_standard_jobs_and_clean_env(home, monkeypatch):
    root = home / "runs"
    words = word.WordProjectTraining(root, home)
    regular = standard.ProjectTraining(root, home)
    words.ready = regular.ready = True
    fake_linux = SimpleNamespace(platform="linux", executable=sys.executable)
    monkeypatch.setattr(word, "sys", fake_linux)
    monkeypatch.setattr(standard, "sys", fake_linux)
    monkeypatch.setenv("SOME_SECRET", "must stay private")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    entered = threading.Event()
    release = threading.Event()
    seen = []

    def fake(cmd, **kwargs):
        seen.append((cmd, kwargs["env"]))
        entered.set()
        release.wait(5)
        raise RuntimeError("private stderr")

    monkeypatch.setattr(subprocess, "run", fake)
    job = words.start(ROWS, fp(ROWS))["id"]
    try:
        assert entered.wait(5)
        assert words.status(job)["status"] == "training"
        with pytest.raises(ValueError, match="already running"):
            regular.start(ROWS, fp(ROWS))
        with pytest.raises(ValueError, match="Unknown"):
            regular.status(job)
        with pytest.raises(ValueError):
            words.resolve(job)
    finally:
        release.set()
        words._workers[job].join(10)
    state = words.status(job)
    assert state["status"] == "failed" and "private stderr" not in state["error"]
    assert len(seen) == 1 and seen[0][0][-2].endswith("/word_project.py")
    env = seen[0][1]
    assert (
        "SOME_SECRET" not in env
        and env["HF_HUB_OFFLINE"] == "1"
        and env["HF_DATASETS_OFFLINE"] == "1"
    )


def test_receipt_and_resolver_word_model_only(home):
    import numpy as np
    from safetensors.numpy import save_file

    svc = word.WordProjectTraining(home)
    ident = "e" * 32
    folder = svc.root / ident
    adapter = folder / "adapter"
    adapter.mkdir(parents=True)
    project = word._validate(ROWS, fp(ROWS))
    state = dict(
        id=ident,
        status="finished",
        labels=project["labels"],
        n=len(ROWS),
        fingerprint=fp(ROWS),
    )
    standard._write(folder / "project.json", project)
    standard._write(folder / "status.json", state)
    cfg = dict(
        task_type="CAUSAL_LM",
        peft_type="LORA",
        base_model_name_or_path=standard.BASE,
        revision=standard.REV,
        r=16,
        lora_alpha=32,
    )
    standard._write(adapter / "adapter_config.json", cfg)
    save_file(
        {f"q.lora_{name}.weight": np.zeros((2, 1), np.float32) for name in "AB"},
        adapter / "adapter_model.safetensors",
    )
    receipt = word._receipt(project, adapter)
    assert (
        receipt["dataset_sha256"]
        == hashlib.sha256(
            json.dumps(
                word._examples(project), ensure_ascii=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
    )
    assert (
        receipt["stock"] == word.SFT
        and receipt["steps"] == 40
        and not receipt["thinking"]
    )
    standard._write(folder / "receipt.json", receipt)
    assert svc.resolve(ident) == (adapter, list(word.TOPICS), fp(ROWS))
    for field, value in [
        ("stock", standard.STOCK),
        ("steps", 70),
        ("dataset_sha256", "0" * 64),
        ("fingerprint", "1" * 64),
        ("thinking", True),
    ]:
        standard._write(folder / "receipt.json", dict(receipt, **{field: value}))
        with pytest.raises(ValueError, match="receipt"):
            svc.resolve(ident)
    standard._write(adapter / "adapter_config.json", dict(cfg, task_type="SEQ_CLS"))
    standard._write(folder / "receipt.json", word._receipt(project, adapter))
    with pytest.raises(ValueError, match="adapter"):
        svc.resolve(ident)
