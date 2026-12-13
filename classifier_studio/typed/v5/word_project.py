"""Studio support-topic word adapter. Only the operator can select a local Halo repository."""

from __future__ import annotations

import argparse
import fcntl
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
WORDS = HERE / "words"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import project_train as shared  # noqa: E402
from project_train import _check, _file, _read, _bytes, _sha, _write  # noqa: E402

SFT = "77ce469efdbdd446fb1e58dd77cf4c66588f73695d74aa0f7275aabb32b64165"
TRAINER = "scripts/training/sft.py"
STEPS = 40
LIMIT = 1024
TOKENS = [4608, 38637, 32390, 68483, 72137]
FILES = {
    "prompt.py": "c47dbb449cadbbf03d010d841d21950244cc479721b0a0193f9e238ee81012a3",
    "words_model.py": "ace2302747cd892163d2093b52f6e60545da8667506ba74ced207070e29a2095",
    "predict.py": "0ce85b17e7c866eada48f37716a5f263e8cdf082992d8545c6816c07eddfd11f",
    "recipe.yaml": "b3be273822892a57c23f9908e728b1c4b0978e7258714eea62c9e336f13e96bf",
}


def _source(name):
    data = _file(WORDS / name).read_bytes()
    _check(_sha(data) == FILES[name], "The frozen word project source changed.")
    return data


def _libraries():
    for name in FILES:
        _source(name)
    sys.path.insert(0, str(WORDS))
    try:
        import predict
        import prompt
        import words_model
    finally:
        sys.path.remove(str(WORDS))
    # The classification service can already have the identical predictor loaded.
    for lib in (predict, prompt, words_model):
        _check(
            predict.digest(lib.__file__) == FILES[lib.__name__ + ".py"],
            "Unexpected word project library.",
        )
    _check(
        (predict.PIN, predict.TREE, predict.BASE, predict.REV)
        == (shared.PIN, shared.TREE, shared.BASE, shared.REV),
        "Unexpected Halo or Qwen revision.",
    )
    return predict, prompt, words_model


predict, prompt, words_model = _libraries()
TOPICS = prompt.TOPICS


def _examples(project):
    _check(
        project["labels"] == list(TOPICS),
        "Use all five support topics only. Include account, billing, delivery, refund and technical.",
    )
    return [
        {"messages": prompt.messages(row["text"], TOPICS, row["label"])}
        for row in project["rows"]
    ]


def _validate(rows, fingerprint):
    project = shared._validate(rows, fingerprint)
    _examples(project)
    return project


def _check_tokens(project, tokenizer):
    """Exact inference prefix + target word + EOS + newline. Never cut a conversation."""
    order = prompt.targets(tokenizer, TOPICS)
    _check(order == TOKENS, "The Qwen support word tokens changed.")
    ids = dict(zip(TOPICS, order))
    examples = _examples(project)
    for i, (row, item) in enumerate(zip(project["rows"], examples), 1):
        rendered = tokenizer.apply_chat_template(
            item["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        full = tokenizer.encode(rendered, add_special_tokens=False, truncation=False)
        _check(
            len(full) <= LIMIT,
            f"Training example {i} exceeds 1,024 tokens. Shorten it before training.",
        )
        pre = prompt.prefix(tokenizer, row["text"], TOPICS)
        _check(
            rendered.count(prompt.ASSISTANT) == 1
            and full == pre + [ids[row["label"]], tokenizer.eos_token_id, 198],
            f"Training example {i} does not match the inference prompt.",
        )
    return examples


def _tokenizer(*, weights):
    predict.offline()
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    try:
        folder = Path(
            snapshot_download(
                shared.BASE, revision=shared.REV, local_files_only=True, token=False
            )
        )
        _check(folder.name == shared.REV, "Unexpected Qwen revision.")
        if weights:
            predict.verified_model(folder)
        else:
            for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
                _check(
                    predict.digest(folder / name) == predict.WEIGHTS[name],
                    "Unexpected Qwen tokenizer.",
                )
    except OSError as exc:
        raise ValueError(
            "The pinned Qwen3 snapshot is missing from the local cache."
        ) from exc
    return AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False
    )


def _stock(repo):
    _check(
        shared._git(repo, "rev-parse", shared.PIN + "^{tree}").decode().strip()
        == shared.TREE
        and _sha(shared._git(repo, "show", shared.PIN + ":" + TRAINER)) == SFT,
        "Use the pinned stock Halo SFT source.",
    )


def _receipt(project, adapter):
    return dict(
        mode="word-sft",
        fingerprint=project["fingerprint"],
        labels=project["labels"],
        n=len(project["rows"]),
        dataset_sha256=_sha(_bytes(_examples(project))),
        halo=shared.PIN,
        stock=SFT,
        model=shared.BASE,
        revision=shared.REV,
        sources=FILES,
        seed=17,
        steps=STEPS,
        thinking=False,
        labelTokens=TOKENS,
        files={name: predict.digest(_file(adapter / name)) for name in shared.ADAPTER},
    )


def _stage(folder, examples):
    import yaml
    from datasets import Dataset, DatasetDict, load_from_disk
    from trl import SFTConfig
    from halo.configs.sft import SFTScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.entrypoints.run_setup import _validate_output_dir

    ds = folder / "dataset"
    DatasetDict(train=Dataset.from_list(examples)).save_to_disk(
        str(ds), num_shards={"train": 1}
    )
    data = load_from_disk(str(ds))
    _check(
        set(data) == {"train"} and list(data["train"]) == examples,
        "Training rows changed.",
    )
    cfg = yaml.safe_load(_source("recipe.yaml"))
    cfg.update(dataset=str(ds), output_dir=str(folder / "out"))
    args, train, base, _ = HaloArgumentParser(
        (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    ).parse_dict(cfg)
    _validate_output_dir(train.output_dir)
    _check(
        base.model_name_or_path == shared.BASE
        and base.model_revision == shared.REV
        and base.use_peft
        and train.max_steps == STEPS
        and train.save_steps == STEPS
        and train.seed == 17
        and train.max_length == LIMIT
        and train.per_device_train_batch_size == 4
        and train.gradient_accumulation_steps == 1
        and train.eval_strategy.value == "no"
        and not train.do_eval
        and not train.packing
        and not args.test_size
        and args.train_on_completions_only
        and args.conversation_field == "messages"
        and cfg["assistant_message_template"] == prompt.ASSISTANT
        and not cfg["interleaved_thinking"]
        and not cfg["push_to_hub"],
        "Unexpected Halo SFT recipe.",
    )
    path = folder / "sft.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _fit(repo):
    _check(
        sys.platform == "linux", "Word training requires a dedicated Linux CUDA host."
    )
    os.umask(0o077)
    folder = Path.cwd()
    project = shared._project(folder / "project.json")
    _examples(project)
    _stock(repo)
    src = folder / "halo"
    src.mkdir()
    (folder / "data").mkdir()
    with tarfile.open(
        fileobj=io.BytesIO(shared._git(repo, "archive", shared.PIN))
    ) as archive:
        archive.extractall(src, filter="data")
    _check(predict.digest(src / TRAINER) == SFT, "Unexpected Halo SFT script.")
    os.environ["PYTHONPATH"] = str(src)
    sys.path.insert(0, str(src))
    predict.offline()
    import torch

    _check(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Select a single CUDA GPU.",
    )
    free, total = torch.cuda.mem_get_info()
    _check(total - free < 2000 * 1024**2, "CUDA device is already busy.")
    examples = _check_tokens(project, _tokenizer(weights=True))
    recipe = _stage(folder, examples)
    subprocess.run(
        [
            str(Path(sys.executable).with_name("halo")),
            "launch",
            "sft",
            str(recipe),
            "--nproc",
            "1",
        ],
        cwd=src,
        check=True,
        stdin=subprocess.DEVNULL,
    )
    checkpoint = folder / "out" / f"checkpoint-{STEPS}"
    _check(
        _read(checkpoint / "trainer_state.json").get("global_step") == STEPS,
        "Incomplete SFT checkpoint.",
    )
    adapter = folder / "adapter"
    adapter.mkdir()
    for name in shared.ADAPTER:
        shutil.copyfile(_file(checkpoint / name), adapter / name)
    words_model.verify_words(adapter)
    _write(folder / "receipt.json", _receipt(project, adapter))


README = f"""Studio support-topic training with Halo and {shared.BASE}

This private ZIP contains only the selected training conversations and the local runner.
Extract on a private disk. Keep the project, output and training log local.

Use python -B word_project.py --check to verify the input fingerprint, topics and source hashes.
Use python -B word_project.py --check-tokens to check all complete prompts on CPU with the cached
Qwen tokenizer and Transformers. The training process always runs this check before launching Halo.

On a dedicated Linux CUDA host with Halo installed in the active Python environment, have
Halo commit {shared.PIN} in the local repository and model revision
{shared.REV} already in the Hugging Face cache. Select one idle CUDA device
with CUDA_VISIBLE_DEVICES (default 0). Explicitly start with

python -B word_project.py --local-halo /absolute/path/to/halo

Stock Halo SFT runs 40 steps at seed 17 with only the selected rows. Each target is one of
account, billing, delivery, refund or technical. Thinking is off. Sequences over 1024 tokens
including the whole chat template, target and terminator fail before training. No evaluation
or uploads run. Find the adapter, receipt.json and training.log in runs/word-projects/<id>/.
"""


class WordProjectTraining(shared.ProjectTraining):
    """Use the classification service's root for the GPU lock. Isolate the word jobs."""

    def __init__(self, root: Path, repo: Path | None = None):
        self.shared_root = Path(root).resolve()
        super().__init__(self.shared_root / "word-projects", repo)
        if self.ready:
            try:
                _stock(self.repo)
            except (OSError, ValueError, subprocess.SubprocessError):
                self.ready = False

    def kit(self, rows, fingerprint):
        project = _validate(rows, fingerprint)
        files = {
            "README.md": README.encode(),
            "project.json": _bytes(project),
            "word_project.py": Path(__file__).read_bytes(),
            "project_train.py": _file(HERE / "project_train.py").read_bytes(),
            **{"words/" + name: _source(name) for name in FILES},
        }
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            for name, data in files.items():
                info = zipfile.ZipInfo(name)
                info.external_attr = 0o100600 << 16
                z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        return out.getvalue()

    def start(self, rows, fingerprint):
        project = _validate(rows, fingerprint)
        _check(
            self.ready and self.repo is not None and sys.platform == "linux",
            "Word training needs a dedicated Linux CUDA host with pinned Halo. Download the training kit instead.",
        )
        for name in FILES:
            _source(name)
        self.shared_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = (self.shared_root / "training.lock").open("a+")
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("A project training job is already running.") from None
            job = uuid.uuid4().hex
            folder = self.root / job
            env = shared._environment(folder)
            self.root.mkdir(mode=0o700, exist_ok=True)
            folder.mkdir(mode=0o700)
            _write(folder / "project.json", project)
            state = dict(
                id=job,
                status="training",
                fingerprint=fingerprint,
                n=len(rows),
                labels=project["labels"],
            )
            _write(folder / "status.json", state)
            thread = threading.Thread(
                target=self._run,
                args=(folder, state, env, lock),
                name="word-project-" + job,
                daemon=False,
            )
            self._workers[job] = thread
            thread.start()
        except BaseException:
            lock.close()
            raise
        return dict(id=job, status="training")

    def _run(self, folder, state, env, lock):
        with lock:
            try:
                with shared._scratch() as tmp, (folder / "training.log").open("xb") as log:
                    env = dict(env, TMPDIR=tmp)
                    subprocess.run(
                        [
                            sys.executable,
                            "-I",
                            "-B",
                            "-c",
                            "import runpy,sys,pathlib;runpy.run_path(sys.argv[1])['_fit'](pathlib.Path(sys.argv[2]))",
                            str(HERE / "word_project.py"),
                            str(self.repo),
                        ],
                        cwd=folder,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        pass_fds=(lock.fileno(),),
                        check=True,
                    )
                self._verify(folder, state)
                state.update(status="finished")
            except Exception:
                state.update(
                    status="failed",
                    error="Word training failed. Check the private training.log on the GPU host.",
                )
            _write(folder / "status.json", state)

    @staticmethod
    def _verify(folder, state):
        for name in FILES:
            _source(name)
        project = shared._project(folder / "project.json")
        adapter = folder / "adapter"
        _check(
            adapter.is_dir()
            and not adapter.is_symlink()
            and {p.name for p in adapter.iterdir()} == set(shared.ADAPTER),
            "Incomplete or changed word adapter.",
        )
        _check(
            state["labels"] == project["labels"]
            and state["fingerprint"] == project["fingerprint"]
            and state["n"] == len(project["rows"])
            and _read(folder / "receipt.json") == _receipt(project, adapter),
            "Word training receipt changed.",
        )
        try:
            words_model.verify_words(adapter)
        except Exception as exc:
            raise ValueError(
                "The Halo word adapter does not match this project."
            ) from exc
        return adapter


def main():
    parser = argparse.ArgumentParser(
        description="Train one private support topic project with stock Halo SFT."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--check-tokens", action="store_true")
    mode.add_argument("--local-halo", type=Path, metavar="PINNED_HALO_REPOSITORY")
    args = parser.parse_args()
    project = shared._project(HERE / "project.json")
    examples = _examples(project)
    if args.check or args.check_tokens:
        if args.check_tokens:
            _check_tokens(project, _tokenizer(weights=False))
            print("Verified all complete prompts and single-token targets.")
        print(
            f"Verified {len(examples)} accepted examples and all five support labels. No training run."
        )
        return
    service = WordProjectTraining(HERE / "runs", args.local_halo)
    job = service.start(project["rows"], project["fingerprint"])["id"]
    print("Training job", job, flush=True)
    service._workers[job].join()
    state = service.status(job)
    _check(state["status"] == "finished", state.get("error", "Training interrupted."))
    print("Verified word adapter", service.resolve(job)[0])


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error))
