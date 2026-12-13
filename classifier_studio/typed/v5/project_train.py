"""Private Halo training for one reviewed Studio project. No remote dispatch."""

from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
PILOT = HERE / "pilot"
PIN = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
TREE = "39ea7f105b533f25337fa1b7974cbab54e198577"
STOCK = "2fcd34813e335654ec1c1485018e4c705ef841f7ebbcbb49c56905622544e461"
BASE = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
FIXED = {
    "predict.py": "0ce85b17e7c866eada48f37716a5f263e8cdf082992d8545c6816c07eddfd11f",
    "recipe.yaml": "ca338023ceebb8c5b57c1840b9f7e772349c456cfac4db837b34f90febe33acd",
}
STEPS = 70
ADAPTER = ("adapter_config.json", "adapter_model.safetensors")
TRAINER = "scripts/training/classification.py"


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _bytes(obj):
    try:
        return json.dumps(
            obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except UnicodeError:
        raise ValueError("Use valid UTF-8 text.") from None


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _validate(rows, fingerprint):
    _check(
        type(rows) is list and 2 <= len(rows) <= 1000,
        "Choose 2 to 1,000 accepted training examples.",
    )
    seen = set()
    labels = set()
    pairs = []
    for row in rows:
        _check(
            type(row) is dict and set(row) == {"text", "label"},
            "Only text and label are accepted.",
        )
        text, label = row["text"], row["label"]
        _check(
            isinstance(text, str)
            and text.strip()
            and len(text) <= 16384
            and "\x00" not in text,
            "Use nonempty training text up to 16,384 characters.",
        )
        _check(
            isinstance(label, str)
            and 0 < len(label) <= 64
            and label.isprintable()
            and label == label.strip(),
            "Use trimmed labels up to 64 characters.",
        )
        key = " ".join(text.casefold().split())
        _check(key not in seen, "Remove duplicate conversations before training.")
        seen.add(key)
        labels.add(label)
        pairs.append([text, label])
    _check(
        2 <= len(labels) <= 12,
        "Use 2 to 12 labels, each with at least one accepted example.",
    )
    _check(
        isinstance(fingerprint, str) and fingerprint == _sha(_bytes(pairs)),
        "Accepted training examples changed. Refresh the project.",
    )
    return dict(rows=rows, fingerprint=fingerprint, labels=sorted(labels))


def _file(path):
    _check(
        path.is_file() and not path.is_symlink(),
        "A required project file is missing or changed.",
    )
    return path


def _write(path, obj):
    temp = path.with_suffix(".part")
    with temp.open("xb") as f:
        f.write(_bytes(obj))
    temp.replace(path)


def _read(path):
    try:
        return json.loads(_file(path).read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot read this training job.") from exc


def _project(path):
    doc = _read(path)
    _check(
        isinstance(doc, dict)
        and set(doc) == {"rows", "labels", "fingerprint"}
        and _validate(doc["rows"], doc["fingerprint"]) == doc,
        "Invalid training project.",
    )
    return doc


def _fixed(name):
    data = _file(PILOT / name).read_bytes()
    _check(_sha(data) == FIXED[name], "The pinned Halo recipe or predictor changed.")
    return data


def _predict():
    _fixed("predict.py")
    spec = importlib.util.spec_from_file_location(
        "studio_project_predict", PILOT / "predict.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(PILOT))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(PILOT))
    _check(
        (module.PIN, module.TREE, module.STOCK, module.BASE, module.REV)
        == (PIN, TREE, STOCK, BASE, REV),
        "Unexpected Halo predictor.",
    )
    return module


def _git(repo, *args):
    # Never inspect or execute the operator's working tree.
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        env=dict(
            PATH="/usr/bin:/bin:/usr/local/bin",
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_NO_REPLACE_OBJECTS="1",
            GIT_NO_LAZY_FETCH="1",
            GIT_ALLOW_PROTOCOL="",
            GIT_TERMINAL_PROMPT="0",
        ),
        stderr=subprocess.DEVNULL,
        timeout=120,
    )


def _verify_repo(repo):
    _check(
        _git(repo, "rev-parse", PIN + "^{tree}").decode().strip() == TREE
        and _sha(_git(repo, "show", PIN + ":" + TRAINER)) == STOCK,
        "Use the pinned stock Halo source.",
    )


def _available(repo):
    if repo is None or sys.platform != "linux" or not repo.is_dir():
        return False
    try:
        if not os.access(Path(sys.executable).with_name("halo"), os.X_OK):
            return False
        _verify_repo(repo)
        gpu = subprocess.check_output(
            ["nvidia-smi", "--list-gpus"],
            timeout=10,
            stderr=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin:/usr/local/bin"},
        )
        return bool(gpu.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def _scratch():
    # multiprocess.Manager appends /pymp-XXXXXXXX/listener-XXXXXXXX.
    # A long project path silently breaks AF_UNIX during Halo dataset mapping.
    return tempfile.TemporaryDirectory(dir="/tmp", prefix="halo-")


def _environment(folder):
    cache = os.environ.get("HF_HUB_CACHE") or str(
        Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    )
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    _check(re.fullmatch(r"[0-9]+", device), "Select one CUDA device.")
    # No inherited API keys, general-purpose environment, implicit credentials or uploads.
    return dict(
        PATH=str(Path(sys.executable).parent) + ":/usr/bin:/bin:/usr/local/bin",
        HOME=str(folder),
        LANG="C.UTF-8",
        CUDA_VISIBLE_DEVICES=device,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        HF_HOME=str(folder / "hf"),
        HF_HUB_CACHE=str(Path(cache).expanduser().resolve()),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        WANDB_MODE="disabled",
        DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
        HALO_DATA_ROOT=str(folder / "data"),
        HALO_ROOT=str(folder / "halo"),
        PYTHONHASHSEED="17",
    )


def _fit(repo):
    """Fresh single-GPU process with an explicit environment and a private cwd."""
    _check(sys.platform == "linux", "Training requires a dedicated Linux CUDA host.")
    os.umask(0o077)
    folder = Path.cwd()
    project = _project(folder / "project.json")
    predictor = _predict()
    predictor.offline()
    _verify_repo(repo)
    src = folder / "halo"
    src.mkdir()
    (folder / "data").mkdir()
    with tarfile.open(fileobj=io.BytesIO(_git(repo, "archive", PIN))) as archive:
        archive.extractall(src, filter="data")
    _check(
        predictor.digest(src / TRAINER) == STOCK,
        "Unexpected Halo classification source.",
    )
    os.environ["PYTHONPATH"] = str(src)
    sys.path.insert(0, str(src))

    import torch
    import yaml
    from datasets import Dataset, DatasetDict, load_from_disk
    from huggingface_hub import snapshot_download

    _check(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Select a single CUDA GPU.",
    )
    free, total = torch.cuda.mem_get_info()
    _check(total - free < 2000 * 1024**2, "CUDA device is already busy.")
    snapshot = Path(
        snapshot_download(BASE, revision=REV, local_files_only=True, token=False)
    )
    _check(snapshot.name == REV, "Unexpected cached model revision.")
    predictor.verified_model(snapshot)
    ds = folder / "dataset"
    DatasetDict(train=Dataset.from_list(project["rows"])).save_to_disk(
        str(ds), num_shards={"train": 1}
    )
    data = load_from_disk(str(ds))
    _check(
        set(data) == {"train"} and list(data["train"]) == project["rows"],
        "Training data changed.",
    )
    stock = predictor.stock(src)
    labels = stock.build_label_list(
        {"train": set(stock.labels_in_split(data, "train"))}
    )
    _check(labels == project["labels"], "Stock label order changed.")
    cfg = yaml.safe_load(_fixed("recipe.yaml"))
    cfg.update(dataset=str(ds), output_dir=str(folder / "out"))
    recipe = folder / "train.yaml"
    recipe.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    cli = Path(sys.executable).with_name("halo")
    subprocess.run(
        [str(cli), "launch", "classification", str(recipe), "--nproc", "1"],
        cwd=src,
        check=True,
        stdin=subprocess.DEVNULL,
    )
    checkpoint = folder / "out" / f"checkpoint-{STEPS}"
    _check(
        _read(checkpoint / "trainer_state.json").get("global_step") == STEPS,
        "Incomplete checkpoint.",
    )
    adapter = folder / "adapter"
    adapter.mkdir()
    for name in ADAPTER:
        shutil.copyfile(_file(checkpoint / name), adapter / name)
    predictor.verify_adapter(adapter, labels)
    _write(
        folder / "receipt.json",
        dict(
            fingerprint=project["fingerprint"],
            labels=labels,
            n=len(project["rows"]),
            halo=PIN,
            stock=STOCK,
            model=BASE,
            revision=REV,
            recipe=FIXED["recipe.yaml"],
            seed=17,
            steps=STEPS,
            files={name: predictor.digest(adapter / name) for name in ADAPTER},
        ),
    )


README = f"""Studio project training with Halo and {BASE}

Private training data is included. Extract on a private disk. Keep the ZIP and results local.
Run python -B project_train.py --check to verify the training input and pinned files.
On a dedicated Linux CUDA machine use the Python environment with Halo and its GPU dependencies.
Have Halo commit {PIN} in your local repository.
Cache {BASE} revision {REV} in the Hugging Face hub cache.
Choose a single idle device with CUDA_VISIBLE_DEVICES (default 0). Start explicitly with

python -B project_train.py --local-halo /absolute/path/to/halo

This runs one stock classification job with seed 17, 70 steps and a maximum sequence length
of 1024 tokens. It uses only accepted rows. No evaluation or uploads are performed.
Find adapter/, receipt.json, status.json and the private training.log under runs/<job id>/.
"""


class ProjectTraining:
    def __init__(self, root: Path, repo: Path | None = None):
        self.root = Path(root).resolve()
        self.repo = None if repo is None else Path(repo).resolve()
        self.ready = _available(self.repo)
        self._workers = {}

    def kit(self, rows, fingerprint):
        project = _validate(rows, fingerprint)
        files = {
            "README.md": README.encode(),
            "project.json": _bytes(project),
            "project_train.py": Path(__file__).read_bytes(),
            **{"pilot/" + name: _fixed(name) for name in FIXED},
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
            "Local training needs a dedicated Linux CUDA host with pinned Halo. Download the training kit instead.",
        )
        for name in FIXED:
            _fixed(name)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = (self.root / "training.lock").open("a+")
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("A project training job is already running.") from None
            job = uuid.uuid4().hex
            folder = self.root / job
            env = _environment(folder)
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
                name="project-" + job,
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
                with _scratch() as tmp, (folder / "training.log").open("xb") as log:
                    env = dict(env, TMPDIR=tmp)
                    subprocess.run(
                        [
                            sys.executable,
                            "-I",
                            "-B",
                            "-c",
                            "import runpy,sys,pathlib;runpy.run_path(sys.argv[1])['_fit'](pathlib.Path(sys.argv[2]))",
                            str(HERE / "project_train.py"),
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
                    error="Training failed. Check the private training.log on the GPU host.",
                )
            _write(folder / "status.json", state)

    @staticmethod
    def _verify(folder, state):
        project = _project(folder / "project.json")
        adapter = folder / "adapter"
        _check(
            adapter.is_dir()
            and not adapter.is_symlink()
            and {p.name for p in adapter.iterdir()} == set(ADAPTER),
            "Incomplete or changed adapter.",
        )
        predictor = _predict()
        _check(
            state["labels"] == project["labels"]
            and state["fingerprint"] == project["fingerprint"]
            and state["n"] == len(project["rows"])
            and _read(folder / "receipt.json")
            == dict(
                fingerprint=project["fingerprint"],
                labels=project["labels"],
                n=len(project["rows"]),
                halo=PIN,
                stock=STOCK,
                model=BASE,
                revision=REV,
                recipe=FIXED["recipe.yaml"],
                seed=17,
                steps=STEPS,
                files={
                    name: predictor.digest(_file(adapter / name)) for name in ADAPTER
                },
            ),
            "Training receipt changed.",
        )
        try:
            predictor.verify_adapter(adapter, state["labels"])
        except Exception as exc:
            raise ValueError("The Halo adapter does not match this project.") from exc
        return adapter

    def status(self, jobid):
        _check(
            isinstance(jobid, str) and re.fullmatch("[a-f0-9]{32}", jobid),
            "Invalid training job ID.",
        )
        folder = self.root / jobid
        _check(folder.is_dir() and not folder.is_symlink(), "Unknown training job.")
        state = _read(folder / "status.json")
        _check(
            isinstance(state, dict)
            and state.get("id") == jobid
            and state.get("status") in ("training", "finished", "failed")
            and set(state)
            == {"id", "status", "fingerprint", "labels", "n"}
            | ({"error"} if state["status"] == "failed" else set()),
            "Invalid job status.",
        )
        return state

    def resolve(self, jobid):
        state = self.status(jobid)
        _check(state["status"] == "finished", "This job has no finished adapter.")
        return (
            self._verify(self.root / jobid, state),
            state["labels"],
            state["fingerprint"],
        )


def main():
    parser = argparse.ArgumentParser(
        description="Train the bundled private Studio project on Halo."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--local-halo", type=Path, metavar="PINNED_HALO_REPOSITORY")
    args = parser.parse_args()
    project = _project(HERE / "project.json")
    for name in FIXED:
        _fixed(name)
    if args.check:
        print(
            f"Verified {len(project['rows'])} training examples, {len(project['labels'])} labels. No training run."
        )
        return
    service = ProjectTraining(HERE / "runs", args.local_halo)
    job = service.start(project["rows"], project["fingerprint"])["id"]
    print("Training job", job, flush=True)
    service._workers[job].join()
    state = service.status(job)
    _check(state["status"] == "finished", state.get("error", "Training interrupted."))
    print("Verified project adapter", service.resolve(job)[0])


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error))
