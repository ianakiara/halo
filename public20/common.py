"""Shared public inputs. Only an explicit --online allows anonymous Hub requests."""
import hashlib
import json
import os
from pathlib import Path
import re
import time

from prompt import TOPICS

ROOT = Path(__file__).resolve().parent
HALO = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
BASE = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
LABELS = list(TOPICS)
WEIGHTS = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def seconds(start):
    return round(time.monotonic() - start, 6)


def inputs(parser):
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--online", action="store_true", help="Allow anonymous fetches from public HF repos")
    mode.add_argument("--cached", action="store_true", help="Use only the local Hugging Face cache")
    parser.add_argument("--parquet", type=Path, help="Use this exact pinned public train file")


def configure(online):
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_DATASETS_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
                      PYTHONDONTWRITEBYTECODE="1", WANDB_MODE="disabled")
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[key] = "0" if online else "1"


def offline():
    configure(False)


def fetch(repo, revision, filename, online, *, kind="model"):
    require(bool(re.fullmatch("[0-9a-f]{40}", revision or "")), "Need a full pinned Hub revision")
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo, repo_type=kind, filename=filename, revision=revision,
                                local_files_only=not online, token=False))


def model_snapshot(online, *, tokenizer_only=False, folder=None):
    for filename, expected in WEIGHTS.items():
        if tokenizer_only and filename == "model.safetensors":
            continue
        path = folder.resolve() / filename if folder else fetch(BASE, REV, filename, online)
        require(digest(path) == expected, f"Unexpected {BASE} file {filename}")
    return path.parent


def adapter_path(model, revision, online):
    if model == "base":
        require(revision is None, "The base revision is fixed")
        return None
    if revision is None:
        path = Path(model)
        require(path.is_dir(), "Use a local checkpoint directory or give a public Hub ID with --revision")
        return path.resolve()
    require(bool(re.fullmatch(r"[\w.-]+/[\w.-]+", model)), "Expected an owner/repository Hub ID")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        path = fetch(model, revision, name, online)
    return path.parent
