"""Resolve the published files for the submitted run. Check the full scoring input before inference."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import huggingface_hub
import yaml


def load_manifest(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("track") != "ft-meta" or not data.get("extra") or not data.get("finetune"):
        raise ValueError("Expected the ft-meta submission manifest with dataset pins")
    return data


def verify(path: Path, expected: str) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError(f"Missing or malformed sha256 for {path.name}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"{path.name} sha256 mismatch, expected {expected}, got {h.hexdigest()}")
    return path


def locate(manifest: dict, name: str, directory: Path | None = None) -> Path:
    """Locate only. The caller must verify the content digest before use."""
    if name not in {"train_anchored.jsonl", "dev_eval.jsonl", "sealed_eval.jsonl", "conformal_calibration.json"}:
        raise ValueError(f"Unexpected input file {name}")
    train = name == "train_anchored.jsonl"
    repo = manifest["finetune"]["dataset" if train else "eval_data"]
    pins = manifest["extra"]
    rev = pins["train_dataset_revision" if train else "eval_dataset_revision"]
    if not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError(f"Expected full dataset commit for {name}")
    if directory is None:
        path = Path(
            huggingface_hub.hf_hub_download(
                repo_id=repo, repo_type="dataset", filename=name, revision=rev, token=False
            )
        )
    else:
        path = directory / name
    return path


def resolve(manifest: dict, name: str, directory: Path | None = None) -> Path:
    return verify(locate(manifest, name, directory), manifest["extra"][Path(name).stem + "_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Get the exact anchored training file used for the reported adapter.")
    p.add_argument("--submission", type=Path, default=Path("competition/submission.yaml"))
    p.add_argument("--data-dir", type=Path)
    args = p.parse_args()
    print(resolve(load_manifest(args.submission), "train_anchored.jsonl", args.data_dir).absolute())
