#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
scratch_root="${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/ft_nemotron_brick"
export HF_DATASET_REPO="${HF_DATASET_REPO:-}"
if [[ -z "${DATA_DIR:-}" ]]; then
  if [[ -z "${HF_DATASET_REPO//[[:space:]]/}" &&
        -f "data/ft_nemotron_brick/train.jsonl" && -f "data/ft_nemotron_brick/wc_contrastive.jsonl" ]]; then
    DATA_DIR="data/ft_nemotron_brick"
  else
    DATA_DIR="$scratch_root/data"
  fi
fi

# Fall back to the manifest when the dataset repo and local file pair are missing.
if [[ -z "${HF_DATASET_REPO//[[:space:]]/}" && ! ( -f "$DATA_DIR/train.jsonl" && -f "$DATA_DIR/wc_contrastive.jsonl" ) ]]; then
  HF_DATASET_REPO="$(python -c '
import re
from ruamel.yaml import YAML
raw = (YAML(typ="safe").load(open("competition/submission.yaml"))["finetune"]["dataset"] or "").strip()
m = re.match(r"^https?://(?:www\.)?huggingface\.co/datasets/([^/?#]+/[^/?#]+)/?$", raw)
print(m.group(1) if m else raw)
')"
  if [[ -z "$HF_DATASET_REPO" ]]; then
    printf '%s\n' 'Set HF_DATASET_REPO or stage train.jsonl and wc_contrastive.jsonl in DATA_DIR.' >&2
    exit 1
  fi
fi

# Each run trains into a fresh scratch directory outside the checkout so a second run never collides
# with Halo's non-empty output_dir check or dirties the repository worktree.
OUT_DIR="${OUT_DIR:-$scratch_root/runs/run-$(date -u +%Y%m%dT%H%M%SZ)-$$}"

# Pinned dataset SHA-256 digests (override only when testing custom synthetic fixtures).
export TRAIN_SHA256="${TRAIN_SHA256:-a1fa60a5d484eaf82f9ef163b49bfaaca18e50e6ac339adc939fb4df62ac0e9d}"
export WC_CONTRASTIVE_SHA256="${WC_CONTRASTIVE_SHA256:-9e2ea24f4e845ae33d6838d9955928ba6f2b14361cf7dffb8c3a088a1b027433}"

# HF_DATASET_REPO and HF_DATASET_REVISION select the public download when staging from Hugging Face.
scratch=$(mktemp -d "${TMPDIR:-/tmp}/halo-bricks.XXXXXXXX")
config="$scratch/train.yaml"
trap 'rm -f -- "$config"; rmdir -- "$scratch"' EXIT

python - "$DATA_DIR" "$OUT_DIR" "$config" <<'PY'
import hashlib
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ruamel.yaml import YAML

data_dir = Path(sys.argv[1])
train_name = "train.jsonl"
wc_name = "wc_contrastive.jsonl"
files = {wc_name: "WC_CONTRASTIVE_SHA256", train_name: "TRAIN_SHA256"}


def expected_digest(digest_env: str) -> str:
    expected = os.environ.get(digest_env, "").strip().lower()
    if not expected:
        raise SystemExit(f"Missing required SHA-256 pin in environment variable {digest_env}.")
    return expected


def verify_dataset_file(path: Path, digest_env: str) -> str:
    if not path.is_file():
        raise SystemExit(f"Missing dataset file {path}. Set DATA_DIR or stage both files with HF_DATASET_REPO.")
    expected = expected_digest(digest_env)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch for {path} ({digest_env}): {actual} != {expected}")
    return actual


repo_id = (os.environ.get("HF_DATASET_REPO") or "").strip()
active_dir = data_dir
if repo_id:
    from huggingface_hub import hf_hub_download

    pin_tag = f"pinned-{expected_digest('TRAIN_SHA256')[:12]}-{expected_digest('WC_CONTRASTIVE_SHA256')[:12]}"
    pinned_dir = data_dir / pin_tag
    data_dir.mkdir(parents=True, exist_ok=True)
    if not (
        pinned_dir.is_dir()
        and all((pinned_dir / name).is_file() for name in files)
    ):
        with TemporaryDirectory(prefix=".dataset-", dir=data_dir) as directory:
            staging = Path(directory)
            for name, digest_env in files.items():
                cached = hf_hub_download(
                    repo_id=repo_id,
                    filename=name,
                    repo_type="dataset",
                    revision=os.environ.get("HF_DATASET_REVISION") or None,
                    token=False,
                )
                shutil.copyfile(cached, staging / name)
                verify_dataset_file(staging / name, digest_env)
            # Single atomic directory publish so a partial failure can never expose a mixed pair.
            try:
                staging.replace(pinned_dir)
            except OSError:
                if not pinned_dir.is_dir():
                    raise
    for name, digest_env in files.items():
        verify_dataset_file(pinned_dir / name, digest_env)
    active_dir = pinned_dir
else:
    for name, digest_env in files.items():
        verify_dataset_file(data_dir / name, digest_env)

# Halo's YAML-mode CLI cannot override the str | list[str] dataset field.
yaml = YAML(typ="safe")
recipe = Path("examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-sql.yaml")
config = yaml.load(recipe)
config["dataset"] = [str(active_dir / train_name)]
config["bricks_wc_contrastive_path"] = str(active_dir / wc_name)
config["output_dir"] = sys.argv[2]
yaml.dump(config, Path(sys.argv[3]))
PY

PYTHONPATH=. python scripts/training/sft.py "$config"
echo "trained adapter: $OUT_DIR"
