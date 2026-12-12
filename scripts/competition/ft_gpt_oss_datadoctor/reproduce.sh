#!/usr/bin/env bash
# Run from the checkout root. With `eval`, run the evaluation instead of training.
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
scratch_root="${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/datadoctor_gptoss"

# Keep parallel launches separate even when they share a one-second timestamp.
run_id="$(date -u +%Y%m%dT%H%M%SZ)-$$"

manifest_input() {
    python -c '
import re
import sys

import yaml

key = sys.argv[1]
with open("competition/submission.yaml", encoding="utf-8") as f:
    raw = (yaml.safe_load(f)["finetune"][key] or "").strip()
if key == "dataset":
    raw = re.sub(r"^https?://(?:www\.)?huggingface\.co/datasets/([^/?#]+/[^/?#]+)/?$", r"\1", raw)
print(raw)
' "$1"
}

resolve_output_path() {
    PYTHONPATH=. python -c '
import sys
from pathlib import Path

from scripts.competition.ft_gpt_oss_datadoctor.output_paths import resolve_output_path

name, value = sys.argv[1:]
print(resolve_output_path(Path(value), setting=name, scan_tree=True))
' "$1" "$2"
}

if [[ "${1:-}" == eval ]]; then
    arm="${ARM:-auto}"
    args=(--arm "$arm" --suite "${SUITE:-rb2}")
    case "${ENGINE:-vllm}" in
        vllm)
            if [[ -z "${VLLM_SERVER_URL:-}" ]]; then
                echo 'Set VLLM_SERVER_URL for vLLM evaluation, or set ENGINE=hf for Hugging Face generation.' >&2
                exit 1
            fi
            args+=(--vllm-server-url "$VLLM_SERVER_URL")
            ;;
        hf) ;;
        *)
            echo 'Set ENGINE to vllm or hf.' >&2
            exit 1
            ;;
    esac
    if [[ "$arm" != base && -z "${MODEL:-}" && ! -f artifacts/datadoctor_gptoss/adapter/adapter_config.json ]]; then
        checkpoint="$(manifest_input checkpoint)"
        : "${checkpoint:?set MODEL to the local adapter path or published HF adapter repo ID, or populate finetune.checkpoint}"
    fi
    work_dir="$(resolve_output_path WORK_DIR "${WORK_DIR:-$scratch_root}")"
    out_dir="$(resolve_output_path OUT_DIR "${OUT_DIR:-$scratch_root/eval_out/$run_id}")"
    read -r -a seeds <<< "${SEEDS:-17 29 43}"
    args+=(--seeds "${seeds[@]}" --work-dir "$work_dir" --out-dir "$out_dir")
    PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=. exec python -m scripts.competition.ft_gpt_oss_datadoctor.run_submission_eval "${args[@]}"
fi

dataset_repo="${DATASET_REPO:-$(manifest_input dataset)}"
: "${dataset_repo:?set DATASET_REPO or populate finetune.dataset in competition/submission.yaml}"
data_dir="$(resolve_output_path DATA_DIR "${DATA_DIR:-$scratch_root/corpus}")"
out_dir="$(resolve_output_path OUT_DIR "${OUT_DIR:-$scratch_root/runs/g1_sft_r16_ep2-$run_id}")"
run_cfg="${out_dir}.run_config.yaml"
mkdir -p "$data_dir" "$(dirname "$out_dir")"

PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts corpus --repo-id "$dataset_repo" --out-dir "$data_dir"

python - "$data_dir/sft_train.jsonl" "$out_dir" "$run_cfg" <<'PY'
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

with open("configs/ft_gpt_oss_datadoctor/ft_gpt_oss_20b_datadoctor_1gpu.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["dataset"] = sys.argv[1]
cfg["output_dir"] = sys.argv[2]
config_path = Path(sys.argv[3])
# Replace the launcher-owned config atomically without following an existing symlink.
with NamedTemporaryFile(mode="w", encoding="utf-8", dir=config_path.parent, delete=False) as f:
    try:
        yaml.safe_dump(cfg, f, sort_keys=False)
        f.close()
        os.replace(f.name, config_path)
    finally:
        Path(f.name).unlink(missing_ok=True)
PY

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/training/sft.py "$run_cfg"
printf 'training output: %s\n' "$out_dir"
adapter_dir="$out_dir/checkpoint-264"
if [[ -f "$adapter_dir/adapter_config.json" && -f "$adapter_dir/adapter_model.safetensors" ]]; then
    printf 'trained adapter: %s\n' "$adapter_dir"
fi
