#!/usr/bin/env bash
# ft-gpt-oss DataDoctor: the fine-tuning run as ONE command (competition/submission.yaml run.command). Run from
# the repository root. The two steps are finetune.command's steps, in order; the first failing step stops the run.
# Each run trains into a new directory (OUT_DIR, default the config's output_dir plus a UTC timestamp), so a second
# run does not stop at the trainer's non-empty output_dir check. The eval is finetune.eval_command.
set -euo pipefail
scratch_root="${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/datadoctor_gptoss"
data_dir="${DATA_DIR:-$scratch_root/corpus}"
out_dir="${OUT_DIR:-$scratch_root/runs/g1_sft_r16_ep2-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$data_dir" "$out_dir"

dataset_repo="${DATASET_REPO:-$(python -c '
import re, yaml
raw = (yaml.safe_load(open("competition/submission.yaml"))["finetune"]["dataset"] or "").strip()
m = re.match(r"^https?://(?:www\.)?huggingface\.co/datasets/([^/?#]+/[^/?#]+)/?$", raw)
print(m.group(1) if m else raw)
')}"
: "${dataset_repo:?set DATASET_REPO or populate finetune.dataset in competition/submission.yaml}"

PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts corpus --repo-id "$dataset_repo" --out-dir "$data_dir"

run_cfg="$out_dir/run_config.yaml"
python - "$data_dir/sft_train.jsonl" "$out_dir" "$run_cfg" <<'PY'
import sys, yaml
with open("configs/ft_gpt_oss_datadoctor/ft_gpt_oss_20b_datadoctor_1gpu.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["dataset"] = sys.argv[1]
cfg["output_dir"] = sys.argv[2]
with open(sys.argv[3], "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/training/sft.py "$run_cfg"
echo "trained adapter: $out_dir"
