#!/usr/bin/env bash
# ft-gpt-oss DataDoctor: the fine-tuning run as ONE command (competition/submission.yaml run.command). Run from
# the repository root. The two steps are finetune.command's steps, in order; the first failing step stops the run.
# Each run trains into a new directory (OUT_DIR, default the config's output_dir plus a UTC timestamp), so a second
# run does not stop at the trainer's non-empty output_dir check. The eval is finetune.eval_command.
set -euo pipefail
out_dir="${OUT_DIR:-artifacts/datadoctor_gptoss/runs/g1_sft_r16_ep2-$(date -u +%Y%m%dT%H%M%SZ)}"
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts corpus --repo-id ${DATASET_REPO:?set HF dataset repo id} --out-dir artifacts/datadoctor_gptoss
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/training/sft.py configs/ft_gpt_oss_datadoctor/ft_gpt_oss_20b_datadoctor_1gpu.yaml --output_dir="$out_dir"
echo "trained adapter: $out_dir"
