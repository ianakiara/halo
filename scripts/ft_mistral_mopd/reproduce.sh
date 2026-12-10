#!/usr/bin/env bash
# ft-mistral MOPD: the whole reproduce run as ONE command (competition/submission.yaml run.command). Run from the
# repository root. The three steps are finetune.command's steps, in order; the first failing step stops the run.
# Each run trains into a new directory (OUT_DIR, default the config's output_dir plus a UTC timestamp), so a second
# run does not stop at the trainer's non-empty output_dir check.
set -euo pipefail
out_dir="${OUT_DIR:-artifacts/ft_mistral_mopd/runs/unified_mopd_bal-$(date -u +%Y%m%dT%H%M%SZ)}"
PYTHONPATH=. python -m scripts.ft_mistral_mopd.corpus_mopd --out-dir data/ft_mistral_mopd
PYTHONPATH=. python -m scripts.ft_mistral_mopd.build_mopd_datasets --train-tasks data/ft_mistral_mopd/train.jsonl --out-dir data/ft_mistral_mopd/mopd
PYTHONPATH=. torchrun --standalone --nproc_per_node=1 scripts/training/distillation/self_distill.py configs/ft_mistral_mopd/ministral3_14b_unified_mopd_bal_opd.yaml --output_dir="$out_dir"
echo "trained adapter: $out_dir"
