#!/usr/bin/env bash
# The one reproduce command behind competition/submission.yaml run.command: regenerates the data and trains.
# It runs the former chained run.command's commands, unchanged and in order, and stops at the first failing
# command (as `&&` did). PYTHONPATH=. refers to the repository root, so it runs from there.
# Usage: bash scripts/ft_nemotron_sql/reproduce.sh
# Each run trains into a new directory (OUT_DIR, default the config's output_dir plus a UTC timestamp), so a second
# run does not stop at the trainer's non-empty output_dir check.
set -euo pipefail
out_dir="${OUT_DIR:-/tmp/ft_nemotron_runs/opd_r1_mid-$(date -u +%Y%m%dT%H%M%SZ)}"
here="$(dirname -- "${BASH_SOURCE[0]}")"
CDPATH= cd -- "$here/../.."

PYTHONPATH=. python -m scripts.ft_nemotron_sql.schemas_and_corpus --out-dir data/ft_nemotron_sql
PYTHONPATH=. python -m scripts.ft_nemotron_sql.build_opd_and_wc_datasets --train-tasks data/ft_nemotron_sql/train.jsonl --out-dir data/ft_nemotron_sql/opd
PYTHONPATH=. torchrun --standalone --nproc_per_node=1 scripts/training/distillation/self_distill.py configs/ft_nemotron_sql/nemotron_3_5_lightning_self_distill_mid_1gpu.yaml --output_dir="$out_dir"
echo "trained adapter: $out_dir"
