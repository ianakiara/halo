#!/usr/bin/env bash
# Reproduces ft-meta training on stock Halo 1.3.1 (zero halo/ edits), writing all outputs outside repo tree.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CDPATH= cd -- "$here/../.."

required_files=(
  "scripts/training/sft.py"
  "scripts/ft_meta_ts_forecast/data_builder.py"
  "configs/ft_meta_ts_forecast/muse_glimmer_30b_ts_lora.yaml"
)
for rel in "${required_files[@]}"; do
  if [ ! -f "$rel" ]; then
    echo "FAIL: missing required ft-meta branch file ($rel). Run from submission branch, not base_commit." >&2
    exit 1
  fi
done

cfg="${CONFIG:-configs/ft_meta_ts_forecast/muse_glimmer_30b_ts_lora_anchored_r64.yaml}"
variant="${TRAIN_VARIANT:-anchored}"
case "$variant" in
  to_self) train_file="train_to_self.jsonl" ;;
  direct) train_file="train_direct.jsonl" ;;
  anchored) train_file="train_anchored.jsonl" ;;
  *)
    echo "FAIL: unsupported TRAIN_VARIANT='$variant' (expected to_self, direct, or anchored)." >&2
    exit 1
    ;;
esac

py="${PYTHON:-python}"
scratch_root="$(mktemp -d "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/ft_meta_repro_${variant}.XXXXXX")"
data_dir="${DATA_DIR:-$scratch_root/data}"
out_dir="${OUT_DIR:-$scratch_root/out}"
mkdir -p "$data_dir" "$out_dir"

if [ ! -f "$data_dir/train_to_self.jsonl" ]; then
  PYTHONPATH=. "$py" -B -m scripts.ft_meta_ts_forecast.data_builder --out-dir "$data_dir" --seed 42 --quiet
fi
if [ "$variant" = "anchored" ] && [ ! -f "$data_dir/train_anchored.jsonl" ]; then
  PYTHONPATH=. "$py" -B -m scripts.ft_meta_ts_forecast.build_anchor_replay --data-dir "$data_dir" --seed 42
fi

train_data="$data_dir/$train_file"
if [ ! -f "$train_data" ]; then
  echo "FAIL: expected training JSONL missing: $train_data" >&2
  exit 1
fi

tmp_cfg_dir="$(mktemp -d "${TMPDIR:-/tmp}/ft_meta_cfg.XXXXXX")"
trap 'rm -rf "${tmp_cfg_dir:-}"' EXIT

run_cfg="$("$py" -B - "$cfg" "$train_data" "$tmp_cfg_dir/config.yaml" <<'PYEOF'
import os
import sys

cfg_path, train_path, out_path = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
try:
    import yaml
    with open(cfg_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data["dataset"] = train_path
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
except ImportError:
    from ruamel.yaml import YAML
    loader = YAML(typ="safe")
    with open(cfg_path, encoding="utf-8") as fh:
        data = loader.load(fh) or {}
    data["dataset"] = train_path
    with open(out_path, "w", encoding="utf-8") as fh:
        loader.dump(data, fh)
print(out_path)
PYEOF
)"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYTHONPATH=. "$py" -B scripts/training/sft.py "$run_cfg" --output_dir="$out_dir" --report_to=none "$@"
echo "ft-meta training complete; artifacts written to: $out_dir"
