#!/usr/bin/env bash
# Single competition reproduce command: builds the deterministic MVP dataset and trains into a fresh OUT_DIR.
# Staged path: scripts/ft_inkling_sys1/reproduce.sh (PYTHONPATH=. assumes repo root).
# Defaults to Arm B (Option-KL + JSON CE); override with ARM=A or CONFIG=... as needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CDPATH= cd -- "$here/../.."

required_files=(
  "scripts/training/sft.py"
  "scripts/ft_inkling_sys1/build_mvp_dataset.py"
  "scripts/ft_inkling_sys1/train_option_kl.py"
  "configs/ft_inkling_sys1/inkling2_mini_sys1_sft_naive.yaml"
  "configs/ft_inkling_sys1/inkling2_mini_sys1_kl.yaml"
)
missing=()
for rel in "${required_files[@]}"; do
  [ -f "$rel" ] || missing+=("$rel")
done
if [ "${#missing[@]}" -gt 0 ]; then
  echo "FAIL: missing required ft-inkling branch files (${missing[*]}). Run from the submission branch, not base commit." >&2
  exit 1
fi

arm="${ARM:-B}"
case "$arm" in
  A|a)
    default_cfg="configs/ft_inkling_sys1/inkling2_mini_sys1_sft_naive.yaml"
    train_script="scripts/training/sft.py"
    default_data="arm_a_train.jsonl"
    run_tag="arm_a_sft_naive"
    default_json_repeat=1
    ;;
  B|b)
    default_cfg="configs/ft_inkling_sys1/inkling2_mini_sys1_kl.yaml"
    train_script="scripts/ft_inkling_sys1/train_option_kl.py"
    default_data="arm_b_train.jsonl"
    run_tag="arm_b_option_kl"
    default_json_repeat=2
    ;;
  *)
    echo "FAIL: unsupported ARM='$arm' (expected A or B)." >&2
    exit 1
    ;;
esac

cfg="${CONFIG:-$default_cfg}"
if [ ! -f "$cfg" ]; then
  echo "FAIL: training config not found: $cfg" >&2
  exit 1
fi

py="${PYTHON:-python}"
torchrun_bin="${TORCHRUN:-$(dirname -- "$py")/torchrun}"
if [ ! -x "$torchrun_bin" ]; then
  torchrun_bin="${TORCHRUN:-torchrun}"
fi
scratch_root="$(mktemp -d "${TMPDIR:-/tmp}/ft_inkling_${run_tag}.XXXXXX")"
if [ -n "${DATA_DIR:-}" ]; then
  data_dir="$DATA_DIR"
  if [ "${ALLOW_EXISTING_DATA_DIR:-0}" = "1" ]; then
    mkdir -p "$data_dir"
  else
    mkdir -p "$(dirname -- "$data_dir")"
    if ! mkdir "$data_dir" 2>/dev/null; then
      echo "FAIL: DATA_DIR already exists (refusing concurrent/reused path): $data_dir (set ALLOW_EXISTING_DATA_DIR=1 to override)." >&2
      exit 1
    fi
  fi
else
  data_dir="$scratch_root/data"
  mkdir "$data_dir"
fi

if [ -n "${OUT_DIR:-}" ]; then
  out_dir="$OUT_DIR"
  if [ "${ALLOW_EXISTING_OUT_DIR:-0}" = "1" ]; then
    mkdir -p "$out_dir"
  else
    mkdir -p "$(dirname -- "$out_dir")"
    if ! mkdir "$out_dir" 2>/dev/null; then
      echo "FAIL: OUT_DIR already exists (refusing concurrent/reused path): $out_dir (set ALLOW_EXISTING_OUT_DIR=1 to override)." >&2
      exit 1
    fi
  fi
else
  out_dir="$scratch_root/out"
  mkdir "$out_dir"
fi
nproc="${NPROC_PER_NODE:-1}"

conf_decimals="${CONF_DECIMALS:-2}"
json_repeat="${JSON_CASE_REPEAT:-$default_json_repeat}"
build_args=(
  --out-dir "$data_dir"
  --conf-decimals "$conf_decimals"
  --json-case-repeat "$json_repeat"
  --quiet
)
if [ -n "${TRAIN_PARQUET:-}" ]; then
  build_args+=(--train-parquet "$TRAIN_PARQUET")
fi
if [ -n "${TEST_PARQUET:-}" ]; then
  build_args+=(--test-parquet "$TEST_PARQUET")
fi

PYTHONPATH=. "$py" -B -m scripts.ft_inkling_sys1.build_mvp_dataset "${build_args[@]}"
train_data="${DATASET:-$data_dir/$default_data}"
if [ ! -f "$train_data" ]; then
  echo "FAIL: expected training JSONL missing after build: $train_data" >&2
  exit 1
fi

tmp_cfg_dir="$(mktemp -d "${TMPDIR:-/tmp}/ft_inkling_cfg.XXXXXX")"
trap 'rm -rf "${tmp_cfg_dir:-}"' EXIT
run_cfg="$("$py" -B - "$cfg" "$train_data" "$tmp_cfg_dir/config.yaml" <<'PYEOF'
import os
import sys

cfg_path, train_path, out_path = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
try:
    import yaml  # type: ignore

    with open(cfg_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    cur = data.get("dataset")
    if isinstance(cur, str) and os.path.abspath(cur) == train_path:
        print(cfg_path)
        raise SystemExit(0)
    data["dataset"] = train_path
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
except ImportError:
    from ruamel.yaml import YAML

    yaml_loader = YAML(typ="safe")
    with open(cfg_path, encoding="utf-8") as fh:
        data = yaml_loader.load(fh) or {}
    cur = data.get("dataset")
    if isinstance(cur, str) and os.path.abspath(cur) == train_path:
        print(cfg_path)
        raise SystemExit(0)
    data["dataset"] = train_path
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml_loader.dump(data, fh)
print(out_path)
PYEOF
)"

PYTHONPATH=. "$torchrun_bin" --standalone --nproc_per_node="$nproc" \
  "$train_script" "$run_cfg" --output_dir="$out_dir" "$@"
echo "trained run dir: $out_dir"
case "$arm" in
  B|b) echo "selected adapter checkpoint (step 70): $out_dir/checkpoint-70" ;;
  A|a) echo "arm A adapter checkpoint (step 80): $out_dir/checkpoint-80" ;;
esac
