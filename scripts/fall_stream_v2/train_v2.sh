#!/usr/bin/env bash
# Reproduces ft-gemma v2 training on UP-Fall with stock Halo sft.py, writing all outputs outside repo tree.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$here/../.." && pwd)"
cd "$ROOT"

V1="$ROOT/scripts/fall_stream"
V1_CFG="$V1/configs"
V1_LIB="$V1/lib"
V2="$ROOT/scripts/fall_stream_v2"
V2_CFG="$V2/configs"

PY="${PY:-python3}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
PROMPT="${PROMPT:-p0}"
TIME_FORMAT="${TIME_FORMAT:-mmss_rel}"
BUDGET="${BUDGET:-70}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
BS="${BS:-4}"
GA="${GA:-4}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-1.5e-4}"
TARGETS="${TARGETS:-.*\\.language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))}"

scratch_root="${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}"
OUT="${OUT_DIR:-$scratch_root/halo_fall_v2_train_${SEED}_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
DATA_DIR="${DATA_DIR:-$OUT/data}"
mkdir -p "$OUT" "$DATA_DIR"

if [ ! -f "$DATA_DIR/manifest.json" ] || [ ! -f "$DATA_DIR/SHA256SUMS" ]; then
  PYTHONPATH="$ROOT" "$PY" -B "$V2/build_upfall_dataset.py" --out-dir "$DATA_DIR" --seed 42 --workers "${WORKERS:-8}"
fi

POSE_DIR="${POSE_DIR:-$DATA_DIR/pose}"
if [ -n "${POSE_HF:-}" ] && [ -d "$POSE_HF/hub" ]; then
  POSE_HF_DIR="$POSE_HF"
else
  POSE_HF_DIR="$OUT/pose_hf"
  if [ ! -d "$POSE_HF_DIR/hub" ]; then
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$PY" -I -B "$V1_LIB/pin.py" "$POSE_HF_DIR" "$OUT/pose_pin.json"
  fi
fi

HF_HOME="$POSE_HF_DIR" HF_HUB_CACHE="$POSE_HF_DIR/hub" HUGGINGFACE_HUB_CACHE="$POSE_HF_DIR/hub" \
  TORCH_HOME="$POSE_HF_DIR/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="$ROOT" "$PY" -I -B "$V2/pose_sparse.py" \
  --frames "$DATA_DIR/frames" \
  --windows "$DATA_DIR/windows_W2_F4_train_balanced.jsonl" \
  --pose-dir "$POSE_DIR" --splits train --cand vitpose-b-rot --device "$DEVICE"

MODEL_DIR="${MODEL_DIR:-$OUT/models/e2b_b${BUDGET}}"
if [ ! -d "$MODEL_DIR" ]; then
  "$PY" - "$V1_CFG" "$V1_LIB" "$OUT" "$MODEL_DIR" "$BUDGET" <<'PYEOF'
import hashlib, json, os, subprocess, sys
from pathlib import Path
from huggingface_hub import snapshot_download

cfg_dir, lib_dir, out_dir, md_dir, budget = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
pick = json.loads((cfg_dir / "pick_stext_s42_timing.json").read_text())
snap = Path(snapshot_download(pick["model_id"], revision=pick["revision"], allow_patterns=["*.json", "*.safetensors"], token=False))
tmpl = out_dir / "models" / "e2b_tmpl"
tmpl.mkdir(parents=True, exist_ok=True)
for f in sorted(snap.iterdir()):
    dst = tmpl / f.name
    if not dst.exists():
        os.symlink(f.resolve(), dst)
(tmpl / "chat_template.jinja").write_bytes((cfg_dir / pick["chat_template"]).read_bytes())
subprocess.run(
    [sys.executable, str(lib_dir / "gemma_input.py"), "budget-dir", "--src", str(tmpl), "--dst", str(md_dir), "--budget", budget],
    check=True, stdout=subprocess.DEVNULL,
)
got = {k: hashlib.sha256((md_dir / k).read_bytes()).hexdigest() for k in pick["model_dir_sha256"]}
if got != pick["model_dir_sha256"]:
    sys.exit(f"STOP: model dir mismatch: {got}")
PYEOF
fi

cd "$OUT"
WIN="$DATA_DIR/windows_W2_F4_train_balanced.jsonl"
if [ ! -d "$OUT/sft" ]; then
  POSE_DIR="$POSE_DIR" PYTHONPATH="$ROOT" "$PY" "$V1_LIB/pod_tools.py" sft-rows "$V1_LIB" "$DATA_DIR" "$OUT/sft" "$PROMPT" "$TIME_FORMAT" "$DATA_DIR/SHA256SUMS" "$WIN"
fi
POSE_DIR="$POSE_DIR" PYTHONPATH="$ROOT" "$PY" "$V1_LIB/pod_tools.py" span-check "$V1_LIB" "$ROOT" "$MODEL_DIR" "$OUT/sft" "$WIN" "$DATA_DIR" "$PROMPT" "$TIME_FORMAT" '<turn|>' "$OUT/train_span.json" > "$OUT/span_check.log" 2>&1 || { tail -n 10 "$OUT/span_check.log"; exit 2; }
PYTHONPATH="$ROOT" "$PY" "$V1_LIB/pod_tools.py" marker "$V1_LIB" "$PROMPT" "$OUT/marker.json"
MJ="$(cat "$OUT/marker.json")"

cp -r "$V2_CFG/e2b_sft_v2.yaml.tmpl" "$OUT/e2b_sft_v2.yaml.tmpl"
mkdir -p "$OUT/models"
if [ "$MODEL_DIR" != "$OUT/models/e2b_b${BUDGET}" ] && [ ! -e "$OUT/models/e2b_b${BUDGET}" ]; then
  ln -s "$MODEL_DIR" "$OUT/models/e2b_b${BUDGET}"
fi

PYTHONPATH="$ROOT" "$PY" "$V1_LIB/pod_tools.py" yaml "$OUT/e2b_sft_v2.yaml.tmpl" "$OUT/train.yaml" \
  BUDGET="$BUDGET" LORA_R="$LORA_R" LORA_ALPHA="$LORA_ALPHA" BS="$BS" GA="$GA" EPOCHS="$EPOCHS" \
  LR="$LR" SEED="$SEED" LOGGING_STEPS="${LOGGING_STEPS:-5}" TARGETS="$TARGETS" MARKER_JSON="$MJ" EOS_JSON='"<turn|>"'

PYTHONPATH="$ROOT" "$PY" -m torch.distributed.run --standalone --nproc_per_node=1 "$ROOT/scripts/training/sft.py" "$OUT/train.yaml" --report_to=none
PYTHONPATH="$ROOT" "$PY" "$V1_LIB/pod_tools.py" train-check "$OUT/runs/adapter" auto "$OUT/train_check.json"
echo "ft-gemma v2 training complete: $OUT/runs/adapter"
