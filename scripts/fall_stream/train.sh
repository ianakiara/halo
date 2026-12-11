#!/usr/bin/env bash
# run.command: rebuild the training set on this machine and train the S-text W2_F4 adapter with stock Halo sft.py.
#   bash scripts/fall_stream/train.sh [OUT_DIR]      (OUT_DIR must not exist; default: a new $TMPDIR/halo_fall_stream_train_<UTC>_<pid>,
#                                                     outside the checkout; a relative OUT_DIR is taken from the repo root)
# 1. the decoder wheel, hash-pinned (eval_requirements.txt, as eval.sh)
# 2. the 62 public training videos at their pinned HF revisions (configs/train_videos.jsonl: sha256 + size each, no token),
#    decoded by the eval's own decoder (lib/fetch_decode.py -> eval_stream.extract) into OUT/data, every frame in SHA256SUMS:
#    training frames and eval frames come from the same code on the same machine
# 3. pose: the two pose models at their pinned commits (lib/pin.py), then lib/eval_pose.py offline (pose_run cbfc6238,
#    pose_text 2154561c, as ruff-formatted for Halo's lint gate: same output), one pose file per clip
# 4. the model dir: google/gemma-4-E2B 433813a6 + the E2B-it chat template without the user-part trim
#    (configs/chat_template_e2b_it_4adf1574_notrim.jinja) + vision budget 70 (gemma_input budget-dir); its
#    processor_config.json / chat_template.jinja must hash to the eval's (configs/pick_*.json model_dir_sha256)
# 5. training rows (pod_tools sft-rows: configs/windows_W2_F4_train_train.jsonl, prompt p0, mmss_rel, one pose line per
#    frame), span check against Halo's own collator, the yaml from configs/e2b_sft.yaml.tmpl (LoRA r8 alpha 16 on the
#    language-model mlp.down_proj, lr 2e-4, 2 epochs, bs 2 x GA 4, seed SEED)
# 6. stock Halo scripts/training/sft.py, then train-check + the LoRA-target gate. Prints "trained adapter: <dir>".
# Env: PY (default python), PIP (default "$PY -m pip"), SEED (default 42), DEVICE (default cuda), WORKERS (default 8),
# OMP_NUM_THREADS (default: the container CPU quota, cpu_threads.sh).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$PWD
D=$ROOT/scripts/fall_stream
C=$D/configs
LIB=$D/lib
PY=${PY:-python}
PIP=${PIP:-$PY -m pip}
SEED=${SEED:-42}
DEVICE=${DEVICE:-cuda}
OUT=$("$PY" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "${1:-${TMPDIR:-/tmp}/halo_fall_stream_train_$(date -u +%Y%m%dT%H%M%SZ)_$$}")
die() { echo "STOP: $*" >&2; exit 2; }
. "$D/cpu_threads.sh"  # OMP/MKL threads = the container CPU quota unless already set
test ! -e "$OUT" || die "$OUT exists"
grep -q '"split": "sealed"' "$C/clips_train.jsonl" "$C/windows_W2_F4_train_train.jsonl" && die "sealed rows in the training inputs"
mkdir -p "$OUT"
stamp() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/stages.log"; }

stamp "1 decoder wheel"
$PIP install --quiet --no-deps --require-hashes --target "$OUT/pydeps" -r "$D/eval_requirements.txt"

stamp "2 videos -> frames"
PYTHONPATH="$OUT/pydeps" HF_HUB_OFFLINE=0 "$PY" "$LIB/fetch_decode.py" --entry "$D" --pins "$C/train_videos.jsonl" \
  --clips "$C/clips_train.jsonl" --out "$OUT/data" --workers "${WORKERS:-8}"

stamp "3 pose"
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$PY" -I -B "$LIB/pin.py" "$OUT/pose_hf" "$OUT/pose_pin.json"
HF_HOME=$OUT/pose_hf HF_HUB_CACHE=$OUT/pose_hf/hub HUGGINGFACE_HUB_CACHE=$OUT/pose_hf/hub TORCH_HOME=$OUT/pose_hf/torch \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$PY" -I -B "$LIB/eval_pose.py" "$OUT/data/frames" "$C/clips_train.jsonl" "$OUT/pose" --cand vitpose-b-rot --device "$DEVICE"
test "$(find "$OUT/pose" -maxdepth 1 -name '*.json' | wc -l)" -eq "$(grep -c . "$C/clips_train.jsonl")" || die "pose files missing"
PD=$(cd "$OUT/pose" && find . -maxdepth 1 -name '*.json' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64)
echo "pose digest $PD" | tee -a "$OUT/stages.log"

stamp "4 model dir"
"$PY" - "$C" "$LIB" "$OUT" <<'PY'
import hashlib, json, os, subprocess, sys
from pathlib import Path
from huggingface_hub import snapshot_download
c, lib, out = map(Path, sys.argv[1:4])
pick = json.loads((c / "pick_stext_s42_timing.json").read_text())
snap = Path(snapshot_download(pick["model_id"], revision=pick["revision"], allow_patterns=["*.json", "*.safetensors"], token=False))
tmpl, md = out / "models" / "e2b_tmpl", out / "models" / f"e2b_b{pick['budget']}"
tmpl.mkdir(parents=True)
for f in sorted(snap.iterdir()):
    os.symlink(f.resolve(), tmpl / f.name)
(tmpl / "chat_template.jinja").write_bytes((c / pick["chat_template"]).read_bytes())
subprocess.run([sys.executable, str(lib / "gemma_input.py"), "budget-dir", "--src", str(tmpl), "--dst", str(md), "--budget",
                str(pick["budget"])], check=True, stdout=subprocess.DEVNULL)
got = {k: hashlib.sha256((md / k).read_bytes()).hexdigest() for k in pick["model_dir_sha256"]}
if got != pick["model_dir_sha256"]:
    sys.exit(f"STOP: model dir differs from the eval's: {got}")
print(f"model dir {md}: {', '.join(f'{k} {v[:8]}' for k, v in got.items())}")
PY

stamp "5 rows"
cd "$OUT"
WIN=$C/windows_W2_F4_train_train.jsonl
POSE_DIR=$OUT/pose PYTHONPATH="$ROOT" "$PY" "$LIB/pod_tools.py" sft-rows "$LIB" "$OUT/data" "$OUT/sft" p0 mmss_rel "$OUT/data/SHA256SUMS" "$WIN"
POSE_DIR=$OUT/pose PYTHONPATH="$ROOT" "$PY" "$LIB/pod_tools.py" span-check "$LIB" "$ROOT" "$OUT/models/e2b_b70" "$OUT/sft" "$WIN" "$OUT/data" p0 mmss_rel \
  '<turn|>' "$OUT/train_span.json" > "$OUT/span_check.log" 2>&1 || { tail -n 5 "$OUT/span_check.log"; die "span check"; }
PYTHONPATH="$ROOT" "$PY" "$LIB/pod_tools.py" marker "$LIB" p0 "$OUT/marker.json"
MJ=$(cat "$OUT/marker.json")
TARGETS='.*\.language_model\.layers\.\d+\.mlp\.down_proj'
PYTHONPATH="$ROOT" "$PY" "$LIB/pod_tools.py" yaml "$C/e2b_sft.yaml.tmpl" "$OUT/train.yaml" BUDGET=70 LORA_R=8 LORA_ALPHA=16 BS=2 GA=4 EPOCHS=2 \
  LR=2.0e-4 SEED="$SEED" LOGGING_STEPS=5 TARGETS="$TARGETS" MARKER_JSON="$MJ" EOS_JSON='"<turn|>"'

stamp "6 train"
PYTHONPATH="$ROOT" "$PY" -m torch.distributed.run --standalone --nproc_per_node=1 "$ROOT/scripts/training/sft.py" "$OUT/train.yaml"
PYTHONPATH="$ROOT" "$PY" "$LIB/pod_tools.py" train-check "$OUT/runs/adapter" auto "$OUT/train_check.json"
CK=$(ls -d "$OUT/runs/adapter"/checkpoint-* | sort -t- -k2 -n | tail -n 1)
PYTHONPATH="$ROOT" "$PY" "$LIB/pod_tools.py" lora-targets "$CK" "$OUT/lora_targets.json"
PYTHONPATH="$ROOT" "$PY" "$LIB/pod_tools.py" lora-gate "$OUT/lora_targets.json" "$TARGETS"
stamp "done"
echo "trained adapter: $CK"
