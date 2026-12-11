#!/bin/bash
# finetune.eval_command for the Gemma 4 E2B fall entry. Run from the repo root:
#   EVAL_DATA=/data/fall_eval ADAPTER=/ckpt/adapter SEED=42 bash scripts/fall_stream/eval.sh   (ADAPTER= for the base model)
# Every call is cold and self-contained in a new run dir that it makes itself with mktemp -d under
# ${TMPDIR:-/tmp}/halo_fall_stream_eval (run_<base|adapter>_seed<SEED>_<UTC>_<random>, outside the checkout, path on
# stderr as "eval out: <dir>"); the caller cannot choose it (EVAL_OUT set = STOP): 1) the pinned decoder
# (eval_requirements.txt, --require-hashes) into <run>/pydeps, 2) eval_stream.py, results in <run>/result (report.json,
# alerts.jsonl, margins, receipt.json), scratch in <run>/work (frames, pose, the pose-model pin, the model dir). No file
# of another call is read (the base model comes from the HF cache at its pinned commit). Optional: PY (default python3),
# PIP (default "$PY -m pip"), extra args passed through to eval_stream.py except --out/--work (set here, in the run dir).
# CPU threads: OMP/MKL default to the container's CPU quota (cpu_threads.sh); set OMP_NUM_THREADS to override.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
PIP=${PIP:-"$PY -m pip"}
DATA=${EVAL_DATA:?set EVAL_DATA}
test -s "$DATA/clips.jsonl" || { echo "STOP: $DATA/clips.jsonl missing" >&2; exit 2; }
test -z "${EVAL_OUT+set}" || { echo "STOP: EVAL_OUT is set: eval.sh makes its own new run dir (mktemp -d); unset EVAL_OUT" >&2; exit 2; }
[[ "${SEED:-0}" =~ ^-?[0-9]+$ ]] || { echo "STOP: SEED must be an integer, got '${SEED}'" >&2; exit 2; }
for x in "$@"; do  # the run dirs are this call's own: no --out/--work from the caller (argparse prefixes included)
  case "$x" in
    --o | --o=* | --ou | --ou=* | --out | --out=* | --work | --work=*)
      echo "STOP: eval.sh sets --out and --work in its own run dir; drop $x" >&2; exit 2 ;;
  esac
done
tag=base; [ -n "${ADAPTER:-}" ] && tag=adapter
mkdir -p "${TMPDIR:-/tmp}/halo_fall_stream_eval"
RUN=$(mktemp -d "${TMPDIR:-/tmp}/halo_fall_stream_eval/run_${tag}_seed${SEED:-0}_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXXXX")
. "$D/cpu_threads.sh"  # OMP/MKL threads = the container CPU quota unless already set
$PIP install --quiet --no-deps --require-hashes --target "$RUN/pydeps" -r "$D/eval_requirements.txt"
export PYTHONPATH="$RUN/pydeps${PYTHONPATH:+:$PYTHONPATH}"
echo "eval out: $RUN" >&2
exec "$PY" "$D/eval_stream.py" --data "$DATA" --adapter "${ADAPTER:-}" --seed "${SEED:-0}" "$@" \
  --out "$RUN/result" --work "$RUN/work"
