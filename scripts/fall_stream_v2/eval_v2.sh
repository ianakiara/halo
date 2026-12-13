#!/usr/bin/env bash
# Cold single-command evaluator wrapper for ft-gemma v2.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$here/../.." && pwd)"
cd "$ROOT"

PY="${PY:-python3}"
DATA="${EVAL_DATA:?set EVAL_DATA to a local eval dir or public HF dataset repo ID}"
SPLIT="${SPLIT:-sealed}"
SEED="${SEED:-42}"
OUT="${EVAL_OUT:-${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/halo_fall_v2_eval_${SPLIT}_s${SEED}_$(date -u +%Y%m%dT%H%M%SZ)_$$}"

args=(
  --data "$DATA"
  --split "$SPLIT"
  --out "$OUT"
  --seed "$SEED"
  --workers "${WORKERS:-12}"
)
if [ -n "${EVAL_DATA_REVISION:-}" ]; then
  args+=(--eval-data-revision "$EVAL_DATA_REVISION")
fi
if [ -n "${ADAPTER:-}" ]; then
  args+=(--adapter "$ADAPTER")
fi
if [ -n "${ADAPTER_REVISION:-}" ]; then
  args+=(--adapter-revision "$ADAPTER_REVISION")
fi
if [ -n "${RULE_JSON:-}" ]; then
  args+=(--rule-json "$RULE_JSON")
elif [ -n "${ADAPTER:-}" ]; then
  args+=(--rule-json "$here/configs/pick_v2_rule.json")
else
  args+=(--rule-json "$here/configs/pick_v2_rule_base.json")
fi
if [ "$SPLIT" = "sealed" ]; then
  args+=(--allow-sealed)
fi

exec "$PY" -B "$here/eval_v2.py" "${args[@]}" "$@"
