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
mkdir -p "$OUT"

if [ ! -d "$DATA" ]; then
  "$PY" -B - "$DATA" "$OUT/hf_eval_data" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download

snapshot_download(repo_id=sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], token=False)
PYEOF
  DATA="$OUT/hf_eval_data"
fi

if ! "$PY" -B - "$DATA" "$SPLIT" <<'PYEOF'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
split = sys.argv[2]
win_name = "windows_W2_F4_train_balanced.jsonl" if split == "train" else f"windows_W2_F4_dense_{split}.jsonl"
win_path = root / win_name
if not win_path.is_file():
    sys.exit(2)
for ln in win_path.read_text(encoding="utf-8").splitlines():
    if not ln.strip():
        continue
    row = json.loads(ln)
    for rel in row.get("frames", ()):
        if not (root / rel).is_file():
            sys.exit(1)
sys.exit(0)
PYEOF
then
  PYTHONPATH="$ROOT" "$PY" -B "$here/build_upfall_dataset.py" \
    --ensure-frames-for "$SPLIT" \
    --data-dir "$DATA" \
    --out-dir "$OUT/eval_data" \
    --workers "${WORKERS:-12}" >/dev/null
  DATA="$OUT/eval_data"
fi

if [ -n "${ADAPTER:-}" ] && [ ! -d "$ADAPTER" ] && [ -z "${ADAPTER_REVISION:-}" ]; then
  ADAPTER_REVISION="$("$PY" -B - "$ROOT/competition/submission.yaml" <<'PYEOF'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8")
m = re.search(r'adapter_revision:\s*["\x27]?([0-9a-f]{40})["\x27]?', text)
if m:
    print(m.group(1))
PYEOF
)"
fi

args=(
  --data "$DATA"
  --split "$SPLIT"
  --out "$OUT"
  --seed "$SEED"
)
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
