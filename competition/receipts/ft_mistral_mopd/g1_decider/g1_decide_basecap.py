"""G1 for a track whose first general-500 read used a 2,048-token cap (ft-mistral). Stdlib; reads only.
Same code as the pinned file (sha256 f49779cc0796e575d70dde03279259727d20776d57aee70779986040eb40b809): only
this docstring, one lint comment and the formatting differ; the AST is equal once docstrings are removed.

  python3 -I -B g1_decide_basecap.py --locked L --bare B2048 [RERUN ...] --trained T2048 [RERUN ...]

The pinned decider (general_g1_decide.py 10d7ecee) requires the first read at 1,024. The rule is otherwise cap-agnostic:
R = items capped in either first read, rerun in both arms at the ladder K (4096 / 8192 / 16384), decide on all 500. This
wrapper copies each first-read receipt (max_new_tokens 2048) to a temp file marked 1024 and runs the pinned decider
unchanged; reruns pass through as they are. It refuses any other first cap and prints the mapping, so a verdict always
says it started at 2,048.
"""

# ruff: noqa: T201, SIM115, B905  (stdlib replay tool: prints its verdict; byte-for-byte pinned logic)

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOWED = 2048


def main() -> int:
    args = sys.argv[1:]
    firsts = {args[args.index(f) + 1] for f in ("--bare", "--trained") if f in args and args.index(f) + 1 < len(args)}
    tmp = tempfile.mkdtemp(prefix="g1_basecap_")
    argv, caps = [], set()
    try:
        for a in args:
            if a in firsts:
                r = json.load(open(a, encoding="utf-8"))
                caps.add(r.get("max_new_tokens"))
                if r.get("max_new_tokens") != ALLOWED:
                    print(
                        f"REFUSED: first read {a} has cap {r.get('max_new_tokens')}, this wrapper maps only {ALLOWED}"
                    )
                    return 2
                r["max_new_tokens"] = 1024
                a2 = Path(tmp) / f"{len(argv)}_{Path(a).name}"
                a2.write_text(json.dumps(r), encoding="utf-8")
                a = str(a2)
            argv.append(a)
        decider = Path(__file__).with_name("general_g1_decide.py")
        out = subprocess.run([sys.executable, "-I", "-B", str(decider), *argv], capture_output=True, text=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(
        f"first reads at {sorted(caps)} tokens, given to the pinned decider as its first read (R = items capped at {ALLOWED})"
    )
    sys.stdout.write(out.stdout + out.stderr)
    return out.returncode


if __name__ == "__main__":
    raise SystemExit(main())
