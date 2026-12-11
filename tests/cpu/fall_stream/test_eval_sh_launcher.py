"""Fall-stream eval launcher (scripts/fall_stream/eval.sh, finetune.eval_command): every call makes its own new run dir
with mktemp -d before the decoder install, the caller cannot choose it, and the dirs it hands eval_stream.py are in it.

PY, PIP and date are stubs: PY prints the argv eval.sh hands it, PIP logs its arguments, date prints one fixed stamp
(so two calls build the same name prefix and only mktemp keeps them apart). Nothing is installed or scored.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVAL_SH = ROOT / "scripts" / "fall_stream" / "eval.sh"
STAMP = "20261211T000000Z"


@pytest.fixture
def stubs(tmp_path):
    """The env for one eval.sh call with stub PY/PIP/date and a one-clip data dir; returns (env, pip log path)."""
    data, bin_dir = tmp_path / "data", tmp_path / "bin"
    data.mkdir()
    bin_dir.mkdir()
    (data / "clips.jsonl").write_text('{"clip_id": "c1", "split": "dev"}\n', encoding="utf-8")
    pip_log = tmp_path / "pip.log"
    for name, body in {
        "py": 'printf "%s\\n" "$@"',
        "pip": f'printf "%s\\n" "$*" >> "{pip_log}"',
        "date": f"echo {STAMP}",
    }.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    (tmp_path / "tmp").mkdir()
    env = {k: v for k, v in os.environ.items() if k != "EVAL_OUT"}
    env.update(
        TMPDIR=str(tmp_path / "tmp"),
        PATH=f"{bin_dir}:{env['PATH']}",
        PY=str(bin_dir / "py"),
        PIP=str(bin_dir / "pip"),
        EVAL_DATA=str(data),
        ADAPTER="",
        SEED="42",
    )
    return env, pip_log


def run_eval_sh(env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(EVAL_SH), *args], env=env, capture_output=True, text=True, check=False)


def assert_stopped_before_anything(env: dict, pip_log: Path, r: subprocess.CompletedProcess, why: str) -> None:
    assert r.returncode == 2
    assert why in r.stderr
    assert not pip_log.exists()
    assert not (Path(env["TMPDIR"]) / "halo_fall_stream_eval").exists()


def test_each_call_makes_its_own_run_dir(stubs):
    """Two calls in the same second: two new run dirs, a pip target in each, eval_stream's --out/--work in it, last."""
    env, pip_log = stubs
    runs = []
    for _ in range(2):
        r = run_eval_sh(env, "--splits", "dev")
        assert r.returncode == 0, r.stderr
        run = Path(next(ln for ln in r.stderr.splitlines() if ln.startswith("eval out: ")).removeprefix("eval out: "))
        argv = r.stdout.splitlines()
        assert argv[-4:] == ["--out", str(run / "result"), "--work", str(run / "work")]
        assert argv[argv.index("--splits") + 1] == "dev"
        runs.append(run)
    assert runs[0] != runs[1]
    for run in runs:
        assert run.is_dir() and run.parent == Path(env["TMPDIR"]) / "halo_fall_stream_eval"
        assert (
            run.name.startswith(f"run_base_seed42_{STAMP}_") and len(run.name) == len(f"run_base_seed42_{STAMP}_") + 8
        )
    targets = [ln.split("--target ")[1].split()[0] for ln in pip_log.read_text(encoding="utf-8").splitlines()]
    assert targets == [str(run / "pydeps") for run in runs]


@pytest.mark.parametrize("value", ["", "/shared/run"])
def test_eval_out_is_refused(stubs, value):
    """The caller cannot choose the run dir: EVAL_OUT set (even empty) stops before any dir or install."""
    env, pip_log = stubs
    assert_stopped_before_anything(env, pip_log, run_eval_sh(dict(env, EVAL_OUT=value)), "EVAL_OUT is set")


@pytest.mark.parametrize(
    "args",
    [
        ("--o", "/shared"),
        ("--o=/shared",),
        ("--ou", "/shared"),
        ("--ou=/shared",),
        ("--out", "/shared"),
        ("--out=/shared",),
        ("--work", "/shared"),
        ("--work=/shared",),
    ],
)
def test_run_dirs_cannot_be_passed_through(stubs, args):
    """Every spelling argparse maps to eval_stream's --out or --work (--w/--wo/--wor are ambiguous with --workers)."""
    env, pip_log = stubs
    assert_stopped_before_anything(env, pip_log, run_eval_sh(env, "--splits", "dev", *args), "sets --out and --work")


@pytest.mark.parametrize("seed", ["../../x", "4 2", "abc"])
def test_a_non_integer_seed_stops(stubs, seed):
    """SEED is part of the run dir name: only an integer gets that far."""
    env, pip_log = stubs
    assert_stopped_before_anything(env, pip_log, run_eval_sh(dict(env, SEED=seed)), "SEED must be an integer")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
