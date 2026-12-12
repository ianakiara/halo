"""gptoss: run.command is the fine-tuning run (reproduce.sh: finetune.command's steps, a new output_dir per run)
and refuses to run outside the submission branch."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh"


def test_reproduce_sh_is_finetune_command_with_a_new_output_dir(tmp_path: Path) -> None:
    manifest = yaml.safe_load((REPO_ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))
    steps = manifest["finetune"]["command"].split(" && ")
    assert len(steps) == 2
    script_text = (REPO_ROOT / SCRIPT).read_text(encoding="utf-8")
    assert "set -euo pipefail" in script_text
    assert "scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts corpus" in script_text
    assert "scripts/training/sft.py" in script_text
    # Run it from a checkout root with a space in its path, stubbing fetch/sft while allowing the inline YAML rewrite
    # to run with the real Python interpreter; verify corpus, runtime YAML, and output_dir all stay outside the repo
    # and that out_dir does not exist (remains empty) when sft.py is invoked.
    root = tmp_path / "check out"
    (root / SCRIPT).parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / SCRIPT, root / SCRIPT)
    cfg_rel = Path("configs/ft_gpt_oss_datadoctor/ft_gpt_oss_20b_datadoctor_1gpu.yaml")
    (root / cfg_rel).parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / cfg_rel, root / cfg_rel)
    log, data_dir, out_dir = tmp_path / "log", tmp_path / "data dir", tmp_path / "run dir"
    cfg_dump = tmp_path / "captured_cfg.yaml"
    real_py = os.path.abspath(sys.executable)
    stubs = (
        "python() {\n"
        '  if [ "${1:-}" = "-" ]; then\n'
        '    "$REAL_PY" "$@"\n'
        "    return $?\n"
        "  fi\n"
        '  if [ "${1:-}" = "scripts/training/sft.py" ]; then\n'
        '    if [ -e "$OUT_DIR" ]; then echo "OUT_DIR pre-created!" >&2; return 9; fi\n'
        '    cp "$2" "$CFG_DUMP"\n'
        "  fi\n"
        '  { printf python; printf \'|%s\' "$@"; echo; } >> "$STUB_LOG"\n'
        "}\n"
        "export -f python\n"
    )
    env = {
        "PATH": os.pathsep.join(("/usr/bin", "/bin")),
        "REAL_PY": real_py,
        "STUB_LOG": str(log),
        "CFG_DUMP": str(cfg_dump),
        "DATA_DIR": str(data_dir),
        "OUT_DIR": str(out_dir),
        "DATASET_REPO": "org/corpus",
        "TMPDIR": str(tmp_path),
    }
    bash = os.path.abspath(shutil.which("bash") or "bash")
    proc = subprocess.run(
        [bash, "-c", f"{stubs}\nbash {SCRIPT}"], cwd=root, env=env, capture_output=True, check=False, timeout=60
    )
    assert (proc.returncode, proc.stdout, proc.stderr) == (0, f"trained adapter: {out_dir}\n".encode(), b"")
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0] == "|".join(
        [
            "python",
            "-m",
            "scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts",
            "corpus",
            "--repo-id",
            "org/corpus",
            "--out-dir",
            str(data_dir),
        ]
    )
    sft_parts = lines[1].split("|")
    assert sft_parts[:2] == ["python", "scripts/training/sft.py"]
    run_cfg_path = Path(sft_parts[2])
    assert not run_cfg_path.is_relative_to(root), "runtime config must not be written inside the repository tree"
    assert not run_cfg_path.is_relative_to(out_dir), "runtime config must not be written inside out_dir"
    assert not run_cfg_path.exists(), "temporary runtime config dir was not cleaned up on exit"
    captured = yaml.safe_load(cfg_dump.read_text(encoding="utf-8"))
    assert captured["dataset"] == str(data_dir / "sft_train.jsonl")
    assert captured["output_dir"] == str(out_dir)


# run.command is the fine-tuning run and runs from the submission branch only: without the script (the base commit,
# or not the checkout root) it exits 1 and says so.
REFUSAL_LINE = "run.command must run from the submission branch: scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh not found (run from the checkout root)"
RUN_COMMAND = f"if [ -f scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh ]; then bash scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh; else echo '{REFUSAL_LINE}' >&2; exit 1; fi"


def test_run_command_runs_the_script_and_refuses_without_it(tmp_path: Path) -> None:
    run_command = yaml.safe_load((REPO_ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))["run"][
        "command"
    ]
    assert run_command == RUN_COMMAND
    bash = shutil.which("bash")
    assert bash
    bash = os.path.abspath(bash)

    def run(root: Path, rc: int = 0) -> tuple[int, bytes, bytes]:
        env = {"PATH": os.pathsep.join(("/usr/bin", "/bin")), "STUB_RC": str(rc)}
        proc = subprocess.run(
            [bash, "-c", run_command], cwd=root, env=env, capture_output=True, check=False, timeout=60
        )
        return proc.returncode, proc.stdout, proc.stderr

    head = tmp_path / "head"  # the submission branch: the script runs and its exit status reaches the rerun
    (head / "scripts/competition/ft_gpt_oss_datadoctor").mkdir(parents=True)
    (head / "scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh").write_text(
        'echo ran\nexit "$STUB_RC"\n', encoding="utf-8"
    )
    assert run(head) == (0, b"ran\n", b"")
    assert run(head, rc=7) == (7, b"ran\n", b"")
    refused = (1, b"", REFUSAL_LINE.encode() + b"\n")
    base = tmp_path / "base"  # the base commit: a manifest, no script
    (base / "competition").mkdir(parents=True)
    (base / "competition/submission.yaml").write_text("template\n", encoding="utf-8")
    assert run(base) == refused
    assert run(head / "scripts/competition/ft_gpt_oss_datadoctor") == refused  # not from the checkout root


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
