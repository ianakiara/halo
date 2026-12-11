"""gptoss: run.command is the fine-tuning run (reproduce.sh: finetune.command's steps, a new output_dir per run)
and refuses to run outside the submission branch."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh"


def test_reproduce_sh_is_finetune_command_with_a_new_output_dir(tmp_path: Path) -> None:
    manifest = yaml.safe_load((REPO_ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))
    steps = manifest["finetune"]["command"].split(" && ")
    assert len(steps) == 2
    script = (REPO_ROOT / SCRIPT).read_bytes().split(b"\n")
    assert [line for line in script if line and not line.startswith(b"#")] == [
        b"set -euo pipefail",
        b'out_dir="${OUT_DIR:-artifacts/datadoctor_gptoss/runs/g1_sft_r16_ep2-$(date -u +%Y%m%dT%H%M%SZ)}"',
        *(step.encode() for step in steps[:-1]),
        steps[-1].encode() + b' --output_dir="$out_dir"',
        b'echo "trained adapter: $out_dir"',
    ]
    # Run it from a checkout root with a space in its path, the trainer stubbed as a shell function (nothing executed
    # from tmp_path); each call logs its arguments one by one, so a split path shows.
    root = tmp_path / "check out"
    (root / SCRIPT).parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / SCRIPT, root / SCRIPT)
    stubs = 'python() { { printf python; printf \'|%s\' "$@"; echo; } >> "$STUB_LOG"; }; export -f python'
    log, out_dir = tmp_path / "log", tmp_path / "run dir"
    env = {
        "PATH": os.pathsep.join(("/usr/bin", "/bin")),
        "STUB_LOG": str(log),
        "OUT_DIR": str(out_dir),
        "DATASET_REPO": "org/corpus",
    }
    bash = os.path.abspath(shutil.which("bash") or "bash")
    proc = subprocess.run(
        [bash, "-c", f"{stubs}\nbash {SCRIPT}"], cwd=root, env=env, capture_output=True, check=False, timeout=60
    )
    assert (proc.returncode, proc.stdout, proc.stderr) == (0, f"trained adapter: {out_dir}\n".encode(), b"")
    fetch = "python -m scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts corpus --repo-id org/corpus"
    train = "python scripts/training/sft.py configs/ft_gpt_oss_datadoctor/ft_gpt_oss_20b_datadoctor_1gpu.yaml"
    assert log.read_text(encoding="utf-8").splitlines() == [
        "|".join([*fetch.split(), "--out-dir", "artifacts/datadoctor_gptoss"]),
        "|".join([*train.split(), f"--output_dir={out_dir}"]),
    ]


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
