"""The GPT-OSS manifest commands share a training launcher that keeps its config out of the training output."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh"


@pytest.mark.parametrize("section", ["run", "finetune"])
def test_training_command_stages_config_beside_output(tmp_path: Path, section: str) -> None:
    manifest = yaml.safe_load((REPO_ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))
    command = manifest[section]["command"]
    root = tmp_path / "check out"
    (root / SCRIPT).parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / SCRIPT, root / SCRIPT)
    output_paths = Path(SCRIPT).with_name("output_paths.py")
    shutil.copy(REPO_ROOT / output_paths, root / output_paths)
    recipe = manifest["finetune"]["recipe"]
    (root / recipe).parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / recipe, root / recipe)
    stubs = """python() {
        if [[ $1 == -c || $1 == - ]]; then
            "$REAL_PYTHON" "$@"
        else
            { printf python; printf '|%s' "$@"; echo; } >> "$STUB_LOG"
        fi
    }
    export -f python"""
    log = tmp_path / "log"
    out_dir = tmp_path / "run dir"
    data_dir = tmp_path / "corpus dir"
    env = {
        "PATH": os.pathsep.join(("/usr/bin", "/bin")),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(tmp_path),
        "REAL_PYTHON": sys.executable,
        "STUB_LOG": str(log),
        "OUT_DIR": str(out_dir),
        "DATA_DIR": str(data_dir),
        "DATASET_REPO": "org/corpus",
    }
    proc = subprocess.run(
        ["bash", "-c", f"{stubs}\n{command}"], cwd=root, env=env, capture_output=True, check=False, timeout=60
    )
    assert (proc.returncode, proc.stdout, proc.stderr) == (0, f"trained adapter: {out_dir}\n".encode(), b"")
    fetch_call, train_call = log.read_text(encoding="utf-8").splitlines()
    fetch = "python -m scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts corpus --repo-id org/corpus"
    assert fetch_call.split("|") == [*fetch.split(), "--out-dir", str(data_dir)]
    python, train, config = train_call.split("|")
    assert (python, train) == ("python", "scripts/training/sft.py")
    run_config = Path(config)
    assert run_config.parent == out_dir.parent
    cfg = yaml.safe_load(run_config.read_text(encoding="utf-8"))
    assert cfg["dataset"] == str(data_dir / "sft_train.jsonl")
    assert cfg["output_dir"] == str(out_dir)
    assert not out_dir.exists() or not any(out_dir.iterdir())

    # Pin the clock so two launches in the same second must still get separate checkpoints.
    env.pop("OUT_DIR")
    env["HALO_DATA_ROOT"] = str(tmp_path)
    fixed_clock = "date() { echo 20261212T000000Z; }; export -f date"
    outputs = []
    for _ in range(2):
        result = subprocess.run(
            ["bash", "-c", f"{stubs}\n{fixed_clock}\n{command}"],
            cwd=root,
            env=env,
            capture_output=True,
            check=True,
            text=True,
            timeout=60,
        )
        chosen = Path(result.stdout.strip().removeprefix("trained adapter: "))
        assert chosen.parent == tmp_path / "datadoctor_gptoss" / "runs"
        assert chosen.name.startswith("g1_sft_r16_ep2-20261212T000000Z-")
        assert Path(f"{chosen}.run_config.yaml").is_file()
        outputs.append(chosen)
    assert outputs[0] != outputs[1]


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
