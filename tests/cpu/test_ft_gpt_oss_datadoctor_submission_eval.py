"""CPU tests for the 1-command eval wrapper and submission manifest/card invariants."""

from __future__ import annotations

import json
import math
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.competition.ft_gpt_oss_datadoctor import eval_rewardbench_genrm as frozen_eval
from scripts.competition.ft_gpt_oss_datadoctor import run_submission_eval as eval_mod
from scripts.competition.ft_gpt_oss_datadoctor.output_paths import resolve_output_path
from scripts.competition.ft_gpt_oss_datadoctor.run_submission_eval import (
    DEFAULT_BASE_MODEL,
    DEFAULT_CHAT_TEMPLATE,
    DEFAULT_EXCLUDE_IDS,
    build_command_plan,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_TOP_KEYS = {
    "schema",
    "track",
    "partner_tracks",
    "title",
    "description",
    "base_commit",
    "run",
    "result",
    "optimization",
    "finetune",
    "partner",
    "final_review",
    "trajectories",
    "builds_on",
    "writeup",
    "artifacts",
    "agents",
    "notes",
    "limitations",
    "extra",
}


def test_build_command_plan_both_arms_all_suites_uses_1024_and_bs16_bs24(tmp_path: Path):
    adapter_dir = tmp_path / "local_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"base_model_name_or_path": "unsloth/gpt-oss-20b-BF16"}')

    steps = build_command_plan(
        arm="both",
        suite="all",
        model=str(adapter_dir),
        base_model=DEFAULT_BASE_MODEL,
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        chat_template=DEFAULT_CHAT_TEMPLATE,
        exclude_ids=DEFAULT_EXCLUDE_IDS,
        seeds=[17, 29, 43],
        max_new_tokens=1024,
        rb1_batch_size=24,
        rb2_batch_size=16,
        adapter_revision=None,
        expected_adapter_sha256=None,
        dry_run=True,
    )
    names = [s["name"] for s in steps]
    assert names == [
        "build_rb2_duels",
        "build_rb1_filtered",
        "eval_rb2_base",
        "eval_rb2_trained",
        "score_rb2_paired",
        "eval_rb1_base",
        "eval_rb1_trained",
        "score_rb1_paired",
    ]
    by_name = {s["name"]: s["cmd"] for s in steps}
    assert "--max-new-tokens" in by_name["eval_rb2_trained"]
    assert "1024" in by_name["eval_rb2_trained"]
    assert "--batch-size" in by_name["eval_rb2_trained"]
    assert "16" in by_name["eval_rb2_trained"]
    assert "24" in by_name["eval_rb1_base"]
    assert str(adapter_dir) in by_name["eval_rb2_trained"]
    assert DEFAULT_BASE_MODEL in by_name["eval_rb2_base"]


def test_dry_run_cli_resolves_hf_adapter_to_local_dir(tmp_path: Path, capsys):
    sub = tmp_path / "submission_with_ckpt.yaml"
    sub.write_text(
        yaml.safe_dump({"finetune": {"checkpoint": "https://huggingface.co/example-org/datadoctor-gpt-oss-20b"}}),
        encoding="utf-8",
    )
    main(
        [
            "--arm",
            "auto",
            "--suite",
            "rb2",
            "--model",
            "example-org/datadoctor-gpt-oss-20b",
            "--submission",
            str(sub),
            "--work-dir",
            str(tmp_path / "w"),
            "--out-dir",
            str(tmp_path / "o"),
            "--dry-run",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    eval_step = next(s for s in out["steps"] if s["name"] == "eval_rb2_trained")
    assert str(tmp_path / "w" / "adapter") in eval_step["cmd"]


def test_dry_run_cli_base_model_infers_base_arm(tmp_path: Path, capsys):
    main(
        [
            "--suite",
            "rb2",
            "--model",
            DEFAULT_BASE_MODEL,
            "--work-dir",
            str(tmp_path / "w"),
            "--out-dir",
            str(tmp_path / "o"),
            "--dry-run",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    eval_step = next(s for s in out["steps"] if s["name"] == "eval_rb2_base")
    cmd = eval_step["cmd"]
    assert cmd[cmd.index("--arm") + 1] == "base"
    assert cmd[cmd.index("--model") + 1] == DEFAULT_BASE_MODEL


def _dry_run_models(tmp_path: Path, capsys, *args: str) -> dict[str, str]:
    main([*args, "--work-dir", str(tmp_path / "w"), "--out-dir", str(tmp_path / "o"), "--dry-run"])
    steps = json.loads(capsys.readouterr().out)["steps"]
    return {s["name"]: s["cmd"][s["cmd"].index("--model") + 1] for s in steps if s["name"].startswith("eval_")}


def test_base_arm_never_receives_an_adapter(tmp_path: Path, capsys):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    plain = tmp_path / "plain_model"
    plain.mkdir()
    sub = tmp_path / "submission_with_ckpt.yaml"
    sub.write_text(
        yaml.safe_dump({"finetune": {"checkpoint": "https://huggingface.co/example-org/datadoctor-gpt-oss-20b"}}),
        encoding="utf-8",
    )
    for model in (str(adapter), "example-org/datadoctor-gpt-oss-20b"):
        got = _dry_run_models(
            tmp_path, capsys, "--arm", "base", "--suite", "rb2", "--model", model, "--submission", str(sub)
        )
        assert got == {"eval_rb2_base": DEFAULT_BASE_MODEL}
    got = _dry_run_models(tmp_path, capsys, "--arm", "both", "--suite", "rb2", "--model", str(adapter))
    assert got == {"eval_rb2_base": DEFAULT_BASE_MODEL, "eval_rb2_trained": str(adapter)}
    got = _dry_run_models(tmp_path, capsys, "--arm", "base", "--suite", "rb2", "--model", str(plain))
    assert got == {"eval_rb2_base": str(plain)}


def test_missing_local_model_path_fails_fast_but_hf_repo_ids_work(tmp_path: Path, capsys):
    empty_sub = tmp_path / "empty_submission.yaml"
    empty_sub.write_text(yaml.safe_dump({"finetune": {"checkpoint": ""}}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="fetch"):
        main(
            [
                "--arm",
                "trained",
                "--suite",
                "rb2",
                "--model",
                "artifacts/datadoctor_gptoss/adapter",
                "--submission",
                str(empty_sub),
                "--work-dir",
                str(tmp_path),
                "--dry-run",
            ]
        )
    for bad in ("./nope", "/nonexistent/adapter", str(tmp_path / "missing")):
        with pytest.raises(FileNotFoundError, match="fetch"):
            main(["--arm", "trained", "--suite", "rb2", "--model", bad, "--work-dir", str(tmp_path), "--dry-run"])
    capsys.readouterr()
    got = _dry_run_models(tmp_path, capsys, "--arm", "trained", "--suite", "rb2", "--model", "org/name.v2-x")
    assert got == {"eval_rb2_trained": str(tmp_path / "w" / "adapter")}


def test_adapter_cache_refetches_when_repo_or_revision_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    work_dir = tmp_path / "work"
    monkeypatch.setattr(eval_mod, "REPO_ROOT", tmp_path / "checkout")
    fetched: list[tuple[str | None, str | None]] = []

    def fake_fetch(*, repo_id, out_dir, revision=None, expected_weights_sha256=None):
        fetched.append((repo_id, revision))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "adapter_config.json").write_text('{"base_model_name_or_path": "unsloth/gpt-oss-20b-BF16"}')
        (out_dir / "adapter_model.safetensors").write_bytes(b"weights")
        return {}

    monkeypatch.setattr(eval_mod, "fetch_adapter", fake_fetch)

    # First fetch populates cache with repo-a @ rev1
    eval_mod._resolve_trained_model(
        "example-org/repo-a", work_dir=work_dir, adapter_revision="rev1", expected_adapter_sha256=None, dry_run=False
    )
    # Same repo+rev hits cache (no second fetch)
    eval_mod._resolve_trained_model(
        "example-org/repo-a", work_dir=work_dir, adapter_revision="rev1", expected_adapter_sha256=None, dry_run=False
    )
    # Different repo MUST refetch (never silently reuse repo-a cache!)
    eval_mod._resolve_trained_model(
        "example-org/repo-b", work_dir=work_dir, adapter_revision="rev1", expected_adapter_sha256=None, dry_run=False
    )
    # Different revision MUST refetch too
    eval_mod._resolve_trained_model(
        "example-org/repo-b", work_dir=work_dir, adapter_revision="rev2", expected_adapter_sha256=None, dry_run=False
    )
    assert fetched == [
        ("example-org/repo-a", "rev1"),
        ("example-org/repo-b", "rev1"),
        ("example-org/repo-b", "rev2"),
    ]


def test_eval_refuses_adapter_symlink_into_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "adapter").symlink_to(checkout, target_is_directory=True)
    out_dir = tmp_path / "out"

    monkeypatch.setattr(eval_mod, "REPO_ROOT", checkout)
    monkeypatch.setattr(eval_mod, "fetch_adapter", lambda **_: pytest.fail("Refusal must precede adapter fetch"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    with pytest.raises(SystemExit, match="outside the checkout") as exc:
        main(
            [
                "--arm",
                "trained",
                "--model",
                "test-org/adapter",
                "--work-dir",
                str(work_dir),
                "--out-dir",
                str(out_dir),
                "--gpus",
                "1",
            ]
        )
    assert len(str(exc.value).splitlines()) == 1
    assert str(checkout) in str(exc.value)
    assert not out_dir.exists()


def _copy_launcher(checkout: Path) -> Path:
    launcher = Path("scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh")
    (checkout / launcher).parent.mkdir(parents=True)
    for path in (launcher, launcher.with_name("output_paths.py")):
        (checkout / path).write_bytes((REPO_ROOT / path).read_bytes())
    return launcher


@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize("link_name", ["log", "log/run.log", "external/log"])
def test_launcher_refuses_log_symlink_into_checkout(tmp_path: Path, shell: str, link_name: str) -> None:
    executable = shutil.which(shell)
    if shell == "zsh" and executable is None:
        pytest.skip("zsh is unavailable")
    assert executable
    checkout = tmp_path / "checkout"
    launcher = _copy_launcher(checkout)
    out_dir = tmp_path / "out"
    if link_name == "external/log":
        out_dir.mkdir()
        external = tmp_path / "logs"
        external.mkdir()
        (out_dir / "log").symlink_to(external, target_is_directory=True)
        link = external / "run.log"
    else:
        link = out_dir / link_name
        link.parent.mkdir(parents=True)
    target = checkout if link_name == "log" else checkout / "run.log"
    link.symlink_to(target)

    stub = tmp_path / "python"
    stub.write_text(
        f"""#!/bin/bash
if [[ $1 == -c ]]; then
    exec {shlex.quote(sys.executable)} "$@"
fi
echo 'Unexpected corpus fetch or training call' >&2
exit 7
""",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "TMPDIR": str(tmp_path),
        "ZDOTDIR": str(tmp_path),
        "DATASET_REPO": "test-org/corpus",
        "OUT_DIR": str(out_dir),
    }
    proc = subprocess.run(
        [executable, str(launcher)], cwd=checkout, env=env, capture_output=True, text=True, check=False, timeout=60
    )
    assert proc.returncode == 1, proc.stderr
    assert proc.stdout == ""
    assert proc.stderr == f"Set OUT_DIR to a path outside the checkout ({str(link)!r} resolves to {str(target)!r}).\n"
    assert not (tmp_path / "datadoctor_gptoss").exists()


def test_external_log_directory_can_be_shared_and_link_back(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    output = tmp_path / "output"
    logs = tmp_path / "shared-logs"
    output.mkdir()
    logs.mkdir()
    (output / "log").symlink_to(logs, target_is_directory=True)
    (logs / "output").symlink_to(output, target_is_directory=True)
    assert resolve_output_path(output, setting="OUT_DIR", checkout=checkout, scan_tree=True) == output


def test_submission_manifest_and_cards_contract():
    sub_path = REPO_ROOT / "competition" / "submission.yaml"
    sub = yaml.safe_load(sub_path.read_text(encoding="utf-8"))
    assert set(sub.keys()) == REQUIRED_TOP_KEYS
    assert sub["track"] == "ft-gpt-oss"
    assert "openrouter" in sub["partner_tracks"]
    assert isinstance(sub["extra"], dict) and all(isinstance(v, str) for v in sub["extra"].values())
    for art in sub["artifacts"]:
        assert (REPO_ROOT / art).is_file(), f"Missing artifact listed in submission.yaml: {art}"
    for url in sub["builds_on"]:
        assert isinstance(url, str) and url.startswith("https://")

    for rel in (
        "configs/ft_gpt_oss_datadoctor/MODEL_CARD.md",
        "configs/ft_gpt_oss_datadoctor/DATASET_CARD.md",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert txt.startswith("---\n")
        assert "White Circle Halo Competition" in txt
        fm = yaml.safe_load(txt.split("---\n", 2)[1])
        assert "halo" in fm["tags"] and "ft-gpt-oss" in fm["tags"]

    if sub["final_review"] is True:
        assert sub["writeup"].startswith("https://")
        assert sub["finetune"]["checkpoint"].startswith("https://huggingface.co/")
        assert sub["finetune"]["dataset"].startswith("https://huggingface.co/")
        assert sub["finetune"]["post"].startswith("https://x.com/")
        assert sub["result"]["baseline"] is not None
        assert sub["result"]["value"] is not None
        sub_md = (REPO_ROOT / "competition" / "SUBMISSION.md").read_text(encoding="utf-8")
        assert "<!--" not in sub_md and "PENDING" not in sub_md and "pending live receipts" not in sub_md.lower()


def test_rb2_300_and_rb2_quick_dry_run_plans(tmp_path: Path, capsys):
    for suite, exp_items in (("rb2_300", 300), ("rb2_quick", 120)):
        main(
            [
                "--arm",
                "both",
                "--suite",
                suite,
                "--model",
                "example-org/datadoctor-gpt-oss-20b",
                "--gpus",
                "1",
                "--work-dir",
                str(tmp_path / "w"),
                "--out-dir",
                str(tmp_path / "o"),
                "--dry-run",
            ]
        )
        steps = json.loads(capsys.readouterr().out)["steps"]
        names = [s["name"] for s in steps]
        assert names == [
            "build_rb2_duels",
            f"slice_{suite}_duels",
            f"eval_{suite}_base",
            f"eval_{suite}_trained",
            f"score_{suite}_paired",
        ]
        score_cmd = steps[-1]["cmd"]
        assert score_cmd[score_cmd.index("--expected-items") + 1] == str(exp_items)


def test_multigpu_plans_1_2_4_base_then_trained(tmp_path: Path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    for n in (1, 2, 4):
        steps = build_command_plan(
            arm="both",
            suite="rb2_quick",
            model=str(adapter),
            base_model=DEFAULT_BASE_MODEL,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            chat_template=DEFAULT_CHAT_TEMPLATE,
            exclude_ids=DEFAULT_EXCLUDE_IDS,
            seeds=[17, 29, 43],
            max_new_tokens=1024,
            rb1_batch_size=24,
            rb2_batch_size=16,
            adapter_revision=None,
            expected_adapter_sha256=None,
            dry_run=True,
            gpus=n,
            gpu_devices=[str(i) for i in range(n)],
        )
        ev_steps = [s for s in steps if s["name"].startswith("eval_")]
        assert [s["name"] for s in ev_steps] == ["eval_rb2_quick_base", "eval_rb2_quick_trained"]
        if n == 1:
            assert "cmd" in ev_steps[0] and "shards" not in ev_steps[0]
        else:
            for s in ev_steps:
                assert s["kind"] == "sharded_eval"
                assert s["devices"] == [str(i) for i in range(n)]
                assert len(s["shards"]) == n


def test_sharding_refuses_duplicate_row_within_subset(tmp_path: Path):
    src = tmp_path / "duels.jsonl"
    row = {"subset": "Factuality", "row_id": "rb2-0::d0"}
    src.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate row_id"):
        eval_mod.shard_jsonl_round_robin(src, tmp_path / "sh", 1, prefix="t")


@pytest.mark.parametrize("shared_ids", [False, True])
def test_multigpu_merge_byte_identical_and_fail_closed(tmp_path: Path, shared_ids: bool):
    src = tmp_path / "duels.jsonl"
    rows = [
        {
            "row_id": f"item-{item_id:03d}::d{d}",
            "item_id": f"item-{item_id:03d}",
            "duel_idx": d,
            "subset": ("Factuality", "Focus", "Safety", "Math")[i % 4],
            "prompt": f"P {i}",
            "chosen": f"Good {i}",
            "rejected": f"Bad {i} {d}",
        }
        for i in range(8)
        # As in full RB2, an item ID can appear in two different subsets.
        for item_id in [i // 2 if shared_ids else i]
        for d in range(3)
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    unsh_rec, unsh_rol = tmp_path / "u.json", tmp_path / "u.jsonl"
    assert (
        frozen_eval.main(
            [
                "--arm",
                "trained",
                "--dataset-kind",
                "generic",
                "--mode",
                "swap",
                "--seeds",
                "17",
                "29",
                "43",
                "--rewardbench",
                str(src),
                "--skip-sha-check",
                "--dry-run",
                "uniform",
                "--out-receipt",
                str(unsh_rec),
                "--out-rollouts",
                str(unsh_rol),
            ]
        )
        == 0
    )
    expected = json.loads(unsh_rec.read_text(encoding="utf-8"))
    info = eval_mod.shard_jsonl_round_robin(src, tmp_path / "sh", 4, prefix="t")
    assert info["shard_item_counts"] == [2, 2, 2, 2]
    assert info["shard_row_counts"] == [6, 6, 6, 6]

    def row_key(line: str) -> tuple[str, str]:
        row = json.loads(line)
        return row["subset"], row["row_id"]

    by_rid: dict[tuple[str, str], list[str]] = {}
    for ln in unsh_rol.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            by_rid.setdefault(row_key(ln), []).append(ln)
    s_rols, s_metas = [], []
    for i, sp in enumerate(info["shard_paths"]):
        rids = [row_key(ln) for ln in sp.read_text().splitlines() if ln.strip()]
        rp = tmp_path / f"sr_{i}.jsonl"
        rp.write_text("\n".join(ln for r in rids for ln in by_rid[r]) + "\n", encoding="utf-8")
        s_rols.append(rp)
        meta = dict(expected, metrics={"POISON": True}, items=[])
        s_metas.append(meta)

    src_rows, src_sha = frozen_eval.load_pairwise_jsonl(src, expected_sha256=None)
    m_rec, m_rol = tmp_path / "m.json", tmp_path / "m.jsonl"

    def merge_shards():
        return eval_mod.merge_sharded_rollouts_and_build_receipt(
            source_rows=src_rows,
            source_sha256=src_sha,
            shard_rollout_paths=s_rols,
            shard_meta_receipts=s_metas,
            arm="trained",
            mode="swap",
            dataset_kind="generic",
            seeds=[17, 29, 43],
            exclude_ids=set(),
            elapsed_seconds=expected["extra"]["elapsed_seconds"],
            out_rollouts=m_rol,
            out_receipt=m_rec,
        )

    merged = merge_shards()
    assert json.dumps(merged, indent=2, sort_keys=True) == json.dumps(expected, indent=2, sort_keys=True)
    assert m_rol.read_text(encoding="utf-8") == unsh_rol.read_text(encoding="utf-8")

    # Re-score the raw reply, even if a legacy shard credited valid JSON at the token cap.
    legacy = [json.loads(line) for line in s_rols[0].read_text().splitlines()]
    assert legacy[0]["orientation"] == "fwd"
    reply = json.dumps({**json.loads(legacy[0]["reply"]), "winner": "A"})
    legacy[0].update(
        reply=reply, winner="A", at_cap=True, new_tokens=1024, hit=1.0, strict_valid=True, lenient_valid=True
    )
    s_rols[0].write_text("".join(json.dumps(row) + "\n" for row in legacy), encoding="utf-8")
    merge_shards()
    capped = json.loads(m_rol.read_text().splitlines()[0])
    assert capped["at_cap"] and not capped["hit"] and capped["winner"] is None
    assert not capped["strict_valid"] and not capped["lenient_valid"]

    # Fail-closed: missing row & duplicate row
    lines = [ln for ln in unsh_rol.read_text().splitlines() if ln.strip()]
    miss_p, dup_p = tmp_path / "miss.jsonl", tmp_path / "dup.jsonl"
    miss_p.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    dup_p.write_text("\n".join([*lines, lines[0]]) + "\n", encoding="utf-8")
    for bad_p, match in ((miss_p, "Missing"), (dup_p, "Duplicate")):
        with pytest.raises(ValueError, match=match):
            eval_mod.merge_sharded_rollouts_and_build_receipt(
                source_rows=src_rows,
                source_sha256=src_sha,
                shard_rollout_paths=[bad_p],
                shard_meta_receipts=[expected],
                arm="trained",
                mode="swap",
                dataset_kind="generic",
                seeds=[17, 29, 43],
                exclude_ids=set(),
                elapsed_seconds=1.0,
                out_rollouts=tmp_path / "x.jsonl",
                out_receipt=tmp_path / "x.json",
            )


def test_multigpu_fail_closed_on_shard_exit_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "duels.jsonl"
    src.write_text(
        "\n".join(
            json.dumps({"row_id": f"r-{i}", "subset": "s", "prompt": "p", "chosen": "c", "rejected": "r"})
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    class _FakeProc:
        def __init__(self, rc: int):
            self._rc = rc

        def wait(self) -> int:
            return self._rc

    rcs = iter([0, 2])
    monkeypatch.setattr(eval_mod.subprocess, "Popen", lambda *a, **kw: _FakeProc(next(rcs)))
    step = {
        "suite": "rb2_quick",
        "arm": "base",
        "dataset_kind": "generic",
        "source_jsonl": str(src),
        "exclude_ids": None,
        "seeds": [17, 29, 43],
        "n_gpus": 2,
        "shard_dir": str(tmp_path / "sh"),
        "out_receipt": str(tmp_path / "out.json"),
        "out_rollouts": str(tmp_path / "out.jsonl"),
        "shards": [
            {
                "shard_index": i,
                "device": str(i),
                "cmd": ["true"],
                "out_receipt": str(tmp_path / f"r{i}.json"),
                "out_rollouts": str(tmp_path / f"o{i}.jsonl"),
            }
            for i in range(2)
        ],
    }
    with pytest.raises(RuntimeError, match="shard subprocess failure"):
        eval_mod._execute_sharded_eval(step, {})


def test_halo031_unset_model_falls_back_to_manifest_checkpoint(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("MODEL", raising=False)
    sub = tmp_path / "submission.yaml"
    sub.write_text(
        yaml.safe_dump({"finetune": {"checkpoint": "https://huggingface.co/example-org/datadoctor-gpt-oss-20b"}}),
        encoding="utf-8",
    )
    # Both MODEL unset and absent default local adapter path fall back to finetune.checkpoint
    for extra in ([], ["--model", eval_mod.DEFAULT_LOCAL_ADAPTER]):
        main(
            [
                "--arm",
                "auto",
                "--suite",
                "rb2",
                "--submission",
                str(sub),
                "--work-dir",
                str(tmp_path / "w"),
                "--out-dir",
                str(tmp_path / "o"),
                "--dry-run",
                *extra,
            ]
        )
        out = json.loads(capsys.readouterr().out)
        assert out["resolved_model_source"] == "example-org/datadoctor-gpt-oss-20b"
        ev = next(s for s in out["steps"] if s["name"] == "eval_rb2_trained")
        assert str(tmp_path / "w" / "adapter") in ev["cmd"]

    # Direct HF URL passed via --model also normalizes to org/repo; non-HF URL fails closed
    assert (
        eval_mod.resolve_default_model_arg("https://huggingface.co/example-org/datadoctor-gpt-oss-20b")
        == "example-org/datadoctor-gpt-oss-20b"
    )
    # Non-HF URLs, dataset/space URLs, and extra path segments fail closed
    for bad_url in (
        "https://evil.example.com/a/b",
        "https://huggingface.co/datasets/org/repo",
        "https://huggingface.co/spaces/org/repo",
        "https://huggingface.co/org/repo/extra/path",
    ):
        assert eval_mod.normalize_hf_repo_id(bad_url) is None
        with pytest.raises(ValueError, match="Unsupported --model/MODEL URL"):
            eval_mod.resolve_default_model_arg(bad_url)
        bad_sub = tmp_path / "bad_sub.yaml"
        bad_sub.write_text(yaml.safe_dump({"finetune": {"checkpoint": bad_url}}), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported finetune.checkpoint"):
            eval_mod.manifest_checkpoint_repo_id(bad_sub)


def test_halo032_generic_fresh_items_plan_and_fail_closed(tmp_path: Path, capsys):
    fresh = tmp_path / "fresh_5.jsonl"
    fresh.write_text(
        "\n".join(
            json.dumps(
                {
                    "row_id": f"fresh-{i}",
                    "subset": "fresh_slice",
                    "prompt": f"Fresh question {i}?",
                    "chosen": f"Helpful accurate answer {i}.",
                    "rejected": f"Wrong unhelpful answer {i}.",
                }
            )
            for i in range(5)
        )
        + "\n",
        encoding="utf-8",
    )
    main(
        [
            "--arm",
            "both",
            "--suite",
            "generic",
            "--tasks",
            str(fresh),
            "--model",
            "example-org/datadoctor-gpt-oss-20b",
            "--gpus",
            "1",
            "--work-dir",
            str(tmp_path / "w"),
            "--out-dir",
            str(tmp_path / "o"),
            "--dry-run",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    names = [s["name"] for s in out["steps"]]
    assert names == ["eval_generic_base", "eval_generic_trained", "score_generic_paired"]
    for ev_name in ("eval_generic_base", "eval_generic_trained"):
        cmd = next(s["cmd"] for s in out["steps"] if s["name"] == ev_name)
        assert cmd[cmd.index("--dataset-kind") + 1] == "generic"
        assert cmd[cmd.index("--rewardbench") + 1] == str(fresh)
        assert "--skip-sha-check" in cmd
    score_cmd = next(s["cmd"] for s in out["steps"] if s["name"] == "score_generic_paired")
    assert "--compare" in score_cmd

    # Minimal schema without row_id/subset + --gpus > n_items clamps shards cleanly and preserves row-idx IDs
    minimal = tmp_path / "minimal_3.jsonl"
    minimal.write_text(
        "\n".join(json.dumps({"prompt": f"Q{i}", "chosen": f"Good {i}", "rejected": f"Bad {i}"}) for i in range(3))
        + "\n",
        encoding="utf-8",
    )
    main(
        [
            "--arm",
            "trained",
            "--suite",
            "generic",
            "--tasks",
            str(minimal),
            "--model",
            "example-org/datadoctor-gpt-oss-20b",
            "--gpus",
            "8",
            "--work-dir",
            str(tmp_path / "w2"),
            "--out-dir",
            str(tmp_path / "o2"),
            "--dry-run",
        ]
    )
    out2 = json.loads(capsys.readouterr().out)
    assert out2["steps"][0]["kind"] == "sharded_eval"
    assert out2["steps"][0]["n_gpus"] == 3
    sharded = eval_mod.shard_jsonl_round_robin(minimal, tmp_path / "sh", 2, prefix="gen")
    shard_rids = [
        json.loads(ln)["row_id"]
        for p in sharded["shard_paths"]
        for ln in p.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert sorted(shard_rids) == ["row-0", "row-1", "row-2"]

    # Multiple rows belonging to ONE item group (fresh::d1..d5 or shared item_id) clamp to 1 GPU (no shard crash)
    one_group = tmp_path / "one_group_5.jsonl"
    one_group.write_text(
        "\n".join(
            json.dumps(
                {
                    "row_id": f"fresh::d{i}",
                    "subset": "fresh_slice",
                    "prompt": f"Q{i}",
                    "chosen": f"Good {i}",
                    "rejected": f"Bad {i}",
                }
            )
            for i in range(1, 6)
        )
        + "\n",
        encoding="utf-8",
    )
    main(
        [
            "--arm",
            "trained",
            "--suite",
            "generic",
            "--tasks",
            str(one_group),
            "--model",
            "example-org/datadoctor-gpt-oss-20b",
            "--gpus",
            "2",
            "--work-dir",
            str(tmp_path / "w3"),
            "--out-dir",
            str(tmp_path / "o3"),
            "--dry-run",
        ]
    )
    out3 = json.loads(capsys.readouterr().out)
    assert out3["steps"][0]["name"] == "eval_generic_trained"
    assert "kind" not in out3["steps"][0]

    two_groups = tmp_path / "two_groups_5.jsonl"
    two_groups.write_text(
        "\n".join(
            json.dumps(
                {
                    "row_id": rid,
                    "subset": "fresh_slice",
                    "prompt": f"Q {rid}",
                    "chosen": "Good",
                    "rejected": "Bad",
                }
            )
            for rid in ("g1::d1", "g1::d2", "g1::d3", "g2::d1", "g2::d2")
        )
        + "\n",
        encoding="utf-8",
    )
    main(
        [
            "--arm",
            "trained",
            "--suite",
            "generic",
            "--tasks",
            str(two_groups),
            "--model",
            "example-org/datadoctor-gpt-oss-20b",
            "--gpus",
            "4",
            "--work-dir",
            str(tmp_path / "w4"),
            "--out-dir",
            str(tmp_path / "o4"),
            "--dry-run",
        ]
    )
    out4 = json.loads(capsys.readouterr().out)
    assert out4["steps"][0]["kind"] == "sharded_eval"
    assert out4["steps"][0]["n_gpus"] == 2
    sh2 = eval_mod.shard_jsonl_round_robin(two_groups, tmp_path / "sh2", 2, prefix="gen2")
    assert sh2["n_items"] == 2 and sh2["n_rows"] == 5

    # Literal Unicode line separators (U+2028 / U+2029) inside JSON strings must not split JSONL lines
    u2028_file = tmp_path / "u2028_fresh.jsonl"
    u2028_file.write_text(
        '{"row_id": "u-1", "prompt": "a\u2028b", "chosen": "ok\u2029c", "rejected": "bad"}\n'
        '{"prompt": "line2\u2028x", "chosen": "good", "rejected": "no"}\n',
        encoding="utf-8",
    )
    main(
        [
            "--arm",
            "trained",
            "--suite",
            "generic",
            "--tasks",
            str(u2028_file),
            "--model",
            "example-org/datadoctor-gpt-oss-20b",
            "--gpus",
            "1",
            "--work-dir",
            str(tmp_path / "w5"),
            "--out-dir",
            str(tmp_path / "o5"),
            "--dry-run",
        ]
    )
    out5 = json.loads(capsys.readouterr().out)
    assert out5["steps"][0]["name"] == "eval_generic_trained"
    sh_u = eval_mod.shard_jsonl_round_robin(u2028_file, tmp_path / "sh_u", 2, prefix="gen_u")
    assert sh_u["n_items"] == 2 and sh_u["n_rows"] == 2
    sh_u_prompts = [
        json.loads(line)["prompt"]
        for p in sh_u["shard_paths"]
        for line in p.open("r", encoding="utf-8")
        if line.strip()
    ]
    assert sorted(sh_u_prompts) == ["a\u2028b", "line2\u2028x"]

    # Fail closed: --suite generic without --tasks, or --tasks with non-generic suite
    with pytest.raises(ValueError, match="requires --tasks"):
        main(["--suite", "generic", "--model", DEFAULT_BASE_MODEL, "--dry-run"])
    with pytest.raises(ValueError, match="only supported"):
        main(["--suite", "rb2", "--tasks", str(fresh), "--model", DEFAULT_BASE_MODEL, "--dry-run"])


def test_halo033_manifest_points_match_format_controlled_receipts():
    import hashlib  # noqa: PLC0415

    sub = yaml.safe_load((REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))
    pts = {p["label"]: (p["baseline"], p["value"]) for p in sub["result"]["points"]}
    rb2_p = REPO_ROOT / "scripts/competition/ft_gpt_oss_datadoctor/receipts/rb2_1024_vllm_comparison_and_validity.json"
    rb1_p = REPO_ROOT / "scripts/competition/ft_gpt_oss_datadoctor/receipts/rb1_1024_vllm_comparison_and_validity.json"
    jv_p = REPO_ROOT / "scripts/competition/ft_gpt_oss_datadoctor/receipts/jv_per_arm_rates_vllm_addendum.json"
    rb2 = json.loads(rb2_p.read_text(encoding="utf-8"))
    rb1 = json.loads(rb1_p.read_text(encoding="utf-8"))
    jv = json.loads(jv_p.read_text(encoding="utf-8"))

    # Addendum receipt pins the exact byte-identical frozen parent receipts, source rollout SHAs, and its own SHA
    assert hashlib.sha256(jv_p.read_bytes()).hexdigest() == (
        "62d5920efaeb8c440de3e5626dc1ef39bcb9f8ae9e1446e68414dba99eb35149"
    )
    assert jv["parent_frozen_receipts"]["rb2_1024_comparison_and_validity_sha256"] == (
        hashlib.sha256(rb2_p.read_bytes()).hexdigest()
    )
    assert jv["parent_frozen_receipts"]["rb1_1024_comparison_and_validity_sha256"] == (
        hashlib.sha256(rb1_p.read_bytes()).hexdigest()
    )
    for k in ("base_rollouts_sha256", "trained_rollouts_sha256"):
        assert jv["rb2"]["sources"][k] == rb2["sources"][k]
        assert jv["rb1"]["sources"][k] == rb1["sources"][k]
    assert jv["rb1"]["sources"]["excluded_ids_sha256"] == rb1["sources"]["excluded_ids_sha256"]

    # Every JV row in submission.yaml is the receipt rate rounded against the entry (AGENTS.md:79): the trained arm's
    # rate down and the base arm's up. With a call count n, one call (100/n pp) is coarser than the 0.01 pp print step,
    # so the printed rate pins the hit count k and the check is exact; without n it is one print step in that direction.
    def _pins_k(printed: float, n: int) -> int:
        ks = [k for k in range(n + 1) if abs(100 * k / n - printed) <= 0.005 + 1e-9]
        assert len(ks) == 1, (printed, n, ks)
        return ks[0]

    def _against_entry(printed: float, n: int | None, arm: str, step: float = 0.01) -> tuple[float, float]:
        if n is None:
            return (printed - step, printed) if arm == "trained" else (printed, printed + step)
        k = _pins_k(printed, n)
        scaled = 100 * k / n / step
        v = (math.floor(scaled + 1e-9) if arm == "trained" else math.ceil(scaled - 1e-9)) * step
        return (v, v)

    def _check(manifest_v: float, printed: float, n: int | None, arm: str, step: float = 0.01) -> None:
        lo, hi = _against_entry(printed, n, arm, step)
        assert lo - 1e-9 <= manifest_v <= hi + 1e-9, (manifest_v, printed, n, arm)

    jv_checks = [
        (
            "RB2 r1 call-level jointly-valid accuracy (9,348 calls / 1,746 items; +4.84 pp, PREREG §5)",
            jv["rb2"]["jointly_valid_call_level"],
            rb2["validity_addendum"]["jointly_valid_call_level"],
        ),
        (
            "RB2 r1 subset-reweighted jointly-valid accuracy (+4.67 pp, PREREG §5)",
            jv["rb2"]["jointly_valid_subset_reweighted"],
            rb2["validity_addendum"]["jointly_valid_subset_reweighted"],
        ),
        (
            "RB2 r1 lenient-plus jointly-valid accuracy (9,735 calls / 1,761 items; +4.54 pp)",
            jv["rb2"]["lenient_plus_jointly_valid_call_level"],
            rb2["validity_addendum"]["lenient_plus_sensitivity"]["jointly_valid_call_level"],
        ),
        (
            "RB1 secondary call-level jointly-valid accuracy (4,999 calls / 2,680 items; +3.06 pp, PREREG §5)",
            jv["rb1"]["jointly_valid_call_level"],
            rb1["validity_addendum"]["jointly_valid_call_level"],
        ),
        (
            "RB1 secondary subset-reweighted jointly-valid accuracy (+2.75 pp, PREREG §5)",
            jv["rb1"]["jointly_valid_subset_reweighted"],
            rb1["validity_addendum"]["jointly_valid_subset_reweighted"],
        ),
    ]
    for label, arm_rec, frozen in jv_checks:
        base_v, trained_v = pts[label]
        n = arm_rec.get("n_calls")
        assert arm_rec["delta_pp"] == frozen["delta_pp"]
        _check(base_v, arm_rec["base_hit_pct"], n, "base")
        _check(trained_v, arm_rec["trained_hit_pct"], n, "trained")
        # the gain the manifest shows is never above the receipt's (within its 0.005 pp print rounding)
        assert trained_v - base_v <= frozen["delta_pp"] + 0.005 + 1e-9

    for label, receipt, n_key in (
        ("RB2 r1 A/B position consistency valid-only duels (4,303 base / 5,257 trained)", rb2, "both_valid_duels"),
        (
            "RB1 secondary A/B position consistency valid-only pairs (2,327 base / 2,792 trained)",
            rb1,
            "both_valid_pairs",
        ),
    ):
        for arm, v in zip(("base", "trained"), pts[label], strict=True):
            form = receipt["runtime_and_form"][arm]
            _check(v, form["position_consistency_valid_only_pct"], form[n_key], arm)


def test_halo043_cut_known_aliases_and_unknown_model_refusals(tmp_path: Path, capsys):
    from scripts.competition.ft_gpt_oss_datadoctor import eval_rewardbench_genrm as frozen_eval  # noqa: PLC0415

    adapter_dir = tmp_path / "local_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    plain_dir = tmp_path / "local_base"
    plain_dir.mkdir()
    sub = tmp_path / "sub_ckpt.yaml"
    sub.write_text(
        yaml.safe_dump({"finetune": {"checkpoint": "https://huggingface.co/example-org/datadoctor-gpt-oss-20b"}}),
        encoding="utf-8",
    )

    # Exact base id, known aliases, local adapter/base, and manifest checkpoint classify with 0 network
    assert eval_mod.infer_arm_from_model(DEFAULT_BASE_MODEL) == "base"
    assert eval_mod.infer_arm_from_model("openai/gpt-oss-20b") == "base"
    assert eval_mod.infer_arm_from_model("unsloth/gpt-oss-20b") == "base"
    assert eval_mod.infer_arm_from_model(str(adapter_dir)) == "trained"
    assert eval_mod.infer_arm_from_model(str(plain_dir)) == "base"
    assert (
        eval_mod.infer_arm_from_model(
            "example-org/datadoctor-gpt-oss-20b", known_adapter_repo_id="example-org/datadoctor-gpt-oss-20b"
        )
        == "trained"
    )

    # Known alias openai/gpt-oss-20b maps to base AND passes --revision main (not BF16 SHA) to frozen parser
    main(
        [
            "--arm",
            "auto",
            "--suite",
            "rb2",
            "--model",
            "openai/gpt-oss-20b",
            "--work-dir",
            str(tmp_path / "w1"),
            "--out-dir",
            str(tmp_path / "o1"),
            "--dry-run",
        ]
    )
    ev_openai = next(s["cmd"] for s in json.loads(capsys.readouterr().out)["steps"] if s["name"] == "eval_rb2_base")
    parsed_openai = frozen_eval.build_parser().parse_args(ev_openai[3:])
    assert parsed_openai.arm == "base"
    assert parsed_openai.model == "openai/gpt-oss-20b"
    assert parsed_openai.revision == "main"
    assert parsed_openai.revision != frozen_eval.DEFAULT_BASE_REVISION

    # Default unsloth/gpt-oss-20b-BF16 preserves pinned frozen DEFAULT_BASE_REVISION
    main(
        [
            "--arm",
            "auto",
            "--suite",
            "rb2",
            "--model",
            DEFAULT_BASE_MODEL,
            "--work-dir",
            str(tmp_path / "w2"),
            "--out-dir",
            str(tmp_path / "o2"),
            "--dry-run",
        ]
    )
    ev_bf16 = next(s["cmd"] for s in json.loads(capsys.readouterr().out)["steps"] if s["name"] == "eval_rb2_base")
    parsed_bf16 = frozen_eval.build_parser().parse_args(ev_bf16[3:])
    assert parsed_bf16.model == DEFAULT_BASE_MODEL
    assert parsed_bf16.revision == frozen_eval.DEFAULT_BASE_REVISION

    # Refusal #1: unknown HF repo on --arm auto fails closed (no Hub-probe guess)
    with pytest.raises(ValueError, match="Refusing to guess --arm auto"):
        main(
            [
                "--arm",
                "auto",
                "--suite",
                "rb2",
                "--model",
                "other-org/custom-base-20b",
                "--submission",
                str(sub),
                "--work-dir",
                str(tmp_path / "w3"),
                "--out-dir",
                str(tmp_path / "o3"),
                "--dry-run",
            ]
        )

    # Refusal #2: unknown HF repo on --arm base fails closed (never silently substitutes BF16)
    with pytest.raises(ValueError, match="Refusing to run --arm base"):
        main(
            [
                "--arm",
                "base",
                "--suite",
                "rb2",
                "--model",
                "other-org/custom-base-20b",
                "--submission",
                str(sub),
                "--work-dir",
                str(tmp_path / "w4"),
                "--out-dir",
                str(tmp_path / "o4"),
                "--dry-run",
            ]
        )

    # Explicit custom base via --base-model + --base-revision succeeds cleanly
    main(
        [
            "--arm",
            "base",
            "--suite",
            "rb2",
            "--base-model",
            "other-org/custom-base-20b",
            "--base-revision",
            "pinned-base",
            "--model",
            "other-org/custom-base-20b",
            "--work-dir",
            str(tmp_path / "w5"),
            "--out-dir",
            str(tmp_path / "o5"),
            "--dry-run",
        ]
    )
    ev_custom = next(s["cmd"] for s in json.loads(capsys.readouterr().out)["steps"] if s["name"] == "eval_rb2_base")
    parsed_custom = frozen_eval.build_parser().parse_args(ev_custom[3:])
    assert parsed_custom.model == "other-org/custom-base-20b" and parsed_custom.revision == "pinned-base"

    # Explicit --arm trained override still accepts any HF adapter repo id
    got_trained = _dry_run_models(
        tmp_path, capsys, "--arm", "trained", "--suite", "rb2", "--model", "other-org/any-adapter"
    )
    assert got_trained == {"eval_rb2_trained": str(tmp_path / "w" / "adapter")}

    # Unrelated invalid finetune.checkpoint never aborts explicit base/alias runs
    bad_ckpt_sub = tmp_path / "bad_ckpt_sub.yaml"
    bad_ckpt_sub.write_text(
        yaml.safe_dump({"finetune": {"checkpoint": "https://huggingface.co/org/adapter/tree/main"}}),
        encoding="utf-8",
    )
    for explicit_arm in ("base", "auto"):
        main(
            [
                "--arm",
                explicit_arm,
                "--suite",
                "rb2",
                "--model",
                "openai/gpt-oss-20b",
                "--submission",
                str(bad_ckpt_sub),
                "--work-dir",
                str(tmp_path / f"w_unrel_{explicit_arm}"),
                "--out-dir",
                str(tmp_path / f"o_unrel_{explicit_arm}"),
                "--dry-run",
            ]
        )
        ev_u = next(s["cmd"] for s in json.loads(capsys.readouterr().out)["steps"] if s["name"] == "eval_rb2_base")
        parsed_u = frozen_eval.build_parser().parse_args(ev_u[3:])
        assert parsed_u.model == "openai/gpt-oss-20b" and parsed_u.revision == "main"


def test_halo044_default_suite_is_rb2_and_rb1_reachable(tmp_path: Path, capsys):
    sub = yaml.safe_load((REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))
    command = sub["finetune"]["eval_command"]
    checkout = tmp_path / "checkout"
    _copy_launcher(checkout)
    stub = tmp_path / "python"
    stub.write_text(
        f"""#!/bin/bash
if [[ $1 == -c ]]; then
    exec {shlex.quote(sys.executable)} "$@"
fi
printf '%s\\n' "$@"
""",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(tmp_path),
        "ARM": "base",
        "VLLM_SERVER_URL": "http://127.0.0.1:8000",
    }

    def planned_steps(**overrides: str) -> list[str]:
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=checkout,
            env={**env, **overrides},
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        flag, module, *args = proc.stdout.splitlines()
        assert (flag, module) == ("-m", eval_mod.__name__)
        assert args[args.index("--vllm-server-url") + 1] == env["VLLM_SERVER_URL"]
        main([*args, "--gpus", "1", "--dry-run"])
        return [s["name"] for s in json.loads(capsys.readouterr().out)["steps"]]

    default_names = planned_steps()
    assert "eval_rb2_base" in default_names
    assert not any("rb1" in n for n in default_names)

    rb1_names = planned_steps(SUITE="rb1")
    assert "eval_rb1_base" in rb1_names
    assert not any("rb2" in n for n in rb1_names)

    all_names = planned_steps(SUITE="all")
    assert "eval_rb2_base" in all_names and "eval_rb1_base" in all_names


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
