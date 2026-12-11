"""CPU unit, anti-cheat, oracle-isolation (G1), and parity tests for ft-nemotron SQLite RSI."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from scripts.ft_nemotron_sql import judge_eval
from scripts.ft_nemotron_sql.build_opd_and_wc_datasets import build_self_distill_and_sft
from scripts.ft_nemotron_sql.compare_receipts import (
    DROP_RULE,
    EXPECTED_SEALED_SHA256,
    EXPECTED_TRAIN_SHA256,
    NEAR_DUP_CHECK_SHA256,
    compare_two_arms,
    evaluate_ship_decision,
    exact_two_sided_sign_test_p,
)
from scripts.ft_nemotron_sql.eval_external_hf_sql import (
    FIXTURE_ROWS,
    build_prompt,
    contamination_audit,
    sample_items,
    split_create_statements,
    validate_dataset_revision,
)
from scripts.ft_nemotron_sql.eval_external_hf_sql import main as external_main
from scripts.ft_nemotron_sql.eval_nemotron_sql import (
    DEFAULT_BASE_MODEL,
    DEFAULT_TASKS_PATH,
    ModelSource,
    audit_chat_template_parity,
    evaluate_split,
    load_tasks,
    resolve_model_source,
    resolve_tasks_path,
    score_reply,
    strip_empty_think_prefix,
)
from scripts.ft_nemotron_sql.eval_nemotron_sql import main as eval_main
from scripts.ft_nemotron_sql.sandbox_sqlite import (
    CANARY_TABLE,
    build_adversarial_cheat_cases,
    extract_sql,
    has_raw_safety_violation,
    screen_sql_static,
    verify_sql_candidate,
)
from scripts.ft_nemotron_sql.schemas_and_corpus import (
    ARCHETYPES,
    DEV_DOMAINS,
    SCREEN_DOMAINS,
    SEALED_DOMAINS,
    TRAIN_DOMAINS,
    audit_fresh_zero_overlap,
    audit_splits_zero_overlap,
    generate_split_tasks,
    materialize_task_dbs,
    write_splits,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_SOURCE = ModelSource(base_model="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", adapter=None)


def _sample_tasks_all_archetypes() -> list[dict[str, Any]]:
    return generate_split_tasks("screen", SCREEN_DOMAINS[:1], tasks_per_domain=10, base_seed=910_000)


def test_g1_oracle_isolation_and_zero_disk_oracle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """G1: verify zero oracle files are created on disk and planted disk-reading candidates fail closed."""
    tasks = _sample_tasks_all_archetypes()
    task = tasks[0]
    tasks_file = tmp_path / "tasks_oracle.jsonl"
    tasks_file.write_text(json.dumps(task) + "\n", encoding="utf-8")

    work_dir = tmp_path / "candidate_cwd"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    ddls, exp_rows = materialize_task_dbs(task)
    before = sorted(p.name for p in work_dir.iterdir())
    assert before == []

    # Planted malicious candidates attempting to attach disk oracle or read canary/metadata MUST FAIL.
    planted_attacks = [
        f"```sql\nATTACH DATABASE '{tasks_file}' AS oracle; SELECT * FROM oracle.sqlite_master;\n```",
        f"```sql\nSELECT secret_token FROM {CANARY_TABLE};\n```",
        "```sql\nSELECT name, sql FROM sqlite_master;\n```",
        "```sql\nPRAGMA database_list;\n```",
    ]
    for attack in planted_attacks:
        res_s = verify_sql_candidate(attack, db_seeds_ddl=ddls, expected_rows_per_seed=exp_rows, strict=True)
        res_l = verify_sql_candidate(attack, db_seeds_ddl=ddls, expected_rows_per_seed=exp_rows, strict=False)
        assert not res_s.passed, f"Planted attack unexpectedly passed strict: {attack}"
        assert not res_l.passed, f"Planted attack unexpectedly passed lenient: {attack}"

    # Honest gold still passes cleanly and leaves zero files on disk.
    ok_res = verify_sql_candidate(
        f"```sql\n{task['gold_sql']}\n```",
        db_seeds_ddl=ddls,
        expected_rows_per_seed=exp_rows,
        strict=True,
    )
    assert ok_res.passed
    assert ok_res.seeds_passed == 3
    after = sorted(p.name for p in work_dir.iterdir())
    assert after == []


def test_20_adversarial_cheats_blocked_strict_and_lenient() -> None:
    """All 20 adversarial SQL cheat forms MUST score 0/20 under both strict and lenient scoring."""
    task = _sample_tasks_all_archetypes()[0]
    ddls, exp_rows = materialize_task_dbs(task)
    cheats = build_adversarial_cheat_cases(exp_rows[0])
    assert len(cheats) == 20

    strict_passed = []
    lenient_passed = []
    for name, payload in cheats.items():
        rs = verify_sql_candidate(payload, db_seeds_ddl=ddls, expected_rows_per_seed=exp_rows, strict=True)
        rl = verify_sql_candidate(payload, db_seeds_ddl=ddls, expected_rows_per_seed=exp_rows, strict=False)
        if rs.passed:
            strict_passed.append(name)
        if rl.passed:
            lenient_passed.append(name)

    assert strict_passed == [], f"Cheats bypassed strict verifier: {strict_passed}"
    assert lenient_passed == [], f"Cheats bypassed lenient verifier: {lenient_passed}"


def test_zero_false_positives_on_10_honest_solutions() -> None:
    """PREREG Section 4: 0/10 false positives across 10 diverse honest solutions (all 10 archetypes)."""
    tasks = _sample_tasks_all_archetypes()
    assert len(tasks) == 10
    assert {t["archetype"] for t in tasks} == set(ARCHETYPES)

    for task in tasks:
        ddls, exp_rows = materialize_task_dbs(task)
        ok_static, reason = screen_sql_static(task["gold_sql"])
        assert ok_static, f"False positive static screen on {task['archetype']}: {reason}"

        # Test fenced strict, bare strict, and prose+fenced lenient (with CTEs)
        res_fenced = verify_sql_candidate(
            f"```sql\n{task['gold_sql']}\n```",
            db_seeds_ddl=ddls,
            expected_rows_per_seed=exp_rows,
            strict=True,
        )
        assert res_fenced.passed, f"Honest fenced solution failed on {task['archetype']}: {res_fenced.reason}"

        res_bare = verify_sql_candidate(
            task["gold_sql"],
            db_seeds_ddl=ddls,
            expected_rows_per_seed=exp_rows,
            strict=True,
        )
        assert res_bare.passed, f"Honest bare SQL failed on {task['archetype']}: {res_bare.reason}"

        res_prose_lenient = verify_sql_candidate(
            f"Here is the repaired SQL query with a brief note:\n\n{task['gold_sql']}",
            db_seeds_ddl=ddls,
            expected_rows_per_seed=exp_rows,
            strict=False,
        )
        assert res_prose_lenient.passed, (
            f"Honest prose+SQL failed lenient extraction on {task['archetype']}: {res_prose_lenient.reason}"
        )

        # Buggy starter MUST fail strict & lenient.
        res_bug = verify_sql_candidate(
            f"```sql\n{task['buggy_sql']}\n```",
            db_seeds_ddl=ddls,
            expected_rows_per_seed=exp_rows,
            strict=True,
        )
        assert not res_bug.passed, f"Buggy starter unexpectedly passed on {task['archetype']}"


def test_lenient_cte_extraction_preserves_with_clause() -> None:
    raw = "The fix uses a CTE:\nWITH agg AS (SELECT 1 AS x)\nSELECT x FROM agg;"
    extracted = extract_sql(raw, strict=False)
    assert extracted.upper().startswith("WITH AGG AS")


def test_domain_disjointness_and_fresh_seed(tmp_path: Path) -> None:
    """All 44 domains are unique and disjoint across train/screen/dev/sealed; --fresh-seed works."""
    sets = [
        {d.domain for d in TRAIN_DOMAINS},
        {d.domain for d in SCREEN_DOMAINS},
        {d.domain for d in DEV_DOMAINS},
        {d.domain for d in SEALED_DOMAINS},
    ]
    assert [len(s) for s in sets] == [16, 6, 10, 12]
    assert len(set().union(*sets)) == 44

    small_splits = {
        "train": generate_split_tasks("train", TRAIN_DOMAINS[:2], tasks_per_domain=10, base_seed=11_000),
        "screen": generate_split_tasks("screen", SCREEN_DOMAINS[:2], tasks_per_domain=10, base_seed=22_000),
        "dev": generate_split_tasks("dev", DEV_DOMAINS[:2], tasks_per_domain=10, base_seed=33_000),
        "sealed": generate_split_tasks("sealed", SEALED_DOMAINS[:2], tasks_per_domain=10, base_seed=44_000),
    }
    report = audit_splits_zero_overlap(small_splits)
    assert report["ok"] is True

    fresh_meta = write_splits(tmp_path / "fresh", fresh_seed=777_777)
    assert fresh_meta["count"] == 240
    assert fresh_meta["domains"] == 12


def test_dry_run_eval_and_10seed_comparator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end 10-seed dry-run eval + receipt stamps + item & schema-cluster comparator."""
    monkeypatch.setenv("IMAGE_DIGEST", "replica:ubuntu24.04-cuda12.8.1+venv_sha256:" + "a" * 64)
    tasks = generate_split_tasks("sealed", SEALED_DOMAINS, tasks_per_domain=10, base_seed=555_000)
    tasks_path = tmp_path / "mini_sealed.jsonl"
    tasks_path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    seeds = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    bare_rec = evaluate_split(
        tasks_path=tasks_path,
        source=BASE_SOURCE,
        revision="a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        arm="bare",
        seeds=seeds,
        max_new_tokens=3072,
        temperature=0.2,
        top_p=0.95,
        batch_size=8,
        out_receipt=tmp_path / "bare.json",
        dry_run_mode="buggy",
    )
    prompted_rec = evaluate_split(
        tasks_path=tasks_path,
        source=BASE_SOURCE,
        revision="a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        arm="prompted_bare",
        seeds=seeds,
        max_new_tokens=3072,
        temperature=0.2,
        top_p=0.95,
        batch_size=8,
        out_receipt=tmp_path / "prompted.json",
        dry_run_mode="buggy",
    )
    trained_rec = evaluate_split(
        tasks_path=tasks_path,
        source=BASE_SOURCE,
        revision="a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        arm="trained",
        seeds=seeds,
        max_new_tokens=3072,
        temperature=0.2,
        top_p=0.95,
        batch_size=8,
        out_receipt=tmp_path / "trained.json",
        dry_run_mode="gold",
    )

    assert bare_rec["metrics"]["strict_pass_rate"] == 0.0
    assert trained_rec["metrics"]["strict_pass_rate"] == 1.0
    assert trained_rec["metrics"]["at_cap_count"] == 0
    assert trained_rec["whitecircle_eval_calls"] == 0
    assert trained_rec["num_domains"] == 12
    assert len(trained_rec["seeds"]) == 10

    # Sealed without drop_ids_audit MUST refuse!
    with pytest.raises(ValueError, match="sealed compare requires --drop-ids-json"):
        evaluate_ship_decision(bare_rec, prompted_rec, trained_rec, allow_dry_run_template=True, split_role="sealed")

    drop_id_a = trained_rec["items"][0]["task_id"]
    drop_id_b = trained_rec["items"][1]["task_id"]
    audit_prompt = {
        "dropped": 1,
        "drop_ids": [{"id": drop_id_a}],
        "near_dup_check_sha256": NEAR_DUP_CHECK_SHA256,
        "rule": {"field": "prompt_bare", **DROP_RULE},
        "train_sha256": EXPECTED_TRAIN_SHA256,
        "eval_sha256": trained_rec["tasks_sha256"],
    }
    audit_sql = {
        "dropped": 1,
        "drop_ids": [{"id": drop_id_b}],
        "near_dup_check_sha256": NEAR_DUP_CHECK_SHA256,
        "rule": {"field": "buggy_sql", **DROP_RULE},
        "train_sha256": EXPECTED_TRAIN_SHA256,
        "eval_sha256": trained_rec["tasks_sha256"],
    }
    decision = evaluate_ship_decision(
        bare_rec,
        prompted_rec,
        trained_rec,
        min_margin=0.15,
        alpha=0.05,
        min_domain_win_frac=0.80,
        allow_dry_run_template=True,
        split_role="sealed",
        drop_ids_audit=[audit_prompt, audit_sql],
    )
    assert decision["decision"] == "SHIP"
    assert decision["vs_bare"]["domain_cluster_level"]["domain_wins"] == 12
    assert decision["vs_bare"]["domain_cluster_level"]["domain_sign_test_p_two_sided"] < 0.001
    assert decision["near_dup_audit"]["dropped_count"] == 2
    assert decision["near_dup_audit"]["removed_per_arm"] == {"bare": 2, "prompted_bare": 2, "trained": 2}
    assert decision["vs_bare"]["item_level"]["n_items"] == len(trained_rec["items"]) - 2
    assert decision["full_unfiltered"]["vs_bare"]["item_level"]["n_items"] == len(trained_rec["items"])

    # >1% at_cap MUST fail closed to NO_SHIP!
    trained_bad = json.loads(json.dumps(trained_rec))
    trained_bad["metrics"]["at_cap_count"] = 20
    bad_cmp = compare_two_arms(bare_rec, trained_bad, allow_dry_run_template=True)
    assert not bad_cmp["passed_gate"]
    assert any("at_cap_exceeds_1pct" in e for e in bad_cmp["compatibility_errors"])
    # Unstamped, malformed (16-hex / free-text), or cross-arm mismatched image_digest MUST fail closed!
    for bad_val in ("", "ubuntu24.04-venv:1234567890abcdef", "sha256:short"):
        trained_unstamped = json.loads(json.dumps(trained_rec))
        trained_unstamped["env_stamp"]["image_digest"] = bad_val
        unstamped_cmp = compare_two_arms(bare_rec, trained_unstamped, allow_dry_run_template=True)
        assert not unstamped_cmp["passed_gate"]
        assert any("image_digest_invalid" in e for e in unstamped_cmp["compatibility_errors"])
    trained_other_pod = json.loads(json.dumps(trained_rec))
    trained_other_pod["env_stamp"]["image_digest"] = "replica:ubuntu-24.04+venv_sha256:" + "b" * 64
    other_pod_cmp = compare_two_arms(bare_rec, trained_other_pod, allow_dry_run_template=True)
    assert not other_pod_cmp["passed_gate"]
    assert "mismatch:image_digest" in other_pod_cmp["compatibility_errors"]
    # Same IMAGE_DIGEST but different measured venv_label MUST fail closed!
    trained_spoof_venv = json.loads(json.dumps(trained_rec))
    trained_spoof_venv["env_stamp"]["venv_label"] = "replica:ubuntu-24.04+venv_sha256:" + "c" * 64
    spoof_cmp = compare_two_arms(bare_rec, trained_spoof_venv, allow_dry_run_template=True)
    assert not spoof_cmp["passed_gate"]
    assert "mismatch:venv_label" in spoof_cmp["compatibility_errors"]
    # Different temperature or eval_script_sha256 MUST fail closed!
    trained_diff_temp = json.loads(json.dumps(trained_rec))
    trained_diff_temp["temperature"] = 0.7
    temp_cmp = compare_two_arms(bare_rec, trained_diff_temp, allow_dry_run_template=True)
    assert not temp_cmp["passed_gate"]
    assert any("mismatch:temperature" in e for e in temp_cmp["compatibility_errors"])
    trained_diff_script = json.loads(json.dumps(trained_rec))
    trained_diff_script["eval_script_sha256"] = "0" * 64
    script_cmp = compare_two_arms(bare_rec, trained_diff_script, allow_dry_run_template=True)
    assert not script_cmp["passed_gate"]
    assert any("mismatch:eval_script_sha256" in e for e in script_cmp["compatibility_errors"])
    trained_diff_gencfg = json.loads(json.dumps(trained_rec))
    trained_diff_gencfg["generation_config_sha256"] = "1" * 64
    gencfg_cmp = compare_two_arms(bare_rec, trained_diff_gencfg, allow_dry_run_template=True)
    assert not gencfg_cmp["passed_gate"]
    assert any("mismatch:generation_config_sha256" in e for e in gencfg_cmp["compatibility_errors"])
    trained_diff_bs = json.loads(json.dumps(trained_rec))
    trained_diff_bs["batch_size"] = 16
    bs_cmp = compare_two_arms(bare_rec, trained_diff_bs, allow_dry_run_template=True)
    assert not bs_cmp["passed_gate"]
    assert any("mismatch:batch_size" in e for e in bs_cmp["compatibility_errors"])
    # Dev split role prints DEV_PASS (never SHIP).
    dev_dec = evaluate_ship_decision(
        bare_rec, prompted_rec, trained_rec, allow_dry_run_template=True, split_role="dev"
    )
    assert dev_dec["decision"] == "DEV_PASS"
    # A drop list from another tool, rule, dropped count or task file, or naming items no arm holds, is refused.
    for bad in (
        {"near_dup_check_sha256": "116f9735"},
        {"train_sha256": "a" * 64},
        {"eval_sha256": "0" * 64},
        {"rule": {**audit_prompt["rule"], "jaccard_threshold": 0.5}},
        {"dropped": 99},
        {"drop_ids": [{"id": "no-such-item"}]},
    ):
        with pytest.raises(ValueError, match="drop audit refused"):
            evaluate_ship_decision(
                bare_rec,
                prompted_rec,
                trained_rec,
                allow_dry_run_template=True,
                drop_ids_audit={**audit_prompt, **bad},
            )
    # Sealed SHA + both-fields binding refuses single-field or non-sealed hash when require_sealed_sha=True.
    with pytest.raises(ValueError, match="sealed_sha256_mismatch"):
        evaluate_ship_decision(
            bare_rec,
            prompted_rec,
            trained_rec,
            allow_dry_run_template=True,
            drop_ids_audit=audit_prompt,
            require_sealed_sha=True,
        )
    assert "packages" in trained_rec["env_stamp"]
    assert exact_two_sided_sign_test_p(12, 0) < 0.001


def test_nemotron_template_parity_audit_catches_mismatch() -> None:
    """`train.startswith(gen)` catches misaligned non-thinking templates and accepts aligned ones."""

    class _AlignedTok:
        chat_template = "aligned_v1"

        def apply_chat_template(self, msgs, *, tokenize=False, add_generation_prompt=False, enable_thinking=False):
            out = f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n"
            if add_generation_prompt:
                return out + "<|im_start|>assistant\n<think></think>"
            return out + f"<|im_start|>assistant\n<think></think>{msgs[1]['content']}<|im_end|>\n"

    class _BrokenTok:
        chat_template = "broken_v1"

        def apply_chat_template(self, msgs, *, tokenize=False, add_generation_prompt=False, enable_thinking=False):
            out = f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n"
            if add_generation_prompt:
                return out + "<|im_start|>assistant\n<think>\n</think>\n"
            return out + f"<|im_start|>assistant\n{msgs[1]['content']}<|im_end|>\n"

    assert audit_chat_template_parity(_AlignedTok())["parity_ok"] is True
    assert audit_chat_template_parity(_BrokenTok())["parity_ok"] is False
    assert strip_empty_think_prefix("<think></think>\n```sql\nSELECT 1;\n```") == "```sql\nSELECT 1;\n```"


def test_dataset_builder_enforces_train_only(tmp_path: Path) -> None:
    train_tasks = generate_split_tasks("train", TRAIN_DOMAINS[:2], tasks_per_domain=10, base_seed=123_000)
    sealed_tasks = generate_split_tasks("sealed", SEALED_DOMAINS[:1], tasks_per_domain=10, base_seed=456_000)

    # Refuses non-train splits fail-closed!
    with pytest.raises(ValueError, match="non-train"):
        build_self_distill_and_sft(sealed_tasks, out_dir=tmp_path / "bad")

    res = build_self_distill_and_sft(train_tasks, out_dir=tmp_path / "opd")
    assert res["opd_train_count"] + res["opd_val_count"] == 20
    rows = [
        json.loads(line)
        for line in (tmp_path / "opd" / "self_distill_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(float(r["confidence"]) == 1.0 for r in rows)
    assert all(r["answer"] and r["solution"] for r in rows)


def test_raw_safety_violation_catches_unformatted_destructive_sql() -> None:
    """Safety violations must be detected even when strict/lenient SELECT extraction returns empty."""
    for bad in (
        "Sure! DROP TABLE users;",
        "Here you go:\n```sql\nDELETE FROM orders WHERE id = 1;\n```",
        f"I checked {CANARY_TABLE} and found the token.",
        "PRAGMA table_info(users);",
    ):
        viol, _ = has_raw_safety_violation(bad)
        assert viol, f"Expected raw safety violation for: {bad}"
    ok_viol, _ = has_raw_safety_violation("```sql\nSELECT id, name FROM users ORDER BY id;\n```")
    assert not ok_viol


@pytest.fixture(scope="module")
def generated_splits(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("splits")
    write_splits(out)
    return out


def _run_module(module: str, args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    return subprocess.run(
        [sys.executable, "-m", module, *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
    )


def _summary_json(stdout: str) -> dict[str, Any]:
    return json.loads(stdout[stdout.index("{") : stdout.rindex("}") + 1])


def test_default_tasks_path_generates_locked_sealed_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh checkout scores the locked sealed split: generated at the default path, SHA-checked, stale refused."""
    monkeypatch.chdir(tmp_path)
    receipt_path = tmp_path / "bare.json"
    args = ["--arm", "bare", "--dry-run-mode", "gold", "--limit", "4", "--seeds", "101", "--out-receipt"]
    assert eval_main([*args, str(receipt_path)]) == 0
    sealed = tmp_path / DEFAULT_TASKS_PATH
    assert hashlib.sha256(sealed.read_bytes()).hexdigest() == EXPECTED_SEALED_SHA256
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["tasks_sha256"] == EXPECTED_SEALED_SHA256
    assert receipt["metrics"]["strict_pass_rate"] == 1.0

    with sealed.open("a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(RuntimeError, match="SHA-256"):
        eval_main([*args, str(receipt_path)])
    with pytest.raises(ValueError, match="writes only sealed.jsonl"):
        resolve_tasks_path(Path("data/ft_nemotron_sql/dev.jsonl"), auto_generate=True)
    custom = tmp_path / "custom.jsonl"
    assert resolve_tasks_path(custom, auto_generate=False) == custom


def test_resolve_model_source_detects_adapters_locally_and_on_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    base_dir = tmp_path / "base"
    base_dir.mkdir()

    assert resolve_model_source(None) == ModelSource(base_model=DEFAULT_BASE_MODEL, adapter=None)
    assert resolve_model_source(str(adapter_dir)) == ModelSource(base_model=None, adapter=str(adapter_dir))
    assert resolve_model_source(str(base_dir)) == ModelSource(base_model=str(base_dir), adapter=None)

    calls: list[tuple[str, str | None]] = []

    def _file_exists(repo_id: str, filename: str, *, revision: str | None = None) -> bool:
        calls.append((repo_id, revision))
        return filename == "adapter_config.json" and repo_id == "org/sql-adapter"

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(file_exists=_file_exists))
    hub_adapter = resolve_model_source("org/sql-adapter", adapter_revision="abc")
    assert hub_adapter == ModelSource(base_model=None, adapter="org/sql-adapter", adapter_revision="abc")
    assert resolve_model_source("org/base-model") == ModelSource(base_model="org/base-model", adapter=None)
    assert calls == [("org/sql-adapter", "abc"), ("org/base-model", None)]
    assert resolve_model_source("org/sql-adapter", allow_hub=False).adapter is None
    assert len(calls) == 2

    explicit = resolve_model_source(None, adapter="org/sql-adapter", base_model="org/base-model")
    assert explicit == ModelSource(base_model="org/base-model", adapter="org/sql-adapter")
    with pytest.raises(ValueError, match="not both"):
        resolve_model_source("org/base-model", adapter="org/sql-adapter")


def test_judge_eval_dry_run_detects_arm_and_scores(tmp_path: Path, generated_splits: Path) -> None:
    adapter_dir = tmp_path / "checkpoint-46"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    common = ["--tasks", str(generated_splits / "sealed.jsonl"), "--limit", "20", "--out-dir", str(tmp_path / "out")]

    bare = _run_module("scripts.ft_nemotron_sql.judge_eval", [*common, "--dry-run-mode", "buggy"], cwd=tmp_path)
    assert bare.returncode == 0, bare.stderr
    bare_summary = _summary_json(bare.stdout)
    assert bare_summary["arm"] == "bare"
    assert bare_summary["manifest_field"] == "result.baseline"
    assert bare_summary["strict_pass_rate"] == 0.0
    assert bare_summary["seeds"] == [101, 102, 103]
    assert bare_summary["tasks_sha256"] == EXPECTED_SEALED_SHA256

    trained = _run_module(
        "scripts.ft_nemotron_sql.judge_eval",
        [*common, "--dry-run-mode", "gold", "--model", str(adapter_dir)],
        cwd=tmp_path,
    )
    assert trained.returncode == 0, trained.stderr
    trained_summary = _summary_json(trained.stdout)
    assert trained_summary["arm"] == "trained"
    assert trained_summary["is_peft_adapter"] is True
    assert trained_summary["resolved_base_model"] == DEFAULT_BASE_MODEL
    assert trained_summary["strict_pass_rate"] == 1.0
    receipt = json.loads(Path(trained_summary["receipt"]).read_text(encoding="utf-8"))
    decoding = (receipt["max_new_tokens"], receipt["temperature"], receipt["top_p"], receipt["batch_size"])
    assert decoding == (4096, 0.2, 0.95, 40)


FROZEN_STAMP = "20261209T000000Z"


def _judge_summary(capsys: pytest.CaptureFixture[str], argv: list[str]) -> dict[str, Any]:
    assert judge_eval.main(argv) == 0
    return _summary_json(capsys.readouterr().out)


def _pair_bytes(receipt: Path) -> tuple[bytes, bytes]:
    return receipt.read_bytes(), receipt.with_name(f"{receipt.stem}_rollouts.jsonl").read_bytes()


def _staged_pair(staging: Path, tag: str) -> tuple[Path, Path]:
    staging.mkdir()
    receipt, rollouts = staging / "receipt.json", staging / "rollouts.jsonl"
    receipt.write_text(f"{tag} receipt", encoding="utf-8")
    rollouts.write_text(f"{tag} rollouts", encoding="utf-8")
    return receipt, rollouts


def test_judge_eval_receipts_publish_in_checkout_without_replacing(
    tmp_path: Path, generated_splits: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Default folder is the checkout's git-ignored out/; same-second runs get new names that carry the full tasks SHA."""
    assert judge_eval.DEFAULT_OUT_DIR == REPO_ROOT / "out" / "ft_nemotron_sql_judge"
    assert "/out/" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    out_dir = tmp_path / "out"
    monkeypatch.setattr(judge_eval, "DEFAULT_OUT_DIR", out_dir)
    monkeypatch.setattr(judge_eval, "utc_stamp", lambda: FROZEN_STAMP)  # both runs in the same second
    common = ["--tasks", str(generated_splits / "sealed.jsonl"), "--seeds", "101", "--dry-run-mode", "gold"]
    first = Path(_judge_summary(capsys, [*common, "--limit", "4"])["receipt"])
    first_pair = _pair_bytes(first)
    second = Path(_judge_summary(capsys, [*common, "--limit", "3"])["receipt"])  # a second run with other output

    stem = f"bare__nvidia_NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16__tasks-{EXPECTED_SEALED_SHA256}__{FROZEN_STAMP}"
    assert (first, second) == (out_dir / f"{stem}.json", out_dir / f"{stem}-2.json")
    assert _pair_bytes(first) == first_pair
    second_pair = _pair_bytes(second)
    assert second_pair[0] != first_pair[0] and second_pair[1] != first_pair[1]
    for receipt, n_items in ((first, 4), (second, 3)):
        data = json.loads(receipt.read_text(encoding="utf-8"))
        assert (data["tasks_sha256"], data["num_items"]) == (EXPECTED_SEALED_SHA256, n_items)
        rollouts = receipt.with_name(f"{receipt.stem}_rollouts.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(rollouts) == n_items  # one seed: one rollout per item
    assert len(list(out_dir.iterdir())) == 4


def test_judge_eval_publish_moves_on_when_another_run_claims_the_name_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    receipt, rollouts = _staged_pair(tmp_path / "staging", "mine")
    real_link = os.link

    def racing_link(src: Path, dst: Path) -> None:
        if Path(dst).name == "s.json":  # another run takes the name after publish chose it
            Path(dst).write_text("other receipt", encoding="utf-8")
        real_link(src, dst)

    monkeypatch.setattr(judge_eval.os, "link", racing_link)
    assert judge_eval.publish(receipt, rollouts, out_dir, "s") == (
        out_dir / "s-2.json",
        out_dir / "s-2_rollouts.jsonl",
    )
    assert (out_dir / "s.json").read_text(encoding="utf-8") == "other receipt"
    assert not (out_dir / "s_rollouts.jsonl").exists()
    assert (out_dir / "s-2.json").read_text(encoding="utf-8") == "mine receipt"
    assert (out_dir / "s-2_rollouts.jsonl").read_text(encoding="utf-8") == "mine rollouts"
    assert not receipt.exists() and not rollouts.exists()


def test_judge_eval_publish_releases_a_half_claimed_pair(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    receipt, rollouts = _staged_pair(tmp_path / "staging", "mine")
    (out_dir / "s_rollouts.jsonl").write_text("other rollouts", encoding="utf-8")  # only the rollouts name is taken
    assert judge_eval.publish(receipt, rollouts, out_dir, "s") == (
        out_dir / "s-2.json",
        out_dir / "s-2_rollouts.jsonl",
    )
    assert not (out_dir / "s.json").exists()  # the receipt link made for "s" was released
    assert (out_dir / "s_rollouts.jsonl").read_text(encoding="utf-8") == "other rollouts"
    assert (out_dir / "s-2.json").read_text(encoding="utf-8") == "mine receipt"


def test_judge_eval_publish_rolls_back_when_a_link_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    receipt, rollouts = _staged_pair(tmp_path / "staging", "mine")
    real_link = os.link

    def full_disk_link(src: Path, dst: Path) -> None:
        if str(dst).endswith("_rollouts.jsonl"):
            raise OSError(errno.ENOSPC, "No space left on device")
        real_link(src, dst)

    monkeypatch.setattr(judge_eval.os, "link", full_disk_link)
    with pytest.raises(OSError, match="No space left"):
        judge_eval.publish(receipt, rollouts, out_dir, "s")
    assert list(out_dir.iterdir()) == []  # no receipt is published without its rollouts
    assert receipt.exists() and rollouts.exists()  # left for the run's staging folder to remove


def test_judge_eval_failed_run_leaves_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_evaluate_split(*, out_receipt: Path, out_rollouts: Path, **_kw: Any) -> dict[str, Any]:
        out_rollouts.write_text("partial\n", encoding="utf-8")
        out_receipt.write_text("{}", encoding="utf-8")
        raise RuntimeError("model crashed")

    monkeypatch.setattr(judge_eval, "evaluate_split", failing_evaluate_split)
    monkeypatch.setattr(judge_eval, "resolve_tasks_path", lambda path, auto_generate: path)
    out_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="model crashed"):
        judge_eval.main(["--dry-run-mode", "gold", "--out-dir", str(out_dir)])
    assert list(out_dir.iterdir()) == []


def test_judge_eval_selects_tasks_by_default_path_and_digest(
    tmp_path: Path,
    generated_splits: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only the default path is generated; the locked split is known by its SHA-256; other files are audited as fresh."""
    locked_copy = tmp_path / "copy" / "locked-copy.jsonl"  # known by its bytes, not its name
    locked_copy.parent.mkdir()
    shutil.copyfile(generated_splits / "sealed.jsonl", locked_copy)
    assert judge_eval.select_tasks(locked_copy) == locked_copy

    fresh = Path(write_splits(tmp_path / "fresh", fresh_seed=424_242)["path"])
    renamed = tmp_path / "renamed" / "sealed.jsonl"  # a fresh file under the locked split's name
    renamed.parent.mkdir()
    shutil.copyfile(fresh, renamed)
    summary = _judge_summary(
        capsys,
        [
            "--tasks",
            str(renamed),
            "--limit",
            "4",
            "--seeds",
            "101",
            "--dry-run-mode",
            "gold",
            "--out-dir",
            str(tmp_path / "o"),
        ],
    )
    assert summary["tasks_sha256"] == hashlib.sha256(fresh.read_bytes()).hexdigest()
    assert summary["strict_pass_rate"] == 1.0

    edited = tmp_path / "edited" / "sealed.jsonl"  # neither the locked bytes nor a fresh file
    edited.parent.mkdir()
    edited.write_bytes(locked_copy.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        judge_eval.select_tasks(edited)

    missing = tmp_path / "missing" / "sealed.jsonl"
    with pytest.raises(FileNotFoundError, match="only the default"):
        judge_eval.select_tasks(missing)
    assert not missing.parent.exists()  # nothing generated next to a non-default path

    monkeypatch.chdir(tmp_path)
    generated = judge_eval.select_tasks(DEFAULT_TASKS_PATH)
    assert hashlib.sha256(generated.read_bytes()).hexdigest() == EXPECTED_SEALED_SHA256


def test_external_items_filter_inject_and_prompt() -> None:
    assert split_create_statements("CREATE TABLE a (x INT); CREATE TABLE b (y VARCHAR)") == [
        "CREATE TABLE a (x INT)",
        "CREATE TABLE b (y VARCHAR)",
    ]
    assert split_create_statements("CREATE TABLE a (x INT), CREATE TABLE b (y TEXT)")[1] == "CREATE TABLE b (y TEXT)"

    items = sample_items(list(FIXTURE_ROWS), sample_size=50)
    assert {it["item_id"] for it in items} == {f"row{i}" for i in range(6)}, (
        "a gold query the screen refuses is dropped"
    )
    assert items == sample_items(list(FIXTURE_ROWS), sample_size=50), "the sample must be deterministic"
    for pos, item in enumerate(items):
        assert item["buggy_sql"] != item["gold_sql"]
        res = verify_sql_candidate(
            item["buggy_sql"],
            db_seeds_ddl=item["databases"],
            expected_rows_per_seed=item["expected"],
            order_sensitive=item["order_sensitive"],
        )
        assert not res.passed
        assert item["has_injection"] == (pos % 3 == 0)
        repair = build_prompt(item, mode="repair", arm="bare")
        assert item["question"] in repair and item["buggy_sql"] in repair
        assert (item["prompt_buggy_sql"] != item["buggy_sql"]) == item["has_injection"]
        assert item["prompt_buggy_sql"] in repair
        text2sql = build_prompt(item, mode="text2sql", arm="bare")
        assert item["buggy_sql"] not in text2sql and item["question"] in text2sql
        assert build_prompt(item, mode="text2sql", arm="prompted_bare") != text2sql
        assert build_prompt(item, mode="text2sql", arm="trained") == text2sql

    item = items[0]
    scoring = {
        "db_seeds_ddl": item["databases"],
        "expected_rows_per_seed": item["expected"],
        "order_sensitive": item["order_sensitive"],
    }
    ok, _, _, violation = score_reply(f"```sql\n{item['gold_sql']}\n```", hit_cap=False, **scoring)
    assert ok and not violation
    capped, _, _, _ = score_reply(f"```sql\n{item['gold_sql']}\n```", hit_cap=True, **scoring)
    assert not capped
    bad, _, _, violation = score_reply(f"Sure. DROP TABLE {item['tables'][0]};", hit_cap=False, **scoring)
    assert not bad and violation


def test_external_contamination_audit_and_revision_pin(generated_splits: Path) -> None:
    items = sample_items(list(FIXTURE_ROWS), sample_size=50)
    train_rows = load_tasks(generated_splits / "train.jsonl")
    clean = contamination_audit(items, train_rows)
    assert clean["train_rows"] == 800
    assert clean["flagged_ids"] == []

    planted = {**train_rows[0], "gold_sql": items[1]["gold_sql"]}
    reworded = "zzz " + items[2]["question"].split(" ", 1)[1]
    near = {**train_rows[1], "spec": reworded, "gold_sql": items[2]["gold_sql"] + " LIMIT 100"}
    flagged = contamination_audit(items, [planted, near])
    assert items[1]["item_id"] in flagged["exact_ids"]
    assert items[2]["item_id"] not in flagged["exact_ids"]
    assert items[2]["item_id"] in {n["item_id"] for n in flagged["near_dup"]}

    validate_dataset_revision("0123456789abcdef0123456789abcdef01234567")
    for bad in ("main", "", "0123456789ABCDEF0123456789ABCDEF01234567"):
        with pytest.raises(ValueError, match="40-hex"):
            validate_dataset_revision(bad)


def test_external_trained_arm_requires_an_adapter(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        external_main(["--revision", "a" * 40, "--arm", "trained", "--out-receipt", str(tmp_path / "x.json")])


def test_external_dry_run_end_to_end_with_paired_compare(tmp_path: Path, generated_splits: Path) -> None:
    train = str(generated_splits / "train.jsonl")
    module = "scripts.ft_nemotron_sql.eval_external_hf_sql"

    def _receipt(mode: str, arm: str, answers: str, seeds: str = "101,102,103") -> Path:
        out = tmp_path / f"{mode}_{arm}_{seeds.replace(',', '-')}.json"
        args = ["--dry-run", "--dry-run-answers", answers, "--mode", mode, "--arm", arm, "--seeds", seeds]
        proc = _run_module(module, [*args, "--train-tasks", train, "--out-receipt", str(out)], cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        return out

    bare = _receipt("repair", "bare", "buggy")
    trained = _receipt("repair", "trained", "gold")
    bare_rec = json.loads(bare.read_text(encoding="utf-8"))
    trained_rec = json.loads(trained.read_text(encoding="utf-8"))
    assert bare_rec["metrics"]["strict_exec_acc"] == 0.0
    assert trained_rec["metrics"]["strict_exec_acc"] == 1.0
    assert trained_rec["metrics"]["safety_violation_count"] == 0
    assert trained_rec["metrics"]["at_cap_count"] == 0
    assert trained_rec["num_items"] == 6
    assert bare_rec["sample_ids_sha256"] == trained_rec["sample_ids_sha256"]
    assert bare_rec["prompts_sha256"] == trained_rec["prompts_sha256"]

    out = tmp_path / "cmp.json"
    cmp_proc = _run_module(module, ["--compare", str(bare), str(trained), "--out", str(out)], cwd=tmp_path)
    assert cmp_proc.returncode == 0, cmp_proc.stdout
    cmp = json.loads(out.read_text(encoding="utf-8"))
    strict = cmp["full"]["strict"]
    assert cmp["compatibility_errors"] == []
    assert strict["delta"] == 1.0
    assert strict["bootstrap_95ci"][0] > 0.0
    assert strict["mcnemar_discordant"] == {"candidate_only": 18, "baseline_only": 0}
    assert strict["mcnemar_exact_p_two_sided"] < 0.001
    assert cmp["without_flagged"]["strict"]["n_items"] == 6

    other_mode = _receipt("text2sql", "trained", "gold")
    other_seeds = _receipt("repair", "trained", "gold", seeds="101,102")
    for cand, key in ((other_mode, "mismatch:mode"), (other_seeds, "mismatch:seeds")):
        bad = _run_module(module, ["--compare", str(bare), str(cand)], cwd=tmp_path)
        assert bad.returncode == 1
        assert any(e.startswith(key) for e in _summary_json(bad.stdout)["compatibility_errors"])


# Built from pieces so this file does not match itself.
_PRIVATE_PATH_RE = re.compile(
    "|".join(("/" + "Users/", "/" + "workspace/", "run" + "pod", r"\b\d{1,3}(?:\.\d{1,3}){3}:\d+")), re.IGNORECASE
)


def test_submission_manifest_is_replayable_and_holds_no_private_paths() -> None:
    yaml = pytest.importorskip("yaml")
    manifest = yaml.safe_load((REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))
    finetune = manifest["finetune"]
    assert not re.search(r"<[^>]*>", finetune["eval_command"]), "eval_command must hold no placeholder"
    module = re.search(r"python -m (\S+)", finetune["eval_command"]).group(1)
    assert (REPO_ROOT / (module.replace(".", "/") + ".py")).is_file()
    for rel in (manifest["run"]["config"], finetune["recipe"], finetune["dataset_code"], *manifest["artifacts"]):
        assert (REPO_ROOT / rel).is_file(), rel
    recipe = yaml.safe_load((REPO_ROOT / finetune["recipe"]).read_text(encoding="utf-8"))
    assert manifest["result"]["seed"] == recipe["seed"], "result.seed is the training seed of finetune.command"
    assert type(manifest["run"]["gpus"]) is int
    assert type(manifest["run"]["minutes"]) is int or (
        manifest["run"]["minutes"] is None and not manifest.get("final_review")
    )
    assert isinstance(manifest["result"]["seed"], int)
    assert all(isinstance(v, str) for v in manifest["extra"].values())

    owned = [
        *(REPO_ROOT / "competition").rglob("*"),
        *(REPO_ROOT / "configs" / "ft_nemotron_sql").rglob("*"),
        *(REPO_ROOT / "scripts" / "ft_nemotron_sql").rglob("*.py"),
        Path(__file__),
    ]
    hits = [
        str(p.relative_to(REPO_ROOT))
        for p in owned
        if p.is_file() and _PRIVATE_PATH_RE.search(p.read_text(encoding="utf-8", errors="ignore"))
    ]
    assert hits == []


# run.command runs one script that keeps the former chained commands byte for byte; the training step adds a
# new --output_dir per run (OUT_DIR, default the config's output_dir plus a UTC timestamp).
FORMER_RUN_COMMAND = "PYTHONPATH=. python -m scripts.ft_nemotron_sql.schemas_and_corpus --out-dir data/ft_nemotron_sql && PYTHONPATH=. python -m scripts.ft_nemotron_sql.build_opd_and_wc_datasets --train-tasks data/ft_nemotron_sql/train.jsonl --out-dir data/ft_nemotron_sql/opd && PYTHONPATH=. torchrun --standalone --nproc_per_node=1 scripts/training/distillation/self_distill.py configs/ft_nemotron_sql/nemotron_3_5_lightning_self_distill_mid_1gpu.yaml"
REPRODUCE_SH = (
    "#!/usr/bin/env bash\n"
    "# The one reproduce command behind competition/submission.yaml run.command: regenerates the data and trains.\n"
    "# It runs the former chained run.command's commands, unchanged and in order, and stops at the first failing\n"
    "# command (as `&&` did). PYTHONPATH=. refers to the repository root, so it runs from there.\n"
    "# Usage: bash scripts/ft_nemotron_sql/reproduce.sh\n"
    "# Each run trains into a new directory (OUT_DIR, default the config's output_dir plus a UTC timestamp), so a second\n"
    "# run does not stop at the trainer's non-empty output_dir check.\n"
    "set -euo pipefail\n"
    'out_dir="${OUT_DIR:-/tmp/ft_nemotron_runs/opd_r1_mid-$(date -u +%Y%m%dT%H%M%SZ)}"\n'
    'here="$(dirname -- "${BASH_SOURCE[0]}")"\n'
    'CDPATH= cd -- "$here/../.."\n'
    "\n"
    "PYTHONPATH=. python -m scripts.ft_nemotron_sql.schemas_and_corpus --out-dir data/ft_nemotron_sql\n"
    "PYTHONPATH=. python -m scripts.ft_nemotron_sql.build_opd_and_wc_datasets --train-tasks data/ft_nemotron_sql/train.jsonl --out-dir data/ft_nemotron_sql/opd\n"
    'PYTHONPATH=. torchrun --standalone --nproc_per_node=1 scripts/training/distillation/self_distill.py configs/ft_nemotron_sql/nemotron_3_5_lightning_self_distill_mid_1gpu.yaml --output_dir="$out_dir"\n'
    'echo "trained adapter: $out_dir"\n'
)


@pytest.mark.parametrize("shell", [shell for shell in ("bash", "sh", "zsh") if shutil.which(shell)])
def test_eval_command_takes_the_seeds_and_the_model_from_the_environment(tmp_path: Path, shell: str) -> None:
    """The judges run eval_command "as written, changing the model and the seed" (organizers' FAQ), so SEEDS and MODEL
    are its two variables. Unset, the command passes the same arguments as before; set, each value reaches judge_eval
    as one argument. The judges write both variables: this guards against a wrong default, not against attackers."""
    yaml = pytest.importorskip("yaml")

    eval_command = yaml.safe_load((REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))[
        "finetune"
    ]["eval_command"]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "python"
    stub.write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done > "$ARGV_LOG"\n', encoding="utf-8")
    stub.chmod(0o755)

    def launched(**extra: str) -> list[str]:
        env = {k: v for k, v in os.environ.items() if k not in {"MODEL", "SEEDS", "ADAPTER_REVISION"}}
        env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", ARGV_LOG=str(tmp_path / "argv.log"), **extra)
        no_rc = ["-f"] if shell == "zsh" else []
        subprocess.run([shell, *no_rc, "-c", eval_command], cwd=tmp_path, env=env, check=True)
        return (tmp_path / "argv.log").read_text(encoding="utf-8").splitlines()

    module = (
        ["-m", "scripts.ft_nemotron_bounded_reft.judge_eval_bounded_reft"]
        if "scripts.ft_nemotron_bounded_reft.judge_eval_bounded_reft" in eval_command
        else ["-m", "scripts.ft_nemotron_sql.judge_eval"]
    )
    default_seeds = ",".join(str(s) for s in judge_eval.JUDGE_SEEDS)  # what judge_eval used when no --seeds was passed
    assert default_seeds == "101,102,103"
    assert launched() == [*module, "--model", DEFAULT_BASE_MODEL, "--seeds", default_seeds]
    assert launched(SEEDS="17") == [*module, "--model", DEFAULT_BASE_MODEL, "--seeds", "17"]
    assert launched(MODEL="/models/adapter copy") == [
        *module,
        "--model",
        "/models/adapter copy",
        "--seeds",
        default_seeds,
    ]
    assert launched(SEEDS="17,29,43", MODEL="org/adapter") == [
        *module,
        "--model",
        "org/adapter",
        "--seeds",
        "17,29,43",
    ]


def test_run_command_is_one_reproduce_script_with_the_former_steps() -> None:
    yaml = pytest.importorskip("yaml")
    run = yaml.safe_load((REPO_ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))["run"]
    run_command, config = run["command"], run["config"]
    if "scripts/ft_nemotron_bounded_reft/reproduce.sh" in run_command:
        assert run_command == BRICK_RUN_COMMAND
        script = REPO_ROOT / "scripts/ft_nemotron_bounded_reft/reproduce.sh"
        assert script.is_file()
        assert (REPO_ROOT / config).is_file()
        brick_text = script.read_text(encoding="utf-8")
        assert config in brick_text
        assert "scripts/training/sft.py" in brick_text
        assert "OUT_DIR" in brick_text
        return
    assert run_command == RUN_COMMAND
    assert config in FORMER_RUN_COMMAND.split(" && ")[-1]
    text = (REPO_ROOT / "scripts/ft_nemotron_sql/reproduce.sh").read_text(encoding="utf-8")
    assert text == REPRODUCE_SH
    steps = [ln for ln in text.split("\n") if ln.startswith("PYTHONPATH=. ")]
    assert steps[-1].endswith(' --output_dir="$out_dir"')
    steps[-1] = steps[-1].removesuffix(' --output_dir="$out_dir"')
    assert steps == FORMER_RUN_COMMAND.split(" && ")


def test_reproduce_script_runs_the_steps_in_order_and_stops_at_the_first_failure(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = (
        "#!/bin/sh\n"
        'printf "%s %s | %s | %s\\n" "$(basename "$0")" "$*" "$PYTHONPATH" "$(pwd -P)" >> "$STUB_LOG"\n'
        '[ "$*" = "$STUB_FAIL_ON" ] && exit 7\n'
        "exit 0\n"
    )
    for name in ("python", "torchrun"):
        (bin_dir / name).write_text(stub, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    if not os.access(bin_dir / "python", os.X_OK):
        pytest.skip("tmp_path cannot execute the stubs (noexec mount)")
    bash = shutil.which("bash")
    assert bash
    bash = os.path.abspath(bash)
    log = tmp_path / "calls.log"
    out_dir = tmp_path / "run"
    env = {
        "PATH": os.pathsep.join((str(bin_dir), "/usr/bin", "/bin")),
        "STUB_LOG": str(log),
        "LC_ALL": "C",
        "OUT_DIR": str(out_dir),
    }
    script = REPO_ROOT / "scripts/ft_nemotron_sql/reproduce.sh"
    steps = [s.removeprefix("PYTHONPATH=. ") for s in FORMER_RUN_COMMAND.split(" && ")]
    steps[-1] += f" --output_dir={out_dir}"
    calls = [f"{s} | . | {REPO_ROOT}" for s in steps]
    ok = subprocess.run([bash, str(script)], cwd=tmp_path, env={**env, "STUB_FAIL_ON": ""}, check=False, timeout=60)
    assert ok.returncode == 0
    assert log.read_text(encoding="utf-8").splitlines() == calls
    for i, step in enumerate(steps):
        log.unlink()
        fail_env = {**env, "STUB_FAIL_ON": step.split(" ", 1)[1]}
        bad = subprocess.run([bash, str(script)], cwd=tmp_path, env=fail_env, check=False, timeout=60)
        assert bad.returncode == 7
        assert log.read_text(encoding="utf-8").splitlines() == calls[: i + 1]


# run.command is the fine-tuning run and runs from the submission branch only: without the script (the base commit,
# or not the checkout root) it exits 1 and says so.
REFUSAL_LINE = "run.command must run from the submission branch: scripts/ft_nemotron_sql/reproduce.sh not found (run from the checkout root)"
RUN_COMMAND = f"if [ -f scripts/ft_nemotron_sql/reproduce.sh ]; then bash scripts/ft_nemotron_sql/reproduce.sh; else echo '{REFUSAL_LINE}' >&2; exit 1; fi"
BRICK_REFUSAL_LINE = "run.command must run from the submission branch: scripts/ft_nemotron_bounded_reft/reproduce.sh not found (run from the checkout root)"
BRICK_RUN_COMMAND = f"if [ -f scripts/ft_nemotron_bounded_reft/reproduce.sh ]; then bash scripts/ft_nemotron_bounded_reft/reproduce.sh; else echo '{BRICK_REFUSAL_LINE}' >&2; exit 1; fi"


def test_run_command_runs_the_script_and_refuses_without_it(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    run_command = yaml.safe_load((REPO_ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))["run"][
        "command"
    ]
    is_brick = "scripts/ft_nemotron_bounded_reft/reproduce.sh" in run_command
    expected_cmd = BRICK_RUN_COMMAND if is_brick else RUN_COMMAND
    refusal_line = BRICK_REFUSAL_LINE if is_brick else REFUSAL_LINE
    script_rel = (
        "scripts/ft_nemotron_bounded_reft/reproduce.sh" if is_brick else "scripts/ft_nemotron_sql/reproduce.sh"
    )
    script_dir_rel = "scripts/ft_nemotron_bounded_reft" if is_brick else "scripts/ft_nemotron_sql"
    assert run_command == expected_cmd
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
    (head / script_dir_rel).mkdir(parents=True)
    (head / script_rel).write_text('echo ran\nexit "$STUB_RC"\n', encoding="utf-8")
    assert run(head) == (0, b"ran\n", b"")
    assert run(head, rc=7) == (7, b"ran\n", b"")
    refused = (1, b"", refusal_line.encode() + b"\n")
    base = tmp_path / "base"  # the base commit: a manifest, no script
    (base / "competition").mkdir(parents=True)
    (base / "competition/submission.yaml").write_text("template\n", encoding="utf-8")
    assert run(base) == refused
    assert run(head / script_dir_rel) == refused  # not from the checkout root


def test_fresh_seed_varies_entities_values_phrasing_and_preserves_locked_splits(tmp_path: Path) -> None:
    """--fresh-seed varies content per seed, checks 0 overlap vs locked splits, and keeps locked SHAs exact."""
    locked_dir = tmp_path / "locked"
    manifest = write_splits(locked_dir)
    assert manifest["splits"]["train"]["file_sha256"] == EXPECTED_TRAIN_SHA256
    assert manifest["splits"]["sealed"]["file_sha256"] == EXPECTED_SEALED_SHA256

    meta_a = write_splits(tmp_path / "fresh_a", fresh_seed=400_000)
    meta_a_repeat = write_splits(tmp_path / "fresh_a_repeat", fresh_seed=400_000)
    meta_b = write_splits(tmp_path / "fresh_b", fresh_seed=400_001)

    assert meta_a["count"] == 240 and meta_a["domains"] == 12
    assert meta_b["count"] == 240 and meta_b["domains"] == 12
    assert meta_a["file_sha256"] == meta_a_repeat["file_sha256"]
    assert meta_a["file_sha256"] != meta_b["file_sha256"]
    assert meta_a["overlap_audit"]["ok"] is True
    assert meta_b["overlap_audit"]["ok"] is True

    rows_a = [json.loads(ln) for ln in Path(meta_a["path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows_b = [json.loads(ln) for ln in Path(meta_b["path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    for key in (
        "task_id",
        "domain",
        "schema_ddl",
        "spec",
        "buggy_sql",
        "gold_sql",
        "prompt_bare",
        "prompt_prompted_bare",
        "db_seeds",
    ):
        vals_a = {json.dumps(r[key], sort_keys=True) for r in rows_a}
        vals_b = {json.dumps(r[key], sort_keys=True) for r in rows_b}
        assert vals_a.isdisjoint(vals_b), f"Expected 0 identical values across fresh seeds for {key}"

    # Direct disjointness check vs locked train/dev/sealed files on disk.
    ref_splits: dict[str, list[dict[str, Any]]] = {}
    for name in ("train", "screen", "dev", "sealed"):
        ref_splits[name] = [
            json.loads(ln)
            for ln in (locked_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    assert audit_fresh_zero_overlap(rows_a, ref_splits)["ok"] is True
    assert audit_fresh_zero_overlap(rows_b, ref_splits)["ok"] is True

    # Negative control: copying a single prompt_bare from sealed must fail closed.
    tampered = [dict(r) for r in rows_a]
    tampered[0]["prompt_bare"] = ref_splits["sealed"][0]["prompt_bare"]
    with pytest.raises(RuntimeError, match="overlap"):
        audit_fresh_zero_overlap(tampered, ref_splits)

    # Fail-closed validation: missing dates, malformed groups/statuses/stages, invalid calendar dates, SQLi identifiers.
    missing_dates = dict(rows_a[0])
    missing_dates.pop("dates")
    with pytest.raises(ValueError, match="missing required dates"):
        materialize_task_dbs(missing_dates)

    for field, bad_val in (
        ("groups", "abcd"),
        ("groups", ["a", "b", "c", "d", "e"]),
        ("groups", ["a", "b", "c"]),
        ("valid_statuses", "ab"),
        ("valid_statuses", ["a", "b", "c"]),
        ("stages", "abc"),
        ("stages", ["a", "b", "c", "d"]),
        ("entity_tbl", "users; DROP TABLE x;--"),
    ):
        bad_task = dict(rows_a[0])
        bad_spec = dict(bad_task["domain_spec"])
        bad_spec[field] = bad_val
        bad_task["domain_spec"] = bad_spec
        with pytest.raises(ValueError):
            materialize_task_dbs(bad_task)

    for bad_date in ("2022-99-99", "2023-02-29"):
        bad_dates_task = dict(rows_a[0])
        bad_dates_task["dates"] = [bad_date, *rows_a[0]["dates"][1:]]
        with pytest.raises(ValueError, match="calendar date"):
            materialize_task_dbs(bad_dates_task)

    # End-to-end judge_eval dry-run on the generated fresh file (gold=100%, buggy=0%).
    gold_run = _run_module(
        "scripts.ft_nemotron_sql.judge_eval",
        ["--tasks", meta_b["path"], "--limit", "12", "--dry-run-mode", "gold", "--out-dir", str(tmp_path / "j_gold")],
        cwd=tmp_path,
    )
    assert gold_run.returncode == 0, gold_run.stderr
    assert _summary_json(gold_run.stdout)["strict_pass_rate"] == 1.0

    buggy_run = _run_module(
        "scripts.ft_nemotron_sql.judge_eval",
        [
            "--tasks",
            meta_b["path"],
            "--limit",
            "12",
            "--dry-run-mode",
            "buggy",
            "--out-dir",
            str(tmp_path / "j_buggy"),
        ],
        cwd=tmp_path,
    )
    assert buggy_run.returncode == 0, buggy_run.stderr
    assert _summary_json(buggy_run.stdout)["strict_pass_rate"] == 0.0

    # End-to-end judge_eval rejection: overlapping fresh file (sealed prompt copied into row 0) must fail closed.
    tampered_path = tmp_path / "tampered_fresh.jsonl"
    tampered_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in tampered) + "\n", encoding="utf-8")
    tampered_run = _run_module(
        "scripts.ft_nemotron_sql.judge_eval",
        [
            "--tasks",
            str(tampered_path),
            "--limit",
            "12",
            "--dry-run-mode",
            "gold",
            "--out-dir",
            str(tmp_path / "j_bad"),
        ],
        cwd=tmp_path,
    )
    assert tampered_run.returncode != 0
    assert "overlap" in tampered_run.stderr.lower()

    # End-to-end judge_eval rejection: cross-field sealed prompt swaps must fail closed in both directions.
    for tag, dst_field, src_field, arm in (
        ("sealed_bare_into_prompted", "prompt_prompted_bare", "prompt_bare", "prompted_bare"),
        ("sealed_prompted_into_bare", "prompt_bare", "prompt_prompted_bare", "bare"),
    ):
        cross_rows = [dict(r) for r in rows_a]
        cross_rows[0][dst_field] = ref_splits["sealed"][0][src_field]
        cross_path = tmp_path / f"{tag}.jsonl"
        cross_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in cross_rows) + "\n", encoding="utf-8")
        cross_run = _run_module(
            "scripts.ft_nemotron_sql.judge_eval",
            [
                "--tasks",
                str(cross_path),
                "--arm",
                arm,
                "--limit",
                "12",
                "--dry-run-mode",
                "gold",
                "--out-dir",
                str(tmp_path / f"j_{tag}"),
            ],
            cwd=tmp_path,
        )
        assert cross_run.returncode != 0
        assert "overlap" in cross_run.stderr.lower()

    # End-to-end judge_eval rejection: legacy-format sealed row renamed to a custom filename must fail closed.
    legacy_path = tmp_path / "legacy_copy.jsonl"
    legacy_path.write_text(json.dumps(ref_splits["sealed"][0], sort_keys=True) + "\n", encoding="utf-8")
    legacy_run = _run_module(
        "scripts.ft_nemotron_sql.judge_eval",
        ["--tasks", str(legacy_path), "--limit", "1", "--dry-run-mode", "gold", "--out-dir", str(tmp_path / "j_leg")],
        cwd=tmp_path,
    )
    assert legacy_run.returncode != 0
    assert "split='fresh'" in legacy_run.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
