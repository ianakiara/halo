"""CPU unit, anti-cheat, oracle-isolation (G1), and parity tests for ft-nemotron SQLite RSI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.ft_nemotron_sql.build_opd_and_wc_datasets import (
    build_self_distill_and_sft,
    build_smpo_preference_pairs,
)
from scripts.ft_nemotron_sql.compare_receipts import (
    DROP_RULE,
    EXPECTED_TRAIN_SHA256,
    NEAR_DUP_CHECK_SHA256,
    compare_two_arms,
    evaluate_ship_decision,
    exact_two_sided_sign_test_p,
)
from scripts.ft_nemotron_sql.eval_nemotron_sql import (
    audit_chat_template_parity,
    evaluate_split,
    strip_empty_think_prefix,
)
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
    audit_splits_zero_overlap,
    generate_split_tasks,
    materialize_task_dbs,
    write_splits,
)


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
    """End-to-end 10-seed dry-run eval + QL receipt stamps + item & schema-cluster comparator."""
    monkeypatch.setenv("IMAGE_DIGEST", "replica:ubuntu24.04-cuda12.8.1+venv_sha256:" + "a" * 64)
    tasks = generate_split_tasks("sealed", SEALED_DOMAINS, tasks_per_domain=10, base_seed=555_000)
    tasks_path = tmp_path / "mini_sealed.jsonl"
    tasks_path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    seeds = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    bare_rec = evaluate_split(
        tasks_path=tasks_path,
        model_arg="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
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
        model_arg="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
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
        model_arg="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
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


def test_dataset_builder_enforces_train_only_and_builds_smpo(tmp_path: Path) -> None:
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
    assert all(0.0 < float(r["confidence"]) <= 1.0 for r in rows)
    assert all(r["answer"] and r["solution"] for r in rows)

    # Simulate failed student rollouts -> builds SMPO preference pairs cleanly.
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts = [
        {"task_id": t["task_id"], "raw_text": f"```sql\n{t['buggy_sql']}\n```", "strict_passed": False}
        for t in train_tasks
    ]
    rollouts_path.write_text("\n".join(json.dumps(r) for r in rollouts) + "\n", encoding="utf-8")
    smpo_res = build_smpo_preference_pairs(train_tasks, rollouts_path, out_dir=tmp_path / "smpo")
    assert smpo_res["total_pairs"] == 20
    assert smpo_res["smpo_train_count"] + smpo_res["smpo_val_count"] == 20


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
