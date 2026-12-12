"""CPU pytest suite for Inkling-2-Mini System-1 MVP dataset builder."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def _load_builder():
    try:
        return importlib.import_module("scripts.ft_inkling_sys1.build_mvp_dataset")
    except ImportError:
        here = Path(__file__).resolve()
        local = here.parent / "build_mvp_dataset.py"
        if not local.is_file():
            local = here.parents[2] / "scripts" / "ft_inkling_sys1" / "build_mvp_dataset.py"
        spec = importlib.util.spec_from_file_location("build_mvp_dataset", local)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _load_optional_eval():
    try:
        return importlib.import_module("scripts.ft_inkling_sys1.eval_typed_decisions_inkling")
    except ImportError:
        here = Path(__file__).resolve()
        sibling = here.parent.parent / "eval" / "eval_typed_decisions_inkling.py"
        if not sibling.is_file():
            return None
        spec = importlib.util.spec_from_file_location("eval_typed_decisions_inkling", sibling)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


bmd = _load_builder()

WORKFLOWS = (
    "agent_trace_observability",
    "customer_service",
    "invoice_processing",
    "security_incidents",
)


def _make_case(workflow: str, idx: int, *, split: str = "train", state_prefix: str = "unique") -> dict[str, Any]:
    state_obj = {
        "case_index": idx,
        "workflow_tag": workflow,
        "summary": (
            f"{state_prefix} operational incident narrative for {workflow} record {idx} "
            f"covering telemetry token alpha_{idx} beta_{idx} gamma_{idx} delta_{idx} "
            f"epsilon_{idx} zeta_{idx} eta_{idx} theta_{idx} iota_{idx}"
        ),
    }
    questions = {
        "action": {
            "type": "choice",
            "instructions": "Select primary action.",
            "criteria": {
                "escalate": "Escalate to specialist.",
                "close": "Close ticket directly.",
                "monitor": "Keep under observation.",
            },
        },
        "needs_review": {
            "type": "noul",
            "instructions": "Does this case need human review?",
            "criteria": {"false": "No review needed.", "true": "Human review required."},
        },
        "duplicate": {
            "type": "noul",
            "instructions": "Is this a duplicate entry?",
            "criteria": None,
        },
        "risk": {
            "type": "score",
            "instructions": "Assess risk severity.",
            "criteria": ["Benign", "Low", "Moderate", "High"],
        },
        "severity": {
            "type": "score",
            "instructions": "Assess overall impact level.",
            "criteria": ["None", "Minor", "Moderate", "Major", "Critical"],
        },
    }
    # Deliberately include unnormalized sums (0.999999 / 1.000001) and a tie on idx % 3 == 0.
    if idx % 3 == 0:
        action_probs = {"close": 0.4, "escalate": 0.4, "monitor": 0.199999}
    else:
        action_probs = {"close": 0.15, "escalate": 0.700001, "monitor": 0.15}
    gold = {
        "action": {"type": "choice", "label": "escalate", "confidence": 0.55, "probabilities": action_probs},
        "needs_review": {
            "type": "noul",
            "label": "true",
            "confidence": 0.5,
            "probabilities": {"false": 0.25, "true": 0.75},
        },
        "duplicate": {
            "type": "noul",
            "label": "false",
            "confidence": 0.6,
            "probabilities": {"false": 0.8, "true": 0.2},
        },
        "risk": {
            "type": "score",
            "label": "2",
            "confidence": 0.3,
            "probabilities": {"0": 0.1, "1": 0.2, "2": 0.5, "3": 0.2},
        },
        "severity": {
            "type": "score",
            "label": "1",
            "confidence": 0.25,
            "probabilities": {"0": 0.1, "1": 0.333333, "2": 0.333333, "3": 0.133333, "4": 0.1},
        },
    }
    return {
        "id": f"{split}_{workflow}_{idx:04d}",
        "workflow": workflow,
        "split": split,
        "state": json.dumps(state_obj, separators=(",", ":")),
        "questions": json.dumps(questions),
        "gold": json.dumps(gold),
    }


def _write_fixture_parquet(path: Path, cases: list[dict[str, Any]]) -> Path:
    table = pa.table(
        {
            "id": pa.array([c["id"] for c in cases], type=pa.string()),
            "workflow": pa.array([c["workflow"] for c in cases], type=pa.string()),
            "split": pa.array([c["split"] for c in cases], type=pa.string()),
            "state": pa.array([c["state"] for c in cases], type=pa.string()),
            "questions": pa.array([c["questions"] for c in cases], type=pa.string()),
            "gold": pa.array([c["gold"] for c in cases], type=pa.string()),
        }
    )
    pq.write_table(table, path)
    return path


def _train_fixture(tmp_path: Path, per_wf: int = 8) -> Path:
    cases = [_make_case(wf, i, split="train", state_prefix="train") for wf in WORKFLOWS for i in range(per_wf)]
    return _write_fixture_parquet(tmp_path / "train.parquet", cases)


def test_determinism_and_case_disjoint_split(tmp_path: Path) -> None:
    train_pq = _train_fixture(tmp_path, per_wf=8)
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    m1 = bmd.build_dataset(train_parquet=train_pq, out_dir=out1, seed=12345, dev_per_workflow=2, skip_sha_check=True)
    m2 = bmd.build_dataset(train_parquet=train_pq, out_dir=out2, seed=12345, dev_per_workflow=2, skip_sha_check=True)

    assert m1["case_counts"] == {"train_fit": 24, "dev_select": 8, "ood_holdout": 0}
    assert m1["case_counts_by_workflow"]["train_fit"] == dict.fromkeys(WORKFLOWS, 6)
    assert m1["case_counts_by_workflow"]["dev_select"] == dict.fromkeys(WORKFLOWS, 2)
    assert m1["files"] == m2["files"]

    for fname in ("arm_a_train.jsonl", "arm_b_train.jsonl", "arm_a_dev.jsonl", "arm_b_dev.jsonl"):
        assert (out1 / fname).read_bytes() == (out2 / fname).read_bytes()
        assert bmd.sha256_file(out1 / fname) == m1["files"][fname]["sha256"]

    train_ids = {json.loads(line)["case_id"] for line in (out1 / "arm_a_train.jsonl").read_text().splitlines()}
    dev_ids = {json.loads(line)["case_id"] for line in (out1 / "arm_a_dev.jsonl").read_text().splitlines()}
    assert len(train_ids) == 24
    assert len(dev_ids) == 8
    assert train_ids.isdisjoint(dev_ids)

    dev_table = pq.read_table(out1 / "dev_select.parquet")
    assert dev_table.num_rows == 8
    assert set(dev_table.column_names) >= {"id", "workflow", "state", "questions", "gold"}
    assert {str(dev_table["id"][i].as_py()) for i in range(dev_table.num_rows)} == dev_ids


def test_lowo_holdout_workflow_split(tmp_path: Path) -> None:
    train_pq = _train_fixture(tmp_path, per_wf=8)
    out = tmp_path / "lowo"
    manifest = bmd.build_dataset(
        train_parquet=train_pq,
        out_dir=out,
        seed=99,
        dev_per_workflow=2,
        holdout_workflow="invoice_processing",
        skip_sha_check=True,
    )

    assert manifest["holdout_workflow"] == "invoice_processing"
    assert manifest["case_counts"] == {"train_fit": 18, "dev_select": 6, "ood_holdout": 8}
    assert "invoice_processing" not in manifest["case_counts_by_workflow"]["train_fit"]
    assert "invoice_processing" not in manifest["case_counts_by_workflow"]["dev_select"]
    assert manifest["case_counts_by_workflow"]["ood_holdout"] == {"invoice_processing": 8}

    for fname in ("arm_a_train.jsonl", "arm_a_dev.jsonl"):
        wfs = {json.loads(line)["workflow"] for line in (out / fname).read_text().splitlines()}
        assert "invoice_processing" not in wfs
    ood_wfs = {json.loads(line)["workflow"] for line in (out / "arm_a_ood_holdout.jsonl").read_text().splitlines()}
    assert ood_wfs == {"invoice_processing"}
    assert "ood_holdout.parquet" in manifest["files"]

    with pytest.raises(ValueError, match="Unknown holdout_workflow"):
        bmd.build_dataset(
            train_parquet=train_pq,
            out_dir=tmp_path / "bad_lowo",
            dev_per_workflow=2,
            holdout_workflow="nonexistent_workflow",
            skip_sha_check=True,
        )


def test_decontamination_gate_passes_clean_and_catches_duplicates(tmp_path: Path) -> None:
    train_pq = _train_fixture(tmp_path, per_wf=6)
    clean_test_cases = [
        _make_case(wf, 100 + i, split="test", state_prefix="disjoint_eval_horizon")
        for wf in WORKFLOWS
        for i in range(2)
    ]
    clean_test_pq = _write_fixture_parquet(tmp_path / "clean_test.parquet", clean_test_cases)

    manifest = bmd.build_dataset(
        train_parquet=train_pq,
        test_parquet=clean_test_pq,
        out_dir=tmp_path / "clean_out",
        dev_per_workflow=2,
        skip_sha_check=True,
    )
    assert manifest["decontam_vs_test"]["status"] == "passed"
    assert manifest["decontam_vs_test"]["exact_id_overlap"] == 0
    assert manifest["decontam_vs_test"]["exact_state_overlap"] == 0
    assert manifest["decontam_vs_test"]["near_overlap_8gram_jaccard_0_8"] == 0

    # Planted duplicate 1: exact normalized state with a different case ID
    donor = _make_case("customer_service", 0, split="train", state_prefix="train")
    exact_dup = dict(clean_test_cases[0])
    exact_dup["state"] = donor["state"].upper()
    dup_pq = _write_fixture_parquet(tmp_path / "exact_dup_test.parquet", [exact_dup, *clean_test_cases[1:]])
    with pytest.raises(bmd.DecontaminationError, match="exact_state_overlap=1"):
        bmd.build_dataset(
            train_parquet=train_pq,
            test_parquet=dup_pq,
            out_dir=tmp_path / "fail_exact",
            dev_per_workflow=2,
            skip_sha_check=True,
        )

    # Planted duplicate 2: 8-gram Jaccard >= 0.8 near-duplicate
    near_dup = dict(clean_test_cases[0])
    words = bmd._norm_text(donor["state"]).split()
    near_dup["state"] = " ".join(words[:-1] + ["slightly_changed_tail"])
    near_pq = _write_fixture_parquet(tmp_path / "near_dup_test.parquet", [near_dup, *clean_test_cases[1:]])
    with pytest.raises(bmd.DecontaminationError, match="near_overlap=1"):
        bmd.build_dataset(
            train_parquet=train_pq,
            test_parquet=near_pq,
            out_dir=tmp_path / "fail_near",
            dev_per_workflow=2,
            skip_sha_check=True,
        )

    # Guard: test split rows cannot be loaded as training input
    with pytest.raises(ValueError, match="Refusing test row"):
        bmd.build_dataset(
            train_parquet=clean_test_pq,
            out_dir=tmp_path / "fail_test_as_train",
            dev_per_workflow=1,
            skip_sha_check=True,
        )


def test_exact_probability_normalization_and_arm_b_alignment(tmp_path: Path) -> None:
    train_pq = _train_fixture(tmp_path, per_wf=6)
    out = tmp_path / "arms"
    bmd.build_dataset(train_parquet=train_pq, out_dir=out, dev_per_workflow=2, skip_sha_check=True)

    a_rows = [json.loads(line) for line in (out / "arm_a_train.jsonl").read_text().splitlines()]
    b_rows = [json.loads(line) for line in (out / "arm_b_train.jsonl").read_text().splitlines()]
    assert len(a_rows) == len(b_rows) == 16 * 6

    lp_count = 0
    jc_count = 0
    for ra, rb in zip(a_rows, b_rows, strict=True):
        assert ra["id"] == rb["id"]
        assert ra["messages"] == rb["messages"]
        assert ra["row_kind"] == rb["row_kind"]
        assert ra["reasoning_effort"] == "none"
        if rb["row_kind"] == "logprob":
            lp_count += 1
            probs = rb["gold_probs"]
            letters = rb["option_letters"]
            assert len(probs) == len(letters) >= 2
            assert letters == list(bmd.LETTERS[: len(probs)])
            assert all(0.0 <= p <= 1.0 for p in probs)
            assert sum(probs) == 1.0
            ans = ra["messages"][1]["content"]
            assert ans == letters[probs.index(max(probs))]
        else:
            jc_count += 1
            assert rb["row_kind"] == "json_case"
            assert rb["option_letters"] == []
            assert rb["gold_probs"] == []

    assert lp_count == 16 * 5
    assert jc_count == 16

    # Direct stress test on tricky 1/3 repeating sums and tied argmax with >1.0 raw sum
    probs_third = bmd.normalize_gold_probs(
        {"type": "score", "probabilities": {"0": 0.333333, "1": 0.333333, "2": 0.333333}},
        ["0", "1", "2"],
    )
    assert sum(probs_third) == 1.0
    assert math.isclose(probs_third[1], 1.0 / 3.0, rel_tol=1e-6)
    assert probs_third.index(max(probs_third)) == 0

    probs_tie = bmd.normalize_gold_probs(
        {"type": "score", "probabilities": {"0": 0.016667, "1": 0.15, "2": 0.416667, "3": 0.416667}},
        ["0", "1", "2", "3"],
    )
    assert sum(probs_tie) == 1.0
    assert probs_tie.index(max(probs_tie)) == 2


def test_prompt_parity_with_eval_typed_decisions() -> None:
    case = _make_case("invoice_processing", 1)
    qs = json.loads(case["questions"])
    state_raw = case["state"]

    # Choice prompt: sorted keys close < escalate < monitor -> A: close, B: escalate, C: monitor
    lp_choice, opts_choice = bmd.build_logprob_prompt("invoice_processing", state_raw, "action", qs["action"])
    expected_choice = (
        "Workflow: invoice_processing\n"
        f"State:\n{state_raw}\n\n"
        "Question (action, type=choice): Select primary action.\n"
        "Options:\n"
        "A: close — Close ticket directly.\n"
        "B: escalate — Escalate to specialist.\n"
        "C: monitor — Keep under observation.\n\n"
        "Respond with exactly one capital letter from [A, B, C] and nothing else."
    )
    assert lp_choice == expected_choice
    assert opts_choice == ["close", "escalate", "monitor"]

    # Noul without criteria uses exact defaults
    lp_dup, opts_dup = bmd.build_logprob_prompt("invoice_processing", state_raw, "duplicate", qs["duplicate"])
    expected_dup = (
        "Workflow: invoice_processing\n"
        f"State:\n{state_raw}\n\n"
        "Question (duplicate, type=noul): Is this a duplicate entry?\n"
        "Options:\n"
        "A: false — The statement is false.\n"
        "B: true — The statement is true.\n\n"
        "Respond with exactly one capital letter from [A, B] and nothing else."
    )
    assert lp_dup == expected_dup
    assert opts_dup == ["false", "true"]

    # Score prompt
    lp_risk, opts_risk = bmd.build_logprob_prompt("invoice_processing", state_raw, "risk", qs["risk"])
    expected_risk = (
        "Workflow: invoice_processing\n"
        f"State:\n{state_raw}\n\n"
        "Question (risk, type=score): Assess risk severity.\n"
        "Options:\n"
        "A: 0 — Benign\n"
        "B: 1 — Low\n"
        "C: 2 — Moderate\n"
        "D: 3 — High\n\n"
        "Respond with exactly one capital letter from [A, B, C, D] and nothing else."
    )
    assert lp_risk == expected_risk
    assert opts_risk == ["0", "1", "2", "3"]

    # json_case prompt
    jc_prompt = bmd.build_json_case_prompt("invoice_processing", state_raw, qs)
    expected_jc = (
        "Workflow: invoice_processing\n"
        f"State:\n{state_raw}\n\n"
        "Answer all questions below in one minified JSON object with no prose, no markdown, and no code fence.\n"
        "For each question key, set `label` to one of its exact allowed option keys and `confidence` to a float "
        "in [0, 1] giving the probability that your label is correct.\n\n"
        "Questions:\n"
        "action (type=choice): Select primary action.\n"
        "  - close: Close ticket directly.\n"
        "  - escalate: Escalate to specialist.\n"
        "  - monitor: Keep under observation.\n\n"
        "duplicate (type=noul): Is this a duplicate entry?\n"
        "  - false: The statement is false.\n"
        "  - true: The statement is true.\n\n"
        "needs_review (type=noul): Does this case need human review?\n"
        "  - false: No review needed.\n"
        "  - true: Human review required.\n\n"
        "risk (type=score): Assess risk severity.\n"
        "  - 0: Benign\n"
        "  - 1: Low\n"
        "  - 2: Moderate\n"
        "  - 3: High\n\n"
        "severity (type=score): Assess overall impact level.\n"
        "  - 0: None\n"
        "  - 1: Minor\n"
        "  - 2: Moderate\n"
        "  - 3: Major\n"
        "  - 4: Critical\n\n"
        "Required JSON shape:\n"
        '{"action":{"label":"<option>","confidence":0.5},"duplicate":{"label":"<option>","confidence":0.5},'
        '"needs_review":{"label":"<option>","confidence":0.5},"risk":{"label":"<option>","confidence":0.5},'
        '"severity":{"label":"<option>","confidence":0.5}}'
    )
    assert jc_prompt == expected_jc

    # Cross-check eval_typed_decisions_inkling directly when staged or present in sibling eval/
    eval_mod = _load_optional_eval()
    if eval_mod is not None:
        for qid, q in qs.items():
            assert bmd.build_logprob_prompt("invoice_processing", state_raw, qid, q) == eval_mod.build_logprob_prompt(
                "invoice_processing", state_raw, qid, q
            )
        assert jc_prompt == eval_mod.build_json_case_prompt("invoice_processing", state_raw, qs)


def test_json_case_targets_are_valid_minified_calibrated_json(tmp_path: Path) -> None:
    train_pq = _train_fixture(tmp_path, per_wf=6)
    out = tmp_path / "jc_out"
    rc = bmd.main(
        [
            "--train-parquet",
            str(train_pq),
            "--out-dir",
            str(out),
            "--dev-per-workflow",
            "2",
            "--skip-sha-check",
            "--quiet",
        ]
    )
    assert rc == 0

    rows = [json.loads(line) for line in (out / "arm_a_dev.jsonl").read_text().splitlines()]
    jc_rows = [r for r in rows if r["row_kind"] == "json_case"]
    assert len(jc_rows) == 8

    for row in jc_rows:
        target = row["messages"][1]["content"]
        assert "```" not in target
        parsed = json.loads(target)
        assert target == json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
        assert list(parsed.keys()) == ["action", "duplicate", "needs_review", "risk", "severity"]
        for entry in parsed.values():
            assert set(entry.keys()) == {"label", "confidence"}
            assert isinstance(entry["label"], str)
            assert 0.0 <= entry["confidence"] <= 1.0
        # Calibrated probability of label (e.g. needs_review P(true)=0.75, NOT margin 0.5)
        assert math.isclose(parsed["needs_review"]["confidence"], 0.75, abs_tol=1e-6)
        assert math.isclose(parsed["duplicate"]["confidence"], 0.8, abs_tol=1e-6)


def test_conf_decimals_and_train_only_json_case_repeat(tmp_path: Path) -> None:
    train_pq = _train_fixture(tmp_path, per_wf=6)
    base_out = tmp_path / "base_out"
    rep_out = tmp_path / "rep_out"

    rc0 = bmd.main(
        [
            "--train-parquet",
            str(train_pq),
            "--out-dir",
            str(base_out),
            "--dev-per-workflow",
            "2",
            "--skip-sha-check",
            "--quiet",
        ]
    )
    rc1 = bmd.main(
        [
            "--train-parquet",
            str(train_pq),
            "--out-dir",
            str(rep_out),
            "--dev-per-workflow",
            "2",
            "--conf-decimals",
            "2",
            "--json-case-repeat",
            "2",
            "--skip-sha-check",
            "--quiet",
        ]
    )
    assert rc0 == 0 and rc1 == 0

    m0 = json.loads((base_out / "split_manifest.json").read_text())
    m1 = json.loads((rep_out / "split_manifest.json").read_text())
    assert m1["conf_decimals"] == 2
    assert m1["json_case_repeat"] == 2
    assert m0["files"]["dev_select.parquet"]["sha256"] == m1["files"]["dev_select.parquet"]["sha256"]

    tr_rows = [json.loads(line) for line in (rep_out / "arm_b_train.jsonl").read_text().splitlines()]
    dv_rows = [json.loads(line) for line in (rep_out / "arm_b_dev.jsonl").read_text().splitlines()]
    tr_jc = [r for r in tr_rows if r["row_kind"] == "json_case"]
    tr_lp = [r for r in tr_rows if r["row_kind"] == "logprob"]
    dv_jc = [r for r in dv_rows if r["row_kind"] == "json_case"]

    assert len(tr_lp) == 16 * 5
    assert len(tr_jc) == 16 * 2
    assert len({r["id"] for r in tr_rows}) == len(tr_rows)
    assert len(dv_jc) == 8

    parsed_tr = json.loads(tr_jc[0]["messages"][1]["content"])
    assert parsed_tr["severity"]["confidence"] == 0.33


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
