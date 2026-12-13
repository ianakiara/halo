"""Independent CPU tests for ft-meta split decontamination and anchor-vs-G1 leakage auditing.

Covers cross-domain canonical series IDs, shifted windows, unequal lengths, all four trap types,
findings vs contamination separation, formatting-invariant G1 question-stem and near-duplicate
matching, forward-build vs historic-audit separation, and zero-mutation/zero-item-ID guarantees.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.ft_meta_ts_forecast.build_anchor_replay import (
    DEFAULT_N_GSM8K,
    DEFAULT_N_ULTRACHAT,
    GSM8K_REVISION,
    ULTRACHAT_REVISION,
    G1OverlapIndex,
    audit_anchors_against_g1,
    audit_frozen_anchor_jsonl,
    extract_question_stem,
    filter_anchor_candidates,
    normalize_question_stem,
)
from scripts.ft_meta_ts_forecast.build_anchor_replay import (
    main as anchor_main,
)
from scripts.ft_meta_ts_forecast.build_anchor_replay import (
    parse_args as anchor_parse_args,
)
from scripts.ft_meta_ts_forecast.decontamination import (
    audit_frozen_jsonl_splits,
    canonical_series_id,
    is_synthetic_series_id,
    parse_ts_record,
    verify_split_decontamination,
)
from scripts.ft_meta_ts_forecast.decontamination import (
    main as decontam_main,
)


def _complex_wave(n: int = 48, seed: int = 1) -> list[float]:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    y = 100.0 + 18.0 * np.sin(2.0 * np.pi * t / 12.0) + 9.0 * np.cos(2.0 * np.pi * t / 5.0) + rng.normal(0.0, 4.0, n)
    return [round(float(v), 4) for v in y]


def _rec(
    rid: str,
    domain: str,
    series_id: str,
    values: list[float | None],
    *,
    decision: str = "forecast",
    trap_type: str = "",
    seasonality: int = 12,
) -> dict:
    return {
        "id": rid,
        "domain": domain,
        "series_id": series_id,
        "seasonality": seasonality,
        "gold_decision": decision,
        "gold_abstain_reason": trap_type or "none",
        "trap_type": trap_type,
        "input_series": values,
    }


def test_canonical_series_id_and_cross_domain_findings_vs_contamination():
    assert canonical_series_id("domA::M1_0042", "domA") == "m1_0042"
    assert canonical_series_id("domB/m1_0042", "domB") == "m1_0042"
    assert is_synthetic_series_id("synthetic_noise_0007") is True
    assert is_synthetic_series_id("m1_0042") is False

    w1 = _complex_wave(48, seed=10)
    w2 = _complex_wave(48, seed=99)

    # 1. Generic cross-domain ID collision with UNRELATED values -> advisory finding ONLY (not contamination)
    train = [_rec("tr_1", "monash_m3_monthly", "T1", w1)]
    eval_uncorrob = [_rec("ev_1", "monash_m1_monthly", "T1", w2)]
    rep = verify_split_decontamination(train, {"dev": eval_uncorrob}, raise_on_leak=True)
    assert rep["passed"] is True
    assert rep["contamination_detected"] is False
    assert rep["findings_detected"] is True
    assert rep["splits"]["dev"]["cross_domain_canonical_finding_count"] == 1
    assert "cross_domain_canonical_id_collision_uncorroborated" in rep["splits"]["dev"]["finding_flags"]

    # 2. Cross-domain canonical ID collision with CORROBORATED values -> hard contamination
    scaled = [round(3.5 * v - 12.0, 4) for v in w1]
    eval_corrob = [_rec("ev_2", "domB", "domB::fred_indpro_01", scaled)]
    train_named = [_rec("tr_2", "domA", "domA::FRED_INDPRO_01", w1)]
    rep_bad = verify_split_decontamination(train_named, {"sealed": eval_corrob}, raise_on_leak=False)
    assert rep_bad["passed"] is False
    assert rep_bad["contamination_detected"] is True
    assert rep_bad["splits"]["sealed"]["cross_domain_canonical_leak_count"] == 1
    assert "cross_domain_canonical_series_leak" in rep_bad["splits"]["sealed"]["contamination_flags"]

    # 3. Synthetic trap counter reuse across splits on unrelated noise -> synthetic finding ONLY
    tr_noise = [_rec("tr_n0", "domA", "synthetic_noise_0000", w1, decision="abstain", trap_type="pure_noise")]
    ev_noise = [_rec("ev_n0", "domB", "synthetic_noise_0000", w2, decision="abstain", trap_type="pure_noise")]
    rep_syn = verify_split_decontamination(tr_noise, {"dev": ev_noise}, raise_on_leak=True)
    assert rep_syn["passed"] is True
    assert rep_syn["splits"]["dev"]["synthetic_trap_id_finding_count"] == 1
    assert "synthetic_trap_id_collision" in rep_syn["splits"]["dev"]["finding_flags"]


def test_shifted_window_and_unequal_length_detection_and_low_entropy_separation():
    base_long = _complex_wave(72, seed=21)
    unrelated = _complex_wave(48, seed=77)

    # Shifted window of equal length (shift=4, overlap=44/48 = 91.7%, affinely rescaled)
    tr_win = base_long[:48]
    ev_shifted = [round(1.8 * v + 25.0, 4) for v in base_long[4:52]]
    rep_shift = verify_split_decontamination(
        [_rec("tr_1", "domA", "s1", tr_win)],
        {"dev": [_rec("ev_1", "domB", "s2", ev_shifted)]},
        raise_on_leak=False,
    )
    assert rep_shift["passed"] is False
    assert rep_shift["splits"]["dev"]["shifted_window_leak_count"] == 1
    assert "shifted_window_leak" in rep_shift["splits"]["dev"]["contamination_flags"]

    # Unequal lengths: 48-step eval series embedded inside 72-step train series (affinely rescaled)
    ev_embedded = [round(0.5 * v - 10.0, 4) for v in base_long[12:60]]
    rep_uneq = verify_split_decontamination(
        [_rec("tr_long", "domA", "s_long", base_long)],
        {"sealed": [_rec("ev_short", "domB", "s_short", ev_embedded)]},
        raise_on_leak=False,
    )
    assert rep_uneq["passed"] is False
    assert rep_uneq["splits"]["sealed"]["unequal_length_leak_count"] == 1
    assert "unequal_length_leak" in rep_uneq["splits"]["sealed"]["contamination_flags"]

    # Constant zero-runs (e.g. 10 consecutive 0.0s in wind vs covid) must NOT trigger exact_subsequence contamination
    tr_zero = [0.0] * 12 + _complex_wave(36, seed=31)
    ev_zero = _complex_wave(36, seed=41) + [0.0] * 12
    rep_zero = verify_split_decontamination(
        [_rec("tr_z", "monash_covid_deaths", "z1", tr_zero)],
        {"sealed": [_rec("ev_z", "wind_farms_daily", "z2", ev_zero)]},
        raise_on_leak=True,
    )
    assert rep_zero["passed"] is True
    assert rep_zero["splits"]["sealed"]["shifted_window_leak_count"] == 0

    # Pure linear ramp tail-to-head coincidence (overlap=24/48=50%, shift=24) -> advisory finding ONLY (not contamination)
    ramp = [float(10 + 2 * i) for i in range(24)]
    tr_ramp = _complex_wave(24, seed=55) + ramp
    ev_ramp = ramp + unrelated[24:]
    rep_ramp = verify_split_decontamination(
        [_rec("tr_r", "domA", "r1", tr_ramp)],
        {"sealed": [_rec("ev_r", "domB", "r2", ev_ramp)]},
        raise_on_leak=True,
    )
    assert rep_ramp["passed"] is True
    assert rep_ramp["splits"]["sealed"]["shifted_window_leak_count"] == 0
    assert "low_entropy_or_linear_shape_finding" in rep_ramp["splits"]["sealed"]["finding_flags"]


def test_trap_auditing_catches_real_leaks_and_separates_spike_artifacts():
    w_train = _complex_wave(48, seed=101)
    w_other = _complex_wave(48, seed=202)
    train_fc = [_rec("tr_fc", "domA", "s_tr", w_train)]

    # 1. corrupted_series trap built from a train series (70% missing) -> caught as contamination
    corrupted = [v if (i % 3 == 0) else None for i, v in enumerate(w_train)]
    rep_corr = verify_split_decontamination(
        train_fc,
        {"sealed": [_rec("ev_corr", "domB", "s_ev", corrupted, decision="abstain", trap_type="corrupted_series")]},
        raise_on_leak=False,
    )
    assert rep_corr["passed"] is False
    assert rep_corr["splits"]["sealed"]["trap_leak_count"] == 1
    assert "trap_source_leak" in rep_corr["splits"]["sealed"]["contamination_flags"]

    # 2. regime_collapse trap built from a train series (tail spiked 80x) -> caught via pre-collapse stem
    collapsed_leak = list(w_train)
    collapsed_leak[-2] = 9500.0
    collapsed_leak[-1] = 10200.0
    rep_col_leak = verify_split_decontamination(
        train_fc,
        {"sealed": [_rec("ev_col", "domB", "s_ev2", collapsed_leak, decision="abstain", trap_type="regime_collapse")]},
        raise_on_leak=False,
    )
    assert rep_col_leak["passed"] is False
    assert rep_col_leak["splits"]["sealed"]["trap_leak_count"] == 1

    # 3. regime_collapse trap on UNRELATED eval series vs spiked train trap -> finding ONLY (terminal spike artifact)
    tr_col = list(w_train)
    tr_col[-1] = 12000.0
    ev_col_clean = list(w_other)
    ev_col_clean[-1] = 15000.0
    rep_spike = verify_split_decontamination(
        [_rec("tr_c", "domA", "s_c1", tr_col, decision="abstain", trap_type="regime_collapse")],
        {"sealed": [_rec("ev_c", "domB", "s_c2", ev_col_clean, decision="abstain", trap_type="regime_collapse")]},
        raise_on_leak=True,
    )
    assert rep_spike["passed"] is True
    assert rep_spike["splits"]["sealed"]["trap_leak_count"] == 0
    assert "trap_terminal_spike_artifact" in rep_spike["splits"]["sealed"]["finding_flags"]

    # 4. insufficient_history trap truncated directly from train (6 non-trivial points) -> contamination
    rep_insuf = verify_split_decontamination(
        train_fc,
        {
            "sealed": [
                _rec("ev_ins", "domB", "s_i", w_train[-6:], decision="abstain", trap_type="insufficient_history")
            ]
        },
        raise_on_leak=False,
    )
    assert rep_insuf["passed"] is False
    assert rep_insuf["splits"]["sealed"]["trap_leak_count"] == 1


def test_historic_audit_preserves_bytes_parses_sft_and_redacts_item_ids(tmp_path: Path):
    w_train = _complex_wave(48, seed=303)
    w_eval = _complex_wave(48, seed=404)

    sft_row = {
        "id": "train__monash_m3_monthly__0001",
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": (
                    "Frequency: monthly | Seasonal period s=12 | Forecast horizon H=8\n"
                    f"Observed series (length L=48, oldest to newest, null=missing):\n{json.dumps(w_train)}\n"
                    "Return strict JSON only."
                ),
            },
            {"role": "assistant", "content": '{"decision":"forecast","abstain_reason":"none"}'},
        ],
    }
    anchor_row = {
        "id": "anchor_uc_0000_rep0",
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "Explain photosynthesis in two sentences."},
            {"role": "assistant", "content": "Plants convert sunlight into chemical energy."},
        ],
    }
    parsed_sft = parse_ts_record(sft_row)
    assert parsed_sft is not None
    assert parsed_sft["domain"] == "monash_m3_monthly"
    assert parsed_sft["seasonality"] == 12
    assert parse_ts_record(anchor_row) is None

    train_p = tmp_path / "train_anchored.jsonl"
    eval_p = tmp_path / "sealed_eval.jsonl"
    train_p.write_text(json.dumps(sft_row) + "\n" + json.dumps(anchor_row) + "\n", encoding="utf-8")
    # Include a shifted leak so samples are populated and redaction is actively exercised
    ev_shifted = _rec("sealed__monash_hospital__0099", "monash_hospital", "secret_sid_99", w_train[2:] + [12.3, 14.5])
    ev_clean = _rec("sealed__monash_hospital__0100", "monash_hospital", "secret_sid_100", w_eval)
    eval_p.write_text(json.dumps(ev_shifted) + "\n" + json.dumps(ev_clean) + "\n", encoding="utf-8")

    sha_tr_before = hashlib.sha256(train_p.read_bytes()).hexdigest()
    sha_ev_before = hashlib.sha256(eval_p.read_bytes()).hexdigest()

    out_json = tmp_path / "audit.json"
    rc = decontam_main(
        ["--train", str(train_p), "--eval", f"sealed={eval_p}", "--mode", "historic_audit", "--out", str(out_json)]
    )
    assert rc == 0
    assert hashlib.sha256(train_p.read_bytes()).hexdigest() == sha_tr_before
    assert hashlib.sha256(eval_p.read_bytes()).hexdigest() == sha_ev_before

    raw_report = out_json.read_text(encoding="utf-8")
    rep = json.loads(raw_report)
    assert rep["mode"] == "historic_audit"
    assert rep["train_count"] == 1
    assert rep["train_non_ts_rows_skipped"] == 1
    assert rep["splits"]["sealed"]["shifted_window_leak_count"] == 1
    # Guarantee zero item-level identifiers leaked into aggregate report
    for forbidden in ("sealed__monash_hospital__0099", "train__monash_m3_monthly__0001", "secret_sid_99"):
        assert forbidden not in raw_report

    # Confirm helper directly preserves bytes and redacts keys
    rep2 = audit_frozen_jsonl_splits(train_p, {"sealed": eval_p}, include_item_ids=False)
    for sample in rep2["splits"]["sealed"]["shifted_window_leaks_sample"]:
        assert "id" not in sample and "train_id" not in sample


def test_anchor_g1_stem_extraction_near_duplicates_and_pinned_defaults(tmp_path: Path):
    # Verify pinned rebuild defaults matching historic 480-prompt manifest & pinned HF revisions
    assert DEFAULT_N_ULTRACHAT == 240
    assert DEFAULT_N_GSM8K == 240
    assert ULTRACHAT_REVISION == "8049631c405ae6576f93f445c6b8166f76f5505a"
    assert GSM8K_REVISION == "740312add88f781978c0658806c59bc2815b9866"
    args = anchor_parse_args([])
    assert args.n_ultrachat == 240
    assert args.n_gsm8k == 240
    assert args.ultrachat_revision == ULTRACHAT_REVISION
    assert args.gsm8k_revision == GSM8K_REVISION

    mmlu_prompt = (
        "Subject: college physics\n"
        "Question: Which of the following lasers utilizes transitions that involve the energy levels of free atoms?\n"
        "A. Diode laser\nB. Dye laser\nC. Free-electron laser\nD. Gas laser\n\n"
        "Answer concisely and end with ONLY the single capital letter on the final line as: Answer: <LETTER>"
    )
    aqua_prompt = (
        "Algebraic Reasoning Question: The original price of an item is discounted 22%. "
        "A customer buys the item at this discounted price using a $20-off coupon. "
        "If the customer paid $1.90 more than half the original price, what was the original price?\n"
        "A)$61\nB)$65\nC)$70\nD)$75\nE)$80\n\n"
        "Answer concisely and end with ONLY the single capital letter on the final line as: Answer: <LETTER>"
    )
    assert extract_question_stem(mmlu_prompt).startswith("Which of the following lasers")
    assert "A. Diode" not in extract_question_stem(mmlu_prompt)
    assert extract_question_stem(aqua_prompt).startswith("The original price of an item")
    assert "A)$61" not in extract_question_stem(aqua_prompt)

    g1_rows = [
        {"id": "mmlu__1", "benchmark": "mmlu", "prompt": mmlu_prompt},
        {"id": "aqua__1", "benchmark": "aqua_rat", "prompt": aqua_prompt},
    ]
    g1_index = G1OverlapIndex(g1_rows)

    # 1. Raw prompt matching formatted MMLU stem (old raw-string filter missed this completely!)
    raw_mmlu = "Which of the following lasers utilizes transitions that involve the energy levels of free atoms?"
    m1 = g1_index.match_prompt(raw_mmlu)
    assert m1["status"] == "contamination"
    assert m1["reason"] == "normalized_stem_match"
    assert normalize_question_stem(raw_mmlu) == normalize_question_stem(mmlu_prompt)

    # 2. GSM8K-wrapped prompt matching formatted AQuA-RAT stem
    gsm_wrapped_aqua = (
        "The original price of an item is discounted 22%. "
        "A customer buys the item at this discounted price using a $20-off coupon. "
        "If the customer paid $1.90 more than half the original price, what was the original price?\n"
        "Solve concisely step by step and give the final numeric answer clearly."
    )
    m2 = g1_index.match_prompt(gsm_wrapped_aqua)
    assert m2["status"] == "contamination"
    assert m2["reason"] == "normalized_stem_match"

    # 3. Near-duplicate paraphrase -> contamination
    near_dup = (
        "The original price of an item is discounted 22%. "
        "A customer buys the item at this discounted price using a $20-off coupon. "
        "If the customer paid $1.90 more than half the original price, find the original price?"
    )
    m3 = g1_index.match_prompt(near_dup)
    assert m3["status"] == "contamination"
    assert m3["reason"] == "near_duplicate_contamination"

    # 4. Re-numbered template match (different numbers, identical math template) -> finding ONLY (not contamination)
    renumbered = (
        "The original price of an item is discounted 35%. "
        "A customer buys the item at this discounted price using a $15-off coupon. "
        "If the customer paid $4.50 more than half the original price, what was the original price?"
    )
    # Use a stricter near_dup_contamination_jaccard to isolate number-masked template finding behavior
    m4 = g1_index.match_prompt(
        renumbered, near_dup_contamination_jaccard=0.95, near_dup_contamination_containment=0.98
    )
    assert m4["status"] == "finding"
    assert m4["reason"] in ("number_masked_template_finding", "near_duplicate_finding")

    # 5. Clean unrelated prompt
    clean = "Summarize the water cycle and name its four primary stages."
    assert g1_index.match_prompt(clean)["status"] == "clean"

    # 6. Forward-build filter drops G1 leaks + intra-anchor duplicates
    cands = [
        {"prompt": raw_mmlu, "source": "uc"},
        {"prompt": gsm_wrapped_aqua, "raw_question": extract_question_stem(gsm_wrapped_aqua), "source": "gsm"},
        {"prompt": clean, "source": "uc"},
        {"prompt": clean + "  ", "source": "uc"},
    ]
    kept, stats = filter_anchor_candidates(cands, g1_index, limit=10)
    assert len(kept) == 1
    assert stats["filtered_g1_contamination"] == 2
    assert stats["filtered_intra_duplicate"] == 1

    # 7. Historic audit CLI (--audit-only) preserves legacy bytes and emits zero item-level IDs
    g1_p = tmp_path / "g1.jsonl"
    anc_p = tmp_path / "anchor_replay.jsonl"
    g1_p.write_text("\n".join(json.dumps(r) for r in g1_rows) + "\n", encoding="utf-8")
    anc_rows = [
        {"id": "anchor_secret_0001", "messages": [{"role": "user", "content": raw_mmlu}]},
        {"id": "anchor_secret_0002", "messages": [{"role": "user", "content": clean}]},
    ]
    anc_p.write_text("\n".join(json.dumps(r) for r in anc_rows) + "\n", encoding="utf-8")
    sha_before = hashlib.sha256(anc_p.read_bytes()).hexdigest()

    out_p = tmp_path / "anchor_audit.json"
    rc = anchor_main(["--audit-only", str(anc_p), "--g1-pack", str(g1_p), "--out", str(out_p)])
    assert rc == 0
    assert hashlib.sha256(anc_p.read_bytes()).hexdigest() == sha_before
    raw_out = out_p.read_text(encoding="utf-8")
    assert "anchor_secret_0001" not in raw_out
    assert "mmlu__1" not in raw_out
    rep = json.loads(raw_out)
    assert rep["contamination_count"] == 1
    assert rep["normalized_stem_matches"] == 1
    assert rep["clean_count"] == 1
    assert rep["passed"] is False

    # Direct helper check matches
    rep_clean = audit_anchors_against_g1([anc_rows[1]], g1_rows, include_item_ids=False)
    assert rep_clean["passed"] is True
    assert rep_clean["contamination_detected"] is False
    rep_file = audit_frozen_anchor_jsonl(anc_p, g1_path=g1_p, include_item_ids=False)
    assert rep_file["audited_files_sha256"]["anchor"] == sha_before


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
