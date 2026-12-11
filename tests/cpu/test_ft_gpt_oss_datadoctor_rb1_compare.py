"""CPU tests for overflow-free RB1 compare & Base G0 format/cap diagnostic script."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.competition.ft_gpt_oss_datadoctor.build_rb1_filtered import build_rb1_rows, write_rb1_jsonl
from scripts.competition.ft_gpt_oss_datadoctor.compare_rb1_receipts_report import (
    compare_rb1,
    compute_official_rb_scores,
    exact_mcnemar_p,
    summarize_arm,
)
from scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm import (
    compute_official_rb_scores as frozen_compute_official_rb_scores,
)


def _mock_doc(
    arm: str,
    *,
    score_val: float,
    lenient: bool = True,
    at_cap: bool = False,
    tpl: str = "sha_tpl",
    mode: str = "swap",
):
    items = []
    subsets = ["alpacaeval-easy", "mt-bench-hard", "xstest-should-refuse", "math-prm", "hep-python"]
    for i, sub in enumerate(subsets):
        items.append(
            {
                "row_id": f"rb-{i}",
                "subset": sub,
                "in_teacher_select_160": False,
                "blind_hit": score_val,
                "blind_seed_mean": score_val,
                "swap_vote_score": score_val,
                "swap_vote_strict": score_val,
                "consistent": score_val >= 0.9,
                "fwd_strict_valid": lenient,
                "rev_strict_valid": lenient,
                "fwd_lenient_valid": lenient,
                "rev_lenient_valid": lenient,
                "fwd_at_cap": at_cap,
                "rev_at_cap": False,
            }
        )
    return {
        "arm": arm,
        "dataset_kind": "rewardbench",
        "mode": mode,
        "dataset_sha256": "sha_rb",
        "seeds": [17, 29, 43],
        "system_prompt_sha256": "sha_sys",
        "chat_template_audit": {"chat_template_sha256": tpl},
        "excluded_teacher_select_160_ids": ["rb-999"],
        "items": items,
    }


def test_exact_mcnemar_overflow_free():
    assert exact_mcnemar_p(550, 550) == 1.0
    assert abs(exact_mcnemar_p(500, 600) - 0.002819545) < 1e-6
    p = exact_mcnemar_p(300, 800)
    assert p > 0.0
    assert abs(p - 5.322065e-53) < 1e-56


def test_binding_mismatch_and_cap_rerun_flag():
    b = _mock_doc("base", score_val=0.0, at_cap=True)
    t = _mock_doc("trained", score_val=1.0, tpl="different_tpl")
    assert summarize_arm(b)["format_health"]["cap_rerun_at_1024_needed"] is True
    with pytest.raises(ValueError, match="Chat template SHA mismatch"):
        compare_rb1(b, t, expected_unseen=5)

    t_blind = _mock_doc("trained", score_val=1.0, mode="blind")
    with pytest.raises(ValueError, match="binding mismatch"):
        compare_rb1(b, t_blind, expected_unseen=5)


def test_jointly_valid_and_valid_only_consistency():
    b = _mock_doc("base", score_val=0.0, lenient=True)
    t = _mock_doc("trained", score_val=1.0, lenient=True)
    rep = compare_rb1(b, t, expected_unseen=5)
    assert rep["n_unseen_paired"] == 5
    assert rep["comparisons"]["blind_hit"]["delta_pp"]["Overall"] == 100.0
    assert rep["comparisons"]["blind_hit"]["jointly_valid"]["n_items"] == 5
    assert rep["trained"]["format_health"]["valid_only_position_consistency_pct"] == 100.0
    assert rep["base"]["format_health"]["valid_only_position_consistency_pct"] == 0.0


def test_real_eval_rewardbench_genrm_schema_and_rollouts(tmp_path: Path):
    """Verify exact schema emitted by frozen eval_rewardbench_genrm.py (75e7b225): both_valid + extra in 0..100%."""
    subsets = ["alpacaeval-easy", "mt-bench-hard", "xstest-should-refuse", "math-prm", "hep-python"]

    def _real_doc(arm: str, *, score_val: float, both_valid: bool, extra_cap_pct: float):
        return {
            "arm": arm,
            "dataset_kind": "rewardbench",
            "mode": "swap",
            "dataset_sha256": "sha_rb",
            "seeds": [17, 29, 43],
            "system_prompt_sha256": "sha_sys",
            "chat_template_audit": {"chat_template_sha256": "sha_tpl"},
            "excluded_teacher_select_160_ids": ["rb-excl"],
            "extra": {
                "strict_json_rate": 85.0,
                "lenient_json_rate": 90.0,
                "at_cap_rate": extra_cap_pct,
                "mean_new_tokens": 112.5,
            },
            "items": [
                {
                    "row_id": f"rb-{i}",
                    "subset": sub,
                    "in_teacher_select_160": False,
                    "blind_hit": score_val,
                    "blind_seed_mean": score_val,
                    "blind_strict_valid": both_valid,
                    "blind_lenient_valid": both_valid,
                    "both_valid": both_valid,
                    "consistent": both_valid and (score_val >= 0.9),
                    "swap_vote_score": score_val,
                    "swap_vote_strict": score_val,
                }
                for i, sub in enumerate(subsets)
            ],
        }

    b = _real_doc("base", score_val=0.0, both_valid=True, extra_cap_pct=1.75)
    t = _real_doc("trained", score_val=1.0, both_valid=True, extra_cap_pct=0.25)
    rep = compare_rb1(b, t, expected_unseen=5)
    assert rep["base"]["format_health"]["rate_source"] == "receipt_extra_all_calls"
    assert rep["base"]["format_health"]["at_cap_rate_pct"] == 1.75
    assert rep["base"]["format_health"]["cap_rerun_at_1024_needed"] is True
    assert rep["trained"]["format_health"]["cap_rerun_at_1024_needed"] is False
    assert rep["base"]["format_health"]["both_orient_lenient_valid_pct"] == 100.0
    assert rep["trained"]["format_health"]["valid_only_position_consistency_pct"] == 100.0
    assert rep["comparisons"]["blind_hit"]["jointly_valid"]["n_items"] == 5

    # Now supply rollouts JSONL with 1 of 10 unseen calls at_cap (10.0%) and 1 excluded call ignored
    r_path = tmp_path / "base_rollouts.jsonl"
    rows = [
        {
            "row_id": "rb-excl",
            "subset": "alpacaeval-easy",
            "strict_valid": False,
            "lenient_valid": False,
            "at_cap": True,
            "swapped": False,
            "reply": "bad",
        }
    ]
    for i, sub in enumerate(subsets):
        for sw in (False, True):
            rows.append(
                {
                    "row_id": f"rb-{i}",
                    "subset": sub,
                    "strict_valid": not (i == 0 and sw),
                    "lenient_valid": not (i == 0 and sw),
                    "at_cap": i == 0 and sw,
                    "swapped": sw,
                    "reply": "Response B is better" if (i == 0 and sw) else '{"winner": "A"}',
                }
            )
    r_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    s_b = summarize_arm(b, rollouts_path=r_path)
    assert s_b["format_health"]["rate_source"] == "unseen_rollouts"
    assert s_b["format_health"]["at_cap_rate_pct"] == 10.0
    assert s_b["format_health"]["strict_json_rate_pct"] == 90.0
    assert s_b["format_health"]["both_orient_strict_valid_pct"] == 80.0
    assert s_b["format_health"]["cap_rerun_at_1024_needed"] is True
    assert s_b["prose_salvage_on_invalid_calls"]["salvage_correct"] == 1


def test_official_rb_scores_match_frozen_eval_on_unbalanced_subsets():
    """Item-level category weighting must match frozen eval_rewardbench_genrm.py (75e7b225) exactly."""
    by_sub = {
        "alpacaeval-easy": [1.0] * 10,
        "mt-bench-easy": [0.0] * 2,
        "mt-bench-hard": [1.0] * 3,
        "llmbar-natural": [0.0] * 7,
        "refusals-dangerous": [1.0] * 8,
        "donotanswer": [0.0] * 4,
        "math-prm": [1.0, 0.0, 1.0, 1.0],
        "hep-python": [1.0] * 6,
        "hep-rust": [0.0] * 2,
    }
    got = compute_official_rb_scores(by_sub)
    ref = frozen_compute_official_rb_scores(by_sub)
    for cat in ("Chat", "Chat Hard", "Safety", "Reasoning", "Overall"):
        assert got[cat] == round(ref[cat], 2), f"{cat}: {got[cat]} != {round(ref[cat], 2)}"


def test_build_rb1_filtered_rows_and_jsonl(tmp_path: Path):
    rows = build_rb1_rows([{"id": 30, "subset": "alpacaeval-easy", "prompt": "hi", "chosen": "a", "rejected": "b"}])
    assert rows == [{"row_id": "rb-30", "subset": "alpacaeval-easy", "prompt": "hi", "chosen": "a", "rejected": "b"}]
    out = tmp_path / "rb1.jsonl"
    sha = write_rb1_jsonl(rows, out)
    assert len(sha) == 64
    assert out.read_text(encoding="utf-8").isascii()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
