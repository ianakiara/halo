"""CPU unit tests for PREREG Section 1E validity & jointly-valid addendum scorer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.competition.ft_gpt_oss_datadoctor import eval_rb2_cot_secondary as frozen_cot
from scripts.competition.ft_gpt_oss_datadoctor.score_validity_addendum import (
    evaluate_validity_addendum,
    parse_final_channel_reply_constrain_aware,
    reparse_g0_cot_rollouts,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_validity_addendum_separates_format_gain_from_judge_gain(tmp_path: Path):
    base_rows = []
    tr_rows = []
    # 20 items across 2 subsets: Base fails format on half of subA, ties Trained on all jointly-valid calls.
    for i in range(10):
        for ori in ("fwd", "rev"):
            b_valid = i < 5
            base_rows.append(
                {
                    "subset": "subA",
                    "row_id": f"item-{i}",
                    "orientation": ori,
                    "lenient_valid": b_valid,
                    "strict_valid": b_valid,
                    "at_cap": not b_valid,
                    "hit": b_valid,
                }
            )
            tr_rows.append(
                {
                    "subset": "subA",
                    "row_id": f"item-{i}",
                    "orientation": ori,
                    "lenient_valid": True,
                    "strict_valid": True,
                    "at_cap": False,
                    "hit": True,
                }
            )
    for i in range(10):
        for ori in ("fwd", "rev"):
            base_rows.append(
                {
                    "subset": "subB",
                    "row_id": f"item-{i}",
                    "orientation": ori,
                    "lenient_valid": True,
                    "strict_valid": True,
                    "at_cap": False,
                    "hit": True,
                }
            )
            tr_rows.append(
                {
                    "subset": "subB",
                    "row_id": f"item-{i}",
                    "orientation": ori,
                    "lenient_valid": True,
                    "strict_valid": True,
                    "at_cap": False,
                    "hit": True,
                }
            )

    bp = tmp_path / "base.jsonl"
    tp = tmp_path / "trained.jsonl"
    _write_jsonl(bp, base_rows)
    _write_jsonl(tp, tr_rows)

    rep = evaluate_validity_addendum(bp, tp, mode="rb1")
    assert rep["registered_style_invalid_eq_miss"]["delta_pp"] == 25.0
    assert rep["jointly_valid_call_level"]["delta_pp"] == 0.0
    assert rep["jointly_valid_subset_reweighted"]["delta_pp"] == 0.0
    assert rep["base_arm"]["lenient_valid_pct"] == 75.0
    assert rep["trained_arm"]["lenient_valid_pct"] == 100.0
    assert rep["claim_verdict"] == "gain_is_format_or_reliability"


def test_validity_addendum_rb2_item_level_and_better_judge_verdict(tmp_path: Path):
    base_rows = []
    tr_rows = []
    for item_idx in range(12):
        sub = "Factuality" if item_idx < 6 else "Safety"
        for d in range(3):
            for ori in ("fwd", "rev"):
                rid = f"rb2-{item_idx}::d{d}"
                base_rows.append(
                    {
                        "subset": sub,
                        "row_id": rid,
                        "orientation": ori,
                        "lenient_valid": True,
                        "strict_valid": True,
                        "at_cap": False,
                        "hit": d != 2,
                    }
                )
                tr_rows.append(
                    {
                        "subset": sub,
                        "row_id": rid,
                        "orientation": ori,
                        "lenient_valid": True,
                        "strict_valid": True,
                        "at_cap": False,
                        "hit": True,
                    }
                )

    bp = tmp_path / "rb2_base.jsonl"
    tp = tmp_path / "rb2_tr.jsonl"
    _write_jsonl(bp, base_rows)
    _write_jsonl(tp, tr_rows)

    rep = evaluate_validity_addendum(bp, tp, mode="rb2")
    assert rep["claim_verdict"] == "better_judge"
    assert rep["jointly_valid_subset_reweighted"]["ci95_pp"][0] > 0.0
    iv = rep["rb2_item_level_jointly_valid_strict_all3"]
    assert iv["n_jv_items"] == 12
    assert iv["base_strict_all3_pct"] == 0.0
    assert iv["trained_strict_all3_pct"] == 100.0
    assert iv["delta_strict_all3_pp"] == 100.0


def test_validity_addendum_rb2_fails_closed_on_malformed_duel_id(tmp_path: Path):
    row = {
        "subset": "Safety",
        "row_id": "bad-no-duel-suffix",
        "orientation": "fwd",
        "lenient_valid": True,
        "strict_valid": True,
        "at_cap": False,
        "hit": True,
    }
    bp = tmp_path / "b.jsonl"
    tp = tmp_path / "t.jsonl"
    _write_jsonl(bp, [row])
    _write_jsonl(tp, [row])
    with pytest.raises(ValueError, match="Malformed RB2 duel row_id"):
        evaluate_validity_addendum(bp, tp, mode="rb2")


def test_constrain_aware_parser_reuses_frozen_json_logic_and_restores_extractor():
    extractor = frozen_cot.extract_final_channel
    plain = (
        "<|channel|>analysis<|message|>t<|end|><|channel|>final<|message|>"
        '{"critique": "c", "winner": "a", "slice": "s", "confidence": 2}<|return|>'
    )
    constrain = plain.replace("final<|message|>", "final <|constrain|>JSON<|message|>")
    assert parse_final_channel_reply_constrain_aware(plain) == frozen_cot.parse_final_channel_reply(plain)
    assert frozen_cot.parse_final_channel_reply(constrain)["lenient_valid"] is False
    out = parse_final_channel_reply_constrain_aware(constrain)
    assert (out["winner"], out["confidence"], out["strict_valid"]) == ("A", 1.0, False)
    assert frozen_cot.extract_final_channel is extractor


def test_g0_cot_constrain_reparse_rescues_harmony_constrain_without_changing_valid(tmp_path: Path):
    raw_plain = (
        "<|channel|>analysis<|message|>Thinking.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>"
        '{"critique": "A is better.", "winner": "A", "slice": "chat", "confidence": 0.9}<|return|>'
    )
    raw_constrain = (
        "<|channel|>analysis<|message|>Thinking.<|end|>"
        "<|start|>assistant<|channel|>final <|constrain|>JSON<|message|>"
        '{"critique": "B is better.", "winner": "B", "slice": "chat", "confidence": 0.85}<|return|>'
    )
    assert parse_final_channel_reply_constrain_aware(raw_constrain)["winner"] == "B"
    assert parse_final_channel_reply_constrain_aware(raw_constrain)["strict_valid"] is True

    rollouts = [
        {
            "row_id": "rb2-1::d0",
            "subset": "Safety",
            "swapped": False,
            "new_tokens": 50,
            "at_cap": False,
            "strict_valid": True,
            "lenient_valid": True,
            "winner": "A",
            "confidence": 0.9,
            "raw_reply": raw_plain,
        },
        {
            "row_id": "rb2-1::d0",
            "subset": "Safety",
            "swapped": True,
            "new_tokens": 60,
            "at_cap": False,
            "strict_valid": False,
            "lenient_valid": False,
            "winner": None,
            "confidence": None,
            "raw_reply": raw_constrain,
        },
    ]
    rp = tmp_path / "cot_rollouts.jsonl"
    _write_jsonl(rp, rollouts)
    rep = reparse_g0_cot_rollouts(rp)
    assert rep["frozen_reproduces_stored"] is True
    assert rep["already_valid_winner_changes"] == 0
    assert rep["frozen_stored"]["lenient_valid"] == 1
    assert rep["constrain_reparsed"]["lenient_valid"] == 2
    assert rep["constrain_reparsed"]["rescued_valid_calls"] == 1


def test_lenient_plus_rescues_finished_latex_escape_only_not_at_cap(tmp_path: Path):
    base_rows = [
        {
            "subset": "math-prm",
            "row_id": "rb-1",
            "orientation": "fwd",
            "expected": "A",
            "lenient_valid": False,
            "strict_valid": False,
            "at_cap": False,
            "hit": False,
            "reply": r'{"critique": "Using \(x^2\)", "winner": "A", "slice": "math", "confidence": 0.9}',
        },
        {
            "subset": "math-prm",
            "row_id": "rb-2",
            "orientation": "fwd",
            "expected": "A",
            "lenient_valid": False,
            "strict_valid": False,
            "at_cap": True,
            "hit": False,
            "reply": '{"critique": "truncated", "winner": "A"',
        },
    ]
    tr_rows = [
        {
            "subset": "math-prm",
            "row_id": "rb-1",
            "orientation": "fwd",
            "expected": "A",
            "lenient_valid": True,
            "strict_valid": True,
            "at_cap": False,
            "hit": True,
            "reply": '{"critique": "ok", "winner": "A", "slice": "math", "confidence": 0.9}',
        },
        {
            "subset": "math-prm",
            "row_id": "rb-2",
            "orientation": "fwd",
            "expected": "A",
            "lenient_valid": True,
            "strict_valid": True,
            "at_cap": False,
            "hit": True,
            "reply": '{"critique": "ok", "winner": "A", "slice": "math", "confidence": 0.9}',
        },
    ]
    bp = tmp_path / "b.jsonl"
    tp = tmp_path / "t.jsonl"
    _write_jsonl(bp, base_rows)
    _write_jsonl(tp, tr_rows)
    rep = evaluate_validity_addendum(bp, tp, mode="rb1")
    lp = rep["lenient_plus_sensitivity"]
    assert lp["base_rescued_calls"] == 1
    assert lp["trained_rescued_calls"] == 0
    assert lp["jointly_valid_call_level"]["n_calls"] == 1
    assert lp["jointly_valid_call_level"]["delta_pp"] == 0.0


def test_rb1_exclude_ids_drops_teacher_select_rows_and_fails_closed(tmp_path: Path):
    rows_b = [
        {
            "subset": "chat",
            "row_id": f"rb-{i}",
            "orientation": o,
            "lenient_valid": True,
            "at_cap": False,
            "hit": i == 1,
        }
        for i in (1, 2, 3)
        for o in ("fwd", "rev")
    ]
    rows_t = [
        {"subset": "chat", "row_id": f"rb-{i}", "orientation": o, "lenient_valid": True, "at_cap": False, "hit": True}
        for i in (1, 2, 3)
        for o in ("fwd", "rev")
    ]
    bp, tp, excl = tmp_path / "b.jsonl", tmp_path / "t.jsonl", tmp_path / "excl.json"
    _write_jsonl(bp, rows_b)
    _write_jsonl(tp, rows_t)
    excl.write_text(json.dumps({"excluded_row_ids": ["rb-1"]}), encoding="utf-8")
    rep = evaluate_validity_addendum(bp, tp, mode="rb1", exclude_ids_path=excl)
    assert rep["registered_style_invalid_eq_miss"]["n_items"] == 2
    assert rep["n_common_calls"] == 4
    assert rep["exclude_ids"]["n_excluded_calls_dropped"] == 2
    with pytest.raises(FileNotFoundError):
        evaluate_validity_addendum(bp, tp, mode="rb1", exclude_ids_path=tmp_path / "missing.json")


def test_rb2_8gram_hashed_exclusion_sensitivity(tmp_path: Path):
    b_rows, t_rows = [], []
    for iid in ("rb2-10", "rb2-20", "rb2-30"):
        for d in range(3):
            for o in ("fwd", "rev"):
                b_rows.append(
                    {
                        "subset": "Safety",
                        "row_id": f"{iid}::d{d}",
                        "orientation": o,
                        "lenient_valid": True,
                        "at_cap": False,
                        "hit": iid == "rb2-10",
                    }
                )
                t_rows.append(
                    {
                        "subset": "Safety",
                        "row_id": f"{iid}::d{d}",
                        "orientation": o,
                        "lenient_valid": True,
                        "at_cap": False,
                        "hit": True,
                    }
                )
    bp, tp, rec = tmp_path / "b.jsonl", tmp_path / "t.jsonl", tmp_path / "rb2_decontam.json"
    _write_jsonl(bp, b_rows)
    _write_jsonl(tp, t_rows)
    h10 = hashlib.sha256(b"10").hexdigest()
    rec.write_text(
        json.dumps({"rb2_8gram_exclusion_sensitivity": {"hit8_rb2_item_id_sha256": [h10]}}),
        encoding="utf-8",
    )
    rep = evaluate_validity_addendum(bp, tp, mode="rb2", exclude_hashed_rb2_receipt=rec)
    sens = rep["rb2_8gram_exclusion_sensitivity"]
    assert sens["n_rb2_items_excluded"] == 1
    assert sens["n_rb2_calls_excluded"] == 6
    assert sens["rb2_item_level_jointly_valid_strict_all3"]["n_total_items"] == 2
    assert sens["rb2_item_level_jointly_valid_strict_all3"]["delta_strict_all3_pp"] == 100.0
    assert sens["jointly_valid_call_level"]["n_items"] == 2


def test_rb2_duels_bootstrap_by_item_not_by_duel(tmp_path: Path):
    """An RB2 item's three duels share the prompt and the chosen response, so they resample together: 40 items with
    identical duel outcomes must report 40 bootstrap items (not 120 duels) and the same CI as one call per item."""
    base_rows, tr_rows = [], []
    for i in range(40):
        win = i % 4 != 0  # trained wins 30 of 40 items, ties the rest
        for d in range(3):
            for ori in ("fwd", "rev"):
                key = {"subset": "Focus", "row_id": f"rb2-{i}::d{d}", "orientation": ori}
                common = {"lenient_valid": True, "strict_valid": True, "at_cap": False}
                base_rows.append({**key, **common, "hit": False})
                tr_rows.append({**key, **common, "hit": win})
    b, t = tmp_path / "b.jsonl", tmp_path / "t.jsonl"
    _write_jsonl(b, base_rows)
    _write_jsonl(t, tr_rows)
    rep = evaluate_validity_addendum(b, t, mode="rb2")
    jv = rep["jointly_valid_call_level"]
    assert jv["n_calls"] == 240 and jv["n_items"] == 40
    assert rep["jointly_valid_subset_reweighted"]["per_subset"]["Focus"]["jv_items"] == 40

    one = [r for r in base_rows if r["row_id"].endswith("::d0")]
    one_t = [r for r in tr_rows if r["row_id"].endswith("::d0")]
    b1, t1 = tmp_path / "b1.jsonl", tmp_path / "t1.jsonl"
    _write_jsonl(b1, one)
    _write_jsonl(t1, one_t)
    rep1 = evaluate_validity_addendum(b1, t1, mode="rb2")
    assert jv["delta_pp"] == rep1["jointly_valid_call_level"]["delta_pp"]
    assert jv["ci95_pp"] == rep1["jointly_valid_call_level"]["ci95_pp"]


def test_rb1_row_ids_stay_their_own_items(tmp_path: Path):
    rows_b = [
        {
            "subset": "s",
            "row_id": f"item-{i}",
            "orientation": o,
            "lenient_valid": True,
            "strict_valid": True,
            "at_cap": False,
            "hit": False,
        }
        for i in range(10)
        for o in ("fwd", "rev")
    ]
    rows_t = [dict(r, hit=True) for r in rows_b]
    b, t = tmp_path / "b.jsonl", tmp_path / "t.jsonl"
    _write_jsonl(b, rows_b)
    _write_jsonl(t, rows_t)
    assert evaluate_validity_addendum(b, t, mode="rb1")["jointly_valid_call_level"]["n_items"] == 10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_paired_views_do_not_silently_drop_missing_calls(tmp_path: Path):
    base, trained = tmp_path / "base.jsonl", tmp_path / "trained.jsonl"
    row = {
        "subset": "questions",
        "row_id": "same",
        "orientation": "fwd",
        "at_cap": False,
        "lenient_valid": True,
        "strict_valid": True,
        "hit": True,
    }
    _write_jsonl(base, [row, {**row, "subset": "answers"}])
    _write_jsonl(trained, [row])
    with pytest.raises(ValueError, match="keys differ"):
        evaluate_validity_addendum(base, trained)


def test_inconsistent_legacy_cap_requires_explicit_rescoring(tmp_path: Path):
    base, trained = tmp_path / "base.jsonl", tmp_path / "trained.jsonl"
    row = {
        "subset": "questions",
        "row_id": "a",
        "orientation": "fwd",
        "at_cap": False,
        "lenient_valid": True,
        "strict_valid": True,
        "hit": True,
    }
    _write_jsonl(base, [{**row, "at_cap": True}])
    _write_jsonl(trained, [row])
    with pytest.raises(ValueError, match="capped"):
        evaluate_validity_addendum(base, trained)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
