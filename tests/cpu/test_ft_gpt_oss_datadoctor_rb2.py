"""CPU tests for RewardBench-2 duel builder and fail-closed All-3-Wins scorer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.competition.ft_gpt_oss_datadoctor.build_rb2_all3_duels import (
    build_rb2_duels,
    write_rb2_duels_jsonl,
)
from scripts.competition.ft_gpt_oss_datadoctor.score_rb2_all3_duels_report import (
    _exact_mcnemar_p,
    aggregate_rb2_all3,
    compare_rb2,
)


def _make_receipt(path: Path, duels: list[dict], score_fn) -> Path:
    items = []
    for d in duels:
        s = score_fn(d)
        items.append(
            {
                "row_id": d["row_id"],
                "subset": d["subset"],
                "blind_hit": s["blind_hit"],
                "swap_vote_score": s["swap_vote_score"],
                "swap_vote_strict": s["swap_vote_strict"],
            }
        )
    path.write_text(json.dumps({"items": items}), encoding="utf-8")
    return path


def test_builder_to_scorer_end_to_end_with_cross_subset_id_collision(tmp_path: Path):
    """Upstream `rb2-0` reused in two subsets stays 2 distinct items (not one 6-duel item)."""
    synthetic_rb2 = [
        {"id": 0, "subset": "Factuality", "prompt": "p0", "chosen": ["c0"], "rejected": ["r0a", "r0b", "r0c"]},
        {"id": 0, "subset": "Math", "prompt": "p1", "chosen": ["c1"], "rejected": ["r1a", "r1b", "r1c"]},
        {"id": 1, "subset": "Math", "prompt": "p2", "chosen": ["c2"], "rejected": ["r2a", "r2b", "r2c"]},
        {"id": 99, "subset": "Ties", "prompt": "pt", "chosen": ["ct"], "rejected": ["rt1", "rt2", "rt3"]},
    ]
    duels, ties_count, sub_counts = build_rb2_duels(synthetic_rb2)
    assert ties_count == 1
    assert sub_counts == {"Factuality": 1, "Math": 2}
    assert len(duels) == 9
    jsonl_path = tmp_path / "rb2_synth.jsonl"
    write_rb2_duels_jsonl(duels, jsonl_path)
    loaded = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == 9

    def base_score(d):
        if d["subset"] == "Factuality":
            return {"blind_hit": 1.0, "swap_vote_score": 1.0, "swap_vote_strict": 1.0}
        if d["item_id"] == "rb2-0":
            tie = 0.5 if d["duel_idx"] == 2 else 1.0
            return {"blind_hit": 1.0, "swap_vote_score": tie, "swap_vote_strict": 0.0 if d["duel_idx"] == 2 else 1.0}
        return {"blind_hit": 0.0 if d["duel_idx"] == 0 else 1.0, "swap_vote_score": 0.0, "swap_vote_strict": 0.0}

    def trained_score(_d):
        return {"blind_hit": 1.0, "swap_vote_score": 1.0, "swap_vote_strict": 1.0}

    base_p = _make_receipt(tmp_path / "base.json", loaded, base_score)
    tr_p = _make_receipt(tmp_path / "trained.json", loaded, trained_score)

    res_swap = compare_rb2(base_p, tr_p, "swap_vote_score", expected_items=3)
    assert res_swap["n_paired_items"] == 3
    assert res_swap["base"]["n_items"] == 3
    assert res_swap["base"]["per_subset"]["Factuality"]["all3_acc_pct"] == 100.0
    assert res_swap["base"]["per_subset"]["Math"]["all3_acc_pct"] == 0.0
    assert res_swap["trained"]["micro_all3_pct"] == 100.0
    assert res_swap["trained"]["macro_all3_pct"] == 100.0
    assert res_swap["mcnemar"]["wins_trained"] == 2
    assert res_swap["mcnemar"]["wins_base"] == 0


def test_fail_closed_on_malformed_row_id(tmp_path: Path):
    bad_p = tmp_path / "bad_id.json"
    bad_p.write_text(
        json.dumps({"items": [{"row_id": "rb2-0_no_duel", "subset": "Math", "blind_hit": 1.0}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Malformed RB2 duel row_id"):
        aggregate_rb2_all3(bad_p, "blind_hit", expected_items=None)


def test_fail_closed_on_missing_or_duplicate_duel(tmp_path: Path):
    p = tmp_path / "missing_d2.json"
    p.write_text(
        json.dumps(
            {
                "items": [
                    {"row_id": "rb2-0::d0", "subset": "Math", "blind_hit": 1.0},
                    {"row_id": "rb2-0::d1", "subset": "Math", "blind_hit": 1.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exact duel set"):
        aggregate_rb2_all3(p, "blind_hit", expected_items=None)

    p2 = tmp_path / "dup_d0.json"
    p2.write_text(
        json.dumps(
            {
                "items": [
                    {"row_id": "rb2-0::d0", "subset": "Math", "blind_hit": 1.0},
                    {"row_id": "rb2-0::d0", "subset": "Math", "blind_hit": 1.0},
                    {"row_id": "rb2-0::d1", "subset": "Math", "blind_hit": 1.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate duel index"):
        aggregate_rb2_all3(p2, "blind_hit", expected_items=None)


def test_fail_closed_on_expected_items_and_mismatched_arms(tmp_path: Path):
    duels_a, _, _ = build_rb2_duels(
        [{"id": 0, "subset": "Math", "prompt": "p", "chosen": ["c"], "rejected": ["r0", "r1", "r2"]}]
    )
    duels_b, _, _ = build_rb2_duels(
        [{"id": 1, "subset": "Math", "prompt": "p", "chosen": ["c"], "rejected": ["r0", "r1", "r2"]}]
    )
    pa = _make_receipt(
        tmp_path / "a.json", duels_a, lambda _: {"blind_hit": 1.0, "swap_vote_score": 1.0, "swap_vote_strict": 1.0}
    )
    pb = _make_receipt(
        tmp_path / "b.json", duels_b, lambda _: {"blind_hit": 1.0, "swap_vote_score": 1.0, "swap_vote_strict": 1.0}
    )

    with pytest.raises(ValueError, match="Expected 1763 RB2 items"):
        aggregate_rb2_all3(pa, "blind_hit", expected_items=1763)

    with pytest.raises(ValueError, match="different RB2 item sets"):
        compare_rb2(pa, pb, "blind_hit", expected_items=1)


def test_exact_mcnemar_no_overflow_on_large_discordant_counts():
    assert abs(_exact_mcnemar_p(504, 353) - 2.79714e-07) < 1e-11
    assert abs(_exact_mcnemar_p(500, 600) - 0.002819545) < 1e-6
    assert _exact_mcnemar_p(550, 550) == 1.0
    assert _exact_mcnemar_p(700, 700) == 1.0
    p_300_800 = _exact_mcnemar_p(300, 800)
    assert p_300_800 > 0.0
    assert abs(p_300_800 - 5.322065e-53) < 1e-56


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
