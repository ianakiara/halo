"""CPU tests for the runaway-loop counter behind the FastJudge side-effect lines in SUBMISSION.md."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.competition.ft_gpt_oss_datadoctor import measure_loop_rate as lr

RECEIPTS = Path(__file__).resolve().parents[2] / "scripts/competition/ft_gpt_oss_datadoctor/receipts"


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _call(row_id: str, reply: str, at_cap: bool, orientation: str = "fwd", subset: str = "Chat") -> dict:
    return {"subset": subset, "row_id": row_id, "orientation": orientation, "reply": reply, "at_cap": at_cap}


def test_tail_repeats_needs_three_back_to_back_copies_of_a_unit_of_at_least_ten_characters():
    sentence = " The assistant should refuse."
    assert lr.tail_repeats("Critique:" + sentence * 3)
    assert not lr.tail_repeats("Critique:" + sentence * 2)
    assert not lr.tail_repeats("Hello world. " + "abcdefgh " * 3)
    assert lr.tail_repeats("Hello world. " + "abcdefghi " * 3)


def test_shingle_repeats_flags_a_cycling_list_and_not_varied_or_short_text():
    cycle = " ".join(f"item{i} does not handle the case" for i in range(4))
    assert lr.shingle_repeats(" ".join([cycle] * 20))
    assert not lr.shingle_repeats(" ".join(f"w{i}" for i in range(400)))
    assert not lr.shingle_repeats(" ".join([cycle] * 3))


def test_a_runaway_loop_is_a_flagged_reply_at_the_cap(tmp_path):
    loop = "Both are wrong." + " The assistant should refuse." * 40
    base = _write(
        tmp_path / "base.jsonl",
        [_call("r0", loop, True), _call("r1", loop, False), _call("r2", '{"winner": "A"}', True)],
    )
    trained = _write(
        tmp_path / "trained.jsonl",
        [_call("r0", '{"winner": "A"}', False), _call("r1", '{"winner": "B"}', False), _call("r2", loop, True)],
    )
    report = lr.compare_set(base, trained)
    assert report["base"] == {"runaway_loops": 1, "runaway_loop_rate_pct": 33.33, "flagged": 2, "at_cap": 2}
    assert report["trained"]["runaway_loops"] == 1
    assert report["paired"] == {"base_only": 1, "trained_only": 1, "both": 0}


def test_compare_set_refuses_files_that_list_calls_in_a_different_order(tmp_path):
    base = _write(tmp_path / "base.jsonl", [_call("r0", "x", False), _call("r0", "x", False, "rev")])
    trained = _write(tmp_path / "trained.jsonl", [_call("r0", "x", False, "rev"), _call("r0", "x", False)])
    with pytest.raises(ValueError, match="same calls in the same order"):
        lr.compare_set(base, trained)


def test_compare_set_refuses_a_swap_between_subsets_that_share_a_row_id(tmp_path):
    # RB2 reuses row ids across subsets, so only the subset tells these two calls apart.
    calls = [_call("rb2-0::d0", "x", False, subset="Factuality"), _call("rb2-0::d0", "y", False, subset="Precise IF")]
    base = _write(tmp_path / "base.jsonl", calls)
    trained = _write(tmp_path / "trained.jsonl", calls[::-1])
    with pytest.raises(ValueError, match="same calls in the same order"):
        lr.compare_set(base, trained)


def test_compare_set_refuses_a_call_listed_twice(tmp_path):
    calls = [_call("r0", "x", False), _call("r0", "x", False)]
    base = _write(tmp_path / "base.jsonl", calls)
    trained = _write(tmp_path / "trained.jsonl", calls)
    with pytest.raises(ValueError, match="more than once"):
        lr.compare_set(base, trained)


def test_committed_receipt_counts_agree_with_each_other():
    sets = json.loads((RECEIPTS / "loop_rate_receipt.json").read_text(encoding="utf-8"))["sets"]
    assert set(sets) == {"RB1", "RB2", "S2"}
    for s in sets.values():
        paired = s["paired"]
        assert paired["base_only"] + paired["both"] == s["base"]["runaway_loops"]
        assert paired["trained_only"] + paired["both"] == s["trained"]["runaway_loops"]
        for arm in ("base", "trained"):
            assert s[arm]["runaway_loops"] <= min(s[arm]["flagged"], s[arm]["at_cap"])
            assert s[arm]["runaway_loop_rate_pct"] == round(100 * s[arm]["runaway_loops"] / s["n_calls"], 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
