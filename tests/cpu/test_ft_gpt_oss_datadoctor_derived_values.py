"""Writeup values no single receipt prints are rebuilt from in-branch receipts and match the manifest text."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from scripts.competition.ft_gpt_oss_datadoctor import derive_writeup_values as dv

REPO_ROOT = Path(__file__).resolve().parents[2]
DERIVED = REPO_ROOT / dv.RECEIPTS / dv.OUT_NAME


def test_derived_values_rebuild_byte_for_byte():
    assert dv.derive(REPO_ROOT) == DERIVED.read_text(encoding="utf-8")


def test_derived_values_are_the_manifest_text():
    d = json.loads(DERIVED.read_text(encoding="utf-8"))
    pc, split = d["rb1_position_consistency_all"], d["sft_internal_split"]
    assert (pc["base"]["consistent_items"], pc["trained"]["consistent_items"], pc["n_items"]) == (1937, 2492, 2824)
    text = yaml.safe_load((REPO_ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))
    conditions, limitations = text["result"]["conditions"], text["limitations"]
    rb1 = f"A/B consistency {pc['base']['against_entry_pct']}% -> {pc['trained']['against_entry_pct']}%"
    assert rb1 in conditions and f"+{pc['gain']['against_entry_pp']} pp all" in conditions
    assert re.search(
        rf"(?<![\d,]){split['train_rows']:,} train / {split['internal_eval_rows']} internal eval rows", limitations
    )


def test_a_printed_rate_pins_one_count_or_fails():
    assert dv.pinned_count(68.59, 2824) == 1937
    with pytest.raises(ValueError, match="not one"):
        dv.pinned_count(50.0, 40_000)  # 0.0025 pp per item: five counts print as 50.00


def test_repeats_pooled_and_per_pass_values_are_the_text():
    d = json.loads(DERIVED.read_text(encoding="utf-8"))["rb2_blind_all3_repeats"]
    pooled, passes, (low, high) = d["pooled"], d["passes"], d["gain_pp_range"]
    assert (pooled["base_all3_hits"], pooled["trained_all3_hits"], pooled["items"]) == (2444, 3602, 5289)
    assert [passes[n]["gain_pp"] for n in ("r1", "r2", "r3")] == ["22.68", "20.81", "22.17"]
    assert (low, high) == ("20.81", "22.68")
    order = ("r1", "r2", "r3")
    base = tuple(passes[n]["base"]["pct"] for n in order)
    trained = tuple(passes[n]["trained"]["pct"] for n in order)
    num = r"(\d+\.\d+)"  # whole number tokens: a longer or shorter value fails the comparison

    text = yaml.safe_load((REPO_ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))
    result = text["result"]
    # the r1 interval and test, as the manifest states them; the page must carry the same tokens
    (r1_stats,) = re.findall(
        rf"every other RB2 figure are pass r1: \+{num} pp \[\+{num}, \+{num}\], McNemar (\d+):(\d+) p=([^;\s]+);",
        result["conditions"],
    )
    r1_stats = r1_stats[1:]
    assert re.findall(rf"every other RB2 figure are pass r1: \+{num} pp", result["conditions"]) == [
        passes["r1"]["gain_pp"]
    ]
    assert (result["baseline"], result["value"]) == (float(pooled["base_pct"]), float(pooled["trained_pct"]))
    assert result["repeats"] == len(passes) == 3
    assert re.findall(
        rf"blind micro all-3 pooled over 3 generation passes per arm {num}% -> {num}% \(\+{num} pp; per pass "
        rf"r1/r2/r3 {num}/{num}/{num}% -> {num}/{num}/{num}%, \+{num} to \+{num} pp;",
        result["conditions"],
    ) == [(pooled["base_pct"], pooled["trained_pct"], pooled["gain_pp"], *base, *trained, low, high)]
    assert re.findall(
        rf"pooled over the 3 vLLM passes Best-of-4 All-3-Wins blind accuracy rises from {num}% to {num}%\.",
        text["description"],
    ) == [(pooled["base_pct"], pooled["trained_pct"])]

    page = (REPO_ROOT / "competition/SUBMISSION.md").read_text(encoding="utf-8")
    assert re.findall(
        rf"pooled over the 3 passes: base \*\*{num}%\*\*, trained \*\*{num}%\*\* \(\+{num} pp\);", page
    ) == [(pooled["base_pct"], pooled["trained_pct"], pooled["gain_pp"])]
    assert re.findall(
        rf"^- per pass r1/r2/r3: base {num}/{num}/{num}%, trained {num}/{num}/{num}%, gain \+{num} to \+{num} pp; "
        r"greedy vLLM at concurrency 128 is not bit-identical across passes, so each is separately measured; "
        rf"intervals, p-values and rows below: r1, \+{num} pp \[\+{num}, \+{num}\], McNemar (\d+):(\d+), p=(\S+)$",
        page,
        flags=re.M,
    ) == [(*base, *trained, low, high, passes["r1"]["gain_pp"], *r1_stats)]

    details = (REPO_ROOT / "competition/SUBMISSION_DETAILS.md").read_text(encoding="utf-8")
    assert re.findall(
        rf"pooled over the 3 vLLM passes, \*\*`{num}%` -> `{num}%`\*\* \(\*\*`\+{num} pp`\*\*; per pass r1/r2/r3 "
        rf"`{num}%`/`{num}%`/`{num}%` -> `{num}%`/`{num}%`/`{num}%`, `\+{num}`/`\+{num}`/`\+{num} pp`",
        details,
    ) == [
        (
            pooled["base_pct"],
            pooled["trained_pct"],
            pooled["gain_pp"],
            *base,
            *trained,
            *(passes[n]["gain_pp"] for n in order),
        )
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
