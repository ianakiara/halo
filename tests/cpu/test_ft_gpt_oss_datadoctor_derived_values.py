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


@pytest.fixture
def rb2_inputs():
    def read(file):
        return {
            name: json.loads((REPO_ROOT / path / file).read_text(encoding="utf-8")) for name, path in dv.RB2_PASSES
        }

    return read(dv.BLIND_HITS), read(dv.ARM_AGGREGATES)


@pytest.mark.parametrize("receipt", [0, 1], ids=["blind_hits", "aggregates"])
@pytest.mark.parametrize("missing", ["pass", "arm"])
def test_repeats_require_all_passes_and_arms(rb2_inputs, receipt, missing):
    rows = rb2_inputs[receipt]
    if missing == "pass":
        del rows["r2"]
    else:
        del rows["r2"]["arms"]["base"]
    with pytest.raises(ValueError, match="passes" if missing == "pass" else "arms"):
        dv.rb2_repeats(*rb2_inputs)


@pytest.mark.parametrize("both_arms", [False, True])
def test_repeats_require_paired_subset_and_item_keys_even_if_counts_match(rb2_inputs, both_arms):
    hits, _ = rb2_inputs
    for arm in ("base", "trained") if both_arms else ("trained",):
        subsets = hits["r3"]["arms"][arm]["hits"]
        left, right = subsets["Focus"], subsets["Safety"]
        a = next(iter(left.keys() - right.keys()))
        b = next(iter(right.keys() - left.keys()))
        left[b], right[a] = left.pop(a), right.pop(b)
    with pytest.raises(ValueError, match="item keys"):
        dv.rb2_repeats(*rb2_inputs)


@pytest.mark.parametrize("invalid", ["01", "0110", "00x", 101, None])
def test_repeats_reject_malformed_duels_even_if_all3_count_is_unchanged(rb2_inputs, invalid):
    hits, _ = rb2_inputs
    subset = hits["r2"]["arms"]["base"]["hits"]["Focus"]
    subset[next(k for k, v in subset.items() if v != "111")] = invalid
    with pytest.raises(ValueError, match="duel hits"):
        dv.rb2_repeats(*rb2_inputs)


@pytest.mark.parametrize("copy_both", [False, True])
def test_repeats_reject_mismatched_or_reused_source_receipts(rb2_inputs, copy_both):
    hits, aggregates = rb2_inputs
    hits["r2"]["arms"]["trained"] = hits["r1"]["arms"]["trained"].copy()
    if copy_both:
        aggregates["r2"]["arms"]["trained"] = aggregates["r1"]["arms"]["trained"].copy()
    with pytest.raises(ValueError, match="reused" if copy_both else "source receipt"):
        dv.rb2_repeats(*rb2_inputs)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("arm", "trained", "source receipt mismatch"),
        ("source_receipt_sha256", None, "source receipt SHA-256"),
        ("n_items", 1763, "duel count"),
    ],
)
def test_repeats_bind_each_arm_to_its_aggregate(rb2_inputs, field, value, message):
    _, aggregates = rb2_inputs
    aggregates["r2"]["arms"]["base"][field] = value
    with pytest.raises(ValueError, match=message):
        dv.rb2_repeats(*rb2_inputs)


def test_repeats_share_dataset_across_arms_too(rb2_inputs):
    _, aggregates = rb2_inputs
    for receipt in aggregates.values():
        receipt["arms"]["trained"]["dataset_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="dataset_sha256"):
        dv.rb2_repeats(*rb2_inputs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
