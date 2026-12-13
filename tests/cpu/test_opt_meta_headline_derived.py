"""The writeup's own figures are result.json's rounded against the entry; the yaml result: block is the kit's print."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from scripts.benchmarks.reference import judging
from scripts.competition.opt_meta import derive_headline as dh

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPETITION = REPO_ROOT / "competition"


def _result() -> dict:
    return json.loads((REPO_ROOT / dh.RESULT).read_text(encoding="utf-8"))


def _derived() -> dict:
    return json.loads((REPO_ROOT / dh.OUT).read_text(encoding="utf-8"))


def _row_points(*, both_fit: bool) -> list[tuple[str, str]]:
    """(kit label, measured point key) of each row point in row order: both sides fit, or the head only."""
    by_key = {p["key"]: p for p in _result()["points"]}
    return [
        (rp["label"], rp["measured"])
        for rp in _result()["row_points"]
        if by_key[rp["measured"]]["base_fits"] == both_fit
    ]


def _page_label(label: str) -> str:
    return label.replace("largest batch that fits", "largest base batch the kit found")


def _notes_label(label: str) -> str:
    return label.replace(",", "").replace(" that fits", "")


def _has(text: str, fragment: str) -> bool:
    """``fragment`` occurs in ``text`` with no digit or decimal point running on at either end."""
    return re.search(rf"(?<![\d.]){re.escape(fragment)}(?![\d])", text) is not None


def _result_section(manifest: str) -> str:
    """The top-level ``result:`` key and everything under it, up to the next top-level key (comments and blank lines
    in between stay in the section, as YAML keeps any indented key after them under ``result:``)."""
    lines = manifest.splitlines(keepends=True)
    start = lines.index("result:\n")
    end = next(i for i in range(start + 1, len(lines)) if re.match(r"[A-Za-z_]", lines[i]))
    return "".join(lines[start:end])


def test_derived_values_rebuild_byte_for_byte():
    assert dh.derive(REPO_ROOT) == (REPO_ROOT / dh.OUT).read_text(encoding="utf-8")


def test_result_block_is_the_kit_printout_unchanged():
    """README.md:181: the manifest's result: block is the one the kit prints, unchanged."""
    manifest = (COMPETITION / "submission.yaml").read_text(encoding="utf-8")
    kit = judging.build_result_block(_result())
    assert _result_section(manifest) == kit
    assert yaml.safe_load(manifest)["result"] == yaml.safe_load(kit)["result"]


def test_geomeans_and_gain_are_the_kits():
    result, headline = _result(), _derived()["headline"]
    measured = [p for p in result["points"] if p["base_fits"] and p["head_fits"]]
    for side in dh.SIDES:
        assert headline[f"{side}_geomean"]["exact"] == judging.geometric_mean([p[f"{side}_rate"] for p in measured])
    assert headline["gain"]["exact"] == result["verdict"]["gain"]


def test_rounding_goes_against_the_entry():
    assert dh.rate("base", 1371.54) == "1371.6" and dh.rate("head", 2895.79) == "2895.7"
    assert dh.peak_gib("base", 84.69) == "84.6" and dh.peak_gib("head", 64.01) == "64.1"
    assert dh.against_entry(2.0000374, 3, round_up=False) == "2.000"


def test_prose_carries_the_derived_values():
    d = _derived()
    h, pts = d["headline"], d["points"]
    base, head, gain, pct = (
        h["base_geomean"]["rounded"],
        h["head_geomean"]["rounded"],
        h["gain"]["rounded"],
        h["gain"]["percent_rounded"],
    )
    page = (COMPETITION / "SUBMISSION.md").read_text(encoding="utf-8")
    details = (COMPETITION / "SUBMISSION_DETAILS.md").read_text(encoding="utf-8")
    manifest = yaml.safe_load((COMPETITION / "submission.yaml").read_text(encoding="utf-8"))
    # The receipt's measured commit, named by its in-history twin (same halo/ tree) as the page does.
    measured = {"3472e64d": "2da71c43"}.get(_result()["head_commit"][:8], _result()["head_commit"][:8])

    assert _has(page, f"base **{base}**, measured commit `{measured}` **{head}** = **{gain}x (+{pct}%)**")
    assert _has(details, f"`{base} -> {head} tokens/s/GPU` = **`{gain}x (+{pct}%)`**")
    assert _has(details, f"(`{base}`, `{head}`; the geometric mean as")
    assert _has(details, f"`{gain}x (+{pct}%)` gain")
    assert _has(manifest["title"], f"({gain}x step time, measured at commit {measured};")
    assert _has(manifest["description"], f": {base} -> {head} tokens/s/GPU ({gain}x, +{pct}%,")

    paired, head_only = _row_points(both_fit=True), _row_points(both_fit=False)
    num = r"(\d+\.\d+)"  # a whole number token: a longer or shorter value fails the comparison
    assert re.findall(rf"^- (seq [^:\n]+): {num} -> {num}$", page, flags=re.M) == [
        (_page_label(label), pts[k]["base_rate"], pts[k]["head_rate"]) for label, k in paired
    ]
    head_once = list(dict.fromkeys(k for _, k in head_only))
    assert re.findall(
        rf"^- seq (\d+k) / (\d+k), batch 1: the base does not fit; `{measured}` {num} / {num} \(head only",
        page,
        flags=re.M,
    ) == [(*(f"{int(k.split('x')[0]) // 1024}k" for k in head_once), *(pts[k]["head_rate"] for k in head_once))]
    assert re.findall(rf"(seq [^=,.]+) = {num} -> {num}(?=[,.] )", manifest["notes"]) == [
        (_notes_label(label), pts[k]["base_rate"], pts[k]["head_rate"]) for label, k in paired
    ]
    assert re.findall(rf"(seq [^=,.]+) = {num} tokens/s/GPU \({num} GiB\)", manifest["notes"]) == [
        (_notes_label(label), pts[k]["head_rate"], pts[k]["head_peak_allocated_gib"]) for label, k in head_only
    ]
    fields = ("base_rate", "head_rate", "speedup", "base_peak_allocated_gib", "head_peak_allocated_gib")
    assert re.findall(
        rf"^- `([^`]+)`: `{num} -> {num} tokens/s/GPU` \(`{num}x`, `{num} -> {num} GiB`\)$", details, flags=re.M
    ) == [(_page_label(label), *(pts[k][f] for f in fields)) for label, k in paired]
    assert re.findall(
        rf"^- `([^`]+)` \(unlocked; OOM on base\): `{num} tokens/s/GPU` \(`{num} GiB` allocated\)$",
        details,
        flags=re.M,
    ) == [
        (_page_label(label), pts[k]["head_rate"], pts[k]["head_peak_allocated_gib"])
        for label, k in head_only
        if "largest" not in label
    ]
    speedups = sorted((pts[k]["speedup"] for _, k in paired), key=float)
    assert re.findall(rf"per-point speedups\s+\(`{num}x` \.\.\.\s+`{num}x`\)", details) == [
        (speedups[0], speedups[-1])
    ]


@pytest.mark.parametrize("bad", ["1378.8", "4118.4", "2.9869x", "+198.69%", "3.103x", "3.155x"])
def test_the_favourable_roundings_are_gone(bad):
    for name in ("SUBMISSION.md", "SUBMISSION_DETAILS.md"):
        assert bad not in (COMPETITION / name).read_text(encoding="utf-8"), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
