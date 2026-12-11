"""The eval_command default (one arm) prints that arm's headline: on each generation pass's receipts it is that pass's
manifest point, and the three passes pooled are the manifest's result."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.competition.ft_gpt_oss_datadoctor import derive_rb2_arm_receipts as derive_mod
from scripts.competition.ft_gpt_oss_datadoctor.arm_headline import against_entry_pct, arm_headline, main
from scripts.competition.ft_gpt_oss_datadoctor.run_submission_eval import (
    DEFAULT_BASE_MODEL,
    DEFAULT_CHAT_TEMPLATE,
    DEFAULT_EXCLUDE_IDS,
    build_command_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RECEIPTS = REPO_ROOT / "scripts/competition/ft_gpt_oss_datadoctor/receipts"
COMPARISON = RECEIPTS / "rb2_1024_vllm_comparison_and_validity.json"
BLIND_HITS = RECEIPTS / "rb2_1024_vllm_blind_hits.json"
ARM_AGGREGATES = RECEIPTS / "rb2_1024_vllm_arm_aggregates.json"
DERIVED = RECEIPTS / "writeup_derived_values.json"
PASS_DIRS = {"r1": RECEIPTS, "r2": RECEIPTS / "rb2_repeats" / "r2", "r3": RECEIPTS / "rb2_repeats" / "r3"}
VLLM_URL = "http://127.0.0.1:8000"  # finetune.eval_command always passes --vllm-server-url


def _receipt(tmp_path: Path, arm: str, out: Path | None = None, pass_dir: Path = RECEIPTS) -> Path:
    """Rebuild one arm's receipt items (row_id, subset, blind_hit of every duel) from a pass's shipped per-item hits,
    which were trimmed from the per-arm receipt file that pass's aggregates (and, for r1, the comparison) cite."""
    arm_hits = json.loads((pass_dir / BLIND_HITS.name).read_text(encoding="utf-8"))["arms"][arm]
    aggregates = json.loads((pass_dir / ARM_AGGREGATES.name).read_text(encoding="utf-8"))["arms"][arm]
    assert arm_hits["trimmed_from_sha256"] == aggregates["source_receipt_sha256"]
    if pass_dir == RECEIPTS:
        comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
        assert arm_hits["trimmed_from_sha256"] == comparison["sources"][f"{arm}_receipt_sha256"]
    items = [
        {"row_id": f"{item_id}::d{d}", "subset": subset, "blind_hit": float(bits[d])}
        for subset, by_item in arm_hits["hits"].items()
        for item_id, bits in by_item.items()
        for d in range(3)
    ]
    out = out or tmp_path / f"rb2_{arm}_swap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"arm": arm, "items": items}), encoding="utf-8")
    return out


def _manifest() -> dict:
    return yaml.safe_load((REPO_ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))


def _pass_point(manifest: dict, name: str) -> dict:
    (point,) = [
        p for p in manifest["result"]["points"] if p["label"].startswith(f"RB2 blind micro all-3, pass {name} ")
    ]
    return point


@pytest.mark.parametrize(
    ("name", "base_hits", "trained_hits"), [("r1", 812, 1212), ("r2", 826, 1193), ("r3", 806, 1197)]
)
def test_each_pass_headline_is_its_manifest_point(tmp_path: Path, name: str, base_hits: int, trained_hits: int):
    point, derived = _pass_point(_manifest(), name), json.loads(DERIVED.read_text(encoding="utf-8"))
    derived = derived["rb2_blind_all3_repeats"]["passes"][name]
    for arm, hits, field in (("base", base_hits, "baseline"), ("trained", trained_hits, "value")):
        headline = arm_headline(_receipt(tmp_path / name, arm, pass_dir=PASS_DIRS[name]), arm)
        assert (headline["hits"], headline["items"], headline["duels"]) == (hits, 1763, 5289)
        assert headline["headline_pct"] == derived[arm]["pct"]
        assert point[field] == float(derived[arm]["pct"])  # the YAML value itself, not a reformatting of it


def test_pooled_passes_reproduce_the_manifest_result_exactly(tmp_path: Path):
    manifest = _manifest()
    hits = {
        arm: sum(
            arm_headline(_receipt(tmp_path / name, arm, pass_dir=d), arm)["hits"] for name, d in PASS_DIRS.items()
        )
        for arm in ("base", "trained")
    }
    assert hits == {"base": 2444, "trained": 3602}
    assert manifest["result"]["repeats"] == len(PASS_DIRS) == 3
    pooled = {
        "baseline": against_entry_pct(hits["base"], 3 * 1763, "base"),
        "value": against_entry_pct(hits["trained"], 3 * 1763, "trained"),
    }
    assert pooled == {"baseline": "46.21", "value": "68.10"}
    (point,) = [
        p
        for p in manifest["result"]["points"]
        if p["label"].startswith("RB2 blind micro all-3 (1,763 items, primary, pooled")
    ]
    for field, text in pooled.items():
        assert manifest["result"][field] == point[field] == float(text)  # the YAML values themselves


def test_frozen_scorer_rounds_nearest_and_the_manifest_against_the_entry(tmp_path: Path):
    # the frozen scorer's own round() gives 68.75 for the r1 trained arm; the manifest point rounds against the entry
    trained = arm_headline(_receipt(tmp_path, "trained"), "trained")
    assert (trained["scorer_rounded_pct"], trained["headline_pct"]) == (68.75, "68.74")


@pytest.mark.parametrize(("arm", "hits", "pct"), [("trained", 1212, "68.74"), ("base", 812, "46.06")])
def test_cli_prints_the_headline(tmp_path: Path, capsys, arm: str, hits: int, pct: str):
    main(["--receipt", str(_receipt(tmp_path, arm)), "--arm", arm])
    out = json.loads(capsys.readouterr().out)
    assert (out["hits"], out["items"], out["exact_fraction"], out["headline_pct"]) == (hits, 1763, f"{hits}/1763", pct)


def test_arm_aggregates_trace_to_the_cited_receipts():
    """Wall times and token means in the writeup come from the per-arm receipts the comparison cites."""
    arms = json.loads(ARM_AGGREGATES.read_text(encoding="utf-8"))["arms"]
    sources = json.loads(COMPARISON.read_text(encoding="utf-8"))["sources"]
    for arm in ("base", "trained"):
        assert arms[arm]["source_receipt_sha256"] == sources[f"{arm}_receipt_sha256"]
    base, trained = arms["base"]["extra"], arms["trained"]["extra"]
    # ratios in the entry's favour are floored: 1.90x faster, 2.49x shorter
    assert math.floor(100 * base["elapsed_seconds"] / trained["elapsed_seconds"]) == 190
    assert math.floor(100 * base["mean_new_tokens"] / trained["mean_new_tokens"]) == 249


def _fake_arm_receipt(path: Path, arm: str, hits: list[float]) -> str:
    items = [
        {"row_id": f"rb2-{i // 3}::d{i % 3}", "subset": "Focus", "blind_hit": h, "raw": "dropped"}
        for i, h in enumerate(hits)
    ]
    engine = {k: k for k in derive_mod.ENGINE_KEYS} | {"served_root": "/pod/path/dropped"}
    data = {
        "arm": arm,
        "mode": "swap",
        "seeds": [17, 29, 43],
        "n_items": len(items),
        "dataset_sha256": "d",
        "checkpoint_fingerprint": "c",
        "git_head": "g",
        "generation_engine": engine,
        "extra": {"elapsed_seconds": 2.0, "mean_new_tokens": 3.5},
        "items": items,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_derive_script_trims_both_arms_and_fails_closed(tmp_path: Path):
    base_sha = _fake_arm_receipt(tmp_path / "b.json", "base", [1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    trained_sha = _fake_arm_receipt(tmp_path / "t.json", "trained", [1.0] * 6)
    out = {
        name: json.loads(text) for name, text in derive_mod.derive(tmp_path / "b.json", tmp_path / "t.json").items()
    }
    hits, aggs = out[derive_mod.BLIND_HITS_NAME]["arms"], out[derive_mod.AGGREGATES_NAME]["arms"]
    assert hits["base"] == {
        "trimmed_from_sha256": base_sha,
        "items": 2,
        "all3_hits": 1,
        "hits": {"Focus": {"rb2-0": "110", "rb2-1": "111"}},
    }
    assert (hits["trained"]["trimmed_from_sha256"], hits["trained"]["all3_hits"]) == (trained_sha, 2)
    assert aggs["base"]["extra"] == {"elapsed_seconds": 2.0, "mean_new_tokens": 3.5}
    assert "served_root" not in aggs["base"]["generation_engine"] and "items" not in aggs["base"]
    _fake_arm_receipt(tmp_path / "half.json", "base", [0.5, 1.0, 1.0])
    with pytest.raises(ValueError, match="not 0 or 1"):
        derive_mod.derive(tmp_path / "half.json", tmp_path / "t.json")
    _fake_arm_receipt(tmp_path / "short.json", "base", [1.0, 1.0])
    with pytest.raises(ValueError, match="d0, d1 and d2"):
        derive_mod.derive(tmp_path / "short.json", tmp_path / "t.json")
    receipt = json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    for bad_row_id, message in (("rb2-0::d0", "duplicate duel"), ("rb2-0::d-1", "is not <item_id>::d0")):
        receipt["items"][1]["row_id"] = bad_row_id
        (tmp_path / "bad.json").write_text(json.dumps(receipt), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            derive_mod.derive(tmp_path / "bad.json", tmp_path / "t.json")
    with pytest.raises(ValueError, match="expected 'trained'"):
        derive_mod.derive(tmp_path / "b.json", tmp_path / "b.json")


def test_against_entry_rounding_is_exact_and_directional():
    assert against_entry_pct(1212, 1763, "trained") == "68.74"
    assert against_entry_pct(1212, 1763, "base") == "68.75"
    assert against_entry_pct(1, 4, "trained") == against_entry_pct(1, 4, "base") == "25.00"
    assert against_entry_pct(1, 3, "trained") == "33.33"
    assert against_entry_pct(1, 3, "base") == "33.34"
    with pytest.raises(ValueError):
        against_entry_pct(1, 3, "both")


def _plan(tmp_path: Path, arm: str, suite: str, vllm_server_url: str | None = None) -> list[dict]:
    adapter_dir = tmp_path / "local_adapter"
    adapter_dir.mkdir(exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text('{"base_model_name_or_path": "unsloth/gpt-oss-20b-BF16"}')
    return build_command_plan(
        arm=arm,
        suite=suite,
        model=str(adapter_dir) if arm != "base" else DEFAULT_BASE_MODEL,
        base_model=DEFAULT_BASE_MODEL,
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        chat_template=DEFAULT_CHAT_TEMPLATE,
        exclude_ids=DEFAULT_EXCLUDE_IDS,
        seeds=[17, 29, 43],
        max_new_tokens=1024,
        rb1_batch_size=24,
        rb2_batch_size=16,
        adapter_revision=None,
        expected_adapter_sha256=None,
        dry_run=True,
        vllm_server_url=vllm_server_url,
    )


@pytest.mark.parametrize("url", [VLLM_URL, None])
@pytest.mark.parametrize("arm", ["trained", "base", "auto"])
def test_one_arm_rb2_plan_ends_with_the_headline(tmp_path: Path, arm: str, url: str | None):
    steps = _plan(tmp_path, arm, "rb2", url)
    names = [s["name"] for s in steps]
    resolved = "base" if arm == "base" else "trained"
    assert names[-2:] == [f"eval_rb2_{resolved}", f"headline_rb2_{resolved}"]
    cmd = steps[-1]["cmd"]
    assert cmd[1:3] == ["-m", "scripts.competition.ft_gpt_oss_datadoctor.arm_headline"]
    assert cmd[cmd.index("--receipt") + 1] == str(tmp_path / "out" / f"rb2_{resolved}_swap.json")
    assert cmd[cmd.index("--arm") + 1] == resolved
    assert "--expected-items" not in cmd


@pytest.mark.parametrize("name", list(PASS_DIRS))
@pytest.mark.parametrize(("arm", "field"), [("trained", "value"), ("base", "baseline"), ("auto", "value")])
def test_eval_command_plan_prints_the_pass_headline(tmp_path: Path, arm: str, field: str, name: str):
    """Run the last step of the one-arm vLLM plan (what finetune.eval_command ends with) on each pass's receipt: it
    prints that pass's manifest point."""
    cmd = _plan(tmp_path, arm, "rb2", VLLM_URL)[-1]["cmd"]
    resolved = cmd[cmd.index("--arm") + 1]
    _receipt(tmp_path, resolved, Path(cmd[cmd.index("--receipt") + 1]), pass_dir=PASS_DIRS[name])
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300, check=True)
    printed = json.loads(proc.stdout)["headline_pct"]
    derived = json.loads(DERIVED.read_text(encoding="utf-8"))["rb2_blind_all3_repeats"]["passes"][name]
    assert printed == derived[resolved]["pct"]
    assert _pass_point(_manifest(), name)[field] == float(printed)


@pytest.mark.parametrize("name", ["r2", "r3"])
def test_repeat_receipts_describe_their_own_pass(name: str):
    for receipt in (BLIND_HITS.name, ARM_AGGREGATES.name):
        what = json.loads((PASS_DIRS[name] / receipt).read_text(encoding="utf-8"))["what"]
        assert f"generation pass {name}" in what
        assert "comparison_and_validity" not in what and "1.90x" not in what and "2.49x" not in what


def test_subset_tier_headline_checks_its_item_count(tmp_path: Path):
    cmd = _plan(tmp_path, "trained", "rb2_quick")[-1]["cmd"]
    assert cmd[cmd.index("--expected-items") + 1] == "120"


def test_both_arms_and_rb1_keep_their_plans(tmp_path: Path):
    assert not [s for s in _plan(tmp_path, "both", "all") if s["name"].startswith("headline_")]
    assert not [s for s in _plan(tmp_path, "trained", "rb1") if s["name"].startswith("headline_")]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
