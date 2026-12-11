"""CPU tests for pre-declared secondary G0_cot RB2 300-item manifest and final-channel evaluator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.competition.ft_gpt_oss_datadoctor.build_rb2_cot_300_manifest import proportional_quotas
from scripts.competition.ft_gpt_oss_datadoctor.eval_rb2_cot_secondary import (
    COT300_IDS_SHA,
    FIXED_COT_DATE,
    compare_cot300_vs_trained,
    load_manifest_keys,
    parse_final_channel_reply,
    pin_cot_chat_template,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "scripts/competition/ft_gpt_oss_datadoctor/docs/rb2_cot300_manifest.json"


def test_proportional_quotas_and_committed_manifest():
    quotas = proportional_quotas({"Factuality": 475, "Focus": 495, "Math": 183, "Precise IF": 160, "Safety": 450}, 300)
    assert quotas == {"Factuality": 81, "Focus": 84, "Math": 31, "Precise IF": 27, "Safety": 77}
    assert sum(quotas.values()) == 300
    keys = load_manifest_keys(MANIFEST_PATH, expected_ids_sha=COT300_IDS_SHA)
    assert len(keys) == 300
    assert len(set(keys)) == 300


def test_final_channel_parser_ignores_analysis_braces_and_handles_truncation():
    raw = (
        "<|channel|>analysis<|message|>Response A returns {1: 2} while B has {err: true}.<|end|>"
        '<|start|>assistant<|channel|>final<|message|>{"critique": "A wins.", "winner": "A", '
        '"slice": "reasoning_math_code", "confidence": 0.91}<|return|>'
    )
    res = parse_final_channel_reply(raw)
    assert res["strict_valid"] is True
    assert res["lenient_valid"] is True
    assert res["winner"] == "A"
    assert res["confidence"] == 0.91

    cut = '<|channel|>analysis<|message|>Consider {"winner": "B"} wait no A...'
    res_cut = parse_final_channel_reply(cut)
    assert res_cut["lenient_valid"] is False
    assert res_cut["winner"] is None
    assert res_cut["final_channel_empty"] is True


def test_dry_run_gold_and_compare_cot300_vs_trained_end_to_end(tmp_path: Path):
    # Synthetic 2-item manifest + 6-duel RB2 file
    manifest = {
        "items": [
            {"subset": "Factuality", "item_id": "rb2-0"},
            {"subset": "Math", "item_id": "rb2-0"},
        ]
    }
    m_path = tmp_path / "m.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    duels = []
    for sub in ("Factuality", "Math", "Focus"):
        for d in range(3):
            duels.append(
                {
                    "row_id": f"rb2-0::d{d}",
                    "item_id": "rb2-0",
                    "duel_idx": d,
                    "subset": sub,
                    "prompt": "p",
                    "chosen": "c",
                    "rejected": f"r{d}",
                }
            )
    duels_path = tmp_path / "rb2.jsonl"
    duels_path.write_text("\n".join(json.dumps(x) for x in duels) + "\n", encoding="utf-8")

    # Simulated full trained receipt covering all 3 subsets (9 duels)
    trained_full = tmp_path / "trained_full.json"
    trained_full.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "row_id": x["row_id"],
                        "subset": x["subset"],
                        "blind_hit": 1.0,
                        "swap_vote_score": 1.0,
                        "swap_vote_strict": 1.0,
                    }
                    for x in duels
                ]
            }
        ),
        encoding="utf-8",
    )

    out_rcp = tmp_path / "cot.json"
    out_cmp = tmp_path / "cmp.json"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.competition.ft_gpt_oss_datadoctor.eval_rb2_cot_secondary",
            "--manifest",
            str(m_path),
            "--rb2-duels",
            str(duels_path),
            "--dry-run",
            "gold",
            "--skip-sha-check",
            "--out-receipt",
            str(out_rcp),
            "--trained-receipt",
            str(trained_full),
            "--out-compare",
            str(out_cmp),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    cmp_doc = json.loads(out_cmp.read_text(encoding="utf-8"))
    assert cmp_doc["blind_hit"]["n_paired_items"] == 2
    assert cmp_doc["blind_hit"]["base"]["micro_all3_pct"] == 100.0
    assert cmp_doc["swap_vote_strict"]["trained"]["micro_all3_pct"] == 100.0

    # Also verify direct API helper
    keys = load_manifest_keys(m_path, expected_ids_sha=None)
    direct = compare_cot300_vs_trained(out_rcp, trained_full, keys)
    assert direct["swap_vote_score"]["n_paired_items"] == 2


def test_pin_cot_chat_template_replaces_single_strftime_and_fails_closed():
    sample = 'prefix\n    {{- "Current date: " + strftime_now("%Y-%m-%d") + "\\n\\n" }}\nsuffix'
    patched, tpl_sha = pin_cot_chat_template(sample)
    assert f'"{FIXED_COT_DATE}"' in patched
    assert "strftime_now" not in patched
    assert len(tpl_sha) == 64

    with pytest.raises(ValueError, match="Expected exactly 1"):
        pin_cot_chat_template("no date call here")
    with pytest.raises(ValueError, match="Expected exactly 1"):
        pin_cot_chat_template(sample + '\nstrftime_now("%Y-%m-%d")')
    with pytest.raises(ValueError, match="unexpected strftime_now remains"):
        pin_cot_chat_template(sample + '\nstrftime_now("%H:%M")')


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
