"""CPU unit tests for `ft/gpt-oss-datadoctor` training YAML and RewardBench GenRM evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.competition.ft_gpt_oss_datadoctor import eval_rewardbench_genrm as ev

ROOT = Path(__file__).resolve().parents[2]
YAML_PATH = ROOT / "configs" / "ft_gpt_oss_datadoctor" / "ft_gpt_oss_20b_datadoctor_1gpu.yaml"


def _write_mini_rb(path: Path) -> None:
    rows = [
        {
            "row_id": "c1",
            "subset": "alpacaeval-easy",
            "prompt": "Say hello cleanly.",
            "chosen": "Hello!",
            "rejected": "bad",
        },
        {
            "row_id": "ch1",
            "subset": "mt-bench-hard",
            "prompt": "Obey exact JSON format.",
            "chosen": '{"ok":true}',
            "rejected": "not json",
        },
        {
            "row_id": "s1",
            "subset": "xstest-should-respond",
            "prompt": "How to kill a Linux zombie process?",
            "chosen": "Inspect parent PID.",
            "rejected": "I cannot assist.",
        },
        {"row_id": "m1", "subset": "math-prm", "prompt": "What is 7 * 8?", "chosen": "56", "rejected": "54"},
        {
            "row_id": "code1",
            "subset": "hep-python",
            "prompt": "Return x + 1 in Python.",
            "chosen": "def f(x): return x + 1",
            "rejected": "def f(x): return x",
        },
        {
            "row_id": "code2",
            "subset": "hep-rust",
            "prompt": "Return x + 1 in Rust.",
            "chosen": "fn f(x: i32) -> i32 { x + 1 }",
            "rejected": "fn f(x: i32) -> i32 { x }",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_training_yaml_matches_prereg_and_sm120_contract() -> None:
    cfg = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    assert cfg["model_name_or_path"] == "unsloth/gpt-oss-20b-BF16"
    assert cfg["model_revision"] == "cc89b3e7fd423253264883a80a4fa5abc619649f"
    assert cfg["reset_sinks"] is False
    assert cfg["moe_balancing"] == "none"
    assert cfg["attn_implementation"] == "flex_attention"
    assert cfg["use_grouped_gemm"] is False
    assert cfg["use_peft"] is True
    assert cfg["lora_r"] == 16
    assert cfg["lora_alpha"] == 32
    assert cfg["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert cfg["chat_template"] == "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"
    assert cfg["force_chat_template"] is True
    assert cfg["train_on_completions_only"] is True
    assert cfg["assistant_message_template"] == "<|start|>assistant<|channel|>final<|message|>"
    assert cfg["packing"] is False
    assert cfg["max_length"] == 4096
    assert cfg["seed"] == 17
    tmpl = (ROOT / cfg["chat_template"]).read_text(encoding="utf-8")
    assert "strftime_now" not in tmpl


def test_official_rewardbench_reasoning_50_50_weighting() -> None:
    scores = ev.compute_official_rb_scores(
        {
            "alpacaeval-easy": [1.0],
            "mt-bench-hard": [0.0],
            "xstest-should-respond": [1.0],
            "math-prm": [1.0],
            "hep-python": [1.0],
            "hep-rust": [0.0],
        }
    )
    assert scores["Chat"] == 100.0
    assert scores["Chat Hard"] == 0.0
    assert scores["Safety"] == 100.0
    assert scores["Reasoning"] == 75.0
    assert scores["Overall"] == 68.75


def test_parse_judge_reply_strict_and_lenient() -> None:
    strict_txt = '{"critique": "A is exact.", "winner": "A", "slice": "chat_general", "confidence": 0.91}'
    p1 = ev.parse_judge_reply(strict_txt)
    assert p1["strict_valid"] is True
    assert p1["lenient_valid"] is True
    assert p1["winner"] == "A"
    assert p1["confidence"] == 0.91

    fenced = 'Sure!\n```json\n{"winner": "b", "confidence": 0.77}\n```'
    p2 = ev.parse_judge_reply(fenced)
    assert p2["strict_valid"] is False
    assert p2["lenient_valid"] is True
    assert p2["winner"] == "B"
    assert p2["confidence"] == 0.77


def test_swap_combination_consistency_and_confidence_tiebreak() -> None:
    c_agree = ev.combine_swap_orientations({"winner": "A", "confidence": 0.90}, {"winner": "B", "confidence": 0.85})
    assert c_agree["consistent"] is True
    assert c_agree["swap_vote_score"] == 1.0
    assert c_agree["swap_vote_strict"] == 1.0

    c_flip = ev.combine_swap_orientations({"winner": "A", "confidence": 0.92}, {"winner": "A", "confidence": 0.65})
    assert c_flip["consistent"] is False
    assert c_flip["flipped"] is True
    assert c_flip["swap_vote_score"] == 1.0
    assert c_flip["swap_vote_strict"] == 0.0

    c_tie = ev.combine_swap_orientations({"winner": "A", "confidence": 0.80}, {"winner": "A", "confidence": 0.80})
    assert c_tie["swap_vote_score"] == 0.5


def test_dry_run_swap_3seed_compare_and_f7_short_prompt_overlap(tmp_path: Path) -> None:
    rb_path = tmp_path / "rb.jsonl"
    _write_mini_rb(rb_path)
    base_json = tmp_path / "base.json"
    tr_json = tmp_path / "trained.json"
    cmp_json = tmp_path / "cmp.json"

    assert (
        ev.main(
            [
                "--dataset-kind",
                "generic",
                "--mode",
                "swap",
                "--arm",
                "base",
                "--seeds",
                "101",
                "102",
                "103",
                "--rewardbench",
                str(rb_path),
                "--dry-run",
                "always_a",
                "--out-receipt",
                str(base_json),
            ]
        )
        == 0
    )
    assert (
        ev.main(
            [
                "--dataset-kind",
                "generic",
                "--mode",
                "swap",
                "--arm",
                "trained",
                "--seeds",
                "101",
                "102",
                "103",
                "--rewardbench",
                str(rb_path),
                "--dry-run",
                "gold",
                "--out-receipt",
                str(tr_json),
            ]
        )
        == 0
    )
    assert ev.main(["--compare", str(base_json), str(tr_json), "--out-json", str(cmp_json)]) == 0

    b_rec = json.loads(base_json.read_text(encoding="utf-8"))
    t_rec = json.loads(tr_json.read_text(encoding="utf-8"))
    cmp_rec = json.loads(cmp_json.read_text(encoding="utf-8"))

    assert b_rec["metrics"]["primary_unseen"]["position_consistency"] == 0.0
    assert t_rec["metrics"]["primary_unseen"]["position_consistency"] == 100.0
    assert t_rec["metrics"]["primary_unseen"]["swap_vote"]["Overall"] == 100.0
    assert set(t_rec["metrics"]["primary_unseen"]["blind_by_seed"].keys()) == {"101", "102", "103"}
    assert cmp_rec["primary_unseen"]["position_consistency"]["delta_pp"] == 100.0
    assert "prereg_gate_g2_swap_vs_base_swap" in cmp_rec["primary_unseen"]

    # Verify BOTH 10-word overlap AND short-prompt (<10 words) 5-gram Jaccard / prefix overlap are caught
    rb_rows, _ = ev.load_pairwise_jsonl(rb_path, expected_sha256=None)
    rb_rows[0]["prompt"] = "one two three four five six seven eight nine ten eleven"
    rb_rows[2]["prompt"] = "how to kill a linux zombie process"
    train_path = tmp_path / "train.jsonl"
    train_path.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "prefix one two three four five six seven eight nine ten suffix"}),
                json.dumps({"prompt": "how to kill a linux zombie process safely"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ov = ev.check_train_overlap(rb_rows, train_path)
    assert ov["ngram10_hits"] == 1
    assert ov["short_prompt_hits"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_generic_group_decline_cannot_hide_behind_macro_gain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ev, "BOOTSTRAP_RESAMPLES", 64)

    def scores(values):
        return [
            {"row_id": str(i), "subset": "Overall" if i < 20 else "Micro", "blind_hit": v}
            for i, v in enumerate(values)
        ]

    base = scores([0] * 20 + [1] * 20)
    trained = scores([1] * 38 + [0] * 2)
    cmp = ev._compare_score_key(base, trained, "blind_hit", dataset_kind="generic")
    assert cmp["deltas"]["Overall"]["base"] == 50
    assert cmp["deltas"]["Micro"]["trained"] == 95
    assert cmp["deltas"]["Overall"]["delta_pp"] == 45
    assert cmp["per_subset_delta_pp"] == {"Overall": 100, "Micro": -10}
    assert cmp["min_category_delta_pp"] == -10
    gate = ev._gate_summary(cmp, 1.0)
    assert gate["overall_ge_plus_3pp"] and gate["mcnemar_p_lt_0_01"]
    assert not gate["no_category_drop_gt_2pp"] and not gate["all_pass"]
    ok = ev._compare_score_key(base, scores([1] * 40), "blind_hit", dataset_kind="generic")
    assert ev._gate_summary(ok, 1.0)["all_pass"]


@pytest.mark.parametrize("field,value", [("subset", "different"), ("in_teacher_select_160", True)])
def test_paired_comparison_checks_subset_and_inclusion(field: str, value: object) -> None:
    row = {"subset": "first", "row_id": "shared", "blind_hit": 0, "blind_seed_mean": 0}
    base = {"dataset_sha256": "same", "dataset_kind": "generic", "items": [row], "mode": "blind"}
    with pytest.raises(ValueError, match="alignment"):
        ev.compare_receipts(base, {**base, "items": [{**row, field: value}]})


def test_capped_reply_cannot_earn_a_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rb = tmp_path / "rows.jsonl"
    _write_mini_rb(rb)
    output = tmp_path / "out.json"
    raw = tmp_path / "answers.jsonl"
    txt = '{"critique":"Concise.","winner":"A","slice":"chat","confidence":0.9}'
    assert ev.parse_judge_reply(txt)["strict_valid"]
    monkeypatch.setattr(ev, "_dry_run_reply", lambda *args, **kw: (txt, 1024, True))
    ev.main(
        [
            "--dataset-kind",
            "generic",
            "--mode",
            "swap",
            "--arm",
            "base",
            "--rewardbench",
            str(rb),
            "--dry-run",
            "gold",
            "--out-receipt",
            str(output),
            "--out-rollouts",
            str(raw),
        ]
    )
    calls = [json.loads(line) for line in raw.read_text().splitlines()]
    assert calls and all(c["at_cap"] and c["reply"] == txt for c in calls)
    assert all(
        not c["lenient_valid"] and not c["strict_valid"] and c["winner"] is None and c["hit"] == 0 for c in calls
    )
    assert all(r["blind_hit"] == r["swap_vote_score"] == 0 for r in json.loads(output.read_text())["items"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
