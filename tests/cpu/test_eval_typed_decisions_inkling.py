"""CPU unit tests for the Inkling-2-Mini System-1 Typed Decisions evaluator and judge wrapper."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import types
from pathlib import Path

import pytest

try:
    from scripts.ft_inkling_sys1 import build_mvp_dataset, judge_eval
    from scripts.ft_inkling_sys1 import eval_typed_decisions_inkling as td
except ImportError:
    import build_mvp_dataset
    import eval_typed_decisions_inkling as td
    import judge_eval


def _sample_questions() -> dict[str, dict]:
    return {
        "action": {
            "type": "choice",
            "instructions": "Pick action.",
            "criteria": {"continue": "Keep going.", "stop": "Stop now."},
        },
        "needs_review": {
            "type": "noul",
            "instructions": "Needs review.",
            "criteria": {"false": "No.", "true": "Yes."},
        },
        "is_dup": {
            "type": "noul",
            "instructions": "Duplicate invoice.",
        },
        "risk": {
            "type": "score",
            "instructions": "Risk level.",
            "criteria": ["Benign", "Low", "Moderate", "High"],
        },
    }


def _sample_cases() -> list[dict]:
    qs = _sample_questions()
    return [
        {
            "id": "case-1",
            "workflow": "security_incidents",
            "state_raw": '{"alert":"completely disjoint security telemetry alpha beta gamma"}',
            "questions": qs,
            "gold": {
                "action": {"type": "choice", "probabilities": {"continue": 0.2, "stop": 0.8}},
                "needs_review": {"type": "noul", "probabilities": {"false": 0.1, "true": 0.9}},
                "is_dup": {"type": "noul", "probabilities": {"false": 0.9, "true": 0.1}},
                "risk": {"type": "score", "probabilities": {"0": 0.0, "1": 0.1, "2": 0.2, "3": 0.7}},
            },
        },
        {
            "id": "case-2",
            "workflow": "invoice_processing",
            "state_raw": '{"amount":4200,"vendor":"acme"}',
            "questions": qs,
            "gold": {
                "action": {"type": "choice", "probabilities": {"continue": 0.7, "stop": 0.3}},
                "needs_review": {"type": "noul", "probabilities": {"false": 0.8, "true": 0.2}},
                "is_dup": {"type": "noul", "probabilities": {"false": 0.2, "true": 0.8}},
                "risk": {"type": "score", "probabilities": {"0": 0.6, "1": 0.3, "2": 0.1, "3": 0.0}},
            },
        },
    ]


class _FakeInklingTokenizer:
    """Mimics Inkling-2-Mini's chat_template.jinja: emits Thinking effort level, omits add_generation_prompt."""

    pad_token = "<|endoftext|>"
    pad_token_id = 199999
    eos_token = "<|content_model_end_sampling|>"
    eos_token_id = 200006
    chat_template = "mock-inkling2-template"

    def __init__(self, *, include_gen_prefix: bool = False, inject_thinking: bool = False):
        self.include_gen_prefix = include_gen_prefix
        self.inject_thinking = inject_thinking

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        reasoning_effort: str | None = None,
    ) -> str:
        assert tokenize is False
        effort_map = {"none": "0", "minimal": "0.1", "low": "0.2", "medium": "0.7", "high": "0.9"}
        effort_val = "0.9" if reasoning_effort is None else effort_map[reasoning_effort]
        parts: list[str] = []
        emitted_effort = False
        for m in messages:
            if not emitted_effort and m["role"] != "system":
                parts.append(f"<|message_system|><|content_text|>Thinking effort level: {effort_val}<|end_message|>")
                emitted_effort = True
            if m["role"] == "system":
                parts.append(f"<|message_system|><|content_text|>{m['content']}<|end_message|>")
            elif m["role"] == "user":
                parts.append(f"<|message_user|><|content_text|>{m['content']}<|end_message|>")
            elif m["role"] == "assistant":
                if self.inject_thinking:
                    parts.append("<|message_model|><|content_thinking|>plan<|end_message|>")
                parts.append(
                    f"<|message_model|><|content_text|>{m['content']}<|end_message|><|content_model_end_sampling|>"
                )
        if add_generation_prompt and self.include_gen_prefix:
            parts.append("<|message_model|>")
        return "".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(c) for c in text]

    def convert_tokens_to_ids(self, token: str) -> int:
        mapping = {
            "<|endoftext|>": 199999,
            "<|message_model|>": 200001,
            "<|content_text|>": 200004,
            "<|content_model_end_sampling|>": 200006,
            "<|content_thinking|>": 200008,
            "<|end_message|>": 200010,
        }
        return mapping.get(token, -1)


def test_score_one_and_compute_ece_10bin() -> None:
    gold = {"type": "noul", "probabilities": {"false": 0.25, "true": 0.75}}
    ok, kl, brier, conf, norm = td.score_one({"yes": 0.75, "no": 0.25}, gold)
    assert ok is True
    assert math.isclose(kl, 0.0, abs_tol=1e-12)
    assert math.isclose(brier, 0.0, abs_tol=1e-12)
    assert math.isclose(conf, 0.75, abs_tol=1e-12)
    assert norm == {"false": 0.25, "true": 0.75}

    # Zero-sum prediction falls back to uniform and breaks ties to index 0 ('false').
    ok2, kl2, brier2, conf2, norm2 = td.score_one({}, gold)
    assert ok2 is False
    assert math.isclose(conf2, 0.5, abs_tol=1e-12)
    assert norm2 == {"false": 0.5, "true": 0.5}
    assert math.isclose(brier2, 0.25**2 + 0.25**2, abs_tol=1e-12)
    expected_kl2 = 0.25 * math.log(0.25 / 0.5) + 0.75 * math.log(0.75 / 0.5)
    assert math.isclose(kl2, expected_kl2, abs_tol=1e-12)

    assert td.compute_ece_10bin([], []) == 0.0
    # Bin 9: conf=0.95 acc=1.0 -> |1-0.95|=0.05; Bin 5: conf=0.55 acc=0.0 -> |0-0.55|=0.55; avg=0.30.
    ece = td.compute_ece_10bin([True, False], [0.95, 0.55])
    assert math.isclose(ece, 0.30, abs_tol=1e-12)


def test_question_options_and_prompts_match_gemma_spec() -> None:
    qs = _sample_questions()
    assert td.question_options(qs["action"]) == [("continue", "Keep going."), ("stop", "Stop now.")]
    assert td.question_options(qs["needs_review"]) == [("false", "No."), ("true", "Yes.")]
    assert td.question_options(qs["is_dup"]) == [
        ("false", "The statement is false."),
        ("true", "The statement is true."),
    ]
    assert td.question_options(qs["risk"]) == [("0", "Benign"), ("1", "Low"), ("2", "Moderate"), ("3", "High")]

    with pytest.raises(ValueError, match="choice question missing dict criteria"):
        td.question_options({"type": "choice", "criteria": []})
    with pytest.raises(ValueError, match="score question missing list criteria"):
        td.question_options({"type": "score", "criteria": {}})
    with pytest.raises(ValueError, match="Unsupported question type"):
        td.question_options({"type": "rank", "criteria": ["a", "b"]})

    lp_prompt, opts = td.build_logprob_prompt("invoice_processing", '{"amount": 100}', "risk", qs["risk"])
    assert opts == ["0", "1", "2", "3"]
    assert "A: 0 — Benign" in lp_prompt
    assert "D: 3 — High" in lp_prompt
    assert "Respond with exactly one capital letter from [A, B, C, D] and nothing else." in lp_prompt
    assert "gold" not in lp_prompt.lower()

    jc_prompt = td.build_json_case_prompt("invoice_processing", '{"amount": 100}', qs)
    assert '"action":{"label":"<option>","confidence":0.5}' in jc_prompt
    assert jc_prompt.index("action (type=choice)") < jc_prompt.index("is_dup (type=noul)")
    assert jc_prompt.index("is_dup (type=noul)") < jc_prompt.index("needs_review (type=noul)")
    assert jc_prompt.index("needs_review (type=noul)") < jc_prompt.index("risk (type=score)")


def test_parse_json_case_reply_edge_cases() -> None:
    qs = _sample_questions()
    valid = {
        "action": {"label": "stop", "confidence": 0.8},
        "needs_review": {"label": "true", "confidence": 0.9},
        "is_dup": {"label": "false", "confidence": 0.7},
        "risk": {"label": "2", "confidence": 0.6},
    }
    s_ok, l_ok, probs, labels = td.parse_json_case_reply(json.dumps(valid, separators=(",", ":")), qs)
    assert s_ok is True and l_ok is True
    assert labels == {"action": "stop", "needs_review": "true", "is_dup": "false", "risk": "2"}
    assert math.isclose(probs["risk"]["2"], 0.6, abs_tol=1e-12)
    assert math.isclose(sum(probs["risk"].values()), 1.0, abs_tol=1e-12)

    # Fenced + yes/bool/int normalization: fails strict, passes lenient.
    fenced = (
        'Reasoning:\n```json\n{"action":{"label":"continue","confidence":0.6},'
        '"needs_review":{"label":"yes","confidence":0.8},'
        '"is_dup":{"label":false,"confidence":0.9},'
        '"risk":{"label":1,"confidence":0.7}}\n```'
    )
    s_f, l_f, _, labels_f = td.parse_json_case_reply(fenced, qs)
    assert s_f is False and l_f is True
    assert labels_f == {"action": "continue", "needs_review": "true", "is_dup": "false", "risk": "1"}

    # Malformed JSON -> fail closed with uniform fallback.
    s_m, l_m, probs_m, labels_m = td.parse_json_case_reply("{bad json", qs)
    assert s_m is False and l_m is False
    assert all(v is None for v in labels_m.values())
    assert probs_m["action"] == {"continue": 0.5, "stop": 0.5}

    # Duplicate keys (top-level and nested) -> fail closed in both strict and lenient.
    dup_top = (
        '{"action":{"label":"stop","confidence":0.8},"action":{"label":"continue","confidence":0.9},'
        '"needs_review":{"label":"true","confidence":0.9},"is_dup":{"label":"false","confidence":0.7},'
        '"risk":{"label":"2","confidence":0.6}}'
    )
    s_dt, l_dt, probs_dt, labels_dt = td.parse_json_case_reply(dup_top, qs)
    assert s_dt is False and l_dt is False
    assert labels_dt["action"] is None
    assert probs_dt["action"] == {"continue": 0.5, "stop": 0.5}

    dup_nested = (
        '{"action":{"label":"stop","label":"continue","confidence":0.8},'
        '"needs_review":{"label":"true","confidence":0.9},"is_dup":{"label":"false","confidence":0.7},'
        '"risk":{"label":"2","confidence":0.6}}'
    )
    s_dn, l_dn, _, _ = td.parse_json_case_reply(dup_nested, qs)
    assert s_dn is False and l_dn is False

    # Missing qid -> fail closed on missing qid.
    missing_qid = json.dumps({k: v for k, v in valid.items() if k != "risk"}, separators=(",", ":"))
    s_mq, l_mq, probs_mq, labels_mq = td.parse_json_case_reply(missing_qid, qs)
    assert s_mq is False and l_mq is False
    assert labels_mq["risk"] is None
    assert probs_mq["risk"] == {"0": 0.25, "1": 0.25, "2": 0.25, "3": 0.25}

    # Extra top-level key -> strict fails, lenient keeps valid qids.
    extra_qid = json.dumps({**valid, "extra": {"label": "x", "confidence": 0.5}}, separators=(",", ":"))
    s_ex, l_ex, _, _ = td.parse_json_case_reply(extra_qid, qs)
    assert s_ex is False and l_ex is True

    # Invalid enum -> fails strict and lenient with uniform fallback.
    bad_enum = json.dumps({**valid, "action": {"label": "abort", "confidence": 0.9}}, separators=(",", ":"))
    s_be, l_be, probs_be, labels_be = td.parse_json_case_reply(bad_enum, qs)
    assert s_be is False and l_be is False
    assert labels_be["action"] is None
    assert probs_be["action"] == {"continue": 0.5, "stop": 0.5}

    # Bool or out-of-range confidence -> strict fails, lenient falls back to 1/k confidence.
    bad_conf = json.dumps({**valid, "action": {"label": "stop", "confidence": True}}, separators=(",", ":"))
    s_bc, l_bc, probs_bc, _ = td.parse_json_case_reply(bad_conf, qs)
    assert s_bc is False and l_bc is True
    assert math.isclose(probs_bc["action"]["stop"], 0.5, abs_tol=1e-12)


def _conv_wrapper(chose_native: bool):
    is_new_implementation = chose_native

    def wrapped(*args, **kwargs):
        return is_new_implementation

    return wrapped


def test_detect_conv_path_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "transformers.models.inkling2_loop.modeling_inkling2_loop"
    for chose_native, expected in ((True, "native_causal_conv1d"), (False, "torch_fallback")):
        wrapper = _conv_wrapper(chose_native)
        monkeypatch.setitem(
            sys.modules, key, types.SimpleNamespace(causal_conv1d_fn=wrapper, causal_conv1d_update=wrapper)
        )
        assert td.detect_conv_path() == expected

    for fn, upd in ((_conv_wrapper(True), _conv_wrapper(False)), (None, None), (object(), object())):
        monkeypatch.setitem(sys.modules, key, types.SimpleNamespace(causal_conv1d_fn=fn, causal_conv1d_update=upd))
        assert td.detect_conv_path() == "unknown"

    assert "unknown" not in td.CONV_PATHS


def test_inkling_chat_formatting_and_non_thinking_tokens() -> None:
    tok = _FakeInklingTokenizer()
    msgs = td.build_messages("Evaluate state.", "bare")
    assert msgs == [{"role": "user", "content": "Evaluate state."}]
    prompted = td.build_messages("Evaluate state.", "prompted_bare")
    assert [m["role"] for m in prompted] == ["system", "user"]

    rendered = td.render_inkling_sys1_prompt(tok, msgs, reasoning_effort="none")
    assert rendered == (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Evaluate state.<|end_message|>"
        "<|message_model|><|content_text|>"
    )
    audit = td.audit_chat_template_parity(tok, reasoning_effort="none")
    assert audit["parity_ok"] is True
    assert audit["pad_token"] == "<|endoftext|>"

    # When a template stops at <|message_model|>, only <|content_text|> is appended.
    tok_half = _FakeInklingTokenizer(include_gen_prefix=True)
    rendered_half = td.render_inkling_sys1_prompt(tok_half, msgs, reasoning_effort="none")
    assert rendered_half.endswith("<|message_model|><|content_text|>")
    assert not rendered_half.endswith("<|message_model|><|message_model|><|content_text|>")
    assert td.audit_chat_template_parity(tok_half, reasoning_effort="none")["parity_ok"] is True

    # If a template injects <|content_thinking|> before the answer, parity audit fails closed.
    tok_think = _FakeInklingTokenizer(inject_thinking=True)
    assert td.audit_chat_template_parity(tok_think, reasoning_effort="none")["parity_ok"] is False

    # Channel extractor strips thinking blocks, stops at end markers, and fails closed if only thinking ran.
    raw_ok = (
        '<|message_model|><|content_thinking|>draft {"a":1}<|end_message|>'
        '<|message_model|><|content_text|>{"action":{"label":"stop","confidence":0.9}}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    assert td.extract_inkling_text_channel(raw_ok) == '{"action":{"label":"stop","confidence":0.9}}'
    assert td.extract_inkling_text_channel("<|content_thinking|>truncated before text") == ""
    assert td.extract_inkling_text_channel('{"a":1}<|end|>') == '{"a":1}'

    stop_ids = td.resolve_stop_token_ids(tok, types.SimpleNamespace(generation_config=None))
    assert stop_ids == (200006, 200010)


def test_cli_parsing_and_judge_resolve(tmp_path: Path) -> None:
    parser = td.build_parser()
    defaults = parser.parse_args(["--arm", "bare", "--out-receipt", "out.json"])
    assert defaults.model == "thinkingmachines/Inkling-2-Mini"
    assert defaults.revision == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    assert defaults.attn_implementation == "eager"
    assert defaults.reasoning_effort == "none"
    assert td.parse_seeds(defaults.seeds) == (101, 102, 103)

    parsed = parser.parse_args(
        [
            "--mode",
            "json_case",
            "--arm",
            "trained",
            "--model",
            "org/custom-adapter",
            "--adapter-revision",
            "a" * 40,
            "--seeds",
            "17,29,43",
            "--attn-implementation",
            "inkling2_relative_flex",
            "--out-receipt",
            "r.json",
        ]
    )
    assert parsed.attn_implementation == "inkling2_relative_flex"
    assert td.parse_seeds(parsed.seeds) == (17, 29, 43)
    assert td.parse_seeds(["17", "29", "43"]) == (17, 29, 43)
    with pytest.raises(ValueError, match="At least one"):
        td.parse_seeds(",")

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert judge_eval.resolve_model(str(adapter_dir)) == (str(adapter_dir), "trained")
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    assert judge_eval.resolve_model(str(base_dir)) == (str(base_dir), "bare")
    assert judge_eval.resolve_model(td.DEFAULT_BASE_MODEL) == (td.DEFAULT_BASE_MODEL, "bare")
    with pytest.raises(judge_eval.ModelResolveError, match="40-character"):
        judge_eval.resolve_model("some/repo", "main")
    assert judge_eval.parse_modes("logprob,json_case") == ("logprob", "json_case")


def test_compare_receipts_bootstrap_and_conv_path_guards(tmp_path: Path) -> None:
    cases = _sample_cases()
    cases[0]["state_raw"] = (
        "security incident telemetry node seven alert critical service failure "
        "unauthorized token replay detected across gateway cluster nine"
    )
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(
        "security incident telemetry node seven alert critical service failure "
        "unauthorized token replay detected across gateway cluster nine extra\n",
        encoding="utf-8",
    )
    ov = td.check_train_overlap(cases, train_file)
    assert ov["near_overlap_cases"] == 1
    assert ov["exact_overlap_cases"] == 0
    assert ov["exact_id_overlap"] == 0

    chat_jsonl = tmp_path / "train_chat.jsonl"
    chat_prompt = (
        f"Workflow: {cases[0]['workflow']}\n"
        f"State:\n{cases[0]['state_raw']}\n\n"
        "Answer all questions below in one minified JSON object."
    )
    chat_row = {
        "case_id": cases[0]["id"],
        "messages": [{"role": "user", "content": chat_prompt}],
    }
    chat_jsonl.write_text(json.dumps(chat_row) + "\n", encoding="utf-8")
    ov_chat = td.check_train_overlap(cases, chat_jsonl)
    assert ov_chat["exact_id_overlap"] == 1
    assert ov_chat["exact_overlap_cases"] == 1
    with pytest.raises(ValueError, match="Train/eval overlap detected"):
        td.check_train_overlap(cases, chat_jsonl, fail_on_overlap=True)

    pyarrow = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    clean_pq = tmp_path / "train_clean.parquet"
    pq.write_table(
        pyarrow.table({"id": ["other-1"], "state": ["completely disjoint synthetic training state"]}),
        clean_pq,
    )
    ov_clean = td.check_train_overlap(cases, clean_pq, fail_on_overlap=True)
    assert ov_clean["exact_id_overlap"] == 0
    assert ov_clean["exact_overlap_cases"] == 0
    assert ov_clean["near_overlap_cases"] == 0

    leak_pq = tmp_path / "train_leak.parquet"
    pq.write_table(
        pyarrow.table(
            {
                "id": [cases[0]["id"], "other-2"],
                "state": [
                    "disjoint state text",
                    cases[0]["state_raw"] + " extra",
                ],
            }
        ),
        leak_pq,
    )
    with pytest.raises(ValueError, match="Train/eval overlap detected"):
        td.check_train_overlap(cases, leak_pq, fail_on_overlap=True)

    dec_u, _, _ = td._run_dry(cases, "uniform")
    dec_g, _, _ = td._run_dry(cases, "gold")
    bare_r = {
        "mode": "logprob",
        "dataset_sha256": "abc",
        "conv_path": "native_causal_conv1d",
        "attn_implementation": "eager",
        "seeds": [101, 102, 103],
        "decisions": dec_u,
    }
    tr_r = {
        "mode": "logprob",
        "dataset_sha256": "abc",
        "conv_path": "native_causal_conv1d",
        "attn_implementation": "eager",
        "seeds": [101, 102, 103],
        "decisions": dec_g,
    }
    cmp_res = td.compare_receipts(bare_r, tr_r)
    assert cmp_res["bare_conv_path"] == "native_causal_conv1d"
    assert cmp_res["trained_conv_path"] == "native_causal_conv1d"
    acc = cmp_res["paired_trained_minus_bare"]["accuracy"]
    assert acc["trained"] == pytest.approx(1.0)
    assert acc["delta"] > 0.0
    assert acc["ci95"][0] <= acc["delta"] <= acc["ci95"][1]
    assert cmp_res["paired_trained_minus_bare"]["kl_from_gold"]["trained"] == pytest.approx(0.0)
    assert cmp_res["paired_trained_minus_bare"]["brier"]["trained"] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="unknown conv_path"):
        td.compare_receipts({**bare_r, "conv_path": "unknown"}, tr_r)
    with pytest.raises(ValueError, match="unknown conv_path"):
        td.compare_receipts(bare_r, {**tr_r, "conv_path": "unknown"})
    with pytest.raises(ValueError, match="unknown conv_path"):
        td.compare_receipts({k: v for k, v in bare_r.items() if k != "conv_path"}, tr_r)
    with pytest.raises(ValueError, match="conv_path mismatch"):
        td.compare_receipts(bare_r, {**tr_r, "conv_path": "torch_fallback"})


def test_judge_eval_dry_run_both_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cases = _sample_cases()
    fake_parquet = tmp_path / "test.parquet"
    fake_parquet.write_bytes(b"fixture")
    monkeypatch.setattr(td, "load_test_cases", lambda path, verify_sha=True: (cases, "fakesha256"))

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    out_dir = tmp_path / "judge_out"

    rc = judge_eval.main(
        [
            "--adapter",
            str(adapter_dir),
            "--parquet",
            str(fake_parquet),
            "--seeds",
            "101,102,103",
            "--submission",
            str(tmp_path / "no_submission.yaml"),
            "--dry-run",
            "gold",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    for mode in ("logprob", "json_case"):
        bare = json.loads((out_dir / f"bare_{mode}.json").read_text(encoding="utf-8"))
        prompted = json.loads((out_dir / f"prompted_bare_{mode}.json").read_text(encoding="utf-8"))
        trained = json.loads((out_dir / f"trained_{mode}.json").read_text(encoding="utf-8"))
        comp_bare = json.loads((out_dir / f"compare_vs_bare_{mode}.json").read_text(encoding="utf-8"))
        comp_prompted = json.loads((out_dir / f"compare_vs_prompted_{mode}.json").read_text(encoding="utf-8"))
        expected_seeds = [101, 102, 103] if mode == "logprob" else [101]
        assert bare["conv_path"] == "dry_run" and prompted["conv_path"] == "dry_run"
        assert trained["conv_path"] == "dry_run"
        assert bare["seeds"] == expected_seeds and trained["seeds"] == expected_seeds
        assert prompted["seeds"] == expected_seeds
        assert comp_bare["paired_trained_minus_bare"]["accuracy"]["trained"] == pytest.approx(1.0)
        assert comp_prompted["paired_trained_minus_bare"]["accuracy"]["trained"] == pytest.approx(1.0)


def test_parse_seeds_and_judge_manifest_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert td.parse_seeds("101,102,103") == (101, 102, 103)
    assert td.parse_seeds("101 102 103") == (101, 102, 103)
    assert td.parse_seeds(["101 102", "103"]) == (101, 102, 103)

    adapter_dir = tmp_path / "pinned_adapter"
    adapter_dir.mkdir()
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    cfg_path.write_text('{"peft_type":"LORA"}\n', encoding="utf-8")
    weights_path.write_bytes(b"weights-payload")
    train_pq = tmp_path / "train_fit.parquet"
    train_pq.write_bytes(b"pinned-train-fit")
    train_sha = td.sha256_file(train_pq)

    cfg_sha = td.sha256_file(cfg_path)
    weights_sha = td.sha256_file(weights_path)
    fp = td._checkpoint_fingerprint(str(adapter_dir), td.DEFAULT_BASE_REVISION)
    rev = "a" * 40
    sub_path = tmp_path / "submission.yaml"
    sub_path.write_text(
        "\n".join(
            [
                "schema: 1",
                "finetune:",
                '  checkpoint: "example/inkling-adapter"',
                "extra:",
                f'  adapter_revision: "{rev}"',
                f'  adapter_config_sha256: "{cfg_sha}"',
                f'  adapter_weights_sha256: "{weights_sha}"',
                f'  checkpoint_fingerprint_sha256: "{fp}"',
                "",
            ]
        ),
        encoding="utf-8",
    )

    sub_missing_digests = tmp_path / "submission_missing_digests.yaml"
    sub_missing_digests.write_text(
        "\n".join(
            [
                "schema: 1",
                "finetune:",
                '  checkpoint: "example/inkling-adapter"',
                "extra:",
                f'  adapter_revision: "{rev}"',
                "",
            ]
        ),
        encoding="utf-8",
    )

    seen_calls: list[dict[str, object]] = []
    seen_train: list[Path | None] = []

    def fake_resolve(model: str, adapter_revision: str | None = None) -> tuple[str, str]:
        seen_calls.append({"model": model, "adapter_revision": adapter_revision})
        return str(adapter_dir), "trained"

    def fake_score(model, arm, mode, args, out_receipt, *, seeds, train_data=None):
        seen_train.append(train_data)
        return {"metrics": {"accuracy": 1.0, "kl_from_gold": 0.0, "brier": 0.0, "ece": 0.0}}

    monkeypatch.setattr(judge_eval, "resolve_model", fake_resolve)
    monkeypatch.setattr(judge_eval, "score_mode", fake_score)

    rc = judge_eval.main(
        [
            "--model",
            "example/inkling-adapter",
            "--submission",
            str(sub_path),
            "--train-data",
            str(train_pq),
            "--expected-train-sha256",
            train_sha,
            "--modes",
            "logprob",
            "--seeds",
            "101 102",
            "--out-dir",
            str(tmp_path / "ok_out"),
        ]
    )
    assert rc == 0
    assert seen_calls == [{"model": "example/inkling-adapter", "adapter_revision": rev}]
    assert seen_train == [train_pq]

    # Fail closed on missing adapter digests when dry_run is None.
    rc_missing = judge_eval.main(
        [
            "--model",
            "example/inkling-adapter",
            "--submission",
            str(sub_missing_digests),
            "--train-data",
            str(train_pq),
            "--expected-train-sha256",
            train_sha,
            "--modes",
            "logprob",
            "--out-dir",
            str(tmp_path / "missing_digests_out"),
        ]
    )
    assert rc_missing == 2

    # Fail closed on train_fit.parquet SHA mismatch.
    rc_bad_train = judge_eval.main(
        [
            "--model",
            "example/inkling-adapter",
            "--submission",
            str(sub_path),
            "--train-data",
            str(train_pq),
            "--expected-train-sha256",
            "0" * 64,
            "--modes",
            "logprob",
            "--out-dir",
            str(tmp_path / "bad_train_out"),
        ]
    )
    assert rc_bad_train == 2

    weights_path.write_bytes(b"tampered-weights")
    rc_bad = judge_eval.main(
        [
            "--model",
            "example/inkling-adapter",
            "--submission",
            str(sub_path),
            "--train-data",
            str(train_pq),
            "--expected-train-sha256",
            train_sha,
            "--modes",
            "logprob",
            "--out-dir",
            str(tmp_path / "bad_out"),
        ]
    )
    assert rc_bad == 2

    rc_skip = judge_eval.main(
        [
            "--model",
            "example/inkling-adapter",
            "--submission",
            str(sub_path),
            "--skip-adapter-sha-check",
            "--skip-train-overlap",
            "--modes",
            "logprob",
            "--out-dir",
            str(tmp_path / "skip_out"),
        ]
    )
    assert rc_skip == 0


def test_judge_eval_resolve_train_and_fail_closed_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen_build_kwargs: list[dict[str, object]] = []
    train_payload = b"resolved-train-fit"
    expected_train_sha = hashlib.sha256(train_payload).hexdigest()

    def fake_build_dataset(**kwargs: object) -> dict[str, object]:
        seen_build_kwargs.append(dict(kwargs))
        out_dir = Path(str(kwargs["out_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_fit.parquet").write_bytes(train_payload)
        return {"ok": True}

    monkeypatch.setattr(build_mvp_dataset, "build_dataset", fake_build_dataset)
    parser = judge_eval.build_parser()
    resolve_args = parser.parse_args(["--expected-train-sha256", expected_train_sha])
    resolved_train = judge_eval.resolve_train_data(resolve_args, tmp_path / "tmp_train")
    assert resolved_train is not None and resolved_train.name == "train_fit.parquet"
    assert seen_build_kwargs == [
        {
            "out_dir": (tmp_path / "tmp_train" / "train_split"),
            "conf_decimals": 2,
            "json_case_repeat": 2,
            "skip_sha_check": False,
        }
    ]

    with pytest.raises(SystemExit) as g1_exc:
        judge_eval.main(["--model", td.DEFAULT_BASE_MODEL, "--run-g1", "--modes", "logprob"])
    assert g1_exc.value.code == 2

    adapter_dir = tmp_path / "dry_adapter"
    adapter_dir.mkdir()
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    cfg_path.write_text('{"peft_type":"LORA"}\n', encoding="utf-8")
    weights_path.write_bytes(b"clean-weights")
    cfg_sha = td.sha256_file(cfg_path)
    weights_sha = td.sha256_file(weights_path)
    fp = td._checkpoint_fingerprint(str(adapter_dir), td.DEFAULT_BASE_REVISION)
    rev = "b" * 40

    bare_dir = tmp_path / "bare_dir"
    bare_dir.mkdir()
    no_sub = tmp_path / "no_submission.yaml"

    sub_pinned = tmp_path / "sub_pinned.yaml"
    sub_pinned.write_text(
        "\n".join(
            [
                "schema: 1",
                "finetune:",
                '  checkpoint: "example/dry-adapter"',
                "extra:",
                f'  adapter_revision: "{rev}"',
                f'  adapter_config_sha256: "{cfg_sha}"',
                f'  adapter_weights_sha256: "{weights_sha}"',
                f'  checkpoint_fingerprint_sha256: "{fp}"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    sub_empty_ckpt = tmp_path / "sub_empty_ckpt.yaml"
    sub_empty_ckpt.write_text(
        "\n".join(
            [
                "schema: 1",
                "finetune:",
                '  checkpoint: ""',
                "extra:",
                f'  adapter_config_sha256: "{cfg_sha}"',
                f'  adapter_weights_sha256: "{weights_sha}"',
                f'  checkpoint_fingerprint_sha256: "{fp}"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    sub_missing_digests = tmp_path / "sub_missing_digests.yaml"
    sub_missing_digests.write_text(
        "\n".join(["schema: 1", "finetune:", '  checkpoint: "example/dry-adapter"', "extra:", "  {}", ""]),
        encoding="utf-8",
    )

    score_calls: list[str] = []

    def fake_resolve(model: str, adapter_revision: str | None = None) -> tuple[str, str]:
        if model == "example/dry-adapter":
            return str(adapter_dir), "trained"
        if Path(model).is_dir() and (Path(model) / "adapter_config.json").is_file():
            return model, "trained"
        return model, "bare"

    def fake_score(model, arm, mode, args, out_receipt, *, seeds, train_data=None):
        score_calls.append(f"{arm}:{mode}")
        return {"metrics": {"accuracy": 1.0, "kl_from_gold": 0.0, "brier": 0.0, "ece": 0.0}}

    monkeypatch.setattr(judge_eval, "resolve_model", fake_resolve)
    monkeypatch.setattr(judge_eval, "score_mode", fake_score)

    for bare_argv in (
        [
            "--model",
            td.DEFAULT_BASE_MODEL,
            "--adapter-revision",
            rev,
            "--submission",
            str(no_sub),
            "--modes",
            "logprob",
            "--dry-run",
            "gold",
        ],
        [
            "--model",
            td.DEFAULT_BASE_MODEL,
            "--expected-adapter-weights-sha256",
            weights_sha,
            "--submission",
            str(no_sub),
            "--modes",
            "logprob",
            "--dry-run",
            "gold",
        ],
        [
            "--model",
            td.DEFAULT_BASE_MODEL,
            "--expected-adapter-weights-sha256",
            weights_sha,
            "--skip-adapter-sha-check",
            "--submission",
            str(no_sub),
            "--modes",
            "logprob",
            "--dry-run",
            "gold",
        ],
        [
            "--adapter",
            str(bare_dir),
            "--submission",
            str(no_sub),
            "--modes",
            "logprob",
            "--dry-run",
            "gold",
        ],
    ):
        assert judge_eval.main([*bare_argv, "--out-dir", str(tmp_path / "bare_guard")]) == 2
        assert score_calls == []

    rc_dry_ok = judge_eval.main(
        [
            "--model",
            "example/dry-adapter",
            "--submission",
            str(sub_pinned),
            "--modes",
            "logprob",
            "--dry-run",
            "gold",
            "--out-dir",
            str(tmp_path / "dry_ok"),
        ]
    )
    assert rc_dry_ok == 0
    assert score_calls == ["trained:logprob"]
    score_calls.clear()

    weights_path.write_bytes(b"tampered-weights")
    for tampered_argv in (
        [
            "--model",
            "example/dry-adapter",
            "--submission",
            str(sub_pinned),
            "--modes",
            "logprob",
            "--dry-run",
            "gold",
        ],
        [
            "--adapter",
            str(adapter_dir),
            "--submission",
            str(sub_empty_ckpt),
            "--modes",
            "logprob",
            "--dry-run",
            "gold",
        ],
        [
            "--model",
            "example/dry-adapter",
            "--submission",
            str(sub_missing_digests),
            "--modes",
            "logprob",
            "--dry-run",
            "gold",
        ],
    ):
        assert judge_eval.main([*tampered_argv, "--out-dir", str(tmp_path / "dry_fail")]) == 2
        assert score_calls == []

    rc_dry_skip = judge_eval.main(
        [
            "--model",
            "example/dry-adapter",
            "--submission",
            str(sub_pinned),
            "--skip-adapter-sha-check",
            "--modes",
            "logprob",
            "--dry-run",
            "gold",
            "--out-dir",
            str(tmp_path / "dry_skip"),
        ]
    )
    assert rc_dry_skip == 0
    assert score_calls == ["trained:logprob"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
