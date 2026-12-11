"""CPU tests for the dataset_doctor helpers and the SFT row format the FastJudge corpus build uses."""

from __future__ import annotations

import json

import pytest

from scripts.competition.ft_gpt_oss_datadoctor import build_datadoctor_gptoss_corpus as corpus
from scripts.competition.ft_gpt_oss_datadoctor.dataset_doctor import io as io_mod
from scripts.competition.ft_gpt_oss_datadoctor.dataset_doctor import teacher_audit as ta


def test_extract_json_dict_is_unchanged_for_the_corpus_builder():
    # build_datadoctor_gptoss_corpus imports _extract_json_dict; its lenient behaviour is kept as on bc866966.
    assert ta._extract_json_dict('[{"a": 1}]') == {"a": 1}
    assert ta._extract_json_dict('x ```json\n{"a": 2}\n``` y') == {"a": 2}
    assert ta._extract_json_dict('{"a": NaN}')["a"] != ta._extract_json_dict('{"a": NaN}')["a"]
    assert ta._extract_json_dict("") is None and ta._extract_json_dict("[1, 2]") is None


def test_dump_used_by_the_corpus_builder_writes_utf8_json_and_refuses_nan(tmp_path):
    # build_datadoctor_gptoss_corpus writes decontamination_receipt.json with io.dump.
    io_mod.dump(tmp_path / "r.json", {"a": "é", "n": 1})
    assert "é" in (tmp_path / "r.json").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8")) == {"a": "é", "n": 1}
    with pytest.raises(ValueError):
        io_mod.dump(tmp_path / "bad.json", {"x": float("nan")})
    assert not (tmp_path / "bad.json").exists()
    io_mod.jsonl(tmp_path / "rows.jsonl", [{"a": 1}, {"b": "é"}])
    lines = (tmp_path / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x) for x in lines] == [{"a": 1}, {"b": "é"}]


def test_resolve_api_key_reads_only_the_named_environment_variable(monkeypatch):
    monkeypatch.setenv("FASTJUDGE_TEST_API_KEY", "  k-1  ")
    assert ta.resolve_api_key("FASTJUDGE_TEST_API_KEY") == "k-1"
    monkeypatch.delenv("FASTJUDGE_TEST_API_KEY")
    assert ta.resolve_api_key("FASTJUDGE_TEST_API_KEY") == ""


def test_corpus_sft_example_is_system_user_and_one_json_verdict_with_the_character_caps():
    msgs = corpus.format_sft_example("P" * 1700, "a" * 2100, "b", "B", "crit", "chat_general", 0.876)["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0]["content"] == corpus.SYSTEM_PROMPT
    assert msgs[1]["content"] == f"PROMPT:\n{'P' * 1600}\n\nRESPONSE A:\n{'a' * 2000}\n\nRESPONSE B:\nb"
    assert json.loads(msgs[2]["content"]) == {
        "critique": "crit",
        "winner": "B",
        "slice": "chat_general",
        "confidence": 0.88,
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
