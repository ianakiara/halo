"""Tests for the Hugging Face preference-pair normalizer and the word tokenizer."""

from __future__ import annotations

import pytest
from dataset_doctor.preference import prepare_preference_rows
from dataset_doctor.signals import tokens


def _msg(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


def test_ultrafeedback_shared_history_and_divergent_rejection():
    context = [_msg("system", "Be concise."), _msg("user", "Explain rain.")]
    example = {
        "prompt": "Explain rain.",
        "chosen": [*context, _msg("assistant", "Water droplets fall from clouds.")],
        "rejected": [*context, _msg("assistant", "The sky dries up instantly.")],
    }
    bad = {
        **example,
        "rejected": [_msg("user", "Explain snow."), _msg("assistant", "Ice crystals fall.")],
    }
    good, bad_row = prepare_preference_rows([example, bad])
    assert good["chosen"] == "Water droplets fall from clouds."
    assert good["chat_prefix"] == context
    assert not good["broken_turn"] and bad_row["broken_turn"]


def test_multiturn_chat_prefix_is_kept_beside_a_wrapper_prompt():
    context = [_msg("system", "Be concise."), _msg("user", "Secret benchmark prompt for eval leak test.")]
    row = {
        "prompt": "Wrapper prompt",
        "chosen": [*context, _msg("assistant", "Good answer.")],
        "rejected": [*context, _msg("assistant", "Bad answer.")],
    }
    (rec,) = prepare_preference_rows([row])
    assert rec["prompt"] == "Wrapper prompt" and rec["chat_prefix"] == context


def test_tokens_casefold_and_split_on_non_word_characters():
    assert tokens("Hello, Café-123!") == ["hello", "café", "123"]


def test_multiturn_list_raw_prompt_preserves_all_turns():
    raw_prompt = [
        _msg("user", "First question about sorting."),
        _msg("assistant", "Use Timsort in Python."),
        _msg("user", "Now compare its worst-case space complexity."),
    ]
    rows = prepare_preference_rows(
        [{"prompt": raw_prompt, "chosen": "O(n) worst-case auxiliary space.", "rejected": "O(1) always."}]
    )
    assert rows[0]["chat_prefix"] == raw_prompt
    assert "Now compare its worst-case space complexity." in rows[0]["prompt"]
    assert "Use Timsort in Python." in rows[0]["prompt"]


def test_a_row_without_a_rejected_side_is_kept_when_rejected_is_not_required():
    (rec,) = prepare_preference_rows([{"prompt": "Name a color.", "chosen": "Blue."}], require_rejected=False)
    assert (rec["prompt"], rec["chosen"], rec["rejected"], rec["broken_turn"]) == ("Name a color.", "Blue.", "", False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
