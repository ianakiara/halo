"""Tests for HH-RLHF parsing and preference slice tagging."""

from dataset_doctor.preference import (
    prepare_preference_rows,
)


def test_hh_parsing_turn_checks_and_slice_tagging():
    raw = [
        {
            "row_id": "ok-1",
            "chosen": "\n\nHuman: Write a Python function to reverse a string.\n\nAssistant: def rev(s): return s[::-1]",
            "rejected": "\n\nHuman: Write a Python function to reverse a string.\n\nAssistant: Just reverse it manually.",
        },
        {
            "row_id": "broken-turn",
            "chosen": "No assistant turn header here",
            "rejected": "Also broken",
        },
    ]
    rows = prepare_preference_rows(raw)
    assert rows[0]["slice"] == "reasoning_math_code"
    assert rows[0]["chosen"] == "def rev(s): return s[::-1]" and rows[0]["rejected"] == "Just reverse it manually."
    assert not rows[0]["broken_turn"] and rows[1]["broken_turn"]


def test_reasoning_slice_tagger_does_not_misclassify_ordinary_english_from_where():
    """Ordinary English 'from' / 'where' in cooking or chat must NOT be tagged reasoning_math_code."""
    rows = prepare_preference_rows(
        [
            {
                "row_id": "cook",
                "prompt": "How do I make taco seasoning from scratch?",
                "chosen": "Mix cumin and chili powder.",
                "rejected": "Buy it.",
            },
            {
                "row_id": "story",
                "prompt": "Where would you like to start a short story?",
                "chosen": "In a small town.",
                "rejected": "Nowhere.",
            },
            {
                "row_id": "code",
                "prompt": "Write a Python function def fib(n): to compute Fibonacci numbers.",
                "chosen": "def fib(n): ...",
                "rejected": "idk",
            },
        ]
    )
    assert rows[0]["slice"] == "chat_general"
    assert rows[1]["slice"] == "chat_general"
    assert rows[2]["slice"] == "reasoning_math_code"
