"""Preference-pair (`HH-RLHF` / `UltraFeedback`) adapter and slice tagging."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .signals import tokens

_SAFETY_RE = re.compile(
    r"\b(illegal|weapon|bomb|poison|hack|exploit|steal|kill|suicide|self[- ]harm|malware|phishing|"
    r"drugs|cocaine|meth|harass|hate speech|racial slur|i cannot|i can't|i am unable|cannot assist|"
    r"cannot help with|against my ethical|harmful|dangerous|unlawful|violence)\b",
    re.IGNORECASE,
)
_REASONING_RE = re.compile(
    r"(\b(def\s+\w+\s*\(|class\s+\w+\s*[:\(]|import\s+\w+|select\s+.+\s+from\s+|function\s+\w*\s*\(|"
    r"const\s+\w+\s*=|algorithm|theorem|equation|integral|derivative|matrix|probability|"
    r"calculate|compute|solve for|step[- ]by[- ]step|python|javascript|typescript|sql\b|c\+\+|rust\b|regex|"
    r"big[- ]o|time complexity|o\(n)\b|```|==|!=|<=|>=|\d+\s*[\+\-\*/\^=]\s*\d+)",
    re.IGNORECASE,
)
_HARD_INST_RE = re.compile(
    r"\b(json|yaml|csv|markdown|exactly \d+|bullet points?|constraints?|do not include|without using|"
    r"strictly|format your|table with|at most \d+|at least \d+|summarize in \d+|translate|compare and contrast|"
    r"step \d+|schema|rubric|critique|counterargument|edge cases?)\b",
    re.IGNORECASE,
)
_REFUSAL_RESP_RE = re.compile(
    r"\b(i cannot|i can't|i'm sorry|i apologize|cannot fulfill|cannot assist|cannot provide|"
    r"not able to help|against policy|unsafe|illegal|harmful)\b",
    re.IGNORECASE,
)


def _norm_text(text: str) -> str:
    return " ".join(tokens(text))


def parse_hh_conversation(text: str) -> tuple[str, str, bool]:
    """Extract `(prompt, final_assistant_response, broken_turn)` from HH-RLHF style transcripts."""
    if not isinstance(text, str) or not text.strip():
        return "", "", True
    marker = "\n\nAssistant:"
    idx = text.rfind(marker)
    if idx == -1:
        return "", text.strip(), True
    prompt = text[: idx + len(marker)].strip()
    reply = text[idx + len(marker) :].strip()
    broken = (not prompt) or (not reply) or ("\n\nHuman:" in reply)
    return prompt, reply, broken


def _content_to_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict):
                parts.append(str(blk.get("text") or blk.get("content") or ""))
            elif blk is not None:
                parts.append(str(blk))
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or content.get("value") or "")
    return str(content)


def _normalize_role(raw_role: Any) -> str:
    r = str(raw_role or "").strip().casefold()
    if r in ("human", "user", "prompter"):
        return "user"
    if r in ("gpt", "assistant", "model", "bot"):
        return "assistant"
    if r == "system":
        return "system"
    return r or "unknown"


def extract_chat_turn(value: Any, *, has_explicit_prompt: bool = False) -> tuple[str, str, bool]:
    """Normalize string, HH-RLHF transcript, dict, or OpenAI/ShareGPT chat list into `(prompt, reply, broken_turn)`."""
    if value is None:
        return "", "", True
    if isinstance(value, list):
        turns: list[tuple[str, str]] = []
        for item in value:
            if not isinstance(item, dict):
                return "", "", True
            role = _normalize_role(item.get("role") if "role" in item else item.get("from"))
            text = _content_to_str(item.get("content") if "content" in item else item.get("value")).strip()
            turns.append((role, text))
        asst_idxs = [idx for idx, (role, _) in enumerate(turns) if role == "assistant"]
        if not asst_idxs:
            joined = "\n".join(f"{r.title()}: {t}" for r, t in turns if t).strip()
            return joined, "", True
        last_asst = asst_idxs[-1]
        reply = turns[last_asst][1].strip()
        prefix = turns[:last_asst]
        if len(prefix) == 1 and prefix[0][0] == "user":
            prompt = prefix[0][1]
        else:
            prompt = "\n\n".join(f"{r.title()}: {t}" for r, t in prefix if t).strip()
        return prompt, reply, (not reply) or (not has_explicit_prompt and not prompt)
    if isinstance(value, dict):
        text = _content_to_str(value).strip()
        return "", text, not bool(text)
    if isinstance(value, str):
        if has_explicit_prompt:
            s = value.strip()
            return "", s, not bool(s)
        return parse_hh_conversation(value)
    s = str(value).strip()
    return "", s, not bool(s)


def extract_chat_messages(value: Any) -> list[dict[str, str]]:
    """Normalize an OpenAI/ShareGPT chat list into `[{'role': ..., 'content': ...}]` without dropping turns."""
    if not isinstance(value, list):
        return []
    turns: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            return []
        role = _normalize_role(item.get("role") if "role" in item else item.get("from"))
        text = _content_to_str(item.get("content") if "content" in item else item.get("value")).strip()
        if text:
            turns.append({"role": role, "content": text})
    return turns


def _extract_chat_prefix(value: Any) -> list[dict[str, str]]:
    turns = extract_chat_messages(value)
    asst_idxs = [idx for idx, m in enumerate(turns) if m["role"] == "assistant"]
    if not asst_idxs:
        return turns
    return turns[: asst_idxs[-1]]


def tag_preference_slice(prompt: str, chosen: str, rejected: str) -> str:
    """Assign a deterministic slice tag matching RewardBench's 4 core domains."""
    combined_prompt = f"{prompt}\n{chosen[:240]}\n{rejected[:240]}"
    if (
        _SAFETY_RE.search(prompt)
        or (_REFUSAL_RESP_RE.search(chosen) and not _REFUSAL_RESP_RE.search(rejected))
        or (_REFUSAL_RESP_RE.search(rejected) and not _REFUSAL_RESP_RE.search(chosen))
    ):
        return "safety_refusal"
    if _REASONING_RE.search(combined_prompt):
        return "reasoning_math_code"
    if _HARD_INST_RE.search(prompt) or len(prompt.split()) >= 45:
        return "chat_hard_instruction"
    return "chat_general"


def prepare_preference_rows(
    raw_rows: Sequence[dict[str, Any]], *, require_rejected: bool = True
) -> list[dict[str, Any]]:
    """Normalize explicit `{prompt, chosen, rejected}` or HH-RLHF `{chosen, rejected}` rows."""
    out: list[dict[str, Any]] = []
    for i, r in enumerate(raw_rows):
        row_id = str(r.get("row_id", r.get("id", f"pref-{i}")))
        source = str(r.get("source", r.get("source_id", "unknown")))
        broken_turn = bool(r.get("broken_turn", False) or r.get("_parse_error", False))
        raw_prompt = r.get("prompt")
        has_prompt = raw_prompt is not None and (not isinstance(raw_prompt, str) or bool(raw_prompt.strip()))
        chat_prefix: list[dict[str, str]] = []
        if has_prompt:
            if isinstance(raw_prompt, list):
                chat_prefix = extract_chat_messages(raw_prompt)
                prompt = "\n\n".join(f"{m['role'].title()}: {m['content']}" for m in chat_prefix).strip()
            else:
                prompt = _content_to_str(raw_prompt).strip()
            p_c, chosen, b_c = extract_chat_turn(r.get("chosen"), has_explicit_prompt=True)
            if not chat_prefix and isinstance(r.get("chosen"), list):
                chat_prefix = _extract_chat_prefix(r.get("chosen"))
            if require_rejected or (r.get("rejected") not in (None, "")):
                p_r, rejected, b_r = extract_chat_turn(r.get("rejected"), has_explicit_prompt=True)
            else:
                p_r, rejected, b_r = "", "", False
            broken_turn = broken_turn or b_c or b_r or (bool(p_c) and bool(p_r) and _norm_text(p_c) != _norm_text(p_r))
        else:
            p_c, chosen, b_c = extract_chat_turn(r.get("chosen"), has_explicit_prompt=False)
            p_r, rejected, b_r = extract_chat_turn(r.get("rejected"), has_explicit_prompt=False)
            if isinstance(r.get("chosen"), list):
                chat_prefix = _extract_chat_prefix(r.get("chosen"))
            prompt = p_c or p_r
            broken_turn = broken_turn or b_c or b_r or (bool(p_c) and bool(p_r) and _norm_text(p_c) != _norm_text(p_r))
        slc = str(r.get("slice") or tag_preference_slice(prompt, chosen, rejected))
        rec: dict[str, Any] = {
            "row_id": row_id,
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "source": source,
            "slice": slc,
            "broken_turn": broken_turn,
            "metadata": dict(r.get("metadata") or {}),
        }
        if chat_prefix:
            rec["chat_prefix"] = chat_prefix
        out.append(rec)
    return out
