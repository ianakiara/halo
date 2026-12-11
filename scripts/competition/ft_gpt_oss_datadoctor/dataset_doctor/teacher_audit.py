"""API-key lookup and the lenient JSON-object extractor the corpus build uses on teacher replies."""

from __future__ import annotations

import json
import os
from typing import Any


def resolve_api_key(env_name: str) -> str:
    """Resolve API key strictly from environment variable (never touches OS keychain)."""
    return os.environ.get(env_name, "").strip()


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    if "```" in s:
        parts = s.split("```")
        for chunk in parts:
            c = chunk.strip()
            if c.startswith("json"):
                c = c[4:].strip()
            if c.startswith("{") and "}" in c:
                s = c
                break
    if "{" in s and "}" in s:
        s = s[s.find("{") : s.rfind("}") + 1]
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None
