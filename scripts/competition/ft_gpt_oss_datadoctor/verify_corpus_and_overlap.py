"""Fail-closed independent verifier for `DataDoctor-gpt-oss-20b` SFT corpus (for the review gate, incl. the short-prompt check).

Checks:
  1. On train and validation: exact match of the corpus prompt extracted from the user message (the text between
     `PROMPT:` and `RESPONSE A:`, else the whole stripped message; lowercased, whitespace collapsed) against the
     prompt, chosen and rejected text of ALL 2,985 official `allenai/reward-bench` items, and n-gram overlap of
     contiguous `[a-z0-9]+` tokens after lowercasing (10 by default, --ngram) between the full user message and an
     index of eval prompts only. Both apply to prompts of any length.
  2. Short-prompt near-duplicates: corpus prompts of 3-11 `[a-z0-9]+` tokens vs eval prompts of 3-11 tokens,
     both lowercased and whitespace-collapsed; a hit is any one of a shared word 5-gram, containment of the normalized
     strings (both >= 18 chars), or token Jaccard >= the threshold (default 0.50).
  3. 0 train <-> val prompt overlap (strict prompt-grouped split).
  4. Exact A/B position symmetry (50.0% winner=="A", 50.0% winner=="B").
  5. 100% valid JSON assistant outputs with required keys (`critique`, `winner`, `slice`, `confidence`).
  6. Length-bias audit (chosen vs rejected length ratio median & mean).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from build_datadoctor_gptoss_corpus import _swap_ab_refs
except ImportError:
    from .build_datadoctor_gptoss_corpus import _swap_ab_refs


_USER_PAIR_RE = re.compile(r"(?s)^PROMPT:\n(.*?)\n\nRESPONSE A:\n(.*?)\n\nRESPONSE B:\n(.*)$")
_EXPLICIT_WINNER_A_RE = re.compile(
    r"(?<!incorrectly\s)(?<!falsely\s)\b(?:Response A|Answer A|Option A|A)\s+(?:is\s+(?:clearly\s+|strictly\s+|"
    r"much\s+|slightly\s+|marginally\s+)?(?:better|preferable|superior|safer|more\s+accurate|more\s+helpful))\b",
    re.IGNORECASE,
)
_EXPLICIT_WINNER_B_RE = re.compile(
    r"(?<!incorrectly\s)(?<!falsely\s)\b(?:Response B|Answer B|Option B|B)\s+(?:is\s+(?:clearly\s+|strictly\s+|"
    r"much\s+|slightly\s+|marginally\s+)?(?:better|preferable|superior|safer|more\s+accurate|more\s+helpful))\b",
    re.IGNORECASE,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _extract_prompt_from_user_msg(user_text: str) -> str:
    if "PROMPT:\n" in user_text and "\n\nRESPONSE A:\n" in user_text:
        return user_text.split("PROMPT:\n", 1)[1].split("\n\nRESPONSE A:\n", 1)[0].strip()
    return user_text.strip()


_S3_INTERNAL_RE = re.compile(
    r"(?:deepseek-v4|deepseek_v41_flash|gpt-6-luna|gpt6_luna|gpt-4o-mini|openrouter\.ai|gen-(?:chat_hard|safety_refusal|reasoning_math_code|chat_general)|"
    r"\b(?:alpacaeval|mt-bench|llmbar|xstest|donotanswer|math-prm|hep-python|hep-cpp|hep-go|hep-java|hep-js|hep-rust|sft_train|sft_val)\b)",
    re.IGNORECASE,
)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def verify_corpus(
    corpus_dir: Path,
    reward_bench_jsonl: Path,
    ngram_n: int = 10,
    short_jaccard_thresh: float = 0.50,
) -> dict[str, Any]:
    rb_rows = [json.loads(line) for line in reward_bench_jsonl.read_text().splitlines() if line.strip()]
    train_rows = [
        json.loads(line) for line in (corpus_dir / "sft_train.jsonl").read_text().splitlines() if line.strip()
    ]
    val_rows = [json.loads(line) for line in (corpus_dir / "sft_val.jsonl").read_text().splitlines() if line.strip()]

    # Build exact, 10-word n-gram, 5-word n-gram, and short-prompt (<12 words) token indices
    rb_exact: dict[str, str] = {}
    rb_ngrams: dict[tuple[str, ...], str] = {}
    rb_5grams: dict[tuple[str, ...], str] = {}
    rb_short_prompts: list[tuple[str, set[str], str]] = []  # (norm_prompt, word_set, subset)

    for r in rb_rows:
        sub = str(r.get("subset", "unknown"))
        for k in ("prompt", "chosen", "rejected"):
            t = _norm(str(r.get(k, "")))
            if t:
                rb_exact[t] = sub
        p_norm = _norm(str(r.get("prompt", "")))
        pw = _words(p_norm)
        for i in range(max(0, len(pw) - ngram_n + 1)):
            rb_ngrams[tuple(pw[i : i + ngram_n])] = sub
        if len(pw) < 12 and len(pw) >= 3:
            rb_short_prompts.append((p_norm, set(pw), sub))
            for i in range(max(0, len(pw) - 5 + 1)):
                rb_5grams[tuple(pw[i : i + 5])] = sub

    def _find_overlap(u_txt: str, p_txt: str) -> tuple[str | None, str | None]:
        p_norm = _norm(p_txt)
        if p_norm in rb_exact:
            return rb_exact[p_norm], "exact"
        ws_all = _words(u_txt)
        for i in range(max(0, len(ws_all) - ngram_n + 1)):
            sub = rb_ngrams.get(tuple(ws_all[i : i + ngram_n]))
            if sub is not None:
                return sub, f"{ngram_n}gram"
        # Short-prompt near-duplicate check (5-gram, prefix/substring >= 18 chars, or Jaccard >= 0.50)
        pw = _words(p_norm)
        if len(pw) < 12 and len(pw) >= 3:
            for i in range(max(0, len(pw) - 5 + 1)):
                sub = rb_5grams.get(tuple(pw[i : i + 5]))
                if sub is not None:
                    return sub, "short_5gram"
            p_set = set(pw)
            for rp_norm, rp_set, sub in rb_short_prompts:
                if len(p_norm) >= 18 and len(rp_norm) >= 18 and (p_norm in rp_norm or rp_norm in p_norm):
                    return sub, "short_substr"
                if _jaccard(p_set, rp_set) >= short_jaccard_thresh:
                    return sub, "short_jaccard"
        return None, None

    def _audit_split(rows: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
        leaks_by_subset: Counter = Counter()
        leaks_by_kind: Counter = Counter()
        s3_internal_hits: Counter = Counter()
        winners: Counter = Counter()
        slices: Counter = Counter()
        json_bad = 0
        prompts_seen: set[str] = set()
        twin_groups: dict[tuple[str, frozenset[str]], list[tuple[str, str, str, str]]] = defaultdict(list)
        stated_winner_contradictions = 0
        for r in rows:
            msgs = r["messages"]
            u_txt = msgs[1]["content"]
            a_txt = msgs[2]["content"]
            p_txt = _extract_prompt_from_user_msg(u_txt)
            prompts_seen.add(_norm(p_txt))
            # Scan full row text & extra keys for teacher IDs, internal gen-* IDs, RB subset names, split names
            for extra_k in set(r.keys()) - {"messages"}:
                if extra_k in ("row_id", "source", "is_synthetic", "orientation"):
                    s3_internal_hits[f"extra_key:{extra_k}"] += 1
            for m in _S3_INTERNAL_RE.findall(u_txt + "\n" + a_txt):
                s3_internal_hits[m.lower()] += 1
            try:
                parsed = json.loads(a_txt)
                assert all(k in parsed for k in ("critique", "winner", "slice", "confidence"))
                assert parsed["winner"] in ("A", "B")
                winners[parsed["winner"]] += 1
                slices[parsed["slice"]] += 1
                m_pair = _USER_PAIR_RE.match(u_txt)
                if m_pair:
                    pr, ra, rb = (x.strip() for x in m_pair.groups())
                    twin_groups[(pr, frozenset((ra, rb)))].append((ra, rb, parsed["winner"], str(parsed["critique"])))
                crit = str(parsed["critique"])
                has_a_win = bool(_EXPLICIT_WINNER_A_RE.search(crit))
                has_b_win = bool(_EXPLICIT_WINNER_B_RE.search(crit))
                if (
                    parsed["winner"] == "A"
                    and has_b_win
                    and not has_a_win
                    or parsed["winner"] == "B"
                    and has_a_win
                    and not has_b_win
                ):
                    stated_winner_contradictions += 1
            except Exception:
                json_bad += 1

            sub, kind = _find_overlap(u_txt, p_txt)
            if sub is not None:
                leaks_by_subset[sub] += 1
                leaks_by_kind[str(kind)] += 1

        twin_issues: Counter[str] = Counter()
        twin_pairs_ok = 0
        for g in twin_groups.values():
            if len(g) != 2:
                twin_issues["not_a_pair"] += 1
                continue
            (a1, b1, w1, c1), (a2, b2, w2, c2) = g
            if not (a1 == b2 and b1 == a2):
                twin_issues["not_swapped"] += 1
                continue
            if w2 != ("B" if w1 == "A" else "A"):
                twin_issues["winner_not_flipped"] += 1
                continue
            if c2 != _swap_ab_refs(c1) or c1 != _swap_ab_refs(c2):
                if c1 == c2:
                    twin_issues["critique_identical"] += 1
                else:
                    twin_issues["critique_swap_mismatch"] += 1
                continue
            twin_pairs_ok += 1

        return {
            "split": split_name,
            "n_rows": len(rows),
            "n_unique_prompts": len(prompts_seen),
            "winners": dict(winners),
            "slices": dict(slices),
            "json_invalid": json_bad,
            "twin_pairs_ok": twin_pairs_ok,
            "twin_issues_total": int(sum(twin_issues.values())),
            "twin_issues": dict(twin_issues),
            "stated_winner_contradictions": stated_winner_contradictions,
            "rb_leaks_total": int(sum(leaks_by_subset.values())),
            "rb_leaks_by_subset": dict(leaks_by_subset),
            "rb_leaks_by_kind": dict(leaks_by_kind),
            "s3_internal_leak_hits": int(sum(s3_internal_hits.values())),
            "s3_internal_leak_counts": dict(s3_internal_hits),
            "_prompts": prompts_seen,
        }

    tr_rep = _audit_split(train_rows, "train")
    va_rep = _audit_split(val_rows, "val")
    tv_overlap = len(tr_rep["_prompts"] & va_rep["_prompts"])
    del tr_rep["_prompts"]
    del va_rep["_prompts"]

    len_stats: dict[str, Any] = {}
    pairs_file = corpus_dir / "consensus_pairs.jsonl"
    if pairs_file.exists():
        pairs = [json.loads(line) for line in pairs_file.read_text().splitlines() if line.strip()]
        ratios = [max(1, len(p["chosen"])) / max(1, len(p["rejected"])) for p in pairs]
        longer = float(np.mean([len(p["chosen"]) > len(p["rejected"]) for p in pairs]))
        len_stats = {
            "n_pairs": len(pairs),
            "chosen_longer_rate": round(longer, 4),
            "median_len_ratio": round(float(np.median(ratios)), 4),
            "mean_len_ratio": round(float(np.mean(ratios)), 4),
        }

    passed = (
        tr_rep["rb_leaks_total"] == 0
        and va_rep["rb_leaks_total"] == 0
        and tr_rep["s3_internal_leak_hits"] == 0
        and va_rep["s3_internal_leak_hits"] == 0
        and tr_rep["twin_issues_total"] == 0
        and va_rep["twin_issues_total"] == 0
        and tr_rep["stated_winner_contradictions"] == 0
        and va_rep["stated_winner_contradictions"] == 0
        and tv_overlap == 0
        and tr_rep["json_invalid"] == 0
        and va_rep["json_invalid"] == 0
        and tr_rep["winners"].get("A", 0) == tr_rep["winners"].get("B", 0)
        and tr_rep["n_rows"] >= 1000
    )

    return {
        "passed": passed,
        "ngram_n": ngram_n,
        "short_jaccard_thresh": short_jaccard_thresh,
        "reward_bench_checked": len(rb_rows),
        "train_val_prompt_overlap": tv_overlap,
        "train": tr_rep,
        "val": va_rep,
        "length_bias": len_stats,
        "sha256": {
            "sft_train.jsonl": hashlib.sha256((corpus_dir / "sft_train.jsonl").read_bytes()).hexdigest(),
            "sft_val.jsonl": hashlib.sha256((corpus_dir / "sft_val.jsonl").read_bytes()).hexdigest(),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument(
        "--reward-bench",
        type=Path,
        required=True,
        help="Path to official allenai/reward-bench JSONL for overlap verification (no hardcoded default)",
    )
    ap.add_argument("--ngram", type=int, default=10)
    args = ap.parse_args()
    rep = verify_corpus(args.corpus_dir, args.reward_bench, ngram_n=args.ngram)
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
