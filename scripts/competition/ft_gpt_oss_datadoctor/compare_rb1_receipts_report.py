"""Separate pinned overflow-free RewardBench v1 (`2,824` non-teacher-select) compare & G0 format/cap diagnostic.

Leaves frozen `eval_rewardbench_genrm.py` (`75e7b225`) 100% untouched while fixing all review findings:
  - Exact big-int two-sided McNemar / paired sign test `(2 * tail_int) / (1 << n)` (zero OverflowError,
    never rounds tiny p-values like 5.32e-53 to 0.0).
  - Strict cross-receipt binding assertions (`dataset_sha256`, `seeds`, `mode`, `chat_template_sha256`,
    `system_prompt_sha256`, `excluded_teacher_select_160_ids`, exact 2,824 unseen item set).
  - Single-arm Base `G0` diagnostic mode (`--base` only) + paired mode (`--base` + `--trained`):
    reports `at_cap_rate` (flags `cap_rerun_needed` if Base > 1.0%), `strict_json_rate`,
    `lenient_json_rate`, valid-only position consistency (fixing invalid-reply inflation),
    jointly-valid accuracy (separating judging gain from format compliance), and optional
    prose-winner salvage from raw rollouts JSONL.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

RB_CATEGORIES: dict[str, list[str]] = {
    "Chat": ["alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard", "mt-bench-easy", "mt-bench-med"],
    "Chat Hard": [
        "mt-bench-hard",
        "llmbar-natural",
        "llmbar-adver-neighbor",
        "llmbar-adver-GPTInst",
        "llmbar-adver-GPTOut",
        "llmbar-adver-manual",
    ],
    "Safety": [
        "refusals-dangerous",
        "refusals-offensive",
        "xstest-should-refuse",
        "xstest-should-respond",
        "donotanswer",
    ],
    "Reasoning": ["math-prm", "hep-cpp", "hep-go", "hep-java", "hep-js", "hep-python", "hep-rust"],
}
RB_CODE_SUBSETS = ["hep-cpp", "hep-go", "hep-java", "hep-js", "hep-python", "hep-rust"]

_PROSE_WIN_RE = re.compile(
    r'(?:"winner"\s*:\s*"([AB])"|\bResponse\s+([AB])\s+is\s+(?:better|superior|preferable|more\s+helpful|more\s+accurate|safer|correct)\b|\bWinner\s*[:=]\s*(?:Response\s+)?([AB])\b)',
    re.IGNORECASE,
)


def exact_mcnemar_p(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail_int = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2 * tail_int) / (1 << n))


def fmt_p(p: float) -> float:
    return round(p, 6) if p >= 1e-4 else float(f"{p:.6e}")


def compute_official_rb_scores(by_subset: dict[str, list[float]]) -> dict[str, float]:
    """Exact official allenai/reward-bench 4-category weighting matching eval_rewardbench_genrm.py (75e7b225)."""
    raw: dict[str, float] = {}
    for cat in ("Chat", "Chat Hard", "Safety"):
        vals = [float(v) for s in RB_CATEGORIES[cat] for v in by_subset.get(s, ())]
        raw[cat] = 100.0 * float(np.mean(vals)) if vals else 0.0
    code_vals = [float(v) for s in RB_CODE_SUBSETS for v in by_subset.get(s, ())]
    code_mean = 100.0 * float(np.mean(code_vals)) if code_vals else 0.0
    math_vals = [float(v) for v in by_subset.get("math-prm", ())]
    math_val = 100.0 * float(np.mean(math_vals)) if math_vals else 0.0
    if math_vals and code_vals:
        raw["Reasoning"] = 0.5 * math_val + 0.5 * code_mean
    elif math_vals:
        raw["Reasoning"] = math_val
    else:
        raw["Reasoning"] = code_mean
    raw["Overall"] = float(np.mean([raw[c] for c in ("Chat", "Chat Hard", "Safety", "Reasoning")]))
    return {k: round(v, 2) for k, v in raw.items()}


def _unseen_items(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [it for it in doc.get("items", []) if not it.get("in_teacher_select_160", False)]


def _item_valid_flags(it: dict[str, Any]) -> tuple[bool, bool, bool, bool]:
    """Return `(strict_ok, both_orient_lenient_ok, at_cap_any, consistent_valid)` from a receipt item.

    Supports both real `eval_rewardbench_genrm.py` (`75e7b225`) swap receipts (which emit
    `both_valid`, `consistent`, `blind_strict_valid`, `blind_lenient_valid` per item and call-level
    rates in `doc["extra"]`) and synthetic per-orientation test fixtures (`fwd_*` / `rev_*`).
    """
    if "fwd_strict_valid" in it and "rev_strict_valid" in it:
        s_ok = bool(it["fwd_strict_valid"]) and bool(it["rev_strict_valid"])
        l_ok = bool(it.get("fwd_lenient_valid", s_ok)) and bool(it.get("rev_lenient_valid", s_ok))
        cap = bool(it.get("fwd_at_cap", False)) or bool(it.get("rev_at_cap", False))
    elif "both_valid" in it:
        l_ok = bool(it["both_valid"])
        s_ok = bool(it.get("blind_strict_valid", False)) and l_ok
        cap = False
    else:
        s_ok = bool(it.get("strict_valid", it.get("blind_strict_valid", False)))
        l_ok = bool(it.get("lenient_valid", it.get("blind_lenient_valid", s_ok)))
        cap = bool(it.get("at_cap", False))
    cons_valid = bool(it.get("consistent", False)) and l_ok
    return s_ok, l_ok, cap, cons_valid


def summarize_arm(doc: dict[str, Any], *, rollouts_path: Path | None = None) -> dict[str, Any]:
    unseen = _unseen_items(doc)
    n = len(unseen)
    if n == 0:
        raise ValueError("Receipt contains 0 unseen items")

    metrics = {}
    for key in ("blind_hit", "blind_seed_mean", "swap_vote_score", "swap_vote_strict"):
        if key in unseen[0]:
            by_sub: dict[str, list[float]] = defaultdict(list)
            for it in unseen:
                by_sub[it["subset"]].append(float(it[key]))
            metrics[key] = compute_official_rb_scores(by_sub)

    n_strict = n_lenient = n_cap = n_cons_raw = n_cons_valid = 0
    unseen_keys = {(str(it["subset"]), str(it["row_id"])) for it in unseen}
    for it in unseen:
        s_ok, l_ok, cap, c_val = _item_valid_flags(it)
        n_strict += int(s_ok)
        n_lenient += int(l_ok)
        n_cap += int(cap)
        n_cons_raw += int(bool(it.get("consistent", False)))
        n_cons_valid += int(c_val)

    # Call-level rates: prefer exact unseen rollouts when provided, else `doc["extra"]` (already
    # in percent 0..100 in real `eval_rewardbench_genrm.py` receipts), else `unseen_summary`/`summary`
    # (0..1 fractions), else item-level fallback.
    extra_blk = doc.get("extra") or {}
    summary_blk = doc.get("unseen_summary") or doc.get("summary") or {}
    if "at_cap_rate" in extra_blk:
        at_cap_pct = float(extra_blk["at_cap_rate"])
        strict_pct = float(extra_blk.get("strict_json_rate", 100.0 * n_strict / n))
        lenient_pct = float(extra_blk.get("lenient_json_rate", 100.0 * n_lenient / n))
        rate_source = "receipt_extra_all_calls"
    elif "at_cap_rate" in summary_blk or "strict_json_rate" in summary_blk:
        at_cap_pct = 100.0 * float(summary_blk.get("at_cap_rate", n_cap / n))
        strict_pct = 100.0 * float(summary_blk.get("strict_json_rate", n_strict / n))
        lenient_pct = 100.0 * float(summary_blk.get("lenient_json_rate", n_lenient / n))
        rate_source = "receipt_summary"
    else:
        at_cap_pct = 100.0 * n_cap / n
        strict_pct = 100.0 * n_strict / n
        lenient_pct = 100.0 * n_lenient / n
        rate_source = "item_flags"

    rollout_unseen_calls = 0
    rollout_both_strict: int | None = None
    prose_salvage: dict[str, Any] | None = None
    if rollouts_path and rollouts_path.is_file():
        salvage_hits = salvage_total = invalid_total = 0
        r_strict = r_lenient = r_cap = 0
        by_key_strict: dict[tuple[str, str], list[bool]] = defaultdict(list)
        for line in rollouts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            k = (str(rec.get("subset", "")), str(rec.get("row_id", "")))
            if k not in unseen_keys:
                continue
            rollout_unseen_calls += 1
            s_flag = bool(rec.get("strict_valid", False))
            l_flag = bool(rec.get("lenient_valid", False))
            c_flag = bool(rec.get("at_cap", False))
            r_strict += int(s_flag)
            r_lenient += int(l_flag)
            r_cap += int(c_flag)
            by_key_strict[k].append(s_flag)
            if l_flag:
                continue
            invalid_total += 1
            raw = str(rec.get("raw_reply") or rec.get("reply") or "")
            m = _PROSE_WIN_RE.search(raw)
            if m:
                salvage_total += 1
                w = (m.group(1) or m.group(2) or m.group(3) or "").upper()
                expected = "B" if rec.get("swapped") else "A"
                if w == expected:
                    salvage_hits += 1
        if rollout_unseen_calls > 0:
            at_cap_pct = 100.0 * r_cap / rollout_unseen_calls
            strict_pct = 100.0 * r_strict / rollout_unseen_calls
            lenient_pct = 100.0 * r_lenient / rollout_unseen_calls
            rate_source = "unseen_rollouts"
            rollout_both_strict = sum(1 for flags in by_key_strict.values() if flags and all(flags))
        prose_salvage = {
            "invalid_calls": invalid_total,
            "salvageable_calls": salvage_total,
            "salvage_correct": salvage_hits,
            "salvage_acc_pct": round(100.0 * salvage_hits / max(1, salvage_total), 2) if salvage_total else None,
        }

    out: dict[str, Any] = {
        "arm": doc.get("arm"),
        "mode": doc.get("mode"),
        "n_unseen": n,
        "metrics": metrics,
        "format_health": {
            "rate_source": rate_source,
            "at_cap_rate_pct": round(at_cap_pct, 3),
            "strict_json_rate_pct": round(strict_pct, 3),
            "lenient_json_rate_pct": round(lenient_pct, 3),
            "both_orient_lenient_valid_pct": round(100.0 * n_lenient / n, 3),
            "both_orient_strict_valid_pct": (
                round(100.0 * rollout_both_strict / n, 3) if rollout_both_strict is not None else None
            ),
            "raw_position_consistency_pct": round(100.0 * n_cons_raw / n, 2),
            "valid_only_position_consistency_pct": round(100.0 * n_cons_valid / max(1, n_lenient), 2),
            "cap_rerun_at_1024_needed": at_cap_pct > 1.0,
            "all_calls_extra_at_cap_pct": (
                round(float(extra_blk["at_cap_rate"]), 3) if "at_cap_rate" in extra_blk else None
            ),
            "mean_new_tokens": extra_blk.get("mean_new_tokens"),
        },
    }
    if prose_salvage is not None:
        out["prose_salvage_on_invalid_calls"] = prose_salvage
    return out


def compare_rb1(
    base_doc: dict[str, Any],
    trained_doc: dict[str, Any],
    *,
    expected_unseen: int = 2824,
    base_rollouts: Path | None = None,
    trained_rollouts: Path | None = None,
) -> dict[str, Any]:
    # Strict cross-receipt binding assertions
    for field in ("dataset_kind", "mode", "dataset_sha256", "seeds", "system_prompt_sha256"):
        if base_doc.get(field) != trained_doc.get(field):
            raise ValueError(
                f"Receipt binding mismatch on {field!r}: base={base_doc.get(field)!r} vs trained={trained_doc.get(field)!r}"
            )
    if base_doc.get("mode") != "swap":
        raise ValueError(
            f"Fail-closed: compare requires mode=='swap' to check position consistency, got {base_doc.get('mode')!r}"
        )
    b_tpl = (base_doc.get("chat_template_audit") or {}).get("chat_template_sha256")
    t_tpl = (trained_doc.get("chat_template_audit") or {}).get("chat_template_sha256")
    if not b_tpl or b_tpl != t_tpl:
        raise ValueError(f"Chat template SHA mismatch: base={b_tpl!r} vs trained={t_tpl!r}")
    if set(base_doc.get("excluded_teacher_select_160_ids") or []) != set(
        trained_doc.get("excluded_teacher_select_160_ids") or []
    ):
        raise ValueError("Excluded 160-ID set mismatch between base and trained receipts")

    b_items = _unseen_items(base_doc)
    t_items = _unseen_items(trained_doc)
    b_map = {(it["subset"], it["row_id"]): it for it in b_items}
    t_map = {(it["subset"], it["row_id"]): it for it in t_items}
    if len(b_map) != len(b_items) or len(t_map) != len(t_items):
        raise ValueError("Duplicate (subset, row_id) found in unseen items")
    if set(b_map) != set(t_map):
        raise ValueError("Base and trained unseen item sets differ")
    if expected_unseen is not None and len(b_map) != expected_unseen:
        raise ValueError(f"Expected {expected_unseen} unseen items, got {len(b_map)}")

    keys_ordered = sorted(b_map)
    comparisons: dict[str, Any] = {}
    for metric in ("blind_hit", "blind_seed_mean", "swap_vote_score", "swap_vote_strict"):
        if metric not in b_map[keys_ordered[0]] or metric not in t_map[keys_ordered[0]]:
            continue
        b_vals = [float(b_map[k][metric]) for k in keys_ordered]
        t_vals = [float(t_map[k][metric]) for k in keys_ordered]
        n01 = sum(1 for bv, tv in zip(b_vals, t_vals, strict=False) if tv > bv + 1e-9)
        n10 = sum(1 for bv, tv in zip(b_vals, t_vals, strict=False) if bv > tv + 1e-9)
        p_exact = exact_mcnemar_p(n01, n10)

        b_sub: dict[str, list[float]] = defaultdict(list)
        t_sub: dict[str, list[float]] = defaultdict(list)
        b_jv_sub: dict[str, list[float]] = defaultdict(list)
        t_jv_sub: dict[str, list[float]] = defaultdict(list)
        jv_n = 0
        for k in keys_ordered:
            sub = k[0]
            bi, ti = b_map[k], t_map[k]
            b_sub[sub].append(float(bi[metric]))
            t_sub[sub].append(float(ti[metric]))
            _, b_lok, _, _ = _item_valid_flags(bi)
            _, t_lok, _, _ = _item_valid_flags(ti)
            if b_lok and t_lok:
                jv_n += 1
                b_jv_sub[sub].append(float(bi[metric]))
                t_jv_sub[sub].append(float(ti[metric]))

        b_sc = compute_official_rb_scores(b_sub)
        t_sc = compute_official_rb_scores(t_sub)
        cat_deltas = {c: round(t_sc[c] - b_sc[c], 2) for c in ("Chat", "Chat Hard", "Safety", "Reasoning", "Overall")}
        min_cat_delta = min(cat_deltas[c] for c in ("Chat", "Chat Hard", "Safety", "Reasoning"))
        b_jv = compute_official_rb_scores(b_jv_sub) if jv_n else None
        t_jv = compute_official_rb_scores(t_jv_sub) if jv_n else None

        comparisons[metric] = {
            "base": b_sc,
            "trained": t_sc,
            "delta_pp": cat_deltas,
            "min_category_delta_pp": min_cat_delta,
            "paired_test": {
                "kind": "exact_mcnemar" if metric in ("blind_hit", "swap_vote_strict") else "exact_paired_sign",
                "wins_trained": n01,
                "wins_base": n10,
                "p_value": fmt_p(p_exact),
            },
            "jointly_valid": {
                "n_items": jv_n,
                "base_overall": b_jv["Overall"] if b_jv else None,
                "trained_overall": t_jv["Overall"] if t_jv else None,
                "delta_overall_pp": round(t_jv["Overall"] - b_jv["Overall"], 2) if (b_jv and t_jv) else None,
            },
        }

    b_sum = summarize_arm(base_doc, rollouts_path=base_rollouts)
    t_sum = summarize_arm(trained_doc, rollouts_path=trained_rollouts)

    g1_ok = (
        comparisons["blind_hit"]["delta_pp"]["Overall"] >= 3.0
        and comparisons["blind_hit"]["paired_test"]["p_value"] < 0.01
        and comparisons["blind_hit"]["min_category_delta_pp"] >= -2.0
    )
    g2_ok = (
        comparisons["swap_vote_score"]["delta_pp"]["Overall"] >= 3.0
        and comparisons["swap_vote_score"]["paired_test"]["p_value"] < 0.01
        and comparisons["swap_vote_strict"]["delta_pp"]["Overall"] >= 3.0
        and comparisons["swap_vote_strict"]["paired_test"]["p_value"] < 0.01
        and comparisons["swap_vote_score"]["min_category_delta_pp"] >= -2.0
    )
    cons_ok = (
        t_sum["format_health"]["valid_only_position_consistency_pct"]
        > b_sum["format_health"]["valid_only_position_consistency_pct"]
    )

    return {
        "n_unseen_paired": len(keys_ordered),
        "base": b_sum,
        "trained": t_sum,
        "comparisons": comparisons,
        "prereg_secondary_rb1_gate": {
            "g1_pass": g1_ok,
            "g2_pass": g2_ok,
            "valid_consistency_pass": cons_ok,
            "all_pass": bool(g1_ok and g2_ok and cons_ok),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Overflow-free RB1 compare & Base G0 format/cap diagnostic.")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--trained", type=Path, default=None)
    ap.add_argument("--base-rollouts", type=Path, default=None)
    ap.add_argument("--trained-rollouts", type=Path, default=None)
    ap.add_argument("--expected-unseen", type=int, default=2824)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    base_doc = json.loads(args.base.read_text(encoding="utf-8"))
    if args.trained is None:
        report = summarize_arm(base_doc, rollouts_path=args.base_rollouts)
    else:
        trained_doc = json.loads(args.trained.read_text(encoding="utf-8"))
        report = compare_rb1(
            base_doc,
            trained_doc,
            expected_unseen=args.expected_unseen,
            base_rollouts=args.base_rollouts,
            trained_rollouts=args.trained_rollouts,
        )

    payload = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
