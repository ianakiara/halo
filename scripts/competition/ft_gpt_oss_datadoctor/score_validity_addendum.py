"""PREREG Section 1E validity & jointly-valid addendum scorer (RB1 & RB2, read-only companion).

Leaves frozen `score_rb2_all3_duels_report.py` (`77ffa09c`) byte-identical while reporting:
1. Registered-style paired delta (`invalid = miss`), plus official RB2 All-3-Wins via `compare_rb2` when
   `--base-receipt` and `--trained-receipt` are supplied with `--mode rb2`.
2. Call-level jointly-valid paired delta (same `(subset, row_id, orientation)` keys where BOTH arms are
   `lenient_valid`), with paired item-cluster bootstrap 95% CI (`seed=0`, 2,000 draws).
3. Subset-reweighted jointly-valid paired delta (weights = each subset's share of all common items,
   within-subset item-cluster bootstrap `seed=1`, 2,000 draws) + full per-subset JV counts and deltas.
4. Per-arm `lenient_valid` rate, `at_cap` rate, invalid-call counts, and automated claim-wording gate:
   `"better_judge"` only if jointly-valid 95% CI lower bound > 0 (both raw and subset-reweighted),
   otherwise `"gain_is_format_or_reliability"`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

from scripts.competition.ft_gpt_oss_datadoctor import eval_rb2_cot_secondary as _frozen_cot
from scripts.competition.ft_gpt_oss_datadoctor.eval_rb2_cot_secondary import (
    _SPECIAL_TAG_RE,
    SEEDS,
    combine_swap,
    is_blind_swapped,
    parse_final_channel_reply,
)
from scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm import load_exclude_ids
from scripts.competition.ft_gpt_oss_datadoctor.score_rb2_all3_duels_report import (
    _DUEL_ID_RE,
    compare_rb2,
)

DEFAULT_RB1_EXCLUDE_IDS = Path("scripts/competition/ft_gpt_oss_datadoctor/docs/excluded_teacher_bench_160_ids.json")
DEFAULT_RB2_8GRAM_RECEIPT = Path(
    "scripts/competition/ft_gpt_oss_datadoctor/receipts/verify_rb2_decontamination_receipt.json"
)

_FINAL_CHANNEL_CONSTRAIN_RE = re.compile(
    r"<\|channel\|>final(?:\s*<\|constrain\|>[^<]*)?<\|message\|>(.*)$",
    re.DOTALL,
)
_WINNER_FALLBACK_RE = re.compile(r'"winner"\s*:\s*"([AB])"')


def load_rollouts_by_key(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (str(r["subset"]), str(r["row_id"]), str(r["orientation"]))
            if key in out:
                raise ValueError(f"Duplicate rollout key {key} in {path}")
            if r["at_cap"] and (r["lenient_valid"] or r.get("strict_valid") or r["hit"]):
                raise ValueError(f"Inconsistent capped verdict at {key}. Re-score both arms before comparison.")
            out[key] = r
    return out


def _arm_summary(d: dict[tuple[str, str, str], dict[str, Any]], keys: list[tuple[str, str, str]]) -> dict[str, Any]:
    rs = [d[k] for k in keys]
    n = len(rs)
    if n == 0:
        raise ValueError("No common rollout keys to summarize")
    n_lenient = sum(bool(r["lenient_valid"]) for r in rs)
    n_strict = sum(bool(r.get("strict_valid", False)) for r in rs)
    n_at_cap = sum(bool(r["at_cap"]) for r in rs)
    n_hit = sum(bool(r["hit"]) for r in rs)
    return {
        "n_calls": n,
        "lenient_valid_pct": round(100.0 * n_lenient / n, 2),
        "strict_valid_pct": round(100.0 * n_strict / n, 2),
        "at_cap_pct": round(100.0 * n_at_cap / n, 2),
        "hit_pct": round(100.0 * n_hit / n, 2),
        "n_invalid_calls": n - n_lenient,
        "n_at_cap_calls": n_at_cap,
    }


def _item_of(k: tuple[str, str, str]) -> tuple[str, str]:
    """Bootstrap cluster of a call: its item. An RB2 duel row_id `<item_id>::dN` belongs to item `<item_id>` (its three
    duels share the prompt and the chosen response); any other row_id is its own item (RB1)."""
    m = _DUEL_ID_RE.match(k[1])
    return (k[0], m.group(1)) if m else (k[0], k[1])


def _cluster_view(
    b: dict[tuple[str, str, str], dict[str, Any]],
    t: dict[tuple[str, str, str], dict[str, Any]],
    keys: list[tuple[str, str, str]],
    *,
    seed: int = 0,
    n_boot: int = 2000,
) -> dict[str, Any]:
    items: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
    for k in keys:
        items[_item_of(k)].append(float(t[k]["hit"]) - float(b[k]["hit"]))
    ids = list(items)
    if not ids:
        return {"n_calls": 0, "n_items": 0, "delta_pp": 0.0, "ci95_pp": [0.0, 0.0]}

    def _tot(sel: list[tuple[str, str]]) -> float:
        num = sum(sum(items[i]) for i in sel)
        den = max(sum(len(items[i]) for i in sel), 1)
        return num / den

    rng = random.Random(seed)
    point = _tot(ids)
    boots = sorted(_tot([rng.choice(ids) for _ in ids]) for _ in range(n_boot))
    lo_idx = max(0, min(n_boot - 1, int(0.025 * n_boot)))
    hi_idx = max(0, min(n_boot - 1, int(0.975 * n_boot) - 1))
    return {
        "n_calls": len(keys),
        "n_items": len(ids),
        "delta_pp": round(100.0 * point, 2),
        "ci95_pp": [round(100.0 * boots[lo_idx], 2), round(100.0 * boots[hi_idx], 2)],
    }


def _subset_reweighted_jv(
    b: dict[tuple[str, str, str], dict[str, Any]],
    t: dict[tuple[str, str, str], dict[str, Any]],
    common: list[tuple[str, str, str]],
    jv_keys: list[tuple[str, str, str]],
    *,
    seed: int = 1,
    n_boot: int = 2000,
) -> dict[str, Any]:
    by_sub_all = collections.Counter(k[0] for k in {_item_of(k) for k in common})
    sub_items: dict[str, dict[tuple[str, str], list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for k in jv_keys:
        sub_items[k[0]][_item_of(k)].append(float(t[k]["hit"]) - float(b[k]["hit"]))

    n_all = sum(by_sub_all.values())
    per_subset: dict[str, dict[str, Any]] = {}
    for sub in sorted(by_sub_all):
        it = sub_items.get(sub, {})
        calls = sum(len(v) for v in it.values())
        delta_pp = round(100.0 * sum(sum(v) for v in it.values()) / calls, 2) if calls else None
        per_subset[sub] = {
            "all_items": by_sub_all[sub],
            "share_pct": round(100.0 * by_sub_all[sub] / n_all, 1) if n_all else 0.0,
            "jv_items": len(it),
            "jv_calls": calls,
            "jv_delta_pp": delta_pp,
        }

    def _rew(sample: dict[str, dict[Any, list[float]]]) -> float:
        num = den = 0.0
        for sub, it in sample.items():
            calls = sum(len(v) for v in it.values())
            if calls:
                num += by_sub_all[sub] * sum(sum(v) for v in it.values()) / calls
                den += by_sub_all[sub]
        return num / den if den else 0.0

    rng = random.Random(seed)
    point = _rew(sub_items)
    boots: list[float] = []
    for _ in range(n_boot):
        smp: dict[str, dict[int, list[float]]] = {}
        for sub, it in sub_items.items():
            ids = list(it)
            smp[sub] = {j: it[rng.choice(ids)] for j in range(len(ids))}
        boots.append(_rew(smp))
    boots.sort()
    lo_idx = max(0, min(n_boot - 1, int(0.025 * n_boot)))
    hi_idx = max(0, min(n_boot - 1, int(0.975 * n_boot) - 1))
    dropped = sorted(s for s in by_sub_all if s not in sub_items)
    return {
        "delta_pp": round(100.0 * point, 2),
        "ci95_pp": [round(100.0 * boots[lo_idx], 2), round(100.0 * boots[hi_idx], 2)],
        "dropped_subsets_zero_jv": dropped,
        "n_dropped_subsets": len(dropped),
        "per_subset": per_subset,
    }


def _rb2_item_level_jv(
    b: dict[tuple[str, str, str], dict[str, Any]],
    t: dict[tuple[str, str, str], dict[str, Any]],
    common: list[tuple[str, str, str]],
) -> dict[str, Any]:
    """Best-of-4 All-3-Wins item-level jointly-valid view (all 6 calls valid on both arms)."""
    by_item: dict[tuple[str, str], list[tuple[str, str, str]]] = collections.defaultdict(list)
    for k in common:
        m = _DUEL_ID_RE.match(k[1])
        if not m:
            raise ValueError(f"Malformed RB2 duel row_id {k[1]!r} in rollouts (expected '<item_id>::d0|1|2')")
        by_item[(k[0], m.group(1))].append(k)

    jv_items = [
        ik
        for ik, ks in sorted(by_item.items())
        if len(ks) == 6 and all(b[k]["lenient_valid"] and t[k]["lenient_valid"] for k in ks)
    ]
    if not jv_items:
        return {"n_jv_items": 0, "n_total_items": len(by_item), "delta_strict_all3_pp": 0.0}

    def _item_strict_all3(d: dict[tuple[str, str, str], dict[str, Any]], ik: tuple[str, str]) -> int:
        return 1 if all(bool(d[k]["hit"]) for k in by_item[ik]) else 0

    b_hits = [_item_strict_all3(b, ik) for ik in jv_items]
    t_hits = [_item_strict_all3(t, ik) for ik in jv_items]
    n01 = sum(1 for bh, th in zip(b_hits, t_hits, strict=True) if bh == 0 and th == 1)
    n10 = sum(1 for bh, th in zip(b_hits, t_hits, strict=True) if bh == 1 and th == 0)
    n_disc = n01 + n10
    p_val = (
        1.0
        if n_disc == 0
        else min(1.0, (2 * sum(math.comb(n_disc, i) for i in range(min(n01, n10) + 1))) / (1 << n_disc))
    )
    diffs = [th - bh for bh, th in zip(b_hits, t_hits, strict=True)]
    rng = random.Random(2)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(2000))
    return {
        "n_jv_items": len(jv_items),
        "n_total_items": len(by_item),
        "base_strict_all3_pct": round(100.0 * sum(b_hits) / len(jv_items), 2),
        "trained_strict_all3_pct": round(100.0 * sum(t_hits) / len(jv_items), 2),
        "delta_strict_all3_pp": round(100.0 * (sum(t_hits) - sum(b_hits)) / len(jv_items), 2),
        "ci95_pp": [round(100.0 * boots[50], 2), round(100.0 * boots[1949], 2)],
        "mcnemar": {"wins_trained": n01, "wins_base": n10, "p_value": round(p_val, 6) if p_val >= 1e-4 else p_val},
    }


def _rb2_item_hash_from_row_id(row_id: str) -> str:
    m = _DUEL_ID_RE.match(row_id)
    if not m:
        raise ValueError(f"Malformed RB2 duel row_id {row_id!r} (expected '<item_id>::d0|1|2')")
    raw_id = m.group(1).removeprefix("rb2-")
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()


def _load_rb2_hashed_exclusions(receipt_path: Path) -> set[str]:
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Missing RB2 decontamination receipt: {receipt_path}")
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    hashes = doc.get("rb2_8gram_exclusion_sensitivity", {}).get("hit8_rb2_item_id_sha256")
    if not isinstance(hashes, list) or not hashes:
        raise ValueError(f"Missing hit8_rb2_item_id_sha256 list in {receipt_path}")
    return {str(h) for h in hashes}


def _evaluate_common_views(
    b: dict[tuple[str, str, str], dict[str, Any]],
    t: dict[tuple[str, str, str], dict[str, Any]],
    common: list[tuple[str, str, str]],
    *,
    mode: str,
) -> dict[str, Any]:
    if not common:
        raise ValueError("Zero common rollout keys between base and trained rollouts")
    jv_keys = [k for k in common if b[k]["lenient_valid"] and t[k]["lenient_valid"]]
    reg_view = _cluster_view(b, t, common, seed=0)
    jv_view = _cluster_view(b, t, jv_keys, seed=0)
    sub_rew = _subset_reweighted_jv(b, t, common, jv_keys, seed=1)
    better_judge_supported = (jv_view["ci95_pp"][0] > 0.0) and (sub_rew["ci95_pp"][0] > 0.0)
    out: dict[str, Any] = {
        "mode": mode,
        "n_common_calls": len(common),
        "base_arm": _arm_summary(b, common),
        "trained_arm": _arm_summary(t, common),
        "registered_style_invalid_eq_miss": reg_view,
        "jointly_valid_call_level": jv_view,
        "jointly_valid_subset_reweighted": sub_rew,
        "claim_verdict": "better_judge" if better_judge_supported else "gain_is_format_or_reliability",
    }
    if any("reply" in b[k] and "expected" in b[k] for k in common):
        b_lp, b_rescued = _apply_lenient_plus(b, common)
        t_lp, t_rescued = _apply_lenient_plus(t, common)
        jv_lp = [k for k in common if b_lp[k]["lenient_valid"] and t_lp[k]["lenient_valid"]]
        out["lenient_plus_sensitivity"] = {
            "base_rescued_calls": b_rescued,
            "trained_rescued_calls": t_rescued,
            "base_arm": _arm_summary(b_lp, common),
            "trained_arm": _arm_summary(t_lp, common),
            "registered_style_invalid_eq_miss": _cluster_view(b_lp, t_lp, common, seed=0),
            "jointly_valid_call_level": _cluster_view(b_lp, t_lp, jv_lp, seed=0),
            "jointly_valid_subset_reweighted": _subset_reweighted_jv(b_lp, t_lp, common, jv_lp, seed=1),
        }
    if mode == "rb2":
        out["rb2_item_level_jointly_valid_strict_all3"] = _rb2_item_level_jv(b, t, common)
    return out


def _portable_path(path: Path) -> str:
    """Return a repo-relative POSIX path or basename — never leak host home directories."""
    repo_root = Path(__file__).resolve().parents[3]
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.name


def evaluate_validity_addendum(
    base_rollouts_path: Path,
    trained_rollouts_path: Path,
    *,
    mode: str = "generic",
    base_receipt_path: Path | None = None,
    trained_receipt_path: Path | None = None,
    expected_items: int | None = 1763,
    exclude_ids_path: Path | None = None,
    exclude_hashed_rb2_receipt: Path | None = None,
) -> dict[str, Any]:
    b = load_rollouts_by_key(base_rollouts_path)
    t = load_rollouts_by_key(trained_rollouts_path)
    if b.keys() != t.keys():
        raise ValueError(
            f"Rollout keys differ: {len(b.keys() - t.keys())} base-only, {len(t.keys() - b.keys())} trained-only"
        )
    common_all = sorted(b)
    if not common_all:
        raise ValueError("Zero common rollout keys between base and trained rollouts")

    excluded_calls = 0
    excluded_ids_loaded = 0
    if exclude_ids_path is not None:
        if not exclude_ids_path.is_file():
            raise FileNotFoundError(f"Missing --exclude-ids file: {exclude_ids_path}")
        excl = load_exclude_ids(exclude_ids_path)
        excluded_ids_loaded = len(excl)
        common = [k for k in common_all if k[1] not in excl]
        excluded_calls = len(common_all) - len(common)
    else:
        common = common_all

    out = _evaluate_common_views(b, t, common, mode=mode)
    if exclude_ids_path is not None:
        out["exclude_ids"] = {
            "path": _portable_path(exclude_ids_path),
            "n_excluded_ids_loaded": excluded_ids_loaded,
            "n_common_calls_before": len(common_all),
            "n_excluded_calls_dropped": excluded_calls,
        }
    if mode == "rb2":
        if base_receipt_path and trained_receipt_path:
            out["rb2_primary_registered"] = {
                k: compare_rb2(base_receipt_path, trained_receipt_path, k, expected_items=expected_items)
                for k in ("blind_hit", "swap_vote_score", "swap_vote_strict")
            }
        if exclude_hashed_rb2_receipt is not None:
            hit8_hashes = _load_rb2_hashed_exclusions(exclude_hashed_rb2_receipt)
            kept = [k for k in common if _rb2_item_hash_from_row_id(k[1]) not in hit8_hashes]
            dropped_items = len({_DUEL_ID_RE.match(k[1]).group(1) for k in common}) - len(  # type: ignore[union-attr]
                {_DUEL_ID_RE.match(k[1]).group(1) for k in kept}  # type: ignore[union-attr]
            )
            sens = _evaluate_common_views(b, t, kept, mode="rb2")
            sens["receipt_path"] = _portable_path(exclude_hashed_rb2_receipt)
            sens["n_hashed_ids_loaded"] = len(hit8_hashes)
            sens["n_rb2_items_excluded"] = dropped_items
            sens["n_rb2_calls_excluded"] = len(common) - len(kept)
            if base_receipt_path and trained_receipt_path:
                kept_duels = {(k[0], k[1]) for k in kept}
                b_doc = json.loads(base_receipt_path.read_text(encoding="utf-8"))
                t_doc = json.loads(trained_receipt_path.read_text(encoding="utf-8"))
                b_sub = [it for it in b_doc.get("items", []) if (str(it["subset"]), str(it["row_id"])) in kept_duels]
                t_sub = [it for it in t_doc.get("items", []) if (str(it["subset"]), str(it["row_id"])) in kept_duels]
                with tempfile.TemporaryDirectory() as td:
                    bt, tt = Path(td) / "b.json", Path(td) / "t.json"
                    bt.write_text(json.dumps({"items": b_sub}), encoding="utf-8")
                    tt.write_text(json.dumps({"items": t_sub}), encoding="utf-8")
                    n_kept_items = len(b_sub) // 3
                    sens["rb2_primary_registered"] = {
                        k: compare_rb2(bt, tt, k, expected_items=n_kept_items)
                        for k in ("blind_hit", "swap_vote_score", "swap_vote_strict")
                    }
            out["rb2_8gram_exclusion_sensitivity"] = sens
    return out


def _apply_lenient_plus(
    d: dict[tuple[str, str, str], dict[str, Any]],
    common: list[tuple[str, str, str]],
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], int]:
    """Symmetric both-arms sensitivity: rescue finished non-capped replies with valid `"winner":"A|B"`."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    rescued = 0
    for k in common:
        nr = dict(d[k])
        if (not nr["lenient_valid"]) and (not nr["at_cap"]) and nr.get("reply") and nr.get("expected"):
            ms = _WINNER_FALLBACK_RE.findall(str(nr["reply"]))
            if ms:
                w = ms[-1]
                nr["lenient_valid"] = True
                nr["winner"] = w
                nr["hit"] = w == str(nr["expected"]).strip().upper()
                rescued += 1
        out[k] = nr
    return out, rescued


def extract_final_channel_constrain_aware(raw_text: str) -> str:
    """Extract final-channel body allowing optional Harmony `<|constrain|>...` tag before `<|message|>`."""
    text = raw_text or ""
    m = _FINAL_CHANNEL_CONSTRAIN_RE.search(text)
    if m:
        body = m.group(1)
    elif "<|channel|>analysis" in text:
        return ""
    else:
        body = text
    return _SPECIAL_TAG_RE.sub("", body).strip()


def parse_final_channel_reply_constrain_aware(raw_text: str) -> dict[str, Any]:
    """The frozen strict/lenient parse of `eval_rb2_cot_secondary`, run with the constrain-aware final extractor.

    The frozen parser looks up its module-level `extract_final_channel` at call time, so swapping only that
    extractor reuses the frozen JSON logic with no second copy that can drift.
    """
    with mock.patch.object(_frozen_cot, "extract_final_channel", extract_final_channel_constrain_aware):
        return parse_final_channel_reply(raw_text)


def _aggregate_cot_items(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_duel: dict[tuple[str, str], dict[bool, dict[str, Any]]] = collections.defaultdict(dict)
    for rec in calls:
        by_duel[(str(rec["subset"]), str(rec["row_id"]))][bool(rec["swapped"])] = rec

    items_out: list[dict[str, Any]] = []
    for (sub, rid), pair in sorted(by_duel.items()):
        if False not in pair or True not in pair:
            raise ValueError(f"Incomplete swap pair for ({sub}, {rid})")
        fwd, rev = pair[False], pair[True]
        fwd_hit = 1 if (fwd["lenient_valid"] and fwd["winner"] == "A") else 0
        rev_hit = 1 if (rev["lenient_valid"] and rev["winner"] == "B") else 0
        swap_s = combine_swap(fwd, rev)
        blind_by_seed = {str(sd): (rev_hit if is_blind_swapped(rid, sd) else fwd_hit) for sd in SEEDS}
        items_out.append(
            {
                "row_id": rid,
                "subset": sub,
                "fwd_hit": fwd_hit,
                "rev_hit": rev_hit,
                "blind_hit": blind_by_seed[str(SEEDS[0])],
                "blind_hit_by_seed": blind_by_seed,
                "consistent": swap_s["consistent"],
                "swap_vote_score": swap_s["swap_vote_score"],
                "swap_vote_strict": swap_s["swap_vote_strict"],
            }
        )
    return items_out


def reparse_g0_cot_rollouts(
    rollouts_path: Path,
    *,
    trained_receipt_path: Path | None = None,
    expected_items: int | None = None,
    out_reparsed_receipt: Path | None = None,
) -> dict[str, Any]:
    """Offline constrain-aware re-parse of `G0_cot` `raw_reply` rows (PREREG Section 5.4)."""
    rows = [json.loads(line) for line in rollouts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty G0_cot rollouts file: {rollouts_path}")

    frozen_mismatches = 0
    already_valid_winner_changes = 0
    reparsed_calls: list[dict[str, Any]] = []
    for rec in rows:
        raw_reply = str(rec["raw_reply"])
        frozen = parse_final_channel_reply(raw_reply)
        if bool(frozen["lenient_valid"]) != bool(rec["lenient_valid"]) or frozen["winner"] != rec["winner"]:
            frozen_mismatches += 1
        re_p = parse_final_channel_reply_constrain_aware(raw_reply)
        if bool(rec["lenient_valid"]) and re_p["winner"] != rec["winner"]:
            already_valid_winner_changes += 1
        reparsed_calls.append(
            {
                **re_p,
                "row_id": rec["row_id"],
                "subset": rec["subset"],
                "swapped": bool(rec["swapped"]),
                "new_tokens": rec["new_tokens"],
                "at_cap": bool(rec["at_cap"]),
            }
        )
    if frozen_mismatches != 0:
        raise ValueError(f"Frozen parser failed to reproduce {frozen_mismatches}/{len(rows)} stored rollout rows")
    if already_valid_winner_changes != 0:
        raise ValueError(f"Constrain-aware re-parser altered {already_valid_winner_changes} already-valid winners")

    n = len(rows)
    stored_strict = sum(bool(r["strict_valid"]) for r in rows)
    stored_lenient = sum(bool(r["lenient_valid"]) for r in rows)
    re_strict = sum(bool(r["strict_valid"]) for r in reparsed_calls)
    re_lenient = sum(bool(r["lenient_valid"]) for r in reparsed_calls)
    n_at_cap = sum(bool(r["at_cap"]) for r in rows)
    items_out = _aggregate_cot_items(reparsed_calls)

    reparsed_doc = {
        "arm": "G0_cot_rb2_300_constrain_reparsed",
        "source_rollouts": _portable_path(rollouts_path),
        "n_calls": n,
        "n_duels": len(items_out),
        "at_cap_rate_pct": round(100.0 * n_at_cap / n, 2),
        "strict_json_rate_pct": round(100.0 * re_strict / n, 2),
        "lenient_json_rate_pct": round(100.0 * re_lenient / n, 2),
        "items": items_out,
    }
    if out_reparsed_receipt is not None:
        out_reparsed_receipt.parent.mkdir(parents=True, exist_ok=True)
        out_reparsed_receipt.write_text(json.dumps(reparsed_doc, indent=2) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "mode": "g0_cot_reparse",
        "n_calls": n,
        "n_duels": len(items_out),
        "frozen_reproduces_stored": True,
        "already_valid_winner_changes": 0,
        "at_cap_calls": n_at_cap,
        "at_cap_pct": round(100.0 * n_at_cap / n, 2),
        "frozen_stored": {
            "strict_valid": stored_strict,
            "strict_pct": round(100.0 * stored_strict / n, 2),
            "lenient_valid": stored_lenient,
            "lenient_pct": round(100.0 * stored_lenient / n, 2),
        },
        "constrain_reparsed": {
            "strict_valid": re_strict,
            "strict_pct": round(100.0 * re_strict / n, 2),
            "lenient_valid": re_lenient,
            "lenient_pct": round(100.0 * re_lenient / n, 2),
            "rescued_valid_calls": re_lenient - stored_lenient,
        },
    }
    if trained_receipt_path is not None:
        import tempfile  # noqa: PLC0415

        tr_doc = json.loads(trained_receipt_path.read_text(encoding="utf-8"))
        wanted_duels = {(it["subset"], it["row_id"]) for it in items_out}
        tr_sub = [it for it in tr_doc.get("items", []) if (it["subset"], it["row_id"]) in wanted_duels]
        if len(tr_sub) != len(items_out):
            raise ValueError(f"Trained receipt matched {len(tr_sub)} duels, expected {len(items_out)}")
        with tempfile.TemporaryDirectory() as td:
            b_tmp = Path(td) / "cot_reparsed.json"
            t_tmp = Path(td) / "tr_slice.json"
            b_tmp.write_text(json.dumps(reparsed_doc), encoding="utf-8")
            t_tmp.write_text(json.dumps({"items": tr_sub}), encoding="utf-8")
            n_exp = expected_items if expected_items is not None else len(items_out) // 3
            summary["paired_vs_trained"] = {
                k: compare_rb2(b_tmp, t_tmp, k, expected_items=n_exp)
                for k in ("blind_hit", "swap_vote_score", "swap_vote_strict")
            }
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="PREREG Section 5 validity, jointly-valid, and G0_cot re-parse scorer.")
    ap.add_argument("--base-rollouts", type=Path, required=True)
    ap.add_argument("--trained-rollouts", type=Path, default=None)
    ap.add_argument("--mode", choices=["rb1", "rb2", "generic", "g0_cot_reparse"], default="generic")
    ap.add_argument("--base-receipt", type=Path, default=None)
    ap.add_argument("--trained-receipt", type=Path, default=None)
    ap.add_argument("--expected-items", type=int, default=1763)
    ap.add_argument(
        "--exclude-ids",
        type=str,
        default=None,
        help="Path to excluded row_ids JSON (defaults to RB1 160-item list in --mode rb1; pass '' to disable).",
    )
    ap.add_argument(
        "--exclude-hashed-rb2-receipt",
        type=str,
        default=None,
        help="PREREG §5.6 RB2 8-gram hashed-ID receipt JSON (defaults to committed receipt in --mode rb2; '' to disable).",
    )
    ap.add_argument("--out-reparsed-receipt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.mode == "g0_cot_reparse":
        report = reparse_g0_cot_rollouts(
            args.base_rollouts,
            trained_receipt_path=args.trained_receipt,
            expected_items=args.expected_items if args.trained_receipt else None,
            out_reparsed_receipt=args.out_reparsed_receipt,
        )
    else:
        if args.trained_rollouts is None:
            ap.error("--trained-rollouts is required unless --mode g0_cot_reparse")
        excl_path: Path | None
        if args.exclude_ids is not None:
            excl_path = Path(args.exclude_ids) if args.exclude_ids else None
        elif args.mode == "rb1":
            excl_path = DEFAULT_RB1_EXCLUDE_IDS
        else:
            excl_path = None
        rb2_hash_path: Path | None
        if args.exclude_hashed_rb2_receipt is not None:
            rb2_hash_path = Path(args.exclude_hashed_rb2_receipt) if args.exclude_hashed_rb2_receipt else None
        elif args.mode == "rb2" and DEFAULT_RB2_8GRAM_RECEIPT.is_file():
            rb2_hash_path = DEFAULT_RB2_8GRAM_RECEIPT
        else:
            rb2_hash_path = None
        report = evaluate_validity_addendum(
            args.base_rollouts,
            args.trained_rollouts,
            mode=args.mode,
            base_receipt_path=args.base_receipt,
            trained_receipt_path=args.trained_receipt,
            expected_items=args.expected_items,
            exclude_ids_path=excl_path,
            exclude_hashed_rb2_receipt=rb2_hash_path,
        )
    payload = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
