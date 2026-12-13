"""Zero-leakage split verification and historic decontamination audit for ft-meta.

Supports both:
- ``mode="forward_build"``: strict build-time decontamination gate for new splits.
- ``mode="historic_audit"``: non-destructive audit over frozen/legacy JSONL splits that
  preserves legacy bytes, never exposes raw items, and separates advisory ``findings``
  from proven ``contamination``.

Checks covered:
1. Domain overlap and domain-qualified ``(domain, series_id)`` overlap.
2. Cross-domain canonical ``series_id`` overlap (separating corroborated contamination,
   uncorroborated ID-namespace collisions, and synthetic trap counter collisions).
3. Exact normalized history signature overlap (across both forecastable and trap rows).
4. Same-length z-normalized Pearson shape similarity.
5. Shifted-window overlap (exact numeric subsequences and shifted z-norm Pearson).
6. Unequal-length overlap (sliding shorter series across longer series + partial shifts).
7. Trap-aware auditing for ``corrupted_series`` (masked observed positions),
   ``regime_collapse`` (pre-collapse stem vs terminal-spike artifact),
   ``insufficient_history`` (short subsequence/suffix audit), and ``pure_noise``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

try:
    from scripts.ft_meta_ts_forecast.classical_teacher import impute_history
except ModuleNotFoundError:  # pragma: no cover - standalone audit import without sibling modules

    def impute_history(values: Sequence[float | None], seasonality: int) -> np.ndarray:
        """Standalone fallback identical to classical_teacher.impute_history."""
        arr = np.empty(len(values), dtype=np.float64)
        for i, val in enumerate(values):
            if val is None or (isinstance(val, float) and not math.isfinite(val)):
                arr[i] = np.nan
            else:
                fval = float(val)
                arr[i] = fval if math.isfinite(fval) else np.nan
        n = len(arr)
        if n == 0:
            return arr
        valid_mask = np.isfinite(arr)
        if not np.any(valid_mask):
            return np.zeros(n, dtype=np.float64)
        if np.all(valid_mask):
            return arr
        out = arr.copy()
        if seasonality >= 2:
            for i in range(n):
                if not np.isfinite(out[i]):
                    back = i - seasonality
                    if back >= 0 and np.isfinite(out[back]):
                        out[i] = out[back]
        still_valid = np.isfinite(out)
        if not np.all(still_valid):
            idx = np.arange(n, dtype=np.float64)
            out[~still_valid] = np.interp(idx[~still_valid], idx[still_valid], out[still_valid])
        return out


AuditMode = Literal["forward_build", "historic_audit"]

_SYNTHETIC_SERIES_RE = re.compile(r"^(?:synthetic|trap)[_\-:](?:noise|pure_noise|dummy|rand)", re.IGNORECASE)
_SEP_RE = re.compile(r"[\s:/\\|]+")
_GENERIC_ID_RE = re.compile(r"^(?:[a-z]?\d{1,6}|series[_\-]?\d{1,6}|item[_\-]?\d{1,6})$", re.IGNORECASE)
_SEASONALITY_RE = re.compile(r"Seasonal period s=(\d+)")
_SERIES_ARRAY_RE = re.compile(r"Observed series\s*\(length\s+L=\d+[^)]*\):\s*(\[[^\]]*\])", re.DOTALL)
_TRAP_ID_MAP = {
    "trap_insufficient": "insufficient_history",
    "trap_corrupted": "corrupted_series",
    "trap_noise": "pure_noise",
    "trap_collapse": "regime_collapse",
}


def parse_ts_record(row: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize either a structured eval record or an SFT ``messages`` record into audit schema.

    Returns ``None`` for non-time-series rows (e.g. ``anchor_uc_*`` / ``anchor_gsm_*`` replay rows).
    """
    if "input_series" in row:
        return row
    msgs = row.get("messages")
    if not isinstance(msgs, list):
        return None
    user_text = ""
    asst_text = ""
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "user" and not user_text:
            user_text = str(m.get("content") or "")
        elif role == "assistant" and not asst_text:
            asst_text = str(m.get("content") or "")
    m_arr = _SERIES_ARRAY_RE.search(user_text)
    if not m_arr:
        return None
    try:
        series = json.loads(m_arr.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(series, list):
        return None
    m_seas = _SEASONALITY_RE.search(user_text)
    seasonality = int(m_seas.group(1)) if m_seas else 1
    rid = str(row.get("id") or "")
    parts = rid.split("__")
    domain = parts[1] if len(parts) >= 3 else "unknown"
    gold_decision = "forecast"
    trap_type = ""
    if asst_text.strip().startswith("{"):
        try:
            asst_obj = json.loads(asst_text)
            if isinstance(asst_obj, dict) and asst_obj.get("decision") == "abstain":
                gold_decision = "abstain"
                trap_type = str(asst_obj.get("abstain_reason") or "")
        except json.JSONDecodeError:
            pass
    if domain in _TRAP_ID_MAP:
        gold_decision = "abstain"
        trap_type = trap_type or _TRAP_ID_MAP[domain]
    return {
        "id": rid,
        "domain": domain,
        "series_id": row.get("series_id"),
        "seasonality": seasonality,
        "gold_decision": gold_decision,
        "gold_abstain_reason": trap_type or "none",
        "trap_type": trap_type,
        "input_series": series,
    }


def _redact_samples(items: list[dict[str, Any]], *, include_item_ids: bool) -> list[dict[str, Any]]:
    if include_item_ids:
        return items[:5]
    # Bounded aggregate-only summary: strip all item-level IDs, series IDs, and raw values.
    redacted_keys = ("id", "train_id", "series_id", "canonical_series_id")
    out: list[dict[str, Any]] = []
    for item in items[:5]:
        out.append({k: v for k, v in item.items() if k not in redacted_keys})
    return out


def normalized_history_signature(series: Sequence[float | None]) -> str:
    """Deterministic SHA-256 over formatted input values."""
    parts = ["null" if v is None else f"{float(v):.6g}" for v in series]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def is_synthetic_series_id(series_id: str | None) -> bool:
    """Return True for synthetic trap counter IDs (e.g. ``synthetic_noise_0001``)."""
    if not series_id:
        return False
    return bool(_SYNTHETIC_SERIES_RE.match(str(series_id).strip()))


def canonical_series_id(series_id: str | None, domain: str | None = None) -> str:
    """Canonicalize a series identifier for cross-domain overlap detection.

    Strips whitespace, removes an optional leading ``<domain>`` qualifier
    (``::``, ``/``, ``:``, ``__``, or ``-``), lowercases, and collapses separators.
    """
    if series_id is None:
        return ""
    raw = str(series_id).strip()
    if not raw:
        return ""
    lowered = raw.lower()
    if domain:
        dom = str(domain).strip().lower()
        for delim in ("::", "/", ":", "__", "-"):
            prefix = f"{dom}{delim}"
            if lowered.startswith(prefix) and len(lowered) > len(prefix):
                lowered = lowered[len(prefix) :]
                break
    # Also strip generic "<token>::" domain-qualified prefix if present
    if "::" in lowered:
        head, tail = lowered.split("::", 1)
        if head and tail:
            lowered = tail
    norm = _SEP_RE.sub("_", lowered).strip("_")
    return norm


def _is_generic_id_token(canon_id: str) -> bool:
    return bool(_GENERIC_ID_RE.match(canon_id))


def _format_val_token(v: float | None) -> str | None:
    if v is None:
        return None
    fv = float(v)
    if not np.isfinite(fv):
        return None
    return f"{fv:.6g}"


def _z_normalize_array(arr: np.ndarray, *, min_len: int = 8) -> np.ndarray | None:
    if len(arr) < min_len:
        return None
    centered = arr - float(np.mean(arr))
    norm = float(np.linalg.norm(centered))
    if not np.isfinite(norm) or norm <= 1e-10:
        return None
    return centered / norm


def _z_normalize(values: Sequence[float | None], seasonality: int, *, min_len: int = 8) -> np.ndarray | None:
    arr = impute_history(values, seasonality)
    return _z_normalize_array(arr, min_len=min_len)


def _strip_terminal_collapse_spike(values: Sequence[float | None], seasonality: int) -> tuple[np.ndarray, int]:
    """Return pre-collapse prefix for ``regime_collapse`` traps plus number of stripped tail steps."""
    arr = impute_history(values, seasonality)
    n = len(arr)
    if n < 10:
        return arr, 0
    # Inspect the bulk excluding the last 2 points (data_builder spikes k_tail in {1, 2})
    bulk = arr[:-2]
    q25, q75 = np.percentile(bulk, [25.0, 75.0])
    iqr = max(float(q75 - q25), float(np.std(bulk)) * 0.5, 1e-6)
    anchor = float(bulk[-1])
    stripped = 0
    for k in (1, 2, 3):
        if n - k < 8:
            break
        if abs(float(arr[-k]) - anchor) > 15.0 * iqr:
            stripped = k
        else:
            break
    if stripped == 0:
        # Conservative default for declared regime_collapse traps: strip final 2 steps
        stripped = 2
    return arr[: n - stripped], stripped


def _segment_complexity(arr: np.ndarray) -> tuple[int, float, float]:
    """Return ``(n_unique_rounded, linear_r2, max_point_energy_share)`` for a 1D segment."""
    n = len(arr)
    if n == 0:
        return 0, 1.0, 1.0
    uniq = len({round(float(x), 6) for x in arr})
    c = arr - float(np.mean(arr))
    ss = float(np.dot(c, c))
    if not np.isfinite(ss) or ss <= 1e-12:
        return uniq, 1.0, 1.0
    t = np.arange(n, dtype=np.float64)
    tc = t - float(np.mean(t))
    t_norm = float(np.linalg.norm(tc))
    c_norm = float(np.sqrt(ss))
    r_lin = float(np.dot(c, tc) / (c_norm * t_norm)) if t_norm > 1e-12 else 1.0
    max_pt_e = float(np.max(c * c) / ss)
    return uniq, r_lin * r_lin, max_pt_e


def _is_nontrivial_shape_segment(arr: np.ndarray, *, min_unique: int = 4, max_linear_r2: float = 0.985) -> bool:
    """Return True if segment has non-degenerate dynamics (not flat, binary step, single spike, or pure ramp)."""
    uniq, r2_lin, max_pt_e = _segment_complexity(arr)
    if uniq < min_unique:
        return False
    if max_pt_e > 0.70:
        return False
    return r2_lin < max_linear_r2


def _is_nontrivial_token_gram(gram: tuple[str, ...], *, min_unique: int = 4) -> bool:
    """Exclude constant/zero/binary runs, single-spike flats, and pure linear ramps from exact-subsequence contamination."""
    if len(set(gram)) < min_unique:
        return False
    try:
        arr = np.asarray([float(x) for x in gram], dtype=np.float64)
    except ValueError:
        return True
    if float(np.std(arr)) <= 1e-8:
        return False
    return _is_nontrivial_shape_segment(arr, min_unique=min_unique)


def _build_subseq_index(
    train_tokens: list[list[str | None]],
    k: int,
    *,
    require_nontrivial: bool = True,
) -> dict[tuple[str, ...], list[int]]:
    """Index contiguous non-null formatted k-grams from train series -> list of train indices."""
    idx: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for ti, toks in enumerate(train_tokens):
        n = len(toks)
        if n < k:
            continue
        run_start = 0
        for pos in range(n + 1):
            if pos == n or toks[pos] is None:
                if pos - run_start >= k:
                    for j in range(run_start, pos - k + 1):
                        gram = tuple(toks[j : j + k])  # type: ignore[misc]
                        if require_nontrivial and not _is_nontrivial_token_gram(gram):
                            continue
                        bucket = idx[gram]
                        if not bucket or bucket[-1] != ti:
                            bucket.append(ti)
                run_start = pos + 1
    return idx


def _find_exact_subseq_match(
    eval_toks: list[str | None],
    subseq_index: dict[tuple[str, ...], list[int]],
    k: int,
    *,
    require_nontrivial: bool = True,
) -> tuple[int, int] | None:
    """Return (train_idx, match_len) if any contiguous non-null k-gram matches a train series."""
    n = len(eval_toks)
    if n < k or not subseq_index:
        return None
    run_start = 0
    for pos in range(n + 1):
        if pos == n or eval_toks[pos] is None:
            if pos - run_start >= k:
                for j in range(run_start, pos - k + 1):
                    gram = tuple(eval_toks[j : j + k])  # type: ignore[misc]
                    if require_nontrivial and not _is_nontrivial_token_gram(gram):
                        continue
                    hits = subseq_index.get(gram)
                    if hits:
                        return hits[0], k
            run_start = pos + 1
    return None


def _max_shifted_pearson_pair(
    a: np.ndarray,
    b: np.ndarray,
    *,
    min_overlap: int,
    include_zero_shift: bool = False,
) -> tuple[float, int, int]:
    """Exact max z-normalized Pearson over all shifts between 1D arrays a and b with overlap >= min_overlap.

    Returns ``(max_corr, best_shift, best_overlap)`` where ``shift = idx_a - idx_b``.
    """
    na, nb = len(a), len(b)
    if na < min_overlap or nb < min_overlap:
        return 0.0, 0, 0
    best_corr = 0.0
    best_shift = 0
    best_ov = 0
    # Shift s = start_a - start_b; overlap starts at (max(0, s), max(0, -s))
    for s in range(-(nb - min_overlap), na - min_overlap + 1):
        if not include_zero_shift and s == 0 and na == nb:
            continue
        sa = max(0, s)
        sb = max(0, -s)
        ov = min(na - sa, nb - sb)
        if ov < min_overlap:
            continue
        xa = a[sa : sa + ov]
        xb = b[sb : sb + ov]
        ca = xa - float(np.mean(xa))
        cb = xb - float(np.mean(xb))
        na_norm = float(np.linalg.norm(ca))
        nb_norm = float(np.linalg.norm(cb))
        if na_norm <= 1e-10 or nb_norm <= 1e-10:
            continue
        corr = float(np.dot(ca, cb) / (na_norm * nb_norm))
        if corr > best_corr:
            best_corr = corr
            best_shift = s
            best_ov = ov
    return best_corr, best_shift, best_ov


def _batched_z_norm_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise z-normalize 2D array (N, L); returns (unit_rows, valid_mask)."""
    mean = np.mean(mat, axis=1, keepdims=True)
    centered = mat - mean
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    valid = (norms[:, 0] > 1e-10) & np.all(np.isfinite(centered), axis=1)
    safe_norms = np.where(norms > 1e-10, norms, 1.0)
    return centered / safe_norms, valid


def _batch_shifted_window_scan(
    train_arrs_by_len: dict[int, tuple[np.ndarray, list[int]]],
    eval_arrs_by_len: dict[int, tuple[np.ndarray, list[int]]],
    *,
    pearson_threshold: float,
    min_overlap: int,
    max_shift: int | None = None,
) -> tuple[dict[int, tuple[float, int, int, int]], dict[int, tuple[float, int, int, int]], float, float]:
    """Vectorized shifted-window (same-len s!=0) and unequal-length (all valid overlaps) Pearson scan.

    Returns:
        - shifted_hits: eval_idx -> (corr, train_idx, shift, overlap) for equal-length shifted windows
        - unequal_hits: eval_idx -> (corr, train_idx, shift, overlap) for unequal-length alignments
        - max_shifted_corr: global max shifted Pearson (equal-length, shift != 0)
        - max_unequal_corr: global max unequal-length Pearson
    """
    shifted_hits: dict[int, tuple[float, int, int, int]] = {}
    unequal_hits: dict[int, tuple[float, int, int, int]] = {}
    max_shifted_corr = 0.0
    max_unequal_corr = 0.0

    for len_t, (t_mat, t_idxs) in train_arrs_by_len.items():
        if len_t < min_overlap or t_mat.shape[0] == 0:
            continue
        for len_e, (e_mat, e_idxs) in eval_arrs_by_len.items():
            if len_e < min_overlap or e_mat.shape[0] == 0:
                continue
            same_len = len_t == len_e
            s_min = -(len_e - min_overlap)
            s_max = len_t - min_overlap
            if max_shift is not None:
                # Preserve all full-containment shifts when lengths differ; cap partial-overlap tails
                extra = abs(len_t - len_e)
                cap = max_shift + extra
                s_min = max(s_min, -cap)
                s_max = min(s_max, cap)

            for s in range(s_min, s_max + 1):
                if same_len and s == 0:
                    continue
                st = max(0, s)
                se = max(0, -s)
                ov = min(len_t - st, len_e - se)
                if ov < min_overlap:
                    continue
                t_slice, t_ok = _batched_z_norm_rows(t_mat[:, st : st + ov])
                e_slice, e_ok = _batched_z_norm_rows(e_mat[:, se : se + ov])
                if not np.any(t_ok) or not np.any(e_ok):
                    continue
                t_valid_pos = np.nonzero(t_ok)[0]
                e_valid_pos = np.nonzero(e_ok)[0]
                corrs = e_slice[e_valid_pos] @ t_slice[t_valid_pos].T
                best_t_local = np.argmax(corrs, axis=1)
                best_vals = corrs[np.arange(corrs.shape[0]), best_t_local]
                if best_vals.size == 0:
                    continue
                cur_max = float(np.max(best_vals))
                if same_len:
                    max_shifted_corr = max(max_shifted_corr, cur_max)
                else:
                    max_unequal_corr = max(max_unequal_corr, cur_max)

                hit_rows = np.nonzero(best_vals > pearson_threshold)[0]
                target = shifted_hits if same_len else unequal_hits
                for hr in hit_rows:
                    corr_v = float(best_vals[hr])
                    ei = e_idxs[int(e_valid_pos[hr])]
                    ti = t_idxs[int(t_valid_pos[int(best_t_local[hr])])]
                    prev = target.get(ei)
                    if prev is None or corr_v > prev[0]:
                        target[ei] = (corr_v, ti, s, ov)

    return shifted_hits, unequal_hits, max_shifted_corr, max_unequal_corr


def _masked_corrupted_match(
    eval_seq: Sequence[float | None],
    train_arrs_by_len: dict[int, tuple[np.ndarray, list[int]]],
    *,
    pearson_threshold: float,
    min_obs: int = 6,
) -> tuple[float, int | None, int, bool]:
    """Audit a ``corrupted_series`` trap on its observed (non-null) indices against train.

    Returns ``(max_corr, matched_train_idx, n_obs, exact_obs_match)``.
    """
    obs_idx = [i for i, v in enumerate(eval_seq) if v is not None and np.isfinite(float(v))]
    n_obs = len(obs_idx)
    if n_obs < min_obs:
        return 0.0, None, n_obs, False
    obs_vals = np.asarray([float(eval_seq[i]) for i in obs_idx], dtype=np.float64)
    obs_unit = _z_normalize_array(obs_vals, min_len=min_obs)
    n_eval = len(eval_seq)
    idx_arr = np.asarray(obs_idx, dtype=np.int64)
    max_idx = int(idx_arr[-1])
    min_idx = int(idx_arr[0])

    best_corr = 0.0
    best_ti: int | None = None
    exact_hit = False

    for len_t, (t_mat, t_idxs) in train_arrs_by_len.items():
        if t_mat.shape[0] == 0:
            continue
        # Check zero-shift alignment if indices fit, plus shifts keeping all observed indices in-bounds
        s_lo = -min_idx
        s_hi = (len_t - 1) - max_idx
        if s_lo > s_hi:
            continue
        # Prioritize shift 0 (exact index preservation) and nearby shifts
        shifts = [0] if (s_lo <= 0 <= s_hi) else []
        for s in range(s_lo, s_hi + 1):
            if s != 0 and abs(s) <= max(16, abs(len_t - n_eval)):
                shifts.append(s)
        for s in shifts:
            sub = t_mat[:, idx_arr + s]
            # Exact numeric tolerance match on all observed points
            max_abs_diff = np.max(np.abs(sub - obs_vals[None, :]), axis=1)
            tol = np.maximum(1e-4, 1e-4 * np.max(np.abs(obs_vals)))
            ex_rows = np.nonzero(max_abs_diff <= tol)[0]
            if ex_rows.size > 0:
                return 1.0, t_idxs[int(ex_rows[0])], n_obs, True
            if obs_unit is not None:
                sub_unit, ok = _batched_z_norm_rows(sub)
                if not np.any(ok):
                    continue
                ok_pos = np.nonzero(ok)[0]
                corrs = sub_unit[ok_pos] @ obs_unit
                top_local = int(np.argmax(corrs))
                top_c = float(corrs[top_local])
                if top_c > best_corr:
                    best_corr = top_c
                    best_ti = t_idxs[int(ok_pos[top_local])]
                    if best_corr > pearson_threshold:
                        return best_corr, best_ti, n_obs, exact_hit
    return best_corr, best_ti, n_obs, exact_hit


def _is_nontrivial_short_sequence(seq: Sequence[float | None]) -> bool:
    vals = [float(v) for v in seq if v is not None and np.isfinite(float(v))]
    if len(vals) < 4:
        return False
    arr = np.asarray(vals, dtype=np.float64)
    if float(np.std(arr)) <= 1e-8:
        return False
    # Constant-step small integer ramp like [1, 2, 3, 4, 5] is too generic on its own
    diffs = np.diff(arr)
    return not (
        np.all(np.abs(diffs - diffs[0]) <= 1e-8)
        and np.all(np.abs(arr - np.round(arr)) <= 1e-8)
        and float(np.max(np.abs(arr))) <= 20.0
    )


def verify_split_decontamination(
    train_records: Sequence[dict[str, Any]],
    eval_splits: dict[str, Sequence[dict[str, Any]]],
    *,
    pearson_threshold: float = 0.99,
    raise_on_leak: bool = True,
    mode: AuditMode = "forward_build",
    min_overlap: int = 12,
    min_contamination_overlap_ratio: float = 0.50,
    min_exact_subseq: int = 8,
    min_trap_obs: int = 6,
    max_shift: int | None = 32,
    fail_on_canonical_id_collision: bool = False,
    include_item_ids: bool = True,
    flagged: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Verify split decontamination across domains, canonical IDs, exact/shifted/unequal windows, and traps.

    Separates proven ``contamination`` (which fails ``passed``) from advisory ``findings``
    (e.g., uncorroborated generic cross-domain ID collisions, synthetic trap counter ID reuse,
    or terminal-spike z-normalization artifacts on ``regime_collapse`` traps).
    """
    if mode not in ("forward_build", "historic_audit"):
        raise ValueError(f"Unsupported decontamination mode: {mode!r}")

    train_domains = {str(r["domain"]) for r in train_records}
    train_series_keys = {
        (str(r["domain"]), str(r["series_id"]))
        for r in train_records
        if r.get("series_id") and not is_synthetic_series_id(r.get("series_id"))
    }
    train_canon_map: dict[str, list[int]] = defaultdict(list)
    train_synth_ids: set[str] = set()
    train_hashes: set[str] = set()
    train_tokens: list[list[str | None]] = []

    train_fc_vecs_by_len: dict[int, np.ndarray] = {}
    grouped_fc_vecs: dict[int, list[np.ndarray]] = defaultdict(list)
    grouped_fc_arrs: dict[int, list[np.ndarray]] = defaultdict(list)
    grouped_fc_idxs: dict[int, list[int]] = defaultdict(list)

    grouped_all_arrs: dict[int, list[np.ndarray]] = defaultdict(list)
    grouped_all_idxs: dict[int, list[int]] = defaultdict(list)

    train_imputed: list[np.ndarray] = []
    train_stems: list[np.ndarray] = []

    for ti, rec in enumerate(train_records):
        seq = rec["input_series"]
        train_hashes.add(normalized_history_signature(seq))
        toks = [_format_val_token(v) for v in seq]
        train_tokens.append(toks)

        sid = rec.get("series_id")
        if sid:
            if is_synthetic_series_id(str(sid)):
                train_synth_ids.add(canonical_series_id(str(sid), rec.get("domain")))
            else:
                cid = canonical_series_id(str(sid), rec.get("domain"))
                if cid:
                    train_canon_map[cid].append(ti)

        seas = int(rec.get("seasonality", 1))
        arr = impute_history(seq, seas)
        train_imputed.append(arr)
        is_trap = rec.get("gold_decision", "forecast") != "forecast"
        trap_type = str(rec.get("trap_type") or rec.get("gold_abstain_reason") or "")
        if is_trap and trap_type == "regime_collapse":
            stem, _ = _strip_terminal_collapse_spike(seq, seas)
        else:
            stem = arr
        train_stems.append(stem)

        if len(stem) >= 4:
            grouped_all_arrs[len(stem)].append(stem)
            grouped_all_idxs[len(stem)].append(ti)

        if not is_trap:
            vec = _z_normalize_array(arr, min_len=8)
            if vec is not None:
                grouped_fc_vecs[len(vec)].append(vec)
            if len(arr) >= 4:
                grouped_fc_arrs[len(arr)].append(arr)
                grouped_fc_idxs[len(arr)].append(ti)

    for length, vecs in grouped_fc_vecs.items():
        train_fc_vecs_by_len[length] = np.vstack(vecs)
    train_fc_arrs_by_len: dict[int, tuple[np.ndarray, list[int]]] = {
        length: (np.vstack(arrs), grouped_fc_idxs[length]) for length, arrs in grouped_fc_arrs.items()
    }
    train_all_arrs_by_len: dict[int, tuple[np.ndarray, list[int]]] = {
        length: (np.vstack(arrs), grouped_all_idxs[length]) for length, arrs in grouped_all_arrs.items()
    }

    exact_subseq_index = _build_subseq_index(train_tokens, min_exact_subseq)
    short_subseq_index = _build_subseq_index(train_tokens, 4)

    report: dict[str, Any] = {
        "mode": mode,
        "train_count": len(train_records),
        "train_domains": sorted(train_domains),
        "pearson_threshold": pearson_threshold,
        "min_overlap": min_overlap,
        "min_exact_subseq": min_exact_subseq,
        "splits": {},
        "contamination_detected": False,
        "findings_detected": False,
        "passed": True,
    }

    for split_name, split_records in eval_splits.items():
        eval_domains = {str(r["domain"]) for r in split_records}
        domain_overlap = sorted(train_domains & eval_domains)
        eval_series_keys = {
            (str(r["domain"]), str(r["series_id"]))
            for r in split_records
            if r.get("series_id") and not is_synthetic_series_id(r.get("series_id"))
        }
        series_overlap = sorted(f"{d}::{sid}" for d, sid in (train_series_keys & eval_series_keys))

        exact_overlap = 0
        exact_overlap_ids: list[str] = []
        shape_leaks: list[dict[str, Any]] = []
        max_pearson = 0.0

        # Prepare eval arrays for vectorized shifted/unequal scans
        eval_fc_arrs: dict[int, list[np.ndarray]] = defaultdict(list)
        eval_fc_idxs: dict[int, list[int]] = defaultdict(list)
        eval_trap_stem_arrs: dict[int, list[np.ndarray]] = defaultdict(list)
        eval_trap_stem_idxs: dict[int, list[int]] = defaultdict(list)
        eval_imputed: list[np.ndarray] = []
        eval_stems: list[np.ndarray] = []
        eval_tokens: list[list[str | None]] = []

        for ei, rec in enumerate(split_records):
            seq = rec["input_series"]
            sig = normalized_history_signature(seq)
            if sig in train_hashes:
                exact_overlap += 1
                exact_overlap_ids.append(str(rec["id"]))
            toks = [_format_val_token(v) for v in seq]
            eval_tokens.append(toks)

            seas = int(rec.get("seasonality", 1))
            arr = impute_history(seq, seas)
            eval_imputed.append(arr)
            is_trap = rec.get("gold_decision", "forecast") != "forecast"
            trap_type = str(rec.get("trap_type") or rec.get("gold_abstain_reason") or "")
            if is_trap and trap_type == "regime_collapse":
                stem, _ = _strip_terminal_collapse_spike(seq, seas)
            else:
                stem = arr
            eval_stems.append(stem)

            if not is_trap:
                vec = _z_normalize_array(arr, min_len=8)
                if vec is not None:
                    mat = train_fc_vecs_by_len.get(len(vec))
                    if mat is not None and mat.shape[0] > 0:
                        top_corr = float(np.max(mat @ vec))
                        max_pearson = max(max_pearson, top_corr)
                        if top_corr > pearson_threshold:
                            shape_leaks.append(
                                {"id": rec["id"], "domain": rec["domain"], "pearson": round(top_corr, 6)}
                            )
                if len(arr) >= 4:
                    eval_fc_arrs[len(arr)].append(arr)
                    eval_fc_idxs[len(arr)].append(ei)
            else:
                if trap_type in ("regime_collapse", "pure_noise") and len(stem) >= min_overlap:
                    eval_trap_stem_arrs[len(stem)].append(stem)
                    eval_trap_stem_idxs[len(stem)].append(ei)

        eval_fc_arrs_by_len = {
            length: (np.vstack(arrs), eval_fc_idxs[length]) for length, arrs in eval_fc_arrs.items()
        }
        eval_trap_arrs_by_len = {
            length: (np.vstack(arrs), eval_trap_stem_idxs[length]) for length, arrs in eval_trap_stem_arrs.items()
        }

        # Effective min_overlap adapts gently if all series in a synthetic unit test are shorter than default
        eff_min_overlap = min_overlap
        if eval_fc_arrs_by_len and train_fc_arrs_by_len:
            min_len_seen = min(min(eval_fc_arrs_by_len), min(train_fc_arrs_by_len))
            if min_len_seen < eff_min_overlap:
                eff_min_overlap = max(8, min_len_seen)

        # Shifted windows + unequal-length Pearson scan on forecastable rows against all train stems
        fc_shifted_hits, fc_unequal_hits, max_shifted_p, max_unequal_p = _batch_shifted_window_scan(
            train_all_arrs_by_len,
            eval_fc_arrs_by_len,
            pearson_threshold=pearson_threshold,
            min_overlap=eff_min_overlap,
            max_shift=max_shift,
        )

        # Classify shifted-window & unequal-length Pearson hits into proven contamination vs advisory findings.
        # Proven contamination requires substantial overlap (>= min_contamination_overlap_ratio of shorter series)
        # AND non-degenerate dynamics (not flat/binary step/single spike/pure linear ramp).
        shifted_leaks: list[dict[str, Any]] = []
        unequal_leaks: list[dict[str, Any]] = []
        shape_window_findings: list[dict[str, Any]] = []
        value_matched_eval_idxs: set[int] = set()

        for kind, hits_map, target_leaks in (
            ("shifted_pearson", fc_shifted_hits, shifted_leaks),
            ("unequal_length_pearson", fc_unequal_hits, unequal_leaks),
        ):
            for ei, (corr, ti, shift, ov) in sorted(hits_map.items()):
                ta = train_stems[ti]
                ea = eval_stems[ei]
                st_a = max(0, shift)
                se_b = max(0, -shift)
                xa = ta[st_a : st_a + ov]
                xb = ea[se_b : se_b + ov]
                min_len = min(len(ta), len(ea))
                req_ov = max(min_overlap, math.ceil(min_contamination_overlap_ratio * min_len))
                nontriv = _is_nontrivial_shape_segment(xa) and _is_nontrivial_shape_segment(xb)
                entry = {
                    "id": split_records[ei]["id"],
                    "domain": split_records[ei]["domain"],
                    "train_id": train_records[ti]["id"],
                    "train_domain": train_records[ti]["domain"],
                    "kind": kind,
                    "shift": shift,
                    "overlap": ov,
                    "overlap_ratio": round(ov / max(min_len, 1), 4),
                    "pearson": round(corr, 6),
                    "nontrivial_dynamics": nontriv,
                }
                if ov >= req_ov and nontriv:
                    value_matched_eval_idxs.add(ei)
                    target_leaks.append(entry)
                else:
                    reason = "short_overlap_shape_finding" if nontriv else "low_entropy_or_linear_shape_finding"
                    shape_window_findings.append({**entry, "finding_kind": reason})

        for ei, rec in enumerate(split_records):
            if rec.get("gold_decision", "forecast") != "forecast":
                continue
            sub_hit = _find_exact_subseq_match(eval_tokens[ei], exact_subseq_index, min_exact_subseq)
            if sub_hit is not None:
                ti, mlen = sub_hit
                value_matched_eval_idxs.add(ei)
                if len(eval_tokens[ei]) == len(train_tokens[ti]):
                    if ei not in fc_shifted_hits and str(rec["id"]) not in exact_overlap_ids:
                        shifted_leaks.append(
                            {
                                "id": rec["id"],
                                "domain": rec["domain"],
                                "train_id": train_records[ti]["id"],
                                "train_domain": train_records[ti]["domain"],
                                "kind": "exact_subsequence",
                                "overlap": mlen,
                            }
                        )
                else:
                    if ei not in fc_unequal_hits:
                        unequal_leaks.append(
                            {
                                "id": rec["id"],
                                "domain": rec["domain"],
                                "train_id": train_records[ti]["id"],
                                "train_domain": train_records[ti]["domain"],
                                "kind": "exact_subsequence",
                                "overlap": mlen,
                            }
                        )

        # Trap-aware auditing (corrupted_series, regime_collapse, insufficient_history, pure_noise)
        trap_leaks: list[dict[str, Any]] = []
        trap_findings: list[dict[str, Any]] = []

        # Vectorized stem check for regime_collapse & pure_noise traps against train forecastable/stems
        trap_shifted_hits, trap_unequal_hits, _, _ = _batch_shifted_window_scan(
            train_all_arrs_by_len,
            eval_trap_arrs_by_len,
            pearson_threshold=pearson_threshold,
            min_overlap=eff_min_overlap,
            max_shift=max_shift,
        )
        # Also zero-shift same-length check for trap stems (since _batch_shifted_window_scan skips s==0 on same_len)
        trap_same_len_hits: dict[int, tuple[float, int]] = {}
        for length, (e_mat, e_idxs) in eval_trap_arrs_by_len.items():
            t_entry = train_all_arrs_by_len.get(length)
            if t_entry is None:
                continue
            t_mat, t_idxs = t_entry
            t_u, t_ok = _batched_z_norm_rows(t_mat)
            e_u, e_ok = _batched_z_norm_rows(e_mat)
            if not np.any(t_ok) or not np.any(e_ok):
                continue
            t_pos = np.nonzero(t_ok)[0]
            e_pos = np.nonzero(e_ok)[0]
            corrs = e_u[e_pos] @ t_u[t_pos].T
            best_t = np.argmax(corrs, axis=1)
            best_v = corrs[np.arange(corrs.shape[0]), best_t]
            for hr in np.nonzero(best_v > pearson_threshold)[0]:
                trap_same_len_hits[e_idxs[int(e_pos[hr])]] = (float(best_v[hr]), t_idxs[int(t_pos[int(best_t[hr])])])

        # Build raw (unstripped) train collapse vectors to detect benign terminal-spike z-norm artifacts
        train_raw_collapse_by_len: dict[int, np.ndarray] = {}
        tmp_rc: dict[int, list[np.ndarray]] = defaultdict(list)
        for ti, trec in enumerate(train_records):
            if str(trec.get("trap_type") or trec.get("gold_abstain_reason") or "") == "regime_collapse":
                v = _z_normalize_array(train_imputed[ti], min_len=8)
                if v is not None:
                    tmp_rc[len(v)].append(v)
        for length, vecs in tmp_rc.items():
            train_raw_collapse_by_len[length] = np.vstack(vecs)

        for ei, rec in enumerate(split_records):
            if rec.get("gold_decision", "forecast") == "forecast":
                continue
            trap_type = str(rec.get("trap_type") or rec.get("gold_abstain_reason") or "abstain")
            seq = rec["input_series"]

            if trap_type == "corrupted_series":
                corr, ti, n_obs, ex_hit = _masked_corrupted_match(
                    seq, train_fc_arrs_by_len, pearson_threshold=pearson_threshold, min_obs=min_trap_obs
                )
                if ti is not None and (ex_hit or corr > pearson_threshold):
                    value_matched_eval_idxs.add(ei)
                    trap_leaks.append(
                        {
                            "id": rec["id"],
                            "domain": rec["domain"],
                            "trap_type": trap_type,
                            "train_id": train_records[ti]["id"],
                            "kind": "masked_exact" if ex_hit else "masked_pearson",
                            "n_obs": n_obs,
                            "pearson": round(corr, 6),
                        }
                    )
            elif trap_type == "insufficient_history":
                n_valid = sum(1 for t in eval_tokens[ei] if t is not None)
                hit4 = _find_exact_subseq_match(eval_tokens[ei], short_subseq_index, 4) if n_valid >= 4 else None
                if hit4 is not None and _is_nontrivial_short_sequence(seq):
                    ti, _ = hit4
                    # Check whether full truncated sequence appears verbatim inside train_tokens[ti]
                    clean_eval = [t for t in eval_tokens[ei] if t is not None]
                    clean_train = [t for t in train_tokens[ti] if t is not None]
                    full_contained = any(
                        clean_train[j : j + len(clean_eval)] == clean_eval
                        for j in range(max(0, len(clean_train) - len(clean_eval) + 1))
                    )
                    if full_contained:
                        cid_e = canonical_series_id(rec.get("series_id"), rec.get("domain"))
                        cid_t = canonical_series_id(
                            train_records[ti].get("series_id"), train_records[ti].get("domain")
                        )
                        same_canon = bool(
                            cid_e and cid_e == cid_t and not is_synthetic_series_id(rec.get("series_id"))
                        )
                        if len(clean_eval) >= 6 or same_canon:
                            value_matched_eval_idxs.add(ei)
                            trap_leaks.append(
                                {
                                    "id": rec["id"],
                                    "domain": rec["domain"],
                                    "trap_type": trap_type,
                                    "train_id": train_records[ti]["id"],
                                    "kind": "short_trap_subsequence_leak",
                                    "overlap": len(clean_eval),
                                    "canonical_id_corroborated": same_canon,
                                }
                            )
                        else:
                            trap_findings.append(
                                {
                                    "id": rec["id"],
                                    "domain": rec["domain"],
                                    "trap_type": trap_type,
                                    "train_id": train_records[ti]["id"],
                                    "kind": "short_trap_subsequence_finding",
                                    "overlap": len(clean_eval),
                                }
                            )
            else:
                # regime_collapse, pure_noise, or generic abstain trap
                stem_hit = trap_same_len_hits.get(ei)
                sh_hit = trap_shifted_hits.get(ei)
                un_hit = trap_unequal_hits.get(ei)
                ex_sub = _find_exact_subseq_match(eval_tokens[ei], exact_subseq_index, min_exact_subseq)
                if stem_hit is not None:
                    corr, ti = stem_hit
                    value_matched_eval_idxs.add(ei)
                    trap_leaks.append(
                        {
                            "id": rec["id"],
                            "domain": rec["domain"],
                            "trap_type": trap_type,
                            "train_id": train_records[ti]["id"],
                            "kind": "trap_stem_pearson",
                            "pearson": round(corr, 6),
                        }
                    )
                elif sh_hit is not None or un_hit is not None:
                    is_sh = sh_hit is not None
                    corr, ti, shift, ov = sh_hit if is_sh else un_hit  # type: ignore[misc]
                    ta, ea = train_stems[ti], eval_stems[ei]
                    st_a, se_b = max(0, shift), max(0, -shift)
                    xa, xb = ta[st_a : st_a + ov], ea[se_b : se_b + ov]
                    min_len = min(len(ta), len(ea))
                    req_ov = max(min_overlap, math.ceil(min_contamination_overlap_ratio * min_len))
                    nontriv = _is_nontrivial_shape_segment(xa) and _is_nontrivial_shape_segment(xb)
                    entry = {
                        "id": rec["id"],
                        "domain": rec["domain"],
                        "trap_type": trap_type,
                        "train_id": train_records[ti]["id"],
                        "train_domain": train_records[ti]["domain"],
                        "kind": "trap_stem_shifted_pearson" if is_sh else "trap_stem_unequal_pearson",
                        "shift": shift,
                        "overlap": ov,
                        "overlap_ratio": round(ov / max(min_len, 1), 4),
                        "pearson": round(corr, 6),
                        "nontrivial_dynamics": nontriv,
                    }
                    if ov >= req_ov and nontriv:
                        value_matched_eval_idxs.add(ei)
                        trap_leaks.append(entry)
                    else:
                        trap_findings.append({**entry, "kind": "trap_short_or_low_entropy_finding"})
                elif ex_sub is not None:
                    ti, mlen = ex_sub
                    value_matched_eval_idxs.add(ei)
                    trap_leaks.append(
                        {
                            "id": rec["id"],
                            "domain": rec["domain"],
                            "trap_type": trap_type,
                            "train_id": train_records[ti]["id"],
                            "kind": "trap_exact_subsequence",
                            "overlap": mlen,
                        }
                    )
                elif trap_type == "regime_collapse":
                    # Check if raw (unstripped) spike creates a spurious z-norm similarity artifact
                    raw_v = _z_normalize_array(eval_imputed[ei], min_len=8)
                    rc_mat = train_raw_collapse_by_len.get(len(raw_v)) if raw_v is not None else None
                    if raw_v is not None and rc_mat is not None and rc_mat.shape[0] > 0:
                        raw_top = float(np.max(rc_mat @ raw_v))
                        if raw_top > pearson_threshold:
                            trap_findings.append(
                                {
                                    "id": rec["id"],
                                    "domain": rec["domain"],
                                    "trap_type": trap_type,
                                    "kind": "trap_terminal_spike_artifact",
                                    "raw_pearson": round(raw_top, 6),
                                }
                            )

        # Cross-domain canonical series ID audit (separate corroborated contamination vs ID-only findings)
        canonical_series_leaks: list[dict[str, Any]] = []
        canonical_id_findings: list[dict[str, Any]] = []
        synthetic_id_findings: list[dict[str, Any]] = []

        for ei, rec in enumerate(split_records):
            sid = rec.get("series_id")
            if not sid:
                continue
            dom_e = str(rec["domain"])
            cid = canonical_series_id(str(sid), dom_e)
            if not cid:
                continue
            if is_synthetic_series_id(str(sid)):
                if cid in train_synth_ids:
                    synthetic_id_findings.append(
                        {
                            "id": rec["id"],
                            "domain": dom_e,
                            "canonical_series_id": cid,
                            "kind": "synthetic_trap_id_collision",
                        }
                    )
                continue
            matched_tis = train_canon_map.get(cid)
            if not matched_tis:
                continue
            # Filter to cross-domain pairs (same-domain already caught by series_overlap)
            cross_tis = [ti for ti in matched_tis if str(train_records[ti]["domain"]) != dom_e]
            if not cross_tis:
                continue
            # Check direct value/shape corroboration against matched canonical train series
            corroborated = ei in value_matched_eval_idxs
            best_pair_corr = 0.0
            best_ti = cross_tis[0]
            if not corroborated:
                for ti in cross_tis[:8]:
                    c_pair, _, _ = _max_shifted_pearson_pair(
                        train_stems[ti],
                        eval_stems[ei],
                        min_overlap=min(eff_min_overlap, len(train_stems[ti]), len(eval_stems[ei])),
                        include_zero_shift=True,
                    )
                    if c_pair > best_pair_corr:
                        best_pair_corr = c_pair
                        best_ti = ti
                    if c_pair > pearson_threshold:
                        corroborated = True
                        break
            entry = {
                "id": rec["id"],
                "eval_domain": dom_e,
                "train_domain": str(train_records[best_ti]["domain"]),
                "train_id": train_records[best_ti]["id"],
                "canonical_series_id": cid,
                "generic_id": _is_generic_id_token(cid),
                "corroborated_by_values": corroborated,
                "pair_max_pearson": round(best_pair_corr, 6),
            }
            if corroborated or (fail_on_canonical_id_collision and not _is_generic_id_token(cid)):
                canonical_series_leaks.append(entry)
            else:
                canonical_id_findings.append(entry)

        if flagged is not None:
            # In-memory selection only. Never serialize record identifiers in public summaries.
            hits = set(exact_overlap_ids)
            for group in (shape_leaks, canonical_series_leaks, shifted_leaks, unequal_leaks, trap_leaks):
                hits.update(str(match["id"]) for match in group)
            flagged[split_name] = hits
        contamination_flags: list[str] = []
        if domain_overlap:
            contamination_flags.append("domain_overlap")
        if series_overlap:
            contamination_flags.append("domain_qualified_series_id_overlap")
        if canonical_series_leaks:
            contamination_flags.append("cross_domain_canonical_series_leak")
        if exact_overlap > 0:
            contamination_flags.append("exact_sequence_overlap")
        if shape_leaks:
            contamination_flags.append("same_length_shape_leak")
        if shifted_leaks:
            contamination_flags.append("shifted_window_leak")
        if unequal_leaks:
            contamination_flags.append("unequal_length_leak")
        if trap_leaks:
            contamination_flags.append("trap_source_leak")

        finding_flags: list[str] = []
        if canonical_id_findings:
            finding_flags.append("cross_domain_canonical_id_collision_uncorroborated")
        if synthetic_id_findings:
            finding_flags.append("synthetic_trap_id_collision")
        if any(f.get("finding_kind") == "short_overlap_shape_finding" for f in shape_window_findings):
            finding_flags.append("short_overlap_shape_finding")
        if any(f.get("finding_kind") == "low_entropy_or_linear_shape_finding" for f in shape_window_findings):
            finding_flags.append("low_entropy_or_linear_shape_finding")
        if any(f["kind"] == "trap_terminal_spike_artifact" for f in trap_findings):
            finding_flags.append("trap_terminal_spike_artifact")
        if any(f["kind"] == "short_trap_subsequence_finding" for f in trap_findings):
            finding_flags.append("short_trap_subsequence_finding")
        if any(f["kind"] == "trap_short_or_low_entropy_finding" for f in trap_findings):
            finding_flags.append("trap_short_or_low_entropy_finding")

        split_contaminated = bool(contamination_flags)
        split_ok = not split_contaminated
        if split_contaminated:
            report["contamination_detected"] = True
            report["passed"] = False
        if finding_flags:
            report["findings_detected"] = True

        report["splits"][split_name] = {
            "count": len(split_records),
            "domains": sorted(eval_domains),
            "domain_overlap": domain_overlap,
            "series_id_overlap_count": len(series_overlap),
            "exact_sequence_overlap": exact_overlap,
            "max_pearson_vs_train": round(max_pearson, 6),
            "shape_leak_count": len(shape_leaks),
            "shape_leaks_sample": _redact_samples(shape_leaks, include_item_ids=include_item_ids),
            "cross_domain_canonical_leak_count": len(canonical_series_leaks),
            "cross_domain_canonical_leaks_sample": _redact_samples(
                canonical_series_leaks, include_item_ids=include_item_ids
            ),
            "cross_domain_canonical_finding_count": len(canonical_id_findings),
            "cross_domain_canonical_findings_sample": _redact_samples(
                canonical_id_findings, include_item_ids=include_item_ids
            ),
            "synthetic_trap_id_finding_count": len(synthetic_id_findings),
            "shifted_window_max_pearson": round(max_shifted_p, 6),
            "shifted_window_leak_count": len(shifted_leaks),
            "shifted_window_leaks_sample": _redact_samples(shifted_leaks, include_item_ids=include_item_ids),
            "unequal_length_max_pearson": round(max_unequal_p, 6),
            "unequal_length_leak_count": len(unequal_leaks),
            "unequal_length_leaks_sample": _redact_samples(unequal_leaks, include_item_ids=include_item_ids),
            "shape_window_finding_count": len(shape_window_findings),
            "shape_window_findings_sample": _redact_samples(shape_window_findings, include_item_ids=include_item_ids),
            "trap_leak_count": len(trap_leaks),
            "trap_leaks_sample": _redact_samples(trap_leaks, include_item_ids=include_item_ids),
            "trap_finding_count": len(trap_findings),
            "trap_findings_sample": _redact_samples(trap_findings, include_item_ids=include_item_ids),
            "contamination_flags": contamination_flags,
            "finding_flags": finding_flags,
            "contamination_detected": split_contaminated,
            "findings_detected": bool(finding_flags),
            "passed": split_ok,
        }

    if raise_on_leak and not report["passed"]:
        raise ValueError(f"Split decontamination failed: {report}")
    return report


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_frozen_jsonl_splits(
    train_path: Path,
    eval_paths: dict[str, Path],
    *,
    pearson_threshold: float = 0.99,
    min_overlap: int = 12,
    min_exact_subseq: int = 8,
    min_trap_obs: int = 6,
    max_shift: int | None = 32,
    include_item_ids: bool = False,
) -> dict[str, Any]:
    """Read-only historic replay audit over existing JSONL files (aggregate-only by default, zero mutations)."""
    raw_train = _load_jsonl_records(train_path)
    train_recs: list[dict[str, Any]] = []
    skipped_non_ts = 0
    for r in raw_train:
        parsed = parse_ts_record(r)
        if parsed is None:
            skipped_non_ts += 1
        else:
            train_recs.append(parsed)

    eval_splits: dict[str, list[dict[str, Any]]] = {}
    for name, p in eval_paths.items():
        parsed_list = [pr for r in _load_jsonl_records(p) if (pr := parse_ts_record(r)) is not None]
        eval_splits[name] = parsed_list

    report = verify_split_decontamination(
        train_recs,
        eval_splits,
        pearson_threshold=pearson_threshold,
        raise_on_leak=False,
        mode="historic_audit",
        min_overlap=min_overlap,
        min_exact_subseq=min_exact_subseq,
        min_trap_obs=min_trap_obs,
        max_shift=max_shift,
        include_item_ids=include_item_ids,
    )
    report["train_raw_rows"] = len(raw_train)
    report["train_non_ts_rows_skipped"] = skipped_non_ts
    report["train_series_id_present_count"] = sum(1 for r in train_recs if r.get("series_id"))
    report["audited_files_sha256"] = {
        "train": _sha256_file(train_path),
        **{name: _sha256_file(p) for name, p in eval_paths.items()},
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit time-series splits for leakage without modifying files.")
    ap.add_argument("--train", type=Path, required=True, help="Path to train JSONL with input_series metadata.")
    ap.add_argument(
        "--eval",
        action="append",
        required=True,
        help="Named eval split as name=/path/to/split.jsonl (repeatable).",
    )
    ap.add_argument("--mode", choices=("forward_build", "historic_audit"), default="historic_audit")
    ap.add_argument("--pearson-threshold", type=float, default=0.99)
    ap.add_argument("--min-overlap", type=int, default=12)
    ap.add_argument("--min-exact-subseq", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args(argv)

    eval_paths: dict[str, Path] = {}
    for spec in args.eval:
        if "=" not in spec:
            raise ValueError(f"--eval must be name=path, got {spec!r}")
        name, raw_path = spec.split("=", 1)
        eval_paths[name] = Path(raw_path)

    report = audit_frozen_jsonl_splits(
        args.train,
        eval_paths,
        pearson_threshold=args.pearson_threshold,
        min_overlap=args.min_overlap,
        min_exact_subseq=args.min_exact_subseq,
    )
    report["mode"] = args.mode
    payload = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    if args.mode == "forward_build" and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
