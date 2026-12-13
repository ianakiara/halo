"""On-policy self-replay general anchor builder and G1 stem/near-duplicate decontamination audit.

Separates:
- Forward build rules (``load_anchor_prompts`` / ``generate_on_policy_anchor``): pinned source
  revisions, rebuild defaults ``n_ultrachat=240`` and ``n_gsm8k=240`` (matching the 480-prompt
  historic anchor manifest), and strict normalized question-stem + near-duplicate filtering
  against the locked G1 regression pack.
- Historic replay audit (``audit_anchors_against_g1`` / ``audit_frozen_anchor_jsonl`` /
  ``--audit-only``): read-only verification over frozen JSONL files that preserves legacy bytes,
  never emits item-level identifiers in aggregate reports, and distinguishes advisory findings
  from proven contamination.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

try:
    from scripts.ft_meta_ts_forecast.eval_ts_forecast import (
        DEFAULT_BASE_MODEL,
        DEFAULT_BASE_REVISION,
        DEFAULT_CHAT_TEMPLATE,
        _load_model_and_tokenizer,
        _set_global_seed,
    )
    from scripts.ft_meta_ts_forecast.metrics import extract_muse_glimmer_channels
except ModuleNotFoundError:  # pragma: no cover - standalone audit import without sibling modules
    DEFAULT_BASE_MODEL = "meta-models/Muse-Glimmer-30B"
    DEFAULT_BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
    DEFAULT_CHAT_TEMPLATE = Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    _load_model_and_tokenizer = None  # type: ignore[assignment]
    _set_global_seed = None  # type: ignore[assignment]
    extract_muse_glimmer_channels = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Pinned upstream source datasets and revisions (forward rebuild defaults).
ULTRACHAT_REPO = "HuggingFaceH4/ultrachat_200k"
ULTRACHAT_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
GSM8K_REPO = "openai/gsm8k"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"

# Rebuild choice: defaults match the 480-prompt historic anchor manifest (240 + 240).
DEFAULT_N_ULTRACHAT = 240
DEFAULT_N_GSM8K = 240
HISTORIC_ANCHOR_MANIFEST_PROMPTS = 480

DEFAULT_G1_PACK = Path("configs/ft_meta_ts_forecast/general_regression_500.jsonl")
_GSM8K_GOLD_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")

# Formatting wrappers used in G1 (MMLU / AQuA-RAT) and GSM8K/anchor prompts.
_SUBJECT_PREFIX_RE = re.compile(r"^\s*subject\s*:\s*[^\n]+\n+", re.IGNORECASE)
_QUESTION_LABEL_RE = re.compile(
    r"^\s*(?:algebraic\s+reasoning\s+question|math\s+question|question|problem|prompt)\s*:\s*",
    re.IGNORECASE,
)
_MCQ_BLOCK_RE = re.compile(r"\n\s*(?:\([A-E]\)|[A-E][\.\)])\s*", re.MULTILINE)
_TRAILING_INSTR_RE = re.compile(
    r"\n*\s*(?:"
    r"answer\s+concisely\b.*|"
    r"solve\s+concisely\s+step\s+by\s+step\b.*|"
    r"end\s+with\s+only\s+the\s+single\s+capital\s+letter\b.*|"
    r"give\s+the\s+final\s+numeric\s+answer\b.*"
    r")$",
    re.IGNORECASE | re.DOTALL,
)
_PUNCT_KEEP_MATH_RE = re.compile(r"[^\w\s%$+\-*/=^.]")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUM_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

AuditMode = Literal["forward_build", "historic_audit"]


def _default_anchor_out_dir() -> Path:
    root = os.environ.get("FT_META_DATA_DIR")
    base = Path(root) if root else Path(tempfile.gettempdir())
    return base / "ft_meta_ts_forecast_data"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_text(text: str) -> str:
    """Canonical lowercase single-space normalization of a raw prompt string."""
    s = unicodedata.normalize("NFKC", str(text))
    return " ".join(s.lower().split())


def extract_question_stem(text: str) -> str:
    """Extract the core question stem by stripping MMLU/AQuA-RAT/GSM8K formatting wrappers.

    Removes leading ``Subject:`` / ``Question:`` / ``Algebraic Reasoning Question:`` headers,
    trailing multiple-choice option blocks (``A. ...``, ``A)...``, ``(A) ...``), and trailing
    answer-formatting instructions.
    """
    s = unicodedata.normalize("NFKC", str(text)).replace("\r\n", "\n").replace("\r", "\n").strip()
    s = _SUBJECT_PREFIX_RE.sub("", s)
    s = _QUESTION_LABEL_RE.sub("", s)
    s = _TRAILING_INSTR_RE.sub("", s).strip()
    # Cut at first multiple-choice options block when it begins on a new line with option A
    m_mcq = _MCQ_BLOCK_RE.search(s)
    if m_mcq is not None:
        lead = s[m_mcq.start() : m_mcq.end()].strip().upper()
        if lead.startswith(("A.", "A)", "(A)")):
            prefix = s[: m_mcq.start()].strip()
            if len(prefix) >= 12:
                s = prefix
    s = _TRAILING_INSTR_RE.sub("", s).strip()
    return s


def normalize_question_stem(text: str) -> str:
    """Normalize an extracted question stem for formatting-invariant exact and near-dup checks."""
    stem = extract_question_stem(text).lower()
    # Normalize common quote/dash variants and punctuation noise
    stem = (
        stem.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    stem = _PUNCT_KEEP_MATH_RE.sub(" ", stem)
    return " ".join(stem.split())


def _mask_numbers(norm_stem: str) -> str:
    return _NUM_TOKEN_RE.sub("<num>", norm_stem)


def _word_tokens(norm_stem: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(norm_stem))


def _shingles(tokens: tuple[str, ...], norm_stem: str, n: int = 4) -> frozenset[str]:
    if len(tokens) >= n:
        return frozenset(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    # Fallback to character 5-grams for very short stems
    compact = norm_stem.replace(" ", "")
    if len(compact) >= 5:
        return frozenset(compact[i : i + 5] for i in range(len(compact) - 4))
    return frozenset(tokens) if tokens else frozenset()


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def _containment(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    denom = min(len(a), len(b))
    if denom == 0:
        return 0.0
    return len(a & b) / float(denom)


def extract_anchor_user_text(record: dict[str, Any]) -> str | None:
    """Extract the user prompt string from either a prompt dict or an SFT ``messages`` row."""
    if isinstance(record.get("prompt"), str):
        return record["prompt"]
    msgs = record.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content") or "")
    return None


def _is_anchor_row(record: dict[str, Any]) -> bool:
    """Return True for general anchor rows (or raw prompt records lacking time-series prompt marker)."""
    rid = str(record.get("id") or "")
    if rid.startswith("anchor_"):
        return True
    if "prompt" in record and "input_series" not in record:
        return True
    user_txt = extract_anchor_user_text(record) or ""
    if "Observed series (length L=" in user_txt:
        return False
    return bool(user_txt)


class G1OverlapIndex:
    """Pre-indexed G1 reference pack supporting raw, normalized-stem, and near-duplicate matching."""

    def __init__(
        self,
        g1_records: Sequence[dict[str, Any]],
        *,
        shingle_n: int = 4,
    ) -> None:
        self.shingle_n = shingle_n
        self.count = len(g1_records)
        self.raw_norms: set[str] = set()
        self.stem_norms: set[str] = set()
        self.masked_stems: dict[str, list[int]] = {}
        self._items: list[dict[str, Any]] = []
        self._inverted: dict[str, list[int]] = {}

        for idx, rec in enumerate(g1_records):
            prompt = str(rec.get("prompt") or "")
            raw = _norm_text(prompt)
            stem = normalize_question_stem(prompt)
            masked = _mask_numbers(stem)
            toks = _word_tokens(stem)
            sh = _shingles(toks, stem, n=shingle_n)
            self.raw_norms.add(raw)
            if stem:
                self.stem_norms.add(stem)
            if masked and len(toks) >= 8:
                self.masked_stems.setdefault(masked, []).append(idx)
            self._items.append(
                {
                    "benchmark": str(rec.get("benchmark") or "unknown"),
                    "raw": raw,
                    "stem": stem,
                    "masked": masked,
                    "n_tokens": len(toks),
                    "shingles": sh,
                }
            )
            for gram in sh:
                self._inverted.setdefault(gram, []).append(idx)

    @classmethod
    def from_jsonl(cls, path: Path, *, shingle_n: int = 4) -> G1OverlapIndex:
        if not path.is_file():
            return cls([], shingle_n=shingle_n)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(rows, shingle_n=shingle_n)

    def match_prompt(
        self,
        text: str,
        *,
        near_dup_contamination_jaccard: float = 0.70,
        near_dup_contamination_containment: float = 0.85,
        near_dup_finding_jaccard: float = 0.45,
        min_containment_tokens: int = 8,
    ) -> dict[str, Any]:
        """Classify a candidate prompt against G1 as clean, advisory finding, or contamination."""
        raw = _norm_text(text)
        stem = normalize_question_stem(text)
        masked = _mask_numbers(stem)
        toks = _word_tokens(stem)
        sh = _shingles(toks, stem, n=self.shingle_n)

        if raw in self.raw_norms:
            return {
                "status": "contamination",
                "reason": "exact_raw_prompt_match",
                "jaccard": 1.0,
                "containment": 1.0,
                "matched_benchmark": self._find_benchmark_by_raw(raw),
            }
        if stem and stem in self.stem_norms:
            return {
                "status": "contamination",
                "reason": "normalized_stem_match",
                "jaccard": 1.0,
                "containment": 1.0,
                "matched_benchmark": self._find_benchmark_by_stem(stem),
            }

        # Inverted-index candidate lookup for exact O(shared_shingles) near-duplicate scoring
        cand_counts: dict[int, int] = {}
        for gram in sh:
            for gidx in self._inverted.get(gram, ()):
                cand_counts[gidx] = cand_counts.get(gidx, 0) + 1

        best_jacc = 0.0
        best_cont = 0.0
        best_bench = None
        for gidx in cand_counts:
            ref = self._items[gidx]
            ref_sh = ref["shingles"]
            jacc = _jaccard(sh, ref_sh)
            cont = _containment(sh, ref_sh)
            if jacc > best_jacc or (jacc == best_jacc and cont > best_cont):
                best_jacc = jacc
                best_cont = cont
                best_bench = ref["benchmark"]

        min_tok = min(len(toks), min_containment_tokens)
        if best_jacc >= near_dup_contamination_jaccard or (
            len(toks) >= min_containment_tokens
            and min_tok >= min_containment_tokens
            and best_cont >= near_dup_contamination_containment
            and best_jacc >= 0.45
        ):
            return {
                "status": "contamination",
                "reason": "near_duplicate_contamination",
                "jaccard": round(best_jacc, 4),
                "containment": round(best_cont, 4),
                "matched_benchmark": best_bench,
            }

        # Number-masked stem match (identical math word-problem template with different numbers)
        if masked in self.masked_stems:
            gidx0 = self.masked_stems[masked][0]
            return {
                "status": "finding",
                "reason": "number_masked_template_finding",
                "jaccard": round(best_jacc, 4),
                "containment": round(best_cont, 4),
                "matched_benchmark": self._items[gidx0]["benchmark"],
            }

        if best_jacc >= near_dup_finding_jaccard:
            return {
                "status": "finding",
                "reason": "near_duplicate_finding",
                "jaccard": round(best_jacc, 4),
                "containment": round(best_cont, 4),
                "matched_benchmark": best_bench,
            }

        return {
            "status": "clean",
            "reason": "none",
            "jaccard": round(best_jacc, 4),
            "containment": round(best_cont, 4),
            "matched_benchmark": best_bench,
        }

    def _find_benchmark_by_raw(self, raw: str) -> str | None:
        for it in self._items:
            if it["raw"] == raw:
                return str(it["benchmark"])
        return None

    def _find_benchmark_by_stem(self, stem: str) -> str | None:
        for it in self._items:
            if it["stem"] == stem:
                return str(it["benchmark"])
        return None


def audit_anchors_against_g1(
    anchor_records: Sequence[dict[str, Any]],
    g1_records: Sequence[dict[str, Any]],
    *,
    mode: AuditMode = "historic_audit",
    near_dup_contamination_jaccard: float = 0.70,
    near_dup_contamination_containment: float = 0.85,
    near_dup_finding_jaccard: float = 0.45,
    shingle_n: int = 4,
    include_item_ids: bool = False,
) -> dict[str, Any]:
    """Audit anchor prompts/rows against G1 using normalized question stems and near duplicates.

    Distinguishes proven ``contamination`` from advisory ``findings`` and emits aggregate-only
    counts by default (``include_item_ids=False``) so no item IDs or raw prompts are exposed.
    """
    index = G1OverlapIndex(g1_records, shingle_n=shingle_n)
    reason_counts: dict[str, int] = {}
    bench_hits: dict[str, int] = {}
    contamination_count = 0
    finding_count = 0
    clean_count = 0
    max_jaccard = 0.0
    max_containment = 0.0
    samples_contamination: list[dict[str, Any]] = []
    samples_findings: list[dict[str, Any]] = []
    unique_stems_seen: set[str] = set()
    ts_rows_skipped = 0

    for rec in anchor_records:
        if not _is_anchor_row(rec):
            ts_rows_skipped += 1
            continue
        user_txt = extract_anchor_user_text(rec)
        if not user_txt:
            continue
        stem_key = normalize_question_stem(user_txt)
        unique_stems_seen.add(stem_key)
        res = index.match_prompt(
            user_txt,
            near_dup_contamination_jaccard=near_dup_contamination_jaccard,
            near_dup_contamination_containment=near_dup_contamination_containment,
            near_dup_finding_jaccard=near_dup_finding_jaccard,
        )
        if res["jaccard"] > max_jaccard:
            max_jaccard = float(res["jaccard"])
        if res["containment"] > max_containment:
            max_containment = float(res["containment"])

        status = res["status"]
        reason = res["reason"]
        if status == "contamination":
            contamination_count += 1
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            if res["matched_benchmark"]:
                b = str(res["matched_benchmark"])
                bench_hits[b] = bench_hits.get(b, 0) + 1
            if len(samples_contamination) < 5:
                entry = {
                    "reason": reason,
                    "jaccard": res["jaccard"],
                    "containment": res["containment"],
                    "matched_benchmark": res["matched_benchmark"],
                }
                if include_item_ids and rec.get("id") is not None:
                    entry["id"] = str(rec["id"])
                samples_contamination.append(entry)
        elif status == "finding":
            finding_count += 1
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            if len(samples_findings) < 5:
                entry = {
                    "reason": reason,
                    "jaccard": res["jaccard"],
                    "containment": res["containment"],
                    "matched_benchmark": res["matched_benchmark"],
                }
                if include_item_ids and rec.get("id") is not None:
                    entry["id"] = str(rec["id"])
                samples_findings.append(entry)
        else:
            clean_count += 1

    contamination_flags = sorted(
        k
        for k in reason_counts
        if k in ("exact_raw_prompt_match", "normalized_stem_match", "near_duplicate_contamination")
    )
    finding_flags = sorted(
        k for k in reason_counts if k in ("near_duplicate_finding", "number_masked_template_finding")
    )

    return {
        "mode": mode,
        "g1_count": index.count,
        "anchor_rows_audited": contamination_count + finding_count + clean_count,
        "anchor_unique_stems": len(unique_stems_seen),
        "non_anchor_rows_skipped": ts_rows_skipped,
        "thresholds": {
            "shingle_n": shingle_n,
            "near_dup_contamination_jaccard": near_dup_contamination_jaccard,
            "near_dup_contamination_containment": near_dup_contamination_containment,
            "near_dup_finding_jaccard": near_dup_finding_jaccard,
        },
        "exact_raw_prompt_matches": reason_counts.get("exact_raw_prompt_match", 0),
        "normalized_stem_matches": reason_counts.get("normalized_stem_match", 0),
        "near_duplicate_contamination_count": reason_counts.get("near_duplicate_contamination", 0),
        "near_duplicate_finding_count": reason_counts.get("near_duplicate_finding", 0),
        "number_masked_template_finding_count": reason_counts.get("number_masked_template_finding", 0),
        "contamination_count": contamination_count,
        "finding_count": finding_count,
        "clean_count": clean_count,
        "max_jaccard_vs_g1": round(max_jaccard, 4),
        "max_containment_vs_g1": round(max_containment, 4),
        "matched_benchmarks": bench_hits,
        "contamination_flags": contamination_flags,
        "finding_flags": finding_flags,
        "contamination_detected": contamination_count > 0,
        "findings_detected": finding_count > 0,
        "contamination_sample": samples_contamination,
        "findings_sample": samples_findings,
        "passed": contamination_count == 0,
    }


def audit_frozen_anchor_jsonl(
    anchor_path: Path,
    g1_path: Path = DEFAULT_G1_PACK,
    *,
    near_dup_contamination_jaccard: float = 0.70,
    near_dup_contamination_containment: float = 0.85,
    near_dup_finding_jaccard: float = 0.45,
    include_item_ids: bool = False,
) -> dict[str, Any]:
    """Read-only historic audit of a frozen anchor/train JSONL against the locked G1 pack."""
    anchor_rows = [json.loads(line) for line in anchor_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    g1_rows = [json.loads(line) for line in g1_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rep = audit_anchors_against_g1(
        anchor_rows,
        g1_rows,
        mode="historic_audit",
        near_dup_contamination_jaccard=near_dup_contamination_jaccard,
        near_dup_contamination_containment=near_dup_contamination_containment,
        near_dup_finding_jaccard=near_dup_finding_jaccard,
        include_item_ids=include_item_ids,
    )
    rep["audited_files_sha256"] = {
        "anchor": _sha256_file(anchor_path),
        "g1_pack": _sha256_file(g1_path),
    }
    return rep


def _extract_gsm8k_gold(answer_field: str) -> str | None:
    m = _GSM8K_GOLD_RE.search(answer_field)
    if not m:
        return None
    return m.group(1).replace(",", "").strip()


def _extract_last_number(text: str) -> str | None:
    nums = _NUM_RE.findall(text)
    if not nums:
        return None
    return nums[-1].replace(",", "").strip()


def _numbers_match(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= 1e-4
    except ValueError:
        return a == b


def filter_anchor_candidates(
    candidates: Sequence[dict[str, Any]],
    g1_index: G1OverlapIndex,
    *,
    limit: int,
    near_dup_contamination_jaccard: float = 0.70,
    near_dup_contamination_containment: float = 0.85,
    near_dup_finding_jaccard: float = 0.45,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Forward-build G1 stem + near-duplicate + intra-anchor deduplication filter."""
    kept: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    stats = {
        "filtered_g1_contamination": 0,
        "g1_advisory_findings_kept": 0,
        "filtered_intra_duplicate": 0,
    }
    for item in candidates:
        if len(kept) >= limit:
            break
        raw_text = str(item.get("raw_question") or item.get("prompt") or "")
        stem = normalize_question_stem(raw_text)
        if not stem or stem in seen_stems:
            stats["filtered_intra_duplicate"] += 1
            continue
        # Check both raw candidate text and final rendered prompt text against G1 stems
        m_raw = g1_index.match_prompt(
            raw_text,
            near_dup_contamination_jaccard=near_dup_contamination_jaccard,
            near_dup_contamination_containment=near_dup_contamination_containment,
            near_dup_finding_jaccard=near_dup_finding_jaccard,
        )
        m_prompt = (
            g1_index.match_prompt(
                str(item["prompt"]),
                near_dup_contamination_jaccard=near_dup_contamination_jaccard,
                near_dup_contamination_containment=near_dup_contamination_containment,
                near_dup_finding_jaccard=near_dup_finding_jaccard,
            )
            if item.get("prompt") and str(item["prompt"]) != raw_text
            else m_raw
        )
        if m_raw["status"] == "contamination" or m_prompt["status"] == "contamination":
            stats["filtered_g1_contamination"] += 1
            continue
        if m_raw["status"] == "finding" or m_prompt["status"] == "finding":
            stats["g1_advisory_findings_kept"] += 1
        seen_stems.add(stem)
        cleaned = {k: v for k, v in item.items() if k != "raw_question"}
        kept.append(cleaned)
    return kept, stats


def load_anchor_prompts(
    *,
    n_ultrachat: int = DEFAULT_N_ULTRACHAT,
    n_gsm8k: int = DEFAULT_N_GSM8K,
    seed: int = 42,
    g1_pack: Path = DEFAULT_G1_PACK,
    ultrachat_revision: str = ULTRACHAT_REVISION,
    gsm8k_revision: str = GSM8K_REVISION,
    near_dup_contamination_jaccard: float = 0.70,
    near_dup_contamination_containment: float = 0.85,
    near_dup_finding_jaccard: float = 0.45,
    return_stats: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample diverse non-overlapping general instruction & math prompts from pinned HF datasets.

    Forward build rule: compares normalized question stems and near-duplicate shingles against
    the formatted G1 pack (stripping MMLU/AQuA-RAT/GSM8K wrappers) and pins both upstream
    dataset revisions. Defaults ``n_ultrachat=240`` and ``n_gsm8k=240`` (rebuild choice matching
    the 480-prompt historic anchor manifest).
    """
    datasets_mod = importlib.import_module("datasets")
    rng = np.random.default_rng(seed)

    g1_index = G1OverlapIndex.from_jsonl(g1_pack)

    uc = datasets_mod.load_dataset(ULTRACHAT_REPO, split="train_sft[:4000]", revision=ultrachat_revision)
    uc_indices = rng.permutation(len(uc))
    uc_cands: list[dict[str, Any]] = []
    for idx in uc_indices:
        msgs = uc[int(idx)]["messages"]
        if not msgs or msgs[0].get("role") != "user":
            continue
        text = str(msgs[0]["content"]).strip()
        if len(text) < 20 or len(text) > 1200:
            continue
        uc_cands.append(
            {"source": ULTRACHAT_REPO, "source_revision": ultrachat_revision, "prompt": text, "gold": None}
        )
        if len(uc_cands) >= max(n_ultrachat * 3, n_ultrachat + 64):
            break
    uc_kept, uc_stats = filter_anchor_candidates(
        uc_cands,
        g1_index,
        limit=n_ultrachat,
        near_dup_contamination_jaccard=near_dup_contamination_jaccard,
        near_dup_contamination_containment=near_dup_contamination_containment,
        near_dup_finding_jaccard=near_dup_finding_jaccard,
    )
    for i, item in enumerate(uc_kept):
        item["id"] = f"anchor_uc_{i:04d}"

    gsm = datasets_mod.load_dataset(GSM8K_REPO, "main", split="train", revision=gsm8k_revision)
    gsm_indices = rng.permutation(len(gsm))
    gsm_cands: list[dict[str, Any]] = []
    for idx in gsm_indices:
        row = gsm[int(idx)]
        q = str(row["question"]).strip()
        gold = _extract_gsm8k_gold(str(row["answer"]))
        if not q or gold is None:
            continue
        prompt = f"{q}\nSolve concisely step by step and give the final numeric answer clearly."
        gsm_cands.append(
            {
                "source": GSM8K_REPO,
                "source_revision": gsm8k_revision,
                "raw_question": q,
                "prompt": prompt,
                "gold": gold,
            }
        )
        if len(gsm_cands) >= max(n_gsm8k * 3, n_gsm8k + 64):
            break
    gsm_kept, gsm_stats = filter_anchor_candidates(
        gsm_cands,
        g1_index,
        limit=n_gsm8k,
        near_dup_contamination_jaccard=near_dup_contamination_jaccard,
        near_dup_contamination_containment=near_dup_contamination_containment,
        near_dup_finding_jaccard=near_dup_finding_jaccard,
    )
    for i, item in enumerate(gsm_kept):
        item["id"] = f"anchor_gsm_{i:04d}"

    prompts = uc_kept + gsm_kept
    if return_stats:
        return prompts, {
            "source_revisions": {
                ULTRACHAT_REPO: ultrachat_revision,
                GSM8K_REPO: gsm8k_revision,
            },
            "g1_pack": str(g1_pack),
            "g1_count": g1_index.count,
            "ultrachat_filter": uc_stats,
            "gsm8k_filter": gsm_stats,
        }
    return prompts


def generate_on_policy_anchor(
    *,
    data_dir: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    base_revision: str = DEFAULT_BASE_REVISION,
    template_path: Path = DEFAULT_CHAT_TEMPLATE,
    n_ultrachat: int = DEFAULT_N_ULTRACHAT,
    n_gsm8k: int = DEFAULT_N_GSM8K,
    anchor_repeat: int = 2,
    seed: int = 42,
    batch_size: int = 64,
    max_new_tokens: int = 1024,
    reasoning_effort: str = "low",
    attn_implementation: str = "auto",
    g1_pack: Path = DEFAULT_G1_PACK,
    ultrachat_revision: str = ULTRACHAT_REVISION,
    gsm8k_revision: str = GSM8K_REVISION,
) -> dict[str, Any]:
    """Generate on-policy Muse-Glimmer completions and merge with train_to_self.jsonl (forward build)."""
    if _load_model_and_tokenizer is None or _set_global_seed is None or extract_muse_glimmer_channels is None:
        raise ModuleNotFoundError(
            "generate_on_policy_anchor requires scripts.ft_meta_ts_forecast.{eval_ts_forecast,metrics}"
        )
    torch = importlib.import_module("torch")
    data_dir.mkdir(parents=True, exist_ok=True)
    ts_train_path = data_dir / "train_to_self.jsonl"
    if not ts_train_path.is_file():
        raise FileNotFoundError(f"Expected {ts_train_path} before building anchored mix")

    prompts, filter_stats = load_anchor_prompts(
        n_ultrachat=n_ultrachat,
        n_gsm8k=n_gsm8k,
        seed=seed,
        g1_pack=g1_pack,
        ultrachat_revision=ultrachat_revision,
        gsm8k_revision=gsm8k_revision,
        return_stats=True,
    )
    model, tokenizer, stop_ids = _load_model_and_tokenizer(
        base_model,
        base_revision,
        None,
        template_path,
        attn_implementation,
    )
    _set_global_seed(seed, torch)

    rendered_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        for item in prompts
    ]

    t0 = time.perf_counter()
    kept_rows: list[dict[str, Any]] = []
    dropped_trunc = 0
    dropped_gsm_wrong = 0
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_items = prompts[start : start + batch_size]
            batch_strs = rendered_prompts[start : start + batch_size]
            enc = tokenizer(
                batch_strs,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            prompt_w = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                do_sample=False,
            )
            for i, item in enumerate(batch_items):
                new_ids = out_ids[i, prompt_w:]
                non_pad = (new_ids != tokenizer.pad_token_id).nonzero(as_tuple=False)
                trimmed = new_ids[: int(non_pad[-1].item()) + 1] if len(non_pad) > 0 else new_ids[:0]
                if int(trimmed.numel()) >= max_new_tokens:
                    dropped_trunc += 1
                    continue
                decoded = tokenizer.decode(trimmed, skip_special_tokens=False)
                reasoning_text, user_text = extract_muse_glimmer_channels(decoded)
                if not user_text.strip():
                    dropped_trunc += 1
                    continue
                if item["gold"] is not None:
                    pred_num = _extract_last_number(user_text)
                    if not _numbers_match(pred_num, item["gold"]):
                        dropped_gsm_wrong += 1
                        continue
                asst_msg: dict[str, Any] = {"role": "assistant", "content": user_text.strip()}
                if reasoning_text.strip():
                    asst_msg["reasoning_content"] = reasoning_text.strip()
                kept_rows.append(
                    {
                        "id": item["id"],
                        "messages": [
                            {"role": "system", "content": "You are a helpful AI assistant."},
                            {"role": "user", "content": item["prompt"]},
                            asst_msg,
                        ],
                        "reasoning_effort": reasoning_effort,
                    }
                )

    anchor_path = data_dir / "anchor_replay.jsonl"
    anchor_path.write_text("\n".join(json.dumps(r) for r in kept_rows) + "\n", encoding="utf-8")

    ts_rows = [json.loads(line) for line in ts_train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    merged = list(ts_rows) + [dict(r, id=f"{r['id']}_rep{rep}") for rep in range(anchor_repeat) for r in kept_rows]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(merged))
    shuffled = [merged[int(i)] for i in perm]

    anchored_path = data_dir / "train_anchored.jsonl"
    anchored_path.write_text("\n".join(json.dumps(r) for r in shuffled) + "\n", encoding="utf-8")

    g1_rows = (
        [json.loads(line) for line in g1_pack.read_text(encoding="utf-8").splitlines() if line.strip()]
        if g1_pack.is_file()
        else []
    )
    g1_audit = audit_anchors_against_g1(kept_rows, g1_rows, mode="forward_build", include_item_ids=False)

    summary = {
        "mode": "forward_build",
        "n_ultrachat_requested": n_ultrachat,
        "n_gsm8k_requested": n_gsm8k,
        "source_revisions": {
            ULTRACHAT_REPO: ultrachat_revision,
            GSM8K_REPO: gsm8k_revision,
        },
        "n_prompts": len(prompts),
        "n_anchor_kept": len(kept_rows),
        "anchor_repeat": anchor_repeat,
        "n_ts_rows": len(ts_rows),
        "n_merged_rows": len(shuffled),
        "anchor_share": round(len(kept_rows) * anchor_repeat / max(len(shuffled), 1), 4),
        "dropped_truncated": dropped_trunc,
        "dropped_gsm_wrong": dropped_gsm_wrong,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "g1_filter_stats": filter_stats,
        "g1_audit": g1_audit,
        "anchor_replay_sha256": _sha256_file(anchor_path),
        "train_anchored_sha256": _sha256_file(anchored_path),
    }
    (data_dir / "anchor_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build on-policy general self-replay anchor mix or audit existing anchors against G1."
    )
    parser.add_argument("--data-dir", type=Path, default=_default_anchor_out_dir())
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--base-revision", type=str, default=DEFAULT_BASE_REVISION)
    parser.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    parser.add_argument(
        "--n-ultrachat",
        type=int,
        default=DEFAULT_N_ULTRACHAT,
        help="UltraChat anchor prompt count (rebuild default: 240, matching 480-prompt historic manifest).",
    )
    parser.add_argument(
        "--n-gsm8k",
        type=int,
        default=DEFAULT_N_GSM8K,
        help="GSM8K anchor prompt count (rebuild default: 240, matching 480-prompt historic manifest).",
    )
    parser.add_argument("--ultrachat-revision", type=str, default=ULTRACHAT_REVISION)
    parser.add_argument("--gsm8k-revision", type=str, default=GSM8K_REVISION)
    parser.add_argument("--g1-pack", type=Path, default=DEFAULT_G1_PACK)
    parser.add_argument("--anchor-repeat", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--attn-implementation", type=str, default="auto")
    parser.add_argument(
        "--audit-only",
        type=Path,
        default=None,
        help="Historic replay audit mode: read-only G1 overlap audit of an existing JSONL (no GPU/writes).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path for --audit-only.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.audit_only is not None:
        report = audit_frozen_anchor_jsonl(args.audit_only, g1_path=args.g1_pack, include_item_ids=False)
        payload = json.dumps(report, indent=2) + "\n"
        if args.out is not None:
            args.out.write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
        return 0

    summary = generate_on_policy_anchor(
        data_dir=args.data_dir,
        base_model=args.base_model,
        base_revision=args.base_revision,
        template_path=args.chat_template,
        n_ultrachat=args.n_ultrachat,
        n_gsm8k=args.n_gsm8k,
        anchor_repeat=args.anchor_repeat,
        seed=args.seed,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        reasoning_effort=args.reasoning_effort,
        attn_implementation=args.attn_implementation,
        g1_pack=args.g1_pack,
        ultrachat_revision=args.ultrachat_revision,
        gsm8k_revision=args.gsm8k_revision,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
