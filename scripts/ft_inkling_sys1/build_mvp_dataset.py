"""Deterministic MVP dataset builder for Inkling-2-Mini System-1 typed decisions.

Reads ONLY LocalLLaMA/typed-decisions all/train parquet (Apache-2.0) to build case-disjoint
train_fit/dev_select/LOWO splits, Arm A/B JSONL files, and 0-overlap decontamination manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover - optional when passing --train-parquet or using local cache
    hf_hub_download = None

SCHEMA_VERSION = "halo-inkling-sys1-mvp-data-v1"
DATASET_REPO = "LocalLLaMA/typed-decisions"
DATASET_REVISION = "6e446bafd4e8031e7f60021dd79e49ab5cbb8fde"
TRAIN_FILE = "all/train-00000-of-00001.parquet"
TRAIN_SHA256 = "46a58d63edfd86e23229c78afe8b72307bb4ca9fb0e8df180cabb3c67ec9dcd5"
TEST_FILE = "all/test-00000-of-00001.parquet"
TEST_SHA256 = "4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c"
DATASET_LICENSE = "apache-2.0"

LETTERS = "ABCDEFGH"
DEFAULT_SEED = 20261211
DEFAULT_DEV_PER_WORKFLOW = 50
DEFAULT_REASONING_EFFORT = "none"
OVERLAP_NGRAM = 8
OVERLAP_DROP_JACCARD = 0.8
_WS_RE = re.compile(r"\s+")


class DecontaminationError(ValueError):
    """Raised when any train case matches or near-duplicates a held-out test case."""


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_train_parquet(train_parquet: Path | None = None) -> Path:
    """Locate the pinned train parquet on disk, in HF cache, or via huggingface_hub."""
    if train_parquet is not None:
        if not train_parquet.is_file():
            raise FileNotFoundError(f"Train parquet not found: {train_parquet}")
        return train_parquet

    cache_root = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
    repo_cache = cache_root / f"datasets--{DATASET_REPO.replace('/', '--')}"
    pinned_blob = repo_cache / "blobs" / TRAIN_SHA256
    if pinned_blob.is_file():
        return pinned_blob

    rev_path = repo_cache / "snapshots" / DATASET_REVISION / TRAIN_FILE
    if rev_path.is_file():
        return rev_path

    if hf_hub_download is not None:
        downloaded = hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=TRAIN_FILE,
            revision=DATASET_REVISION,
        )
        return Path(downloaded)

    raise FileNotFoundError(
        f"Could not resolve {DATASET_REPO} {TRAIN_FILE}@{DATASET_REVISION} locally and huggingface_hub is unavailable; "
        "pass --train-parquet."
    )


def load_parquet_cases(
    parquet_path: Path,
    *,
    expected_sha256: str | None = None,
    verify_sha: bool = True,
    forbid_test_rows: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Load typed-decisions cases from parquet with optional SHA verification and split guard."""
    actual_sha = sha256_file(parquet_path)
    if forbid_test_rows and actual_sha == TEST_SHA256:
        raise ValueError(f"Refusing to load pinned test parquet ({TEST_SHA256}) as training data: {parquet_path}")
    if verify_sha and expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"Pinned parquet SHA mismatch: expected {expected_sha256}, got {actual_sha}")

    table = pq.read_table(parquet_path)
    has_split_col = "split" in table.column_names
    cases: list[dict[str, Any]] = []
    for i in range(table.num_rows):
        split_val = str(table["split"][i].as_py()) if has_split_col else "train"
        if forbid_test_rows and split_val.lower() == "test":
            raise ValueError(f"Refusing test row {i} inside training input {parquet_path}")
        q_raw = str(table["questions"][i].as_py())
        g_raw = str(table["gold"][i].as_py())
        cases.append(
            {
                "id": str(table["id"][i].as_py()),
                "workflow": str(table["workflow"][i].as_py()),
                "split": split_val,
                "state_raw": str(table["state"][i].as_py()),
                "questions_raw": q_raw,
                "gold_raw": g_raw,
                "questions": json.loads(q_raw),
                "gold": json.loads(g_raw),
            }
        )
    return cases, actual_sha


def question_options(question: dict[str, Any]) -> list[tuple[str, str]]:
    """Derive canonical `(option_key, description)` pairs strictly from the input question schema (never reading gold)."""
    qtype = question["type"]
    criteria = question.get("criteria")
    if qtype == "choice":
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError(f"choice question missing dict criteria: {question!r}")
        return [(str(k), str(criteria[k])) for k in sorted(criteria.keys())]
    if qtype == "noul":
        defaults = {"false": "The statement is false.", "true": "The statement is true."}
        if isinstance(criteria, dict):
            return [(k, str(criteria.get(k, defaults[k]))) for k in ("false", "true")]
        return [(k, defaults[k]) for k in ("false", "true")]
    if qtype == "score":
        if not isinstance(criteria, list) or not criteria:
            raise ValueError(f"score question missing list criteria: {question!r}")
        return [(str(i), str(desc)) for i, desc in enumerate(criteria)]
    raise ValueError(f"Unsupported question type: {qtype!r}")


def build_logprob_prompt(workflow: str, state_json: str, qid: str, question: dict[str, Any]) -> tuple[str, list[str]]:
    """Format single-question logprob prompt matching `eval_typed_decisions_gemma.py` character-for-character."""
    opts = question_options(question)
    if len(opts) > len(LETTERS):
        raise ValueError(f"Too many options ({len(opts)}) for letter labels")
    opt_lines = [f"{LETTERS[i]}: {opt} — {desc}" for i, (opt, desc) in enumerate(opts)]
    valid_letters = LETTERS[: len(opts)]
    prompt = (
        f"Workflow: {workflow}\n"
        f"State:\n{state_json}\n\n"
        f"Question ({qid}, type={question['type']}): {question['instructions']}\n"
        "Options:\n"
        + "\n".join(opt_lines)
        + f"\n\nRespond with exactly one capital letter from [{', '.join(valid_letters)}] and nothing else."
    )
    return prompt, [opt for opt, _ in opts]


def build_json_case_prompt(workflow: str, state_json: str, questions: dict[str, dict[str, Any]]) -> str:
    """Format multi-question json_case prompt matching `eval_typed_decisions_gemma.py` character-for-character."""
    q_blocks = []
    qids = sorted(questions.keys())
    for qid in qids:
        q = questions[qid]
        opts = question_options(q)
        opt_lines = [f"  - {opt}: {desc}" for opt, desc in opts]
        q_blocks.append(f"{qid} (type={q['type']}): {q['instructions']}\n" + "\n".join(opt_lines))
    schema_hint = "{" + ",".join(f'"{qid}":{{"label":"<option>","confidence":0.5}}' for qid in qids) + "}"
    return (
        f"Workflow: {workflow}\n"
        f"State:\n{state_json}\n\n"
        "Answer all questions below in one minified JSON object with no prose, no markdown, and no code fence.\n"
        "For each question key, set `label` to one of its exact allowed option keys and `confidence` to a float "
        "in [0, 1] giving the probability that your label is correct.\n\n"
        "Questions:\n" + "\n\n".join(q_blocks) + f"\n\nRequired JSON shape:\n{schema_hint}"
    )


def normalize_gold_probs(gold_q: dict[str, Any], opts: Sequence[str]) -> list[float]:
    """Normalize gold option probabilities in canonical option order so `sum(probs) == 1.0` exactly."""
    raw_map = {str(k): v for k, v in gold_q["probabilities"].items()}
    if gold_q.get("type") == "noul":
        raw_map = {{"yes": "true", "no": "false"}.get(k, k): v for k, v in raw_map.items()}
    if set(raw_map.keys()) != set(opts):
        raise ValueError(f"Gold probability keys {sorted(raw_map)} do not match option keys {list(opts)}")

    raw = [float(raw_map[o]) for o in opts]
    if any(not math.isfinite(v) or v < 0.0 for v in raw):
        raise ValueError(f"Invalid gold probabilities (non-finite or negative): {raw!r}")
    total = sum(raw)
    if total <= 0.0:
        raise ValueError(f"Gold probabilities sum must be positive, got {total!r}")

    probs = [v / total for v in raw]
    max_val = max(probs)
    ties = [i for i, v in enumerate(probs) if v == max_val]
    for _ in range(4):
        diff = 1.0 - sum(probs)
        if diff == 0.0:
            break
        if diff > 0.0:
            probs[ties[0]] += diff
        else:
            probs[ties[-1]] = max(0.0, probs[ties[-1]] + diff)
    if sum(probs) != 1.0:
        raise ValueError(f"Failed exact IEEE-754 probability normalization: sum={sum(probs)!r}")
    if probs.index(max(probs)) != raw.index(max(raw)):
        raise ValueError("Normalization altered argmax tie-breaking order")
    return probs


def _deterministic_rank_key(seed: int, case_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}:{case_id}".encode()).hexdigest()
    return (digest, case_id)


def split_cases(
    cases: Sequence[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    dev_per_workflow: int = DEFAULT_DEV_PER_WORKFLOW,
    holdout_workflow: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Split train cases into deterministic, case-disjoint `train_fit`, `dev_select`, and optional `ood_holdout`."""
    if dev_per_workflow <= 0:
        raise ValueError(f"dev_per_workflow must be positive, got {dev_per_workflow}")

    seen_ids: set[str] = set()
    by_workflow: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        cid = case["id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate case id in train input: {cid!r}")
        seen_ids.add(cid)
        by_workflow[case["workflow"]].append(case)

    if holdout_workflow is not None and holdout_workflow not in by_workflow:
        raise ValueError(f"Unknown holdout_workflow {holdout_workflow!r}; available: {sorted(by_workflow)}")

    ood_holdout: list[dict[str, Any]] = []
    if holdout_workflow is not None:
        ood_holdout = sorted(by_workflow[holdout_workflow], key=lambda c: _deterministic_rank_key(seed, c["id"]))

    train_fit: list[dict[str, Any]] = []
    dev_select: list[dict[str, Any]] = []
    for wf in sorted(by_workflow):
        if wf == holdout_workflow:
            continue
        ranked = sorted(by_workflow[wf], key=lambda c: _deterministic_rank_key(seed, c["id"]))
        if len(ranked) <= dev_per_workflow:
            raise ValueError(
                f"Workflow {wf!r} has only {len(ranked)} cases, cannot hold out {dev_per_workflow} for dev_select"
            )
        dev_select.extend(ranked[:dev_per_workflow])
        train_fit.extend(ranked[dev_per_workflow:])

    train_fit.sort(key=lambda c: (c["workflow"], c["id"]))
    dev_select.sort(key=lambda c: (c["workflow"], c["id"]))
    ood_holdout.sort(key=lambda c: (c["workflow"], c["id"]))

    train_ids = {c["id"] for c in train_fit}
    dev_ids = {c["id"] for c in dev_select}
    ood_ids = {c["id"] for c in ood_holdout}
    if (train_ids & dev_ids) or (train_ids & ood_ids) or (dev_ids & ood_ids):
        raise AssertionError("Case-disjoint split invariant violated")

    return {"train_fit": train_fit, "dev_select": dev_select, "ood_holdout": ood_holdout}


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text.lower()).strip()


def _ngrams(norm_text: str, n: int = OVERLAP_NGRAM) -> set[str]:
    words = norm_text.split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def check_decontam_vs_test(
    train_cases: Sequence[dict[str, Any]],
    test_cases: Sequence[dict[str, Any]],
    *,
    fail_on_overlap: bool = True,
) -> dict[str, Any]:
    """Verify zero ID overlap, zero exact normalized state overlap, and zero 8-gram Jaccard >= 0.8 overlap."""
    train_ids = {c["id"] for c in train_cases}
    test_ids = {c["id"] for c in test_cases}
    id_overlap = sorted(train_ids & test_ids)

    train_norm_states = [_norm_text(c["state_raw"]) for c in train_cases]
    train_norm_set = set(train_norm_states)
    train_grams = [_ngrams(s) for s in train_norm_states]

    gram_index: dict[str, list[int]] = defaultdict(list)
    for idx, grams in enumerate(train_grams):
        for g in grams:
            gram_index[g].append(idx)

    exact_state_hits = 0
    near_hits = 0
    max_jaccard = 0.0
    for tc in test_cases:
        norm = _norm_text(tc["state_raw"])
        if norm in train_norm_set:
            exact_state_hits += 1
            max_jaccard = 1.0
            continue
        cg = _ngrams(norm)
        if not cg:
            continue
        candidates: set[int] = set()
        for g in cg:
            candidates.update(gram_index.get(g, ()))
        c_len = len(cg)
        hit_near = False
        for idx in candidates:
            tg = train_grams[idx]
            t_len = len(tg)
            if min(c_len, t_len) / max(c_len, t_len) < OVERLAP_DROP_JACCARD:
                continue
            inter = len(cg & tg)
            jacc = inter / (c_len + t_len - inter)
            max_jaccard = max(max_jaccard, jacc)
            if jacc >= OVERLAP_DROP_JACCARD:
                hit_near = True
                break
        if hit_near:
            near_hits += 1

    result = {
        "status": "passed",
        "train_cases_checked": len(train_cases),
        "test_cases_checked": len(test_cases),
        "exact_id_overlap": len(id_overlap),
        "exact_state_overlap": exact_state_hits,
        "near_overlap_8gram_jaccard_0_8": near_hits,
        "max_candidate_8gram_jaccard": round(max_jaccard, 6),
    }
    if id_overlap or exact_state_hits or near_hits:
        result["status"] = "failed"
        if fail_on_overlap:
            raise DecontaminationError(
                f"Decontamination gate failed: id_overlap={len(id_overlap)}, "
                f"exact_state_overlap={exact_state_hits}, near_overlap={near_hits}"
            )
    return result


def build_arm_rows(
    cases: Sequence[dict[str, Any]],
    *,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    conf_decimals: int = 6,
    json_case_repeat: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build aligned Arm A (naive SFT) and Arm B (option-KL) chat rows for a case split."""
    if conf_decimals < 1:
        raise ValueError(f"conf_decimals must be >= 1, got {conf_decimals}")
    if json_case_repeat < 1:
        raise ValueError(f"json_case_repeat must be >= 1, got {json_case_repeat}")
    arm_a: list[dict[str, Any]] = []
    arm_b: list[dict[str, Any]] = []
    by_kind: Counter[str] = Counter()
    by_workflow: Counter[str] = Counter()
    by_qtype: Counter[str] = Counter()

    for case in cases:
        cid = case["id"]
        wf = case["workflow"]
        state_raw = case["state_raw"]
        questions = case["questions"]
        gold = case["gold"]

        case_target: dict[str, dict[str, Any]] = {}
        for qid in sorted(questions.keys()):
            q = questions[qid]
            gq = gold[qid]
            if gq.get("type") != q.get("type"):
                raise ValueError(f"Question type mismatch for {cid}/{qid}: {q.get('type')} vs {gq.get('type')}")
            lp_prompt, opts = build_logprob_prompt(wf, state_raw, qid, q)
            gold_probs = normalize_gold_probs(gq, opts)
            best_idx = gold_probs.index(max(gold_probs))
            best_letter = LETTERS[best_idx]
            option_letters = list(LETTERS[: len(opts)])

            case_target[qid] = {
                "label": opts[best_idx],
                "confidence": round(gold_probs[best_idx], conf_decimals),
            }

            messages_lp = [
                {"role": "user", "content": lp_prompt},
                {"role": "assistant", "content": best_letter},
            ]
            base_lp = {
                "id": f"{cid}::logprob::{qid}",
                "case_id": cid,
                "workflow": wf,
                "row_kind": "logprob",
                "question_id": qid,
                "question_type": q["type"],
                "reasoning_effort": reasoning_effort,
                "messages": messages_lp,
            }
            arm_a.append(base_lp)
            arm_b.append({**base_lp, "option_letters": option_letters, "gold_probs": gold_probs})
            by_kind["logprob"] += 1
            by_workflow[wf] += 1
            by_qtype[q["type"]] += 1

        jc_prompt = build_json_case_prompt(wf, state_raw, questions)
        jc_target = json.dumps(case_target, separators=(",", ":"), ensure_ascii=False)
        messages_jc = [
            {"role": "user", "content": jc_prompt},
            {"role": "assistant", "content": jc_target},
        ]
        for rep in range(json_case_repeat):
            row_id = f"{cid}::json_case" if rep == 0 else f"{cid}::json_case::rep{rep}"
            base_jc = {
                "id": row_id,
                "case_id": cid,
                "workflow": wf,
                "row_kind": "json_case",
                "question_id": "__all__",
                "question_type": "case",
                "reasoning_effort": reasoning_effort,
                "messages": messages_jc,
            }
            arm_a.append(base_jc)
            arm_b.append({**base_jc, "option_letters": [], "gold_probs": []})
            by_kind["json_case"] += 1
            by_workflow[wf] += 1
            by_qtype["case"] += 1

    stats = {
        "total_rows": len(arm_a),
        "by_row_kind": dict(sorted(by_kind.items())),
        "by_workflow": dict(sorted(by_workflow.items())),
        "by_question_type": dict(sorted(by_qtype.items())),
    }
    return arm_a, arm_b, stats


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"sha256": sha256_file(path), "rows": len(rows), "bytes": path.stat().st_size}


def _write_cases_parquet(path: Path, cases: Sequence[dict[str, Any]], split_name: str) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "id": pa.array([c["id"] for c in cases], type=pa.string()),
            "workflow": pa.array([c["workflow"] for c in cases], type=pa.string()),
            "split": pa.array([split_name for _ in cases], type=pa.string()),
            "state": pa.array([c["state_raw"] for c in cases], type=pa.string()),
            "questions": pa.array(
                [c.get("questions_raw") or json.dumps(c["questions"], ensure_ascii=False) for c in cases],
                type=pa.string(),
            ),
            "gold": pa.array(
                [c.get("gold_raw") or json.dumps(c["gold"], ensure_ascii=False) for c in cases],
                type=pa.string(),
            ),
        }
    )
    pq.write_table(table, path)
    return {"sha256": sha256_file(path), "cases": len(cases), "bytes": path.stat().st_size}


def build_dataset(
    *,
    train_parquet: Path | None = None,
    test_parquet: Path | None = None,
    out_dir: Path = Path("data/ft_inkling_sys1"),
    seed: int = DEFAULT_SEED,
    dev_per_workflow: int = DEFAULT_DEV_PER_WORKFLOW,
    holdout_workflow: str | None = None,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    conf_decimals: int = 6,
    json_case_repeat: int = 1,
    skip_sha_check: bool = False,
) -> dict[str, Any]:
    """Run the deterministic dataset build pipeline and write JSONL/parquet outputs + split_manifest.json."""
    if conf_decimals < 1:
        raise ValueError(f"conf_decimals must be >= 1, got {conf_decimals}")
    if json_case_repeat < 1:
        raise ValueError(f"json_case_repeat must be >= 1, got {json_case_repeat}")
    resolved_train = resolve_train_parquet(train_parquet)
    all_cases, train_sha = load_parquet_cases(
        resolved_train,
        expected_sha256=TRAIN_SHA256,
        verify_sha=not skip_sha_check,
        forbid_test_rows=True,
    )

    splits = split_cases(
        all_cases,
        seed=seed,
        dev_per_workflow=dev_per_workflow,
        holdout_workflow=holdout_workflow,
    )

    if test_parquet is not None:
        test_cases, test_sha = load_parquet_cases(
            test_parquet,
            expected_sha256=TEST_SHA256,
            verify_sha=not skip_sha_check,
            forbid_test_rows=False,
        )
        decontam = check_decontam_vs_test(all_cases, test_cases, fail_on_overlap=True)
        decontam["test_parquet_sha256"] = test_sha
        decontam["test_file"] = TEST_FILE
    else:
        decontam = {
            "status": "not_run",
            "train_cases_checked": len(all_cases),
            "test_cases_checked": 0,
            "exact_id_overlap": 0,
            "exact_state_overlap": 0,
            "near_overlap_8gram_jaccard_0_8": 0,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    row_counts: dict[str, Any] = {}

    arm_a_tr, arm_b_tr, stats_tr = build_arm_rows(
        splits["train_fit"],
        reasoning_effort=reasoning_effort,
        conf_decimals=conf_decimals,
        json_case_repeat=json_case_repeat,
    )
    arm_a_dv, arm_b_dv, stats_dv = build_arm_rows(
        splits["dev_select"],
        reasoning_effort=reasoning_effort,
        conf_decimals=conf_decimals,
        json_case_repeat=1,
    )
    files["arm_a_train.jsonl"] = _write_jsonl(out_dir / "arm_a_train.jsonl", arm_a_tr)
    files["arm_b_train.jsonl"] = _write_jsonl(out_dir / "arm_b_train.jsonl", arm_b_tr)
    files["arm_a_dev.jsonl"] = _write_jsonl(out_dir / "arm_a_dev.jsonl", arm_a_dv)
    files["arm_b_dev.jsonl"] = _write_jsonl(out_dir / "arm_b_dev.jsonl", arm_b_dv)
    files["train_fit.parquet"] = _write_cases_parquet(out_dir / "train_fit.parquet", splits["train_fit"], "train_fit")
    files["dev_select.parquet"] = _write_cases_parquet(
        out_dir / "dev_select.parquet", splits["dev_select"], "dev_select"
    )
    row_counts["train_fit"] = stats_tr
    row_counts["dev_select"] = stats_dv

    if holdout_workflow is not None:
        arm_a_ood, arm_b_ood, stats_ood = build_arm_rows(
            splits["ood_holdout"],
            reasoning_effort=reasoning_effort,
            conf_decimals=conf_decimals,
            json_case_repeat=1,
        )
        files["arm_a_ood_holdout.jsonl"] = _write_jsonl(out_dir / "arm_a_ood_holdout.jsonl", arm_a_ood)
        files["arm_b_ood_holdout.jsonl"] = _write_jsonl(out_dir / "arm_b_ood_holdout.jsonl", arm_b_ood)
        files["ood_holdout.parquet"] = _write_cases_parquet(
            out_dir / "ood_holdout.parquet", splits["ood_holdout"], "ood_holdout"
        )
        row_counts["ood_holdout"] = stats_ood

    case_counts_by_workflow = {
        sp: dict(sorted(Counter(c["workflow"] for c in sc).items())) for sp, sc in splits.items() if sc
    }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "train_file": TRAIN_FILE,
        "train_parquet_sha256": train_sha,
        "dataset_license": DATASET_LICENSE,
        "seed": seed,
        "dev_per_workflow": dev_per_workflow,
        "holdout_workflow": holdout_workflow,
        "reasoning_effort": reasoning_effort,
        "conf_decimals": conf_decimals,
        "json_case_repeat": json_case_repeat,
        "disjointness_verified": True,
        "case_counts": {sp: len(sc) for sp, sc in splits.items()},
        "case_counts_by_workflow": case_counts_by_workflow,
        "row_counts": row_counts,
        "decontam_vs_test": decontam,
        "files": files,
    }
    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for the MVP dataset builder."""
    ap = argparse.ArgumentParser(description="Build deterministic Arm A/B datasets from LocalLLaMA/typed-decisions.")
    ap.add_argument(
        "--train-parquet", type=Path, default=None, help="Path to pinned all/train-00000-of-00001.parquet."
    )
    ap.add_argument(
        "--test-parquet",
        type=Path,
        default=None,
        help="Optional test parquet used ONLY for strict 0-overlap / 8-gram Jaccard >= 0.8 decontamination.",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("data/ft_inkling_sys1"))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--dev-per-workflow", type=int, default=DEFAULT_DEV_PER_WORKFLOW)
    ap.add_argument("--holdout-workflow", default=None, help="Optional workflow name for LOWO OOD validation.")
    ap.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    ap.add_argument("--conf-decimals", type=int, default=6)
    ap.add_argument("--json-case-repeat", type=int, default=1)
    ap.add_argument(
        "--skip-sha-check", action="store_true", help="Skip pinned SHA-256 check (for unit fixtures only)."
    )
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    manifest = build_dataset(
        train_parquet=args.train_parquet,
        test_parquet=args.test_parquet,
        out_dir=args.out_dir,
        seed=args.seed,
        dev_per_workflow=args.dev_per_workflow,
        holdout_workflow=args.holdout_workflow,
        reasoning_effort=args.reasoning_effort,
        conf_decimals=args.conf_decimals,
        json_case_repeat=args.json_case_repeat,
        skip_sha_check=args.skip_sha_check,
    )
    if not args.quiet:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
