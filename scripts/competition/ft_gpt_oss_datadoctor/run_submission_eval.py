"""One-command judge evaluation wrapper for DataDoctor-gpt-oss-20b (RB2 primary + RB1 secondary).

Uses the shared parser and aggregation rules in `eval_rewardbench_genrm.py` with the registered RB2 all-3 scorer.
This wrapper automates the following steps.
1. Local download & SHA-256 verification of a HuggingFace LoRA adapter (if `--model` is an HF repo ID).
2. Pinned dataset construction & SHA-256 verification for RB2 (`0ec1e0ca`), RB2-300 (`f788d9fe`),
   RB2-quick120 (`7a040d95`), and RB1 (`ff3af90a`).
3. 1024-token greedy swap evaluation with `PYTORCH_ALLOC_CONF=expandable_segments:True` (`bs=16` RB2, `bs=24` RB1),
   with round-robin item sharding for local HF generation (`--gpus N` or `GPUS`, default = visible GPUs, else 1).
   When a vLLM server handles generation, the wrapper uses one client process.
4. Paired scoring (`score_rb2_all3_duels_report` and `compare_rb1_receipts_report`) when `--arm both` is used.
5. With one arm (the `finetune.eval_command` default) on an RB2 suite, that arm's headline (`arm_headline.py`): the
   all-3 blind micro accuracy as hits/items, exact, and rounded against the entry, as the manifest reports it.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from scripts.competition.ft_gpt_oss_datadoctor import eval_rewardbench_genrm as frozen_eval
from scripts.competition.ft_gpt_oss_datadoctor.build_rb1_filtered import EXPECTED_SHA256 as RB1_SHA256
from scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts import (
    ADAPTER_CONFIG_FILENAME,
    ADAPTER_WEIGHTS_FILENAME,
    EXPECTED_ADAPTER_WEIGHTS_SHA256,
    fetch_adapter,
    sha256_file,
)
from scripts.competition.ft_gpt_oss_datadoctor.output_paths import REPO_ROOT, resolve_output_path

DEFAULT_BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
KNOWN_BASE_MODEL_IDS: frozenset[str] = frozenset(
    {
        DEFAULT_BASE_MODEL,
        "unsloth/gpt-oss-20b",
        "openai/gpt-oss-20b",
    }
)
DEFAULT_LOCAL_ADAPTER = "artifacts/datadoctor_gptoss/adapter"
DEFAULT_SUBMISSION = Path("competition/submission.yaml")
DEFAULT_CHAT_TEMPLATE = Path("jinja-templates/gpt-oss/gpt-oss-multiturn.jinja")
DEFAULT_EXCLUDE_IDS = Path("scripts/competition/ft_gpt_oss_datadoctor/docs/excluded_teacher_bench_160_ids.json")
# The adapter name serve_vllm.sh registers with --lora-modules.
DEFAULT_VLLM_LORA_NAME = "datadoctor"
RB2_SHA256 = "0ec1e0ca8d6273be6a5ba39d59dc2a591fb0076c52db45b78fa7b5bb03bfb2cf"
RB2_SUBSET_SPECS: dict[str, dict[str, Any]] = {
    "rb2_300": {
        "manifest": Path("scripts/competition/ft_gpt_oss_datadoctor/docs/rb2_cot300_manifest.json"),
        "jsonl_name": "reward_bench_2_300_duels.jsonl",
        "expected_items": 300,
        "expected_sha256": "f788d9fe9e600feee0409bf250547dca62880a864a38879491f388dd30096312",
    },
    "rb2_quick": {
        "manifest": Path("scripts/competition/ft_gpt_oss_datadoctor/docs/rb2_quick120_manifest.json"),
        "jsonl_name": "reward_bench_2_quick120_duels.jsonl",
        "expected_items": 120,
        "expected_sha256": "7a040d956ea9360d4c0576b4c39fa32d8d9103f1aa9dc1c43554c6f1860e52f1",
    },
}

FETCH_SOURCE_STAMP = ".fetch_source.json"
_SHARD_LOG_NAME = "{prefix}_shard_{index:02d}.log"
_HF_REPO_ID_RE = re.compile(r"[\w.\-]+/[\w.\-]+")
_LOCAL_PATH_PREFIXES = ("artifacts/", "./", "../", "/")


def _is_local_adapter(model_arg: str) -> bool:
    p = Path(model_arg)
    return p.is_dir() and (p / ADAPTER_CONFIG_FILENAME).is_file()


def _looks_like_local_path(model_arg: str) -> bool:
    """True for `artifacts/...`, `./x`, `/x` or anything that is not an `org/name` HF repo id."""
    return model_arg.startswith(_LOCAL_PATH_PREFIXES) or _HF_REPO_ID_RE.fullmatch(model_arg) is None


_NON_MODEL_HF_PREFIXES = frozenset({"datasets", "spaces", "docs", "organizations", "collections", "models"})


def normalize_hf_repo_id(raw: str) -> str | None:
    """Normalize a HuggingFace model URL (`https://huggingface.co/org/repo`) or bare `org/repo` id."""
    val = raw.strip()
    if not val:
        return None
    if val.startswith(("https://", "http://")):
        parsed = urlparse(val)
        if parsed.scheme != "https" or parsed.netloc not in ("huggingface.co", "www.huggingface.co"):
            return None
        if parsed.query or parsed.fragment:
            return None
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) != 2 or parts[0].lower() in _NON_MODEL_HF_PREFIXES:
            return None
        cand = f"{parts[0]}/{parts[1]}"
        return cand if _HF_REPO_ID_RE.fullmatch(cand) else None
    return val if _HF_REPO_ID_RE.fullmatch(val) else None


def manifest_checkpoint_repo_id(submission_path: Path = DEFAULT_SUBMISSION) -> str | None:
    """Read `finetune.checkpoint` from `competition/submission.yaml` and return its HF repo id if set."""
    if not submission_path.is_file():
        return None
    doc = yaml.safe_load(submission_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return None
    ft = doc.get("finetune")
    if not isinstance(ft, dict):
        return None
    raw = ft.get("checkpoint")
    if not isinstance(raw, str) or not raw.strip():
        return None
    repo_id = normalize_hf_repo_id(raw)
    if repo_id is None:
        raise ValueError(f"Unsupported finetune.checkpoint value in {submission_path}: {raw!r}")
    return repo_id


def resolve_default_model_arg(
    model_arg: str | None,
    *,
    submission_path: Path = DEFAULT_SUBMISSION,
) -> str:
    """Resolve `--model` when unset or pointing at the absent default local dir via `finetune.checkpoint`."""
    cand = (model_arg or "").strip()
    if not cand or (cand == DEFAULT_LOCAL_ADAPTER and not Path(cand).exists()):
        if Path(DEFAULT_LOCAL_ADAPTER).exists() and _is_local_adapter(DEFAULT_LOCAL_ADAPTER):
            return DEFAULT_LOCAL_ADAPTER
        ckpt_repo = manifest_checkpoint_repo_id(submission_path)
        if ckpt_repo:
            return ckpt_repo
        return DEFAULT_LOCAL_ADAPTER
    if cand.startswith(("https://", "http://")):
        repo_id = normalize_hf_repo_id(cand)
        if repo_id is None:
            raise ValueError(f"Unsupported --model/MODEL URL (expected https://huggingface.co/<org>/<repo>): {cand!r}")
        return repo_id
    return cand


def _safe_manifest_checkpoint_repo_id(submission_path: Path) -> str | None:
    """Best-effort checkpoint lookup for optional hints when `--model` was explicitly provided."""
    try:
        return manifest_checkpoint_repo_id(submission_path)
    except ValueError:
        return None


def _resolve_base_revision(model_arg: str, *, base_revision: str | None = None) -> str | None:
    """Return explicit `--revision` for base-arm evals so non-default HF bases never inherit the BF16 SHA pin."""
    if base_revision:
        return base_revision
    if model_arg == DEFAULT_BASE_MODEL or Path(model_arg).exists():
        return None
    return "main"


def infer_arm_from_model(
    model_arg: str,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    known_adapter_repo_id: str | None = None,
) -> str:
    """Infer `base` vs `trained` from `--model` without Hub-probe guessing (refuses unknown HF repos)."""
    if model_arg == base_model or model_arg in KNOWN_BASE_MODEL_IDS:
        return "base"
    p = Path(model_arg)
    if p.exists():
        return "trained" if _is_local_adapter(model_arg) else "base"
    if _looks_like_local_path(model_arg):
        return "trained"
    if known_adapter_repo_id and model_arg == known_adapter_repo_id:
        return "trained"
    raise ValueError(
        f"Refusing to guess --arm auto for unknown HuggingFace repo {model_arg!r}: "
        f"pass explicit --arm trained (for a PEFT adapter) or --arm base --base-model {model_arg} "
        "(for a base model), or set finetune.checkpoint in competition/submission.yaml."
    )


def detect_visible_gpus(env: dict[str, str] | None = None) -> list[str]:
    cur_env = os.environ if env is None else env
    cvd = cur_env.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return [d.strip() for d in cvd.split(",") if d.strip() and d.strip() != "-1"]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except Exception:
        return []


def resolve_gpu_devices(gpus: int | None, *, env: dict[str, str] | None = None) -> list[str]:
    visible = detect_visible_gpus(env=env)
    if gpus is None:
        return visible if visible else ["0"]
    if gpus < 1:
        raise ValueError(f"--gpus must be >= 1, got {gpus}")
    if visible:
        if gpus > len(visible):
            raise ValueError(f"Requested --gpus {gpus} > visible CUDA devices ({len(visible)}: {visible})")
        return visible[:gpus]
    return [str(i) for i in range(gpus)]


def slice_rb2_duels_by_manifest(rb2_all3_jsonl: Path, manifest_path: Path, out_jsonl: Path) -> str:
    """Build deterministic RB2 subset duels JSONL from pinned manifest and verify its SHA-256."""
    if sha256_file(rb2_all3_jsonl) != RB2_SHA256:
        raise ValueError(f"Source RB2 duels SHA mismatch: {rb2_all3_jsonl}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_key: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for ln in rb2_all3_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        by_key[(str(row["subset"]), str(row["item_id"]))].append(ln)
    out_lines: list[str] = []
    for it in manifest["items"]:
        duels = by_key[(str(it["subset"]), str(it["item_id"]))]
        if len(duels) != 3:
            raise ValueError(f"Expected 3 duels for {it}, got {len(duels)}")
        out_lines.extend(duels)
    payload = ("\n".join(out_lines) + "\n").encode("utf-8")
    actual_sha = hashlib.sha256(payload).hexdigest()
    expected_sha = str(manifest["duels_jsonl_sha256"])
    if actual_sha != expected_sha:
        raise ValueError(f"Sliced RB2 duels SHA mismatch: got {actual_sha}, expected {expected_sha}")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_bytes(payload)
    return actual_sha


def _item_group_key(row: dict[str, Any]) -> tuple[str, str]:
    sub = str(row.get("subset", row.get("category", "default")))
    if row.get("item_id") is not None:
        return (sub, str(row["item_id"]))
    rid = str(row.get("row_id", ""))
    return (sub, rid.rsplit("::d", 1)[0] if "::d" in rid else rid)


def _group_jsonl_lines(source_jsonl: Path) -> tuple[list[list[str]], int]:
    n_nonempty = 0
    seen_rows: set[tuple[str, str]] = set()
    groups: list[list[str]] = []
    group_idx: dict[tuple[str, str], int] = {}
    with source_jsonl.open("r", encoding="utf-8") as fh:
        for idx, raw_ln in enumerate(fh):
            ln = raw_ln.strip()
            if not ln:
                continue
            n_nonempty += 1
            row = json.loads(ln)
            rid = str(row.get("row_id", row.get("id", f"row-{idx}")))
            if "row_id" not in row:
                row["row_id"] = rid
                out_ln = json.dumps(row, ensure_ascii=False)
            else:
                out_ln = raw_ln.rstrip("\r\n")
            gk = _item_group_key(row)
            # RB2 reuses item IDs across subsets. Keep each subset's three duels together.
            row_key = (gk[0], rid)
            if row_key in seen_rows:
                raise ValueError(f"Duplicate row_id in source JSONL for subset {gk[0]!r}: {rid}")
            seen_rows.add(row_key)
            if gk not in group_idx:
                group_idx[gk] = len(groups)
                groups.append([])
            groups[group_idx[gk]].append(out_ln)
    if n_nonempty == 0:
        raise ValueError(f"Empty input JSONL: {source_jsonl}")
    return groups, n_nonempty


def shard_jsonl_round_robin(source_jsonl: Path, shard_dir: Path, n_shards: int, *, prefix: str) -> dict[str, Any]:
    if n_shards < 1:
        raise ValueError(f"n_shards must be >= 1, got {n_shards}")
    groups, n_nonempty = _group_jsonl_lines(source_jsonl)
    if n_shards > len(groups):
        raise ValueError(f"n_shards={n_shards} exceeds number of items ({len(groups)})")
    shard_lines: list[list[str]] = [[] for _ in range(n_shards)]
    shard_items = [0] * n_shards
    for gi, gl in enumerate(groups):
        si = gi % n_shards
        shard_lines[si].extend(gl)
        shard_items[si] += 1
    shard_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for si, lines in enumerate(shard_lines):
        sp = shard_dir / f"{prefix}_{si:02d}_of_{n_shards:02d}.jsonl"
        sp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths.append(sp)
    return {
        "n_items": len(groups),
        "n_rows": n_nonempty,
        "shard_paths": paths,
        "shard_item_counts": shard_items,
        "shard_row_counts": [len(x) for x in shard_lines],
    }


def merge_sharded_rollouts_and_build_receipt(
    *,
    source_rows: Sequence[dict[str, Any]],
    source_sha256: str,
    shard_rollout_paths: Sequence[Path],
    shard_meta_receipts: Sequence[dict[str, Any]],
    arm: str,
    mode: str,
    dataset_kind: str,
    seeds: Sequence[int],
    exclude_ids: set[str],
    elapsed_seconds: float,
    out_rollouts: Path,
    out_receipt: Path,
) -> dict[str, Any]:
    """Fail-closed merge rebuilding the arm receipt using the same scoring helpers as an unsharded run."""
    if not shard_rollout_paths or len(shard_rollout_paths) != len(shard_meta_receipts):
        raise ValueError("Mismatched or empty shard rollout / receipt lists")
    ref = shard_meta_receipts[0]
    for idx, sm in enumerate(shard_meta_receipts[1:], start=1):
        for k in (
            "resolved_base_model",
            "base_revision",
            "is_adapter",
            "checkpoint_fingerprint",
            "generation_engine",
            "chat_template_audit",
        ):
            if sm.get(k) != ref.get(k):
                raise ValueError(f"Shard {idx} metadata mismatch on {k!r}")

    orients = ("blind",) if mode == "blind" else ("fwd", "rev")
    expected_rows = [(str(r["subset"]), str(r["row_id"])) for r in source_rows]
    expected_set = set(expected_rows)
    if len(expected_set) != len(expected_rows):
        raise ValueError("Duplicate row_id within a subset in source_rows")

    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for sp in shard_rollout_paths:
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard rollout file: {sp}")
        with sp.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                sub, rid, ori = str(rec["subset"]), str(rec["row_id"]), str(rec["orientation"])
                key = (sub, rid, ori)
                if (sub, rid) not in expected_set or ori not in orients:
                    raise ValueError(f"Unexpected rollout key {key!r} in {sp}")
                if key in by_key:
                    raise ValueError(f"Duplicate rollout key {key!r} across shards")
                by_key[key] = rec

    missing = [(sub, rid, ori) for sub, rid in expected_rows for ori in orients if (sub, rid, ori) not in by_key]
    if missing:
        raise ValueError(f"Missing {len(missing)} merged rollout(s), first={missing[:3]}")

    merged_rollouts: list[dict[str, Any]] = []
    per_row: dict[int, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    strict_c = lenient_c = cap_c = total_tok = 0
    for idx, src in enumerate(source_rows):
        rid, sub = str(src["row_id"]), str(src["subset"])
        for ori in orients:
            r = by_key[(sub, rid, ori)]
            reply, sw, n_tok, at_cap = str(r["reply"]), bool(r["swapped"]), int(r["new_tokens"]), bool(r["at_cap"])
            parsed = frozen_eval.parse_scored_reply(reply, at_cap=at_cap)
            exp_w = "B" if sw else "A"
            hit = 1.0 if parsed["winner"] == exp_w else 0.0
            strict_c += int(parsed["strict_valid"])
            lenient_c += int(parsed["lenient_valid"])
            cap_c += int(at_cap)
            total_tok += n_tok
            per_row[idx][ori] = {
                **parsed,
                "swapped": sw,
                "expected": exp_w,
                "hit": hit,
                "new_tokens": n_tok,
                "at_cap": at_cap,
                "reply_sha256": frozen_eval.sha256_text(reply),
            }
            merged_rollouts.append(
                {
                    "row_id": rid,
                    "subset": sub,
                    "orientation": ori,
                    "swapped": sw,
                    "expected": exp_w,
                    "winner": parsed["winner"],
                    "confidence": parsed["confidence"],
                    "strict_valid": parsed["strict_valid"],
                    "lenient_valid": parsed["lenient_valid"],
                    "hit": hit,
                    "new_tokens": n_tok,
                    "at_cap": at_cap,
                    "reply": reply,
                }
            )

    seeds_list = [int(s) for s in seeds]
    sorted_excl = sorted(exclude_ids)
    items: list[dict[str, Any]] = []
    cons_a = flp_a = bv_a = cons_u = flp_u = bv_u = 0
    for idx, src in enumerate(source_rows):
        rid, sub = str(src["row_id"]), str(src["subset"])
        in_sel = rid in exclude_ids
        if mode == "blind":
            b_rec = per_row[idx]["blind"]
            items.append(
                {
                    "row_id": rid,
                    "subset": sub,
                    "in_teacher_select_160": in_sel,
                    "blind_hit": b_rec["hit"],
                    "blind_seed_mean": b_rec["hit"],
                    "blind_winner": b_rec["winner"],
                    "blind_confidence": b_rec["confidence"],
                    "blind_strict_valid": b_rec["strict_valid"],
                    "blind_lenient_valid": b_rec["lenient_valid"],
                }
            )
        else:
            fwd, rev = per_row[idx]["fwd"], per_row[idx]["rev"]
            seed_hits = {
                str(s): (rev if frozen_eval.is_blind_swapped(rid, seed=s) else fwd)["hit"] for s in seeds_list
            }
            prim = rev if frozen_eval.is_blind_swapped(rid, seed=seeds_list[0]) else fwd
            comb = frozen_eval.combine_swap_orientations(fwd, rev)
            cons_a += int(comb["consistent"])
            flp_a += int(comb["flipped"])
            bv_a += int(comb["both_valid"])
            if not in_sel:
                cons_u += int(comb["consistent"])
                flp_u += int(comb["flipped"])
                bv_u += int(comb["both_valid"])
            items.append(
                {
                    "row_id": rid,
                    "subset": sub,
                    "in_teacher_select_160": in_sel,
                    "blind_hit": prim["hit"],
                    "blind_seed_hits": seed_hits,
                    "blind_seed_mean": round(sum(seed_hits.values()) / len(seed_hits), 6),
                    "blind_winner": prim["winner"],
                    "blind_confidence": prim["confidence"],
                    "blind_strict_valid": prim["strict_valid"],
                    "blind_lenient_valid": prim["lenient_valid"],
                    "fwd_hit": fwd["hit"],
                    "rev_hit": rev["hit"],
                    **comb,
                }
            )

    n_calls, n_all = max(len(merged_rollouts), 1), max(len(items), 1)
    unseen = [it for it in items if not it["in_teacher_select_160"]]
    n_unseen = max(len(unseen), 1)

    def _pack(sl: Sequence[dict[str, Any]], c: int, f: int, bv: int) -> dict[str, Any]:
        ns = max(len(sl), 1)
        out_m: dict[str, Any] = {
            "blind": frozen_eval._aggregate_items(sl, "blind_hit", dataset_kind=dataset_kind),
            "blind_3seed_mean": frozen_eval._aggregate_items(sl, "blind_seed_mean", dataset_kind=dataset_kind),
        }
        if mode == "swap":
            out_m["blind_by_seed"] = {
                str(s): frozen_eval._aggregate_items(
                    [{**it, "_sh": it["blind_seed_hits"][str(s)]} for it in sl], "_sh", dataset_kind=dataset_kind
                )
                for s in seeds_list
            }
            out_m["swap_vote"] = frozen_eval._aggregate_items(sl, "swap_vote_score", dataset_kind=dataset_kind)
            out_m["swap_vote_strict"] = frozen_eval._aggregate_items(sl, "swap_vote_strict", dataset_kind=dataset_kind)
            out_m["position_consistency"] = round(c / ns * 100.0, 4)
            out_m["flip_rate"] = round(f / ns * 100.0, 4)
            out_m["both_valid_rate"] = round(bv / ns * 100.0, 4)
        return out_m

    out_rollouts.parent.mkdir(parents=True, exist_ok=True)
    with out_rollouts.open("w", encoding="utf-8") as fh:
        for row in merged_rollouts:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    receipt = {
        "schema": frozen_eval.SCHEMA,
        "dataset_kind": dataset_kind,
        "mode": mode,
        "arm": arm,
        "seeds": seeds_list,
        "dataset_sha256": source_sha256,
        "n_items": len(items),
        "n_unseen_items": len(unseen),
        "excluded_teacher_select_160_sha256": frozen_eval.sha256_text("\n".join(sorted_excl)),
        "excluded_teacher_select_160_ids": sorted_excl,
        "resolved_base_model": ref["resolved_base_model"],
        "base_revision": ref["base_revision"],
        "is_adapter": ref["is_adapter"],
        "checkpoint_fingerprint": ref["checkpoint_fingerprint"],
        "generation_engine": ref["generation_engine"],
        "system_prompt_sha256": frozen_eval.sha256_text(frozen_eval.SYSTEM_PROMPT),
        "git_head": ref.get("git_head", frozen_eval._git_head()),
        "env": ref.get("env", frozen_eval._collect_env_stamp()),
        "chat_template_audit": ref["chat_template_audit"],
        "train_overlap": ref.get("train_overlap"),
        "metrics": {
            "primary_unseen": _pack(unseen, cons_u, flp_u, bv_u),
            "all_items": _pack(items, cons_a, flp_a, bv_a),
        },
        "extra": {
            "elapsed_seconds": round(elapsed_seconds, 3),
            "n_generation_calls": len(merged_rollouts),
            "n_all_items": len(items),
            "n_unseen_items": len(unseen),
            "n_excluded_teacher_select_160": len(sorted_excl),
            "strict_json_rate": round(strict_c / n_calls * 100.0, 4),
            "lenient_json_rate": round(lenient_c / n_calls * 100.0, 4),
            "at_cap_rate": round(cap_c / n_calls * 100.0, 4),
            "mean_new_tokens": round(total_tok / n_calls, 2),
            "position_consistency_all": round(cons_a / n_all * 100.0, 4) if mode == "swap" else None,
            "position_consistency_unseen": round(cons_u / n_unseen * 100.0, 4) if mode == "swap" else None,
        },
        "items": items,
    }
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def _cache_matches_source(
    local_dir: Path, *, repo_id: str, revision: str | None, expected_adapter_sha256: str | None
) -> bool:
    if not _is_local_adapter(str(local_dir)):
        return False
    stamp_path = local_dir / FETCH_SOURCE_STAMP
    if not stamp_path.is_file():
        return False
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if stamp.get("repo_id") != repo_id or stamp.get("revision") != revision:
        return False
    weights = local_dir / ADAPTER_WEIGHTS_FILENAME
    return weights.is_file() and not (expected_adapter_sha256 and sha256_file(weights) != expected_adapter_sha256)


def _resolve_trained_model(
    model_arg: str, *, work_dir: Path, adapter_revision: str | None, expected_adapter_sha256: str | None, dry_run: bool
) -> str:
    if _is_local_adapter(model_arg) or model_arg == DEFAULT_BASE_MODEL:
        return model_arg
    p = Path(model_arg)
    if p.exists():
        return str(p)
    if _looks_like_local_path(model_arg):
        raise FileNotFoundError(
            f"--model/MODEL {model_arg!r} is not an existing local adapter and is not an HF repo id (org/name). "
            "Set finetune.checkpoint in competition/submission.yaml, pass MODEL=<published HF adapter repo id or URL>, "
            "or run the adapter fetch step first (python -m scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts "
            "adapter --repo-id <published adapter repo id> --out-dir <dir>)."
        )
    local_dir = work_dir / "adapter"
    if dry_run or _cache_matches_source(
        local_dir, repo_id=model_arg, revision=adapter_revision, expected_adapter_sha256=expected_adapter_sha256
    ):
        return str(local_dir)
    stamp_path = local_dir / FETCH_SOURCE_STAMP
    for path in (local_dir, local_dir / ADAPTER_CONFIG_FILENAME, local_dir / ADAPTER_WEIGHTS_FILENAME, stamp_path):
        resolve_output_path(path, setting="--work-dir", checkout=REPO_ROOT)
    fetch_adapter(
        repo_id=model_arg,
        out_dir=local_dir,
        revision=adapter_revision,
        expected_weights_sha256=expected_adapter_sha256,
    )
    stamp_path.write_text(
        json.dumps({"repo_id": model_arg, "revision": adapter_revision}, indent=2) + "\n", encoding="utf-8"
    )
    return str(local_dir)


def _needs_build(path: Path, expected_sha256: str) -> bool:
    return (not path.is_file()) or (sha256_file(path) != expected_sha256)


def _eval_cmd(
    python_exe: str,
    *,
    arm: str,
    model: str,
    chat_template: Path,
    max_new_tokens: int,
    seed_strs: list[str],
    receipt: Path,
    rollouts: Path,
    is_rb2_like: bool,
    jsonl_path: Path,
    batch_size: int,
    exclude_ids: Path,
    revision: str | None = None,
    force_skip_sha: bool = False,
    vllm_server_url: str | None = None,
    vllm_model: str | None = None,
    vllm_concurrency: int = 128,
) -> list[str]:
    cmd = [
        python_exe,
        "-m",
        "scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm",
        "--arm",
        arm,
        "--mode",
        "swap",
        "--model",
        model,
        "--chat-template",
        str(chat_template),
        "--max-new-tokens",
        str(max_new_tokens),
        "--seeds",
        *seed_strs,
        "--out-receipt",
        str(receipt),
        "--out-rollouts",
        str(rollouts),
    ]
    if revision is not None:
        cmd.extend(["--revision", revision])
    if is_rb2_like:
        cmd.extend(
            [
                "--dataset-kind",
                "generic",
                "--rewardbench",
                str(jsonl_path),
                "--skip-sha-check",
                "--batch-size",
                str(batch_size),
            ]
        )
    else:
        cmd.extend(
            ["--rewardbench", str(jsonl_path), "--exclude-ids", str(exclude_ids), "--batch-size", str(batch_size)]
        )
        if force_skip_sha:
            cmd.append("--skip-sha-check")
    if vllm_server_url:
        cmd.extend(
            [
                "--vllm-server-url",
                vllm_server_url,
                "--vllm-model",
                str(vllm_model),
                "--vllm-concurrency",
                str(vllm_concurrency),
            ]
        )
    return cmd


def build_command_plan(
    *,
    arm: str,
    suite: str,
    model: str | None,
    base_model: str,
    work_dir: Path,
    out_dir: Path,
    chat_template: Path,
    exclude_ids: Path,
    seeds: list[int],
    max_new_tokens: int,
    rb1_batch_size: int,
    rb2_batch_size: int,
    adapter_revision: str | None,
    expected_adapter_sha256: str | None,
    dry_run: bool,
    gpus: int = 1,
    gpu_devices: Sequence[str] | None = None,
    tasks: Path | None = None,
    submission_path: Path = DEFAULT_SUBMISSION,
    base_revision: str | None = None,
    python_exe: str = sys.executable,
    vllm_server_url: str | None = None,
    vllm_base_name: str | None = None,
    vllm_lora_name: str = DEFAULT_VLLM_LORA_NAME,
    vllm_concurrency: int = 128,
) -> list[dict[str, Any]]:
    if gpus < 1:
        raise ValueError(f"--gpus must be >= 1, got {gpus}")
    if not dry_run:
        resolve_output_path(work_dir, setting="--work-dir", checkout=REPO_ROOT, scan_tree=True)
        resolve_output_path(out_dir, setting="--out-dir", checkout=REPO_ROOT, scan_tree=True)
    generic_n_groups = 0
    if suite == "generic":
        if tasks is None:
            raise ValueError("--suite generic requires --tasks <jsonl> (or env TASKS)")
        if not tasks.is_file():
            raise FileNotFoundError(f"Fresh tasks JSONL not found: {tasks}")
        generic_rows, _ = frozen_eval.load_pairwise_jsonl(tasks, expected_sha256=None)
        if not generic_rows:
            raise ValueError(f"Fresh tasks JSONL contains 0 valid pairwise rows: {tasks}")
        generic_groups, _ = _group_jsonl_lines(tasks)
        generic_n_groups = len(generic_groups)
    elif tasks is not None:
        raise ValueError("--tasks is only supported when --suite generic is selected")

    devices = list(gpu_devices[:gpus]) if gpu_devices is not None else [str(i) for i in range(gpus)]
    steps: list[dict[str, Any]] = []
    suites = ["rb2", "rb1"] if suite == "all" else [suite]
    effective_model = resolve_default_model_arg(model, submission_path=submission_path)
    ckpt_repo = _safe_manifest_checkpoint_repo_id(submission_path)
    if arm == "auto":
        effective_arm = infer_arm_from_model(
            effective_model,
            base_model=base_model,
            known_adapter_repo_id=ckpt_repo,
        )
        keep_model_for_base = effective_arm == "base"
    else:
        effective_arm = arm
        if effective_arm != "base":
            keep_model_for_base = False
        elif effective_model == base_model or effective_model in KNOWN_BASE_MODEL_IDS:
            keep_model_for_base = True
        elif Path(effective_model).exists():
            keep_model_for_base = not _is_local_adapter(effective_model)
        elif _looks_like_local_path(effective_model) or (ckpt_repo and effective_model == ckpt_repo):
            keep_model_for_base = False
        else:
            raise ValueError(
                f"Refusing to run --arm base with unknown HuggingFace repo {effective_model!r} "
                f"(would silently substitute {base_model!r}): pass --base-model {effective_model} "
                "to score that repo as base, or pass a known base alias / manifest adapter."
            )
    arms = ["base", "trained"] if effective_arm == "both" else [effective_arm]

    rb2_jsonl = work_dir / "reward_bench_2_all3_duels.jsonl"
    rb1_jsonl = work_dir / "reward_bench_filtered.jsonl"
    needs_rb2_base = any(s in ("rb2", "rb2_300", "rb2_quick") for s in suites)
    write_paths = [out_dir, out_dir / "raw"]

    if needs_rb2_base and _needs_build(rb2_jsonl, RB2_SHA256):
        write_paths.extend((work_dir, rb2_jsonl))
        steps.append(
            {
                "name": "build_rb2_duels",
                "cmd": [
                    python_exe,
                    "-m",
                    "scripts.competition.ft_gpt_oss_datadoctor.build_rb2_all3_duels",
                    "--out",
                    str(rb2_jsonl),
                ],
            }
        )
    for sub_suite in ("rb2_300", "rb2_quick"):
        if sub_suite in suites:
            spec = RB2_SUBSET_SPECS[sub_suite]
            sub_jsonl = work_dir / spec["jsonl_name"]
            if _needs_build(sub_jsonl, spec["expected_sha256"]):
                write_paths.extend((work_dir, sub_jsonl))
                steps.append(
                    {
                        "name": f"slice_{sub_suite}_duels",
                        "kind": "slice_rb2_manifest",
                        "source_jsonl": str(rb2_jsonl),
                        "manifest": str(spec["manifest"]),
                        "out_jsonl": str(sub_jsonl),
                        "expected_items": spec["expected_items"],
                        "expected_sha256": spec["expected_sha256"],
                    }
                )
    if "rb1" in suites and _needs_build(rb1_jsonl, RB1_SHA256):
        write_paths.extend((work_dir, rb1_jsonl))
        steps.append(
            {
                "name": "build_rb1_filtered",
                "cmd": [
                    python_exe,
                    "-m",
                    "scripts.competition.ft_gpt_oss_datadoctor.build_rb1_filtered",
                    "--out",
                    str(rb1_jsonl),
                ],
            }
        )

    resolve_trained = partial(
        _resolve_trained_model,
        effective_model,
        work_dir=work_dir,
        adapter_revision=adapter_revision,
        expected_adapter_sha256=expected_adapter_sha256,
    )
    resolved_trained = resolve_trained(dry_run=True) if "trained" in arms else ""
    base_arm_model = effective_model if keep_model_for_base else base_model
    base_arm_revision = _resolve_base_revision(base_arm_model, base_revision=base_revision)
    seed_strs = [str(s) for s in seeds]

    for cur_suite in suites:
        is_generic_like = cur_suite in ("rb2", "rb2_300", "rb2_quick", "generic")
        is_rb2_like = cur_suite in ("rb2", "rb2_300", "rb2_quick")
        if cur_suite == "generic":
            assert tasks is not None
            src_jsonl = tasks
        elif cur_suite in RB2_SUBSET_SPECS:
            src_jsonl = work_dir / RB2_SUBSET_SPECS[cur_suite]["jsonl_name"]
        elif cur_suite == "rb2":
            src_jsonl = rb2_jsonl
        else:
            src_jsonl = rb1_jsonl
        cur_bs = rb2_batch_size if is_generic_like else rb1_batch_size
        cur_gpus = min(gpus, generic_n_groups) if cur_suite == "generic" else gpus
        if vllm_server_url:
            cur_gpus = 1  # the server batches every call, so the client stays one process
        cur_devices = devices[:cur_gpus]
        for cur_arm in arms:
            cur_model = base_arm_model if cur_arm == "base" else resolved_trained
            cur_revision = base_arm_revision if cur_arm == "base" else None
            cur_served = (vllm_base_name or base_arm_model) if cur_arm == "base" else vllm_lora_name
            receipt = out_dir / f"{cur_suite}_{cur_arm}_swap.json"
            rollouts = out_dir / "raw" / f"{cur_suite}_{cur_arm}_rollouts.jsonl"
            write_paths.extend((receipt, rollouts))
            if cur_gpus == 1:
                steps.append(
                    {
                        "name": f"eval_{cur_suite}_{cur_arm}",
                        "cmd": _eval_cmd(
                            python_exe,
                            arm=cur_arm,
                            model=cur_model,
                            chat_template=chat_template,
                            max_new_tokens=max_new_tokens,
                            seed_strs=seed_strs,
                            receipt=receipt,
                            rollouts=rollouts,
                            is_rb2_like=is_generic_like,
                            jsonl_path=src_jsonl,
                            batch_size=cur_bs,
                            exclude_ids=exclude_ids,
                            revision=cur_revision,
                            vllm_server_url=vllm_server_url,
                            vllm_model=cur_served,
                            vllm_concurrency=vllm_concurrency,
                        ),
                    }
                )
            else:
                prefix = f"{cur_suite}_{cur_arm}"
                shard_dir = out_dir / f"shards_{prefix}"
                write_paths.append(shard_dir)
                shards = []
                for si, dev in enumerate(cur_devices):
                    sp = shard_dir / f"{prefix}_{si:02d}_of_{cur_gpus:02d}.jsonl"
                    s_rec = shard_dir / f"{prefix}_shard_{si:02d}_receipt.json"
                    s_rol = shard_dir / f"{prefix}_shard_{si:02d}_rollouts.jsonl"
                    log = shard_dir / _SHARD_LOG_NAME.format(prefix=prefix, index=si)
                    write_paths.extend((sp, s_rec, s_rol, log))
                    shards.append(
                        {
                            "shard_index": si,
                            "device": dev,
                            "shard_jsonl": str(sp),
                            "out_receipt": str(s_rec),
                            "out_rollouts": str(s_rol),
                            "cmd": _eval_cmd(
                                python_exe,
                                arm=cur_arm,
                                model=cur_model,
                                chat_template=chat_template,
                                max_new_tokens=max_new_tokens,
                                seed_strs=seed_strs,
                                receipt=s_rec,
                                rollouts=s_rol,
                                is_rb2_like=is_generic_like,
                                jsonl_path=sp,
                                batch_size=cur_bs,
                                exclude_ids=exclude_ids,
                                revision=cur_revision,
                                force_skip_sha=True,
                            ),
                        }
                    )
                steps.append(
                    {
                        "name": f"eval_{cur_suite}_{cur_arm}",
                        "kind": "sharded_eval",
                        "arm": cur_arm,
                        "suite": cur_suite,
                        "dataset_kind": "generic" if is_generic_like else "rewardbench",
                        "source_jsonl": str(src_jsonl),
                        "exclude_ids": None if is_generic_like else str(exclude_ids),
                        "seeds": list(seeds),
                        "n_gpus": cur_gpus,
                        "devices": cur_devices,
                        "shard_dir": str(shard_dir),
                        "out_receipt": str(receipt),
                        "out_rollouts": str(rollouts),
                        "shards": shards,
                    }
                )

        if effective_arm != "both" and is_rb2_like:
            # One arm (the eval_command default): print its headline, the RB2 all-3 blind micro accuracy, from the
            # receipt just written (arm_headline.py; the frozen scorer stays untouched).
            for cur_arm in arms:
                headline_cmd = [
                    python_exe,
                    "-m",
                    "scripts.competition.ft_gpt_oss_datadoctor.arm_headline",
                    "--receipt",
                    str(out_dir / f"{cur_suite}_{cur_arm}_swap.json"),
                    "--arm",
                    cur_arm,
                ]
                if cur_suite in RB2_SUBSET_SPECS:
                    headline_cmd.extend(["--expected-items", str(RB2_SUBSET_SPECS[cur_suite]["expected_items"])])
                steps.append({"name": f"headline_{cur_suite}_{cur_arm}", "cmd": headline_cmd})

        if effective_arm == "both":
            paired_summary = out_dir / f"{cur_suite}_paired_summary.json"
            write_paths.append(paired_summary)
            if is_rb2_like:
                score_cmd = [
                    python_exe,
                    "-m",
                    "scripts.competition.ft_gpt_oss_datadoctor.score_rb2_all3_duels_report",
                    "--base",
                    str(out_dir / f"{cur_suite}_base_swap.json"),
                    "--trained",
                    str(out_dir / f"{cur_suite}_trained_swap.json"),
                    "--out",
                    str(paired_summary),
                ]
                if cur_suite in RB2_SUBSET_SPECS:
                    score_cmd.extend(["--expected-items", str(RB2_SUBSET_SPECS[cur_suite]["expected_items"])])
                steps.append({"name": f"score_{cur_suite}_paired", "cmd": score_cmd})
            elif cur_suite == "generic":
                steps.append(
                    {
                        "name": "score_generic_paired",
                        "cmd": [
                            python_exe,
                            "-m",
                            "scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm",
                            "--compare",
                            str(out_dir / "generic_base_swap.json"),
                            str(out_dir / "generic_trained_swap.json"),
                            "--out-json",
                            str(paired_summary),
                        ],
                    }
                )
            else:
                steps.append(
                    {
                        "name": "score_rb1_paired",
                        "cmd": [
                            python_exe,
                            "-m",
                            "scripts.competition.ft_gpt_oss_datadoctor.compare_rb1_receipts_report",
                            "--base",
                            str(out_dir / "rb1_base_swap.json"),
                            "--trained",
                            str(out_dir / "rb1_trained_swap.json"),
                            "--base-rollouts",
                            str(out_dir / "raw" / "rb1_base_rollouts.jsonl"),
                            "--trained-rollouts",
                            str(out_dir / "raw" / "rb1_trained_rollouts.jsonl"),
                            "--out",
                            str(paired_summary),
                        ],
                    }
                )
    if not dry_run:
        for path in write_paths:
            resolve_output_path(path, setting="--work-dir and --out-dir", checkout=REPO_ROOT)
        if "trained" in arms:
            resolve_trained(dry_run=False)
    return steps


def _execute_sharded_eval(step: dict[str, Any], env: dict[str, str]) -> None:
    src = Path(step["source_jsonl"])
    shard_dir = Path(step["shard_dir"])
    prefix = f"{step['suite']}_{step['arm']}"
    shard_jsonl_round_robin(src, shard_dir, int(step["n_gpus"]), prefix=prefix)
    t0 = time.perf_counter()
    procs: list[tuple[int, str, subprocess.Popen[Any], Path, Path]] = []
    for sh in step["shards"]:
        s_env = dict(env)
        s_env["CUDA_VISIBLE_DEVICES"] = str(sh["device"])
        log_path = shard_dir / _SHARD_LOG_NAME.format(prefix=prefix, index=sh["shard_index"])
        log_fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(sh["cmd"], env=s_env, stdout=log_fh, stderr=subprocess.STDOUT)
        procs.append((sh["shard_index"], str(sh["device"]), proc, Path(sh["out_receipt"]), Path(sh["out_rollouts"])))

    failures = [(si, dev, rc) for si, dev, proc, _, _ in procs if (rc := proc.wait()) != 0]
    if failures:
        raise RuntimeError(f"Fail-closed: shard subprocess failure(s): {failures}")

    wall_s = time.perf_counter() - t0
    source_rows, source_sha = frozen_eval.load_pairwise_jsonl(src, expected_sha256=None)
    excl = frozen_eval.load_exclude_ids(Path(step["exclude_ids"])) if step.get("exclude_ids") else set()
    merge_sharded_rollouts_and_build_receipt(
        source_rows=source_rows,
        source_sha256=source_sha,
        shard_rollout_paths=[p[4] for p in procs],
        shard_meta_receipts=[json.loads(p[3].read_text(encoding="utf-8")) for p in procs],
        arm=step["arm"],
        mode="swap",
        dataset_kind=step["dataset_kind"],
        seeds=step["seeds"],
        exclude_ids=excl,
        elapsed_seconds=wall_s,
        out_rollouts=Path(step["out_rollouts"]),
        out_receipt=Path(step["out_receipt"]),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="One-command DataDoctor-gpt-oss-20b evaluator (RB2 primary + RB1 secondary)."
    )
    ap.add_argument("--arm", choices=["auto", "base", "trained", "both"], default="auto")
    ap.add_argument("--suite", choices=["rb2", "rb1", "all", "rb2_300", "rb2_quick", "generic"], default="rb2")
    ap.add_argument(
        "--tasks",
        type=Path,
        default=Path(os.environ["TASKS"]) if os.environ.get("TASKS") else None,
        help="Fresh pairwise JSONL ({prompt, chosen, rejected}) used when --suite generic (or env TASKS).",
    )
    ap.add_argument(
        "--model",
        default=os.environ.get("MODEL") or None,
        help=(
            "Trained arm: local adapter dir (with adapter_config.json) or HF adapter repo ID; when unset or pointing "
            "at the absent default local dir, falls back to finetune.checkpoint in --submission. Base arm never "
            "receives an adapter."
        ),
    )
    ap.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--base-revision", default=os.environ.get("BASE_REVISION", "") or None)
    ap.add_argument("--adapter-revision", default=os.environ.get("ADAPTER_REVISION", "") or None)
    ap.add_argument("--expected-adapter-sha256", default=EXPECTED_ADAPTER_WEIGHTS_SHA256)
    ap.add_argument("--work-dir", type=Path, default=Path("artifacts/datadoctor_gptoss"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/datadoctor_gptoss/eval_out"))
    ap.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    ap.add_argument("--exclude-ids", type=Path, default=DEFAULT_EXCLUDE_IDS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--rb1-batch-size", type=int, default=24)
    ap.add_argument("--rb2-batch-size", type=int, default=16)
    ap.add_argument(
        "--gpus",
        type=int,
        default=int(os.environ["GPUS"]) if os.environ.get("GPUS") else None,
        help="Number of GPUs on one node (default: env GPUS, else visible CUDA devices, else 1).",
    )
    ap.add_argument(
        "--vllm-server-url",
        default=None,
        help="vLLM server the eval generates on (eval_command passes $VLLM_SERVER_URL; launch line: serve_vllm). "
        "Unset: in-process HF generate.",
    )
    ap.add_argument(
        "--vllm-base-name", default=None, help="Served name of the base model (default: the base arm's id)."
    )
    ap.add_argument("--vllm-lora-name", default=DEFAULT_VLLM_LORA_NAME, help="Served name of the adapter.")
    ap.add_argument("--vllm-concurrency", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    devices = resolve_gpu_devices(args.gpus)
    resolved_model_source = resolve_default_model_arg(args.model, submission_path=args.submission)
    steps = build_command_plan(
        arm=args.arm,
        suite=args.suite,
        model=resolved_model_source,
        base_model=args.base_model,
        work_dir=args.work_dir,
        out_dir=args.out_dir,
        chat_template=args.chat_template,
        exclude_ids=args.exclude_ids,
        seeds=args.seeds,
        max_new_tokens=args.max_new_tokens,
        rb1_batch_size=args.rb1_batch_size,
        rb2_batch_size=args.rb2_batch_size,
        adapter_revision=args.adapter_revision,
        expected_adapter_sha256=args.expected_adapter_sha256 or None,
        dry_run=args.dry_run,
        gpus=len(devices),
        gpu_devices=devices,
        tasks=args.tasks,
        submission_path=args.submission,
        base_revision=args.base_revision,
        vllm_server_url=args.vllm_server_url,
        vllm_base_name=args.vllm_base_name,
        vllm_lora_name=args.vllm_lora_name,
        vllm_concurrency=args.vllm_concurrency,
    )

    if args.dry_run:
        print(json.dumps({"dry_run": True, "resolved_model_source": resolved_model_source, "steps": steps}, indent=2))
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "raw").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = f".:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "."

    for step in steps:
        if step.get("kind") == "slice_rb2_manifest":
            slice_rb2_duels_by_manifest(Path(step["source_jsonl"]), Path(step["manifest"]), Path(step["out_jsonl"]))
        elif step.get("kind") == "sharded_eval":
            _execute_sharded_eval(step, env)
        else:
            subprocess.run(step["cmd"], check=True, env=env)


if __name__ == "__main__":
    main()
