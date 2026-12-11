#!/usr/bin/env python3
"""TRAIN-ONLY disagreement miner for BRICKS Disposable-Teacher Extractor + matched Gold-Only Control.

Strictly operates on decontaminated TRAIN tasks (`0/0/0/0` overlap against all 5 eval/sealed splits,
enforced fail-closed). Evaluates BOTH a temporary Full LoRA teacher AND a baseline BRICKS adapter
via live read-only SQLite execution (`$0` oracle) and partitions into 4 buckets:
  - `[LoRA OK, BRICKS FAIL]` -> Extract & Teach! Re-render each SQLite-verified LoRA win across `K`
    distinct prompt formats (`PROMPT_FORMAT_IDS`), pairing verified LoRA SQL against BRICKS's failing SQL.
  - `[LoRA FAIL, BRICKS OK]` -> Protect BRICKS + Contrastive LoRA Failure! Pair BRICKS's verified SQL
    against LoRA's actual failing SQL as affix-masked contrastive negative.
  - `[Both OK]` -> Preserve! Keep verified solution as anchor.
  - `[Both FAIL]` -> Fallback to gold SQL vs buggy SQL (or skip if `--disagreements-only`).

Also emits a matched Gold-Only Control JSONL (`--out-control`) with identical task & prompt-format counts
using `gold_sql` vs `buggy_sql` (zero LoRA outputs) so causal value of LoRA extraction is cleanly isolated.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from scripts.ft_nemotron_bounded_reft.eval_nemotron_bounded_reft import attach_and_verify_brick
from scripts.ft_nemotron_bounded_reft.synthesize_full_analytical_train import _assert_zero_leak, _load_eval_seal
from scripts.ft_nemotron_bounded_reft.train_nemotron_bounded_reft import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    wrap_sql_reply,
)
from scripts.ft_nemotron_sql.eval_nemotron_sql import (
    ModelSource,
    audit_chat_template_parity,
    generate_batch_hf,
    load_model_and_tokenizer,
)
from scripts.ft_nemotron_sql_v3.prompt_formats import PROMPT_FORMAT_IDS, format_repair_prompt
from scripts.ft_nemotron_sql_v3.realdb_sandbox import execute_sql_on_file_ro, score_realdb_reply


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_clean_sql(reply: str) -> str:
    m = re.search(r"```sql\s*(.*?)\s*```", reply or "", flags=re.S | re.I)
    return (m.group(1) if m else (reply or "")).strip()


def _select_balanced_train_tasks(
    pool_path: Path,
    *,
    base_train_path: Path | None,
    n_bird: int,
    n_spider: int,
    n_analytical: int,
    n_v2_analytical: int,
    seed: int,
    seal: dict[str, set[str]],
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    base_task_ids: set[str] = set()
    v2_analytical_pool: list[dict[str, Any]] = []
    if base_train_path is not None and base_train_path.is_file():
        for ln in base_train_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            br = json.loads(ln)
            tid = str(br.get("task_id") or "")
            if tid:
                base_task_ids.add(tid)
            src_b = str(br.get("source") or "")
            dbp_b = br.get("db_path")
            if (
                src_b.startswith("realdb_analytical_v2:")
                and dbp_b
                and Path(str(dbp_b)).is_file()
                and br.get("gold_sql")
                and str(br.get("db_id") or "").strip().lower() not in seal["dbs"]
            ):
                v2_analytical_pool.append(br)

    rows = [json.loads(ln) for ln in pool_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    buckets: dict[str, list[dict[str, Any]]] = {"bird": [], "spider": [], "analytical": []}
    for r in rows:
        if r.get("split") != "train":
            continue
        dbp = r.get("db_path")
        if not dbp or not Path(str(dbp)).is_file():
            continue
        if str(r.get("db_id") or "").strip().lower() in seal["dbs"]:
            continue
        src = str(r.get("source") or "")
        if src.startswith("bird"):
            buckets["bird"].append(r)
        elif src.startswith("spider"):
            buckets["spider"].append(r)
        elif src.startswith("realdb_analytical"):
            buckets["analytical"].append(r)

    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for key, cap in (("bird", n_bird), ("spider", n_spider), ("analytical", n_analytical)):
        grp = buckets[key]
        rng.shuffle(grp)
        # Prioritize tasks NOT yet in base_train and harder multi-bug rows first
        grp.sort(
            key=lambda x: (
                0 if str(x.get("task_id") or "") not in base_task_ids else 1,
                -len(x.get("bug_families") or []),
            )
        )
        for item in grp[:cap]:
            tid = str(item.get("task_id") or "")
            if tid not in seen_ids:
                seen_ids.add(tid)
                picked.append(item)

    if n_v2_analytical > 0 and v2_analytical_pool:
        rng.shuffle(v2_analytical_pool)
        for item in v2_analytical_pool[:n_v2_analytical]:
            tid = str(item.get("task_id") or "")
            if tid not in seen_ids:
                seen_ids.add(tid)
                picked.append(item)

    _assert_zero_leak(picked, seal)
    return picked


def _rerender_multi_format(task: dict[str, Any], k_formats: int, rng: random.Random) -> list[tuple[str, str]]:
    """Return `k_formats` distinct `(format_id, prompt)` views evenly sampled across all training formats."""
    orig_fmt = str(task.get("prompt_format") or "minimal_direct")
    orig_prompt = str(task.get("prompt_bare") or task.get("prompt") or "")
    out: list[tuple[str, str]] = [(orig_fmt, orig_prompt)]
    if k_formats <= 1:
        return out
    other_fmts = [f for f in PROMPT_FORMAT_IDS if f != orig_fmt]
    rng.shuffle(other_fmts)
    ddl = str(task.get("schema_ddl") or "")
    question = str(task.get("question") or "")
    buggy = str(task.get("buggy_sql") or "")
    if not (ddl and question and buggy):
        return out
    for fmt in other_fmts[: max(0, k_formats - 1)]:
        p = format_repair_prompt(
            format_id=fmt,
            db_id=str(task.get("db_id") or "sqlite_db"),
            schema_ddl=ddl,
            question=question,
            buggy_sql=buggy,
            evidence=str(task.get("evidence") or ""),
            arm="bare",
        )
        out.append((fmt, p))
    return out


def _score_model_on_tasks(
    *,
    label: str,
    model: torch.nn.Module,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    expected_rows: list[list[tuple[Any, ...]]],
    batch_size: int,
    max_new_tokens: int,
    seed: int,
) -> list[dict[str, Any]]:
    t0 = time.monotonic()
    parity = audit_chat_template_parity(tokenizer)
    prompts = [str(t["prompt_bare"]) for t in tasks]
    outs = generate_batch_hf(
        model,
        tokenizer,
        prompts,
        seed=seed,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        batch_size=batch_size,
        uses_enable_thinking=bool(parity["uses_enable_thinking"]),
    )
    scored: list[dict[str, Any]] = []
    n_pass = 0
    for t, exp, (reply, ntok, hit_cap) in zip(tasks, expected_rows, outs, strict=True):
        sc = score_realdb_reply(
            reply,
            Path(str(t["db_path"])),
            exp,
            order_sensitive=bool(t.get("order_sensitive", False)),
        )
        ok = bool(sc.strict_passed and not sc.any_safety_violation)
        n_pass += int(ok)
        scored.append(
            {
                "task_id": t["task_id"],
                "reply": reply,
                "strict_ok": ok,
                "safety_viol": bool(sc.any_safety_violation),
                "gen_tokens": int(ntok),
                "hit_cap": bool(hit_cap),
            }
        )
    print(
        f"[mine:{label}] pass={n_pass}/{len(tasks)} ({100.0 * n_pass / max(1, len(tasks)):.2f}%) "
        f"wall={time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return scored


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--realdb-pool", type=Path, required=True, help="Decontaminated train_v31_realdb_pool.jsonl.")
    ap.add_argument("--base-train", type=Path, required=True, help="Base BRICKS train JSONL.")
    ap.add_argument(
        "--eval-splits", type=Path, nargs="+", required=True, help="All 5 eval/sealed splits for 0-leak audit."
    )
    ap.add_argument("--lora-adapter", type=Path, required=True, help="Disposable Full LoRA teacher checkpoint.")
    ap.add_argument("--brick-checkpoint", type=Path, required=True, help="Baseline BRICKS checkpoint.")
    ap.add_argument("--base-model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--revision", type=str, default=DEFAULT_REVISION)
    ap.add_argument("--n-bird", type=int, default=300)
    ap.add_argument("--n-spider", type=int, default=200)
    ap.add_argument("--n-analytical", type=int, default=100)
    ap.add_argument(
        "--n-v2-analytical", type=int, default=150, help="LoRA-unseen realdb_analytical_v2 CTE rows from base_train."
    )
    ap.add_argument("--multi-format-k", type=int, default=3, help="Prompt-format views per verified LoRA win.")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seal = _load_eval_seal(args.eval_splits)

    tasks = _select_balanced_train_tasks(
        args.realdb_pool,
        base_train_path=args.base_train,
        n_bird=args.n_bird,
        n_spider=args.n_spider,
        n_analytical=args.n_analytical,
        n_v2_analytical=args.n_v2_analytical,
        seed=args.seed,
        seal=seal,
    )
    valid_tasks: list[dict[str, Any]] = []
    expected_rows: list[list[tuple[Any, ...]]] = []
    for t in tasks:
        ok_g, _, g_rows = execute_sql_on_file_ro(Path(str(t["db_path"])), str(t["gold_sql"]), timeout_s=2.0)
        if ok_g and g_rows:
            valid_tasks.append(t)
            expected_rows.append(g_rows)
    tasks = valid_tasks
    print(f"[mine] selected {len(tasks)} SQLite-verified train-only tasks (0 eval/sealed overlap)", flush=True)

    # 1. Evaluate temporary LoRA teacher (v3.1) — persist/reuse raw cache so GPU work is never lost!
    lora_cache = args.out_dir / "raw_lora_rollouts.jsonl"
    task_id_list = [t["task_id"] for t in tasks]
    lora_res: list[dict[str, Any]] | None = None
    if lora_cache.is_file():
        cached = [json.loads(ln) for ln in lora_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if [r.get("task_id") for r in cached] == task_id_list:
            lora_res = cached
            print(f"[mine:lora_teacher] loaded {len(lora_res)} cached rollouts from {lora_cache}", flush=True)
    if lora_res is None:
        lora_src = ModelSource(base_model=args.base_model, adapter=str(args.lora_adapter))
        model_l, tok_l, _, _ = load_model_and_tokenizer(lora_src, args.revision)
        lora_res = _score_model_on_tasks(
            label="lora_teacher",
            model=model_l,
            tokenizer=tok_l,
            tasks=tasks,
            expected_rows=expected_rows,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        lora_cache.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in lora_res), encoding="utf-8")
        del model_l, tok_l
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Evaluate current BRICKS champion (1f) — persist/reuse raw cache!
    brick_cache = args.out_dir / "raw_brick_rollouts.jsonl"
    brick_res: list[dict[str, Any]] | None = None
    if brick_cache.is_file():
        cached_b = [json.loads(ln) for ln in brick_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if [r.get("task_id") for r in cached_b] == task_id_list:
            brick_res = cached_b
            print(f"[mine:bricks_student] loaded {len(brick_res)} cached rollouts from {brick_cache}", flush=True)
    if brick_res is None:
        base_src = ModelSource(base_model=args.base_model, adapter=None)
        model_b, tok_b, _, _ = load_model_and_tokenizer(base_src, args.revision)
        attach_and_verify_brick(model_b, args.brick_checkpoint, tok_b, verify_sha256=True)
        brick_res = _score_model_on_tasks(
            label="bricks_student",
            model=model_b,
            tokenizer=tok_b,
            tasks=tasks,
            expected_rows=expected_rows,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        brick_cache.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in brick_res), encoding="utf-8")
        del model_b, tok_b
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save rich per-task disagreement rollouts for offline Mac-side live White Circle API auditing
    wc_bundle_path = args.out_dir / "disagreement_rollouts_for_wc.jsonl"
    wc_bundle_rows = [
        {
            "task_id": t["task_id"],
            "db_id": t["db_id"],
            "source": t.get("source"),
            "prompt_format": t.get("prompt_format"),
            "prompt_bare": t.get("prompt_bare"),
            "gold_sql": t.get("gold_sql"),
            "buggy_sql": t.get("buggy_sql"),
            "lora_ok": lr["strict_ok"],
            "lora_reply": lr["reply"],
            "bricks_ok": br["strict_ok"],
            "bricks_reply": br["reply"],
        }
        for t, lr, br in zip(tasks, lora_res, brick_res, strict=True)
    ]
    wc_bundle_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in wc_bundle_rows), encoding="utf-8")

    # 3. Partition into exact 4 disagreement buckets & build BRICKS Extractor + Gold-Only Control
    buckets: Counter[str] = Counter()
    buckets_by_source: dict[str, Counter[str]] = {}
    extractor_new: list[dict[str, Any]] = []
    control_new: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    fmt_rng = random.Random(args.seed + 31)

    for t, lr, br in zip(tasks, lora_res, brick_res, strict=True):
        l_ok, b_ok = lr["strict_ok"], br["strict_ok"]
        src_grp = str(t.get("source") or "unknown").split(":")[0]
        if src_grp not in buckets_by_source:
            buckets_by_source[src_grp] = Counter()
        gold_wrapped = wrap_sql_reply(str(t["gold_sql"]).strip())
        buggy_wrapped = wrap_sql_reply(str(t["buggy_sql"]).strip())

        if l_ok and not b_ok:
            bucket_name = "lora_ok__bricks_fail"
            # Canonical clean SQL block (zero LoRA prose/chatter) — avoid oversampling COALESCE-free SUM!
            lora_sql = _extract_clean_sql(lr["reply"])
            lora_clean = wrap_sql_reply(lora_sql) if lora_sql else lr["reply"].strip()
            if "sum(" in lora_sql.lower() and "coalesce" not in lora_sql.lower():
                views = _rerender_multi_format(t, 1, fmt_rng)
            else:
                views = _rerender_multi_format(t, args.multi_format_k, fmt_rng)
            neg_b = br["reply"].strip()
            neg_b = neg_b if (neg_b and neg_b != lora_clean) else buggy_wrapped
            for v_idx, (fmt, prompt_txt) in enumerate(views):
                extractor_new.append(
                    {
                        "task_id": f"extract_lora_win__{t['task_id']}__f{v_idx}",
                        "db_id": t["db_id"],
                        "source": "extractor:lora_ok_bricks_fail",
                        "prompt_format": fmt,
                        "messages": [
                            {"role": "user", "content": prompt_txt},
                            {"role": "assistant", "content": lora_clean},
                        ],
                        "buggy_reply": neg_b,
                    }
                )
                control_new.append(
                    {
                        "task_id": f"control_gold__{t['task_id']}__f{v_idx}",
                        "db_id": t["db_id"],
                        "source": "control_gold:lora_ok_bricks_fail_matched",
                        "prompt_format": fmt,
                        "messages": [
                            {"role": "user", "content": prompt_txt},
                            {"role": "assistant", "content": gold_wrapped},
                        ],
                        "buggy_reply": buggy_wrapped,
                    }
                )
        elif (not l_ok) and b_ok:
            bucket_name = "lora_fail__bricks_ok"
            # Protect BRICKS + Contrastive LoRA Failure
            brick_sql = _extract_clean_sql(br["reply"])
            brick_clean = wrap_sql_reply(brick_sql) if brick_sql else br["reply"].strip()
            prompt_txt = str(t["prompt_bare"])
            neg_l = lr["reply"].strip()
            neg_l = neg_l if (neg_l and neg_l != brick_clean) else buggy_wrapped
            extractor_new.append(
                {
                    "task_id": f"protect_bricks_vs_lora_fail__{t['task_id']}",
                    "db_id": t["db_id"],
                    "source": "extractor:lora_fail_bricks_ok_contrastive",
                    "prompt_format": str(t.get("prompt_format") or "orig"),
                    "messages": [
                        {"role": "user", "content": prompt_txt},
                        {"role": "assistant", "content": brick_clean},
                    ],
                    "buggy_reply": neg_l,
                }
            )
            control_new.append(
                {
                    "task_id": f"control_gold_protect__{t['task_id']}",
                    "db_id": t["db_id"],
                    "source": "control_gold:lora_fail_bricks_ok_matched",
                    "prompt_format": str(t.get("prompt_format") or "orig"),
                    "messages": [
                        {"role": "user", "content": prompt_txt},
                        {"role": "assistant", "content": gold_wrapped},
                    ],
                    "buggy_reply": buggy_wrapped,
                }
            )
        elif l_ok and b_ok:
            bucket_name = "both_ok"
        else:
            bucket_name = "both_fail"

        buckets[bucket_name] += 1
        buckets_by_source[src_grp][bucket_name] += 1
        audit_rows.append(
            {
                "task_id": t["task_id"],
                "db_id": t["db_id"],
                "source": t.get("source"),
                "bucket": bucket_name,
                "lora_ok": l_ok,
                "bricks_ok": b_ok,
                "lora_tokens": lr["gen_tokens"],
                "bricks_tokens": br["gen_tokens"],
                "lora_cap": lr["hit_cap"],
                "bricks_cap": br["hit_cap"],
            }
        )

    base_rows = [json.loads(ln) for ln in args.base_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(args.seed + 7)
    extractor_merged = base_rows + extractor_new
    ctrl_merged = base_rows + control_new
    rng.shuffle(extractor_merged)
    rng.shuffle(ctrl_merged)

    _assert_zero_leak(extractor_merged, seal)
    _assert_zero_leak(ctrl_merged, seal)

    out_ext = args.out_dir / "bricks_extractor_train.jsonl"
    out_ctrl = args.out_dir / "control_gold_train.jsonl"
    out_audit = args.out_dir / "mined_disagreements_audit.jsonl"
    out_ext.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in extractor_merged), encoding="utf-8")
    out_ctrl.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in ctrl_merged), encoding="utf-8")
    out_audit.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in audit_rows), encoding="utf-8")

    summary = {
        "n_train_tasks_mined": len(tasks),
        "buckets": dict(buckets),
        "buckets_by_source": {k: dict(v) for k, v in sorted(buckets_by_source.items())},
        "extractor_new_rows": len(extractor_new),
        "control_new_rows": len(control_new),
        "extractor_total_rows": len(extractor_merged),
        "extractor_sha256": _sha256_file(out_ext),
        "control_total_rows": len(ctrl_merged),
        "control_sha256": _sha256_file(out_ctrl),
        "eval_splits_audited": len(args.eval_splits),
        "leak_audit": "0/0/0/0 PASS",
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (args.out_dir / "mining_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
