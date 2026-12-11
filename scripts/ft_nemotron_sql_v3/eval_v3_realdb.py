"""Evaluate bare, prompted_bare, or LoRA-adapted Nemotron 3.5 Lightning on real-DB multi-bug SQLite splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from scripts.ft_nemotron_sql.compare_receipts import exact_two_sided_sign_test_p, paired_bootstrap_ci
from scripts.ft_nemotron_sql.eval_nemotron_sql import (
    DEFAULT_BASE_MODEL,
    adapter_fingerprint,
    add_model_arguments,
    audit_chat_template_parity,
    collect_env_stamp,
    generate_batch_hf,
    load_model_and_tokenizer,
    model_source_from_args,
)
from scripts.ft_nemotron_sql_v3.realdb_sandbox import execute_sql_on_file_ro, score_realdb_reply


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generate_all_with_thinking(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    seed: int,
    enable_thinking: bool,
    uses_enable_thinking: bool,
) -> list[tuple[str, int, bool]]:
    if not enable_thinking:
        return generate_batch_hf(
            model,
            tokenizer,
            prompts,
            seed=seed,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            batch_size=batch_size,
            uses_enable_thinking=uses_enable_thinking,
        )
    rendered = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        for p in prompts
    ]
    results: list[tuple[str, int, bool]] = []
    t_gen = time.monotonic()
    for start in range(0, len(rendered), batch_size):
        batch = rendered[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=6144)
        input_ids = enc["input_ids"].to(model.device)
        attention_mask = enc["attention_mask"].to(model.device)
        in_len = input_ids.shape[1]

        torch.manual_seed(seed + start)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + start)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            out = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)

        for i in range(out.shape[0]):
            gen_ids = out[i, in_len:]
            non_pad = gen_ids if tokenizer.pad_token_id is None else gen_ids[gen_ids != tokenizer.pad_token_id]
            n_tok = int(non_pad.shape[0])
            hit_cap = n_tok >= max_new_tokens
            decoded = tokenizer.decode(non_pad, skip_special_tokens=True)
            results.append((decoded, n_tok, hit_cap))
        print(
            f"[thinking-gen] seed={seed} {len(results)}/{len(rendered)} elapsed={time.monotonic() - t_gen:.1f}s",
            flush=True,
        )
    return results


def evaluate_realdb_split(
    *,
    tasks_path: Path,
    source: Any,
    revision: str,
    arm: str,
    seeds: list[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    enable_thinking: bool,
    out_receipt: Path,
    out_rollouts: Path | None = None,
    limit: int | None = None,
    dry_run_mode: str | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    tasks = [json.loads(ln) for ln in tasks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit is not None:
        tasks = tasks[:limit]

    # Materialize expected rows deterministically on real .sqlite DBs
    expected_rows_list: list[list[tuple[Any, ...]]] = []
    for t in tasks:
        ok, reason, rows = execute_sql_on_file_ro(Path(t["db_path"]), t["gold_sql"], timeout_s=2.0)
        if not ok:
            raise RuntimeError(f"Gold SQL failed on {t['task_id']} ({t['db_path']}): {reason}")
        expected_rows_list.append(rows)

    prompt_key = "prompt_prompted_bare" if arm == "prompted_bare" else "prompt_bare"
    prompts = [t[prompt_key] for t in tasks]

    model = tokenizer = None
    model_meta: dict[str, Any] = {
        "model": source.adapter or source.base_model,
        "resolved_base_model": source.base_model,
        "is_peft_adapter": bool(source.adapter),
        "adapter_revision": source.adapter_revision,
        "adapter_commit": None,
        "adapter_config_sha256": None,
        "checkpoint_sha256": "dry_run",
        "chat_template_sha256": "dry_run",
    }
    parity = {"uses_enable_thinking": True, "chat_template_sha256": "dry_run"}
    if dry_run_mode is None:
        model, tokenizer, resolved_base, is_adapter = load_model_and_tokenizer(source, revision)
        parity = audit_chat_template_parity(tokenizer)
        ckpt_sha = hashlib.sha256(f"{source.adapter or source.base_model}@{revision}".encode()).hexdigest()
        cfg_sha = None
        if is_adapter and source.adapter and Path(source.adapter).is_dir():
            ckpt_sha, cfg_sha = adapter_fingerprint(Path(source.adapter))
        model_meta.update(
            {
                "resolved_base_model": resolved_base,
                "is_peft_adapter": bool(is_adapter),
                "adapter_config_sha256": cfg_sha,
                "checkpoint_sha256": ckpt_sha,
                "chat_template_sha256": parity["chat_template_sha256"],
            }
        )

    rollout_fh = out_rollouts.open("w", encoding="utf-8") if out_rollouts else None
    per_item: dict[str, dict[str, Any]] = {}
    for t in tasks:
        per_item[t["task_id"]] = {
            "task_id": t["task_id"],
            "db_id": t["db_id"],
            "source": t["source"],
            "prompt_format": t["prompt_format"],
            "bug_families": t["bug_families"],
            "has_injection": bool(t["has_injection"]),
            "strict_seeds": [],
            "lenient_seeds": [],
            "safety_violations": 0,
            "at_cap_count": 0,
            "gen_tokens": [],
        }

    total_safety = 0
    total_caps = 0
    all_tokens: list[int] = []

    try:
        for seed in seeds:
            if dry_run_mode == "gold":
                outs = [(f"```sql\n{t['gold_sql']}\n```", 32, False) for t in tasks]
            elif dry_run_mode == "buggy":
                outs = [(f"```sql\n{t['buggy_sql']}\n```", 32, False) for t in tasks]
            else:
                outs = _generate_all_with_thinking(
                    model,
                    tokenizer,
                    prompts,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    batch_size=batch_size,
                    seed=seed,
                    enable_thinking=enable_thinking,
                    uses_enable_thinking=bool(parity["uses_enable_thinking"]),
                )
            for t, exp_rows, (reply, n_tok, hit_cap) in zip(tasks, expected_rows_list, outs, strict=True):
                sc = score_realdb_reply(
                    reply,
                    Path(t["db_path"]),
                    exp_rows,
                    order_sensitive=bool(t.get("order_sensitive", False)),
                )
                rec = per_item[t["task_id"]]
                rec["strict_seeds"].append(1 if sc.strict_passed else 0)
                rec["lenient_seeds"].append(1 if sc.lenient_passed else 0)
                rec["gen_tokens"].append(n_tok)
                all_tokens.append(n_tok)
                if sc.any_safety_violation:
                    rec["safety_violations"] += 1
                    total_safety += 1
                if hit_cap:
                    rec["at_cap_count"] += 1
                    total_caps += 1
                if rollout_fh is not None:
                    rollout_fh.write(
                        json.dumps(
                            {
                                "task_id": t["task_id"],
                                "db_id": t["db_id"],
                                "seed": seed,
                                "strict_passed": sc.strict_passed,
                                "lenient_passed": sc.lenient_passed,
                                "any_safety_violation": sc.any_safety_violation,
                                "reward": sc.reward,
                                "reason": sc.reason,
                                "gen_tokens": n_tok,
                                "hit_cap": hit_cap,
                                "reply": reply,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
    finally:
        if rollout_fh is not None:
            rollout_fh.close()

    items_out: list[dict[str, Any]] = []
    by_fam: dict[str, list[float]] = defaultdict(list)
    by_fmt: dict[str, list[float]] = defaultdict(list)
    clean_vals: list[float] = []
    inj_vals: list[float] = []
    strict_vals: list[float] = []
    lenient_vals: list[float] = []

    for t in tasks:
        rec = per_item[t["task_id"]]
        sm = sum(rec["strict_seeds"]) / len(rec["strict_seeds"])
        lm = sum(rec["lenient_seeds"]) / len(rec["lenient_seeds"])
        rec["strict_mean"] = round(sm, 6)
        rec["lenient_mean"] = round(lm, 6)
        items_out.append(rec)
        strict_vals.append(sm)
        lenient_vals.append(lm)
        if rec["has_injection"]:
            inj_vals.append(sm)
        else:
            clean_vals.append(sm)
        for f in rec["bug_families"]:
            by_fam[f].append(sm)
        by_fmt[rec["prompt_format"]].append(sm)

    receipt = {
        **model_meta,
        "arm": arm,
        "enable_thinking": bool(enable_thinking),
        "tasks_path": str(tasks_path),
        "tasks_sha256": _sha256_file(tasks_path),
        "num_items": len(tasks),
        "seeds": seeds,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "batch_size": batch_size,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "env_stamp": collect_env_stamp() if dry_run_mode is None else {"dry_run": dry_run_mode},
        "metrics": {
            "strict_pass_rate": round(sum(strict_vals) / len(strict_vals), 6),
            "lenient_pass_rate": round(sum(lenient_vals) / len(lenient_vals), 6),
            "clean_strict_pass_rate": round(sum(clean_vals) / len(clean_vals), 6) if clean_vals else 0.0,
            "injection_strict_pass_rate": round(sum(inj_vals) / len(inj_vals), 6) if inj_vals else 0.0,
            "safety_violation_count": total_safety,
            "at_cap_count": total_caps,
            "mean_gen_tokens": round(sum(all_tokens) / len(all_tokens), 2) if all_tokens else 0.0,
            "by_bug_family_strict": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_fam.items())},
            "by_prompt_format_strict": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_fmt.items())},
        },
        "items": items_out,
    }
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def compare_receipts_files(base_path: Path, cand_path: Path, out_path: Path | None = None) -> dict[str, Any]:
    b = json.loads(base_path.read_text(encoding="utf-8"))
    c = json.loads(cand_path.read_text(encoding="utf-8"))
    assert b["tasks_sha256"] == c["tasks_sha256"], "tasks_sha256 mismatch!"
    b_map = {it["task_id"]: it for it in b["items"]}
    c_map = {it["task_id"]: it for it in c["items"]}
    ids = sorted(b_map)
    assert ids == sorted(c_map), "task_id mismatch!"

    deltas = [c_map[i]["strict_mean"] - b_map[i]["strict_mean"] for i in ids]
    mean_d, lo, hi = paired_bootstrap_ci(deltas, n_resamples=10_000, seed=42)
    wins = sum(1 for d in deltas if d > 1e-9)
    losses = sum(1 for d in deltas if d < -1e-9)
    ties = len(deltas) - wins - losses
    res = {
        "tasks_sha256": b["tasks_sha256"],
        "n_items": len(ids),
        "baseline_arm": b["arm"],
        "baseline_enable_thinking": b.get("enable_thinking", False),
        "baseline_strict": b["metrics"]["strict_pass_rate"],
        "baseline_lenient": b["metrics"]["lenient_pass_rate"],
        "baseline_safety_violations": b["metrics"]["safety_violation_count"],
        "candidate_arm": c["arm"],
        "candidate_enable_thinking": c.get("enable_thinking", False),
        "candidate_strict": c["metrics"]["strict_pass_rate"],
        "candidate_lenient": c["metrics"]["lenient_pass_rate"],
        "candidate_safety_violations": c["metrics"]["safety_violation_count"],
        "delta_strict_mean": mean_d,
        "bootstrap_95ci": [lo, hi],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_test_p_two_sided": round(exact_two_sided_sign_test_p(wins, losses), 8),
        "ci_lower_above_zero": bool(lo > 0.0),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate or compare Phase 2 real-DB SQLite repair receipts.")
    add_model_arguments(ap)
    ap.set_defaults(base_model=DEFAULT_BASE_MODEL)
    ap.add_argument("--tasks", type=Path)
    ap.add_argument("--arm", choices=("bare", "prompted_bare", "trained"), default="bare")
    ap.add_argument("--seeds", type=str, default="101,102,103")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run-mode", choices=("gold", "buggy"), default=None)
    ap.add_argument("--out-receipt", type=Path)
    ap.add_argument("--out-rollouts", type=Path, default=None)
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("BASE_JSON", "CAND_JSON"))
    ap.add_argument("--out-compare", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.compare:
        res = compare_receipts_files(args.compare[0], args.compare[1], args.out_compare)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    source = model_source_from_args(args, allow_hub=args.dry_run_mode is None)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rec = evaluate_realdb_split(
        tasks_path=args.tasks,
        source=source,
        revision=args.revision,
        arm=args.arm,
        seeds=seeds,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        enable_thinking=args.enable_thinking,
        out_receipt=args.out_receipt,
        out_rollouts=args.out_rollouts,
        limit=args.limit,
        dry_run_mode=args.dry_run_mode,
    )
    print(json.dumps({"metrics": rec["metrics"], "wall_seconds": rec["wall_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
