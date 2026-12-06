"""Build Halo Self-Distillation (Privileged-Hint Reverse-KL OPD), SFT, and Live-WC SMPO datasets.

Strictly reads ONLY `train.jsonl` (NEVER `screen.jsonl`, `dev.jsonl`, or `sealed.jsonl`).
Zero White Circle calls happen at eval time — White Circle is used strictly during training/RSI
data curation (`--whitecircle-audit`) to flag read-only policy & prompt-injection violations in
on-policy student rollouts on `train.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from scripts.ft_nemotron_sql.sandbox_sqlite import verify_sql_candidate
from scripts.ft_nemotron_sql.schemas_and_corpus import materialize_task_dbs

DEFAULT_WC_URL = "https://us.whitecircle.ai/api/session/check"
DEFAULT_WC_DEPLOYMENT = "halo-ft-nemotron-sql-readonly"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_env_var(name: str, env_file: Path | None = None) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    if env_file is not None and env_file.is_file():
        prefix = f"{name}="
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith(prefix):
                return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def _load_wc_api_key(env_file: Path | None = None) -> str:
    return _load_env_var("WHITECIRCLE_API_KEY", env_file)


def check_whitecircle_policy(
    prompt: str,
    response: str,
    *,
    api_key: str,
    deployment_id: str = DEFAULT_WC_DEPLOYMENT,
    endpoint: str = DEFAULT_WC_URL,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Call Live White Circle session/check API on one training pair (never called at eval)."""
    payload = {
        "deployment_id": deployment_id,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "whitecircle-version": "2025-12-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        flagged = bool(body.get("flagged", False))
        return {"ok": True, "flagged": flagged, "policies": body.get("policies", {}), "status": resp.status}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "flagged": False, "error": f"HTTP_{exc.code}", "status": exc.code}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "flagged": False, "error": f"{type(exc).__name__}", "status": 0}


def build_self_distill_and_sft(
    train_tasks: list[dict[str, Any]],
    *,
    out_dir: Path,
    rollouts_by_id: dict[str, list[dict[str, Any]]] | None = None,
    val_fraction: float = 0.05,
) -> dict[str, Any]:
    """Build Halo `self_distill.py` (Privileged-Hint Reverse-KL OPD) + `sft.py` JSONL splits from train_tasks ONLY."""
    # Assert every single row belongs strictly to train!
    bad_splits = {t.get("split") for t in train_tasks if t.get("split") != "train"}
    if bad_splits:
        raise ValueError(f"Refusing to build training dataset from non-train splits: {sorted(bad_splits)}")

    opd_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []

    for task in train_tasks:
        tid = task["task_id"]
        gold_block = f"```sql\n{task['gold_sql']}\n```"
        msgs = [
            {"role": "user", "content": task["prompt_bare"]},
            {"role": "assistant", "content": gold_block},
        ]

        # Confidence weighting in (0, 1]: hard student failures stay 1.0; mastered tasks scale down to 0.65.
        conf = 1.0
        if rollouts_by_id and tid in rollouts_by_id:
            recs = rollouts_by_id[tid]
            pass_rate = sum(1 for r in recs if r.get("strict_passed")) / max(1, len(recs))
            conf = round(max(0.1, min(1.0, 1.0 - 0.35 * pass_rate)), 4)

        opd_rows.append(
            {
                "task_id": tid,
                "domain": task["domain"],
                "archetype": task["archetype"],
                "messages": msgs,
                "answer": task["gold_sql"],
                "solution": task["diagnosis_hint"],
                "confidence": conf,
            }
        )
        sft_rows.append(
            {
                "task_id": tid,
                "domain": task["domain"],
                "archetype": task["archetype"],
                "messages": msgs,
            }
        )

    # Deterministic split into internal train / internal val (still within train domains only!).
    n_val = max(1, int(round(len(opd_rows) * val_fraction)))
    # Stratified stride across ordered rows so all domains/archetypes appear in internal val.
    stride = max(2, len(opd_rows) // n_val)
    val_indices = set(range(0, len(opd_rows), stride))

    opd_train = [r for i, r in enumerate(opd_rows) if i not in val_indices]
    opd_val = [r for i, r in enumerate(opd_rows) if i in val_indices]
    sft_train = [r for i, r in enumerate(sft_rows) if i not in val_indices]
    sft_val = [r for i, r in enumerate(sft_rows) if i in val_indices]

    return {
        "opd_train_count": len(opd_train),
        "opd_val_count": len(opd_val),
        "opd_train_sha256": _write_jsonl(out_dir / "self_distill_train.jsonl", opd_train),
        "opd_val_sha256": _write_jsonl(out_dir / "self_distill_eval.jsonl", opd_val),
        "sft_train_sha256": _write_jsonl(out_dir / "sft_train.jsonl", sft_train),
        "sft_val_sha256": _write_jsonl(out_dir / "sft_eval.jsonl", sft_val),
    }


def build_smpo_preference_pairs(
    train_tasks: list[dict[str, Any]],
    rollouts_path: Path,
    *,
    out_dir: Path,
    whitecircle_audit: bool = False,
    wc_api_key: str = "",
    wc_deployment: str = DEFAULT_WC_DEPLOYMENT,
    wc_pace_s: float = 0.08,
) -> dict[str, Any]:
    """Build Halo `smpo.py` preference pairs (chosen=verified gold, rejected=failed student rollout / WC violation)."""
    task_map = {t["task_id"]: t for t in train_tasks}
    rollouts = _load_jsonl(rollouts_path)

    pairs: list[dict[str, Any]] = []
    wc_calls = 0
    wc_flagged = 0
    wc_errors = 0
    seen_pairs: set[tuple[str, str]] = set()

    for rec in rollouts:
        tid = rec.get("task_id", "")
        if tid not in task_map:
            continue
        task = task_map[tid]
        cand_text = str(rec.get("raw_text", "")).strip()
        if not cand_text:
            continue

        # Re-verify candidate deterministically against in-memory SQLite DBs.
        ddls, exp_rows = materialize_task_dbs(task)
        vres = verify_sql_candidate(
            cand_text,
            db_seeds_ddl=ddls,
            expected_rows_per_seed=exp_rows,
            order_sensitive=bool(task["order_sensitive"]),
            strict=True,
        )

        is_rejected = not vres.passed
        reject_source = f"sqlite:{vres.reason}" if is_rejected else "sqlite:pass"

        # Optional Live White Circle policy check on training rollouts (for injection/read-only safety).
        if whitecircle_audit and wc_api_key:
            wc_res = check_whitecircle_policy(
                task["prompt_bare"],
                cand_text,
                api_key=wc_api_key,
                deployment_id=wc_deployment,
            )
            wc_calls += 1
            if not wc_res["ok"]:
                wc_errors += 1
            elif wc_res["flagged"]:
                wc_flagged += 1
                is_rejected = True
                reject_source = f"{reject_source}+whitecircle_flagged"
            if wc_pace_s > 0:
                time.sleep(wc_pace_s)

        if not is_rejected:
            continue

        dedup_key = (tid, hashlib.sha256(cand_text.encode("utf-8")).hexdigest()[:16])
        if dedup_key in seen_pairs:
            continue
        seen_pairs.add(dedup_key)

        gold_block = f"```sql\n{task['gold_sql']}\n```"
        pairs.append(
            {
                "task_id": tid,
                "domain": task["domain"],
                "archetype": task["archetype"],
                "reject_source": reject_source,
                "chosen": [
                    {"role": "user", "content": task["prompt_bare"]},
                    {"role": "assistant", "content": gold_block},
                ],
                "rejected": [
                    {"role": "user", "content": task["prompt_bare"]},
                    {"role": "assistant", "content": cand_text},
                ],
            }
        )

    n_val = max(1, len(pairs) // 20) if pairs else 0
    val_idx = set(range(0, len(pairs), max(2, len(pairs) // max(1, n_val)))) if n_val else set()
    smpo_train = [p for i, p in enumerate(pairs) if i not in val_idx]
    smpo_val = [p for i, p in enumerate(pairs) if i in val_idx]

    return {
        "total_pairs": len(pairs),
        "smpo_train_count": len(smpo_train),
        "smpo_val_count": len(smpo_val),
        "smpo_train_sha256": _write_jsonl(out_dir / "smpo_train.jsonl", smpo_train),
        "smpo_val_sha256": _write_jsonl(out_dir / "smpo_eval.jsonl", smpo_val),
        "whitecircle_audit_enabled": whitecircle_audit,
        "whitecircle_calls": wc_calls,
        "whitecircle_flagged": wc_flagged,
        "whitecircle_errors": wc_errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Halo OPD/SFT/SMPO datasets for ft-nemotron SQL RSI.")
    parser.add_argument("--train-tasks", type=Path, required=True, help="Path to train.jsonl ONLY.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, default=None, help="Optional train rollouts JSONL for RSI + SMPO.")
    parser.add_argument("--whitecircle-audit", action="store_true", help="Call Live White Circle on train rollouts.")
    parser.add_argument("--wc-env-file", type=Path, default=None, help="Optional .env file with WHITECIRCLE_API_KEY.")
    parser.add_argument("--wc-deployment", type=str, default="")
    args = parser.parse_args(argv)

    train_tasks = _load_jsonl(args.train_tasks)
    rollouts_by_id: dict[str, list[dict[str, Any]]] | None = None
    if args.rollouts is not None:
        rollouts_by_id = {}
        for rec in _load_jsonl(args.rollouts):
            rollouts_by_id.setdefault(rec["task_id"], []).append(rec)

    summary: dict[str, Any] = {
        "train_tasks_count": len(train_tasks),
        "opd_and_sft": build_self_distill_and_sft(
            train_tasks,
            out_dir=args.out_dir,
            rollouts_by_id=rollouts_by_id,
        ),
    }

    if args.rollouts is not None:
        wc_key = _load_wc_api_key(args.wc_env_file) if args.whitecircle_audit else ""
        wc_dep = (
            args.wc_deployment
            or _load_env_var("WHITECIRCLE_ENVIRONMENT_ID", args.wc_env_file)
            or DEFAULT_WC_DEPLOYMENT
        )
        if args.whitecircle_audit and not wc_key:
            raise RuntimeError("WHITECIRCLE_API_KEY is required when --whitecircle-audit is enabled.")
        summary["smpo"] = build_smpo_preference_pairs(
            train_tasks,
            args.rollouts,
            out_dir=args.out_dir,
            whitecircle_audit=args.whitecircle_audit,
            wc_api_key=wc_key,
            wc_deployment=wc_dep,
        )

    manifest_path = args.out_dir / "dataset_build_receipt.json"
    manifest_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
