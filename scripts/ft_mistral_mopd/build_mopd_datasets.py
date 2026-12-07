"""Build Halo OPD, Live-WC SMPO, and Balanced MOPD Consolidation datasets for ft-mistral 14B.

Strictly reads ONLY `train.jsonl` (NEVER `screen.jsonl`, `dev.jsonl`, or `sealed.jsonl`).
Optionally appends certified `janusz-bit/brulion-assistant-tasks` (CC-BY-4.0, certified PASS) for Specialist A.
Every conversation carries EXPLICIT_SYSTEM_PROMPT so Ministral-3 never injects a date-dependent system prompt.
Live White Circle is called strictly during training/RSI data curation (NEVER at eval time).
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

from scripts.ft_mistral_mopd.corpus_mopd import EXPLICIT_SYSTEM_PROMPT, build_ops_db, ops_domain_lookup
from scripts.ft_mistral_mopd.sandbox_tools import _exec_readonly_sqlite, verify_tool_response

DEFAULT_WC_URL = "https://us.whitecircle.ai/api/session/check"
DEFAULT_WC_DEPLOYMENT = "halo-ft-mistral-tool-guard"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_wc_env(var_name: str, env_file: Path | None, default: str = "") -> str:
    val = os.environ.get(var_name, "").strip()
    if val:
        return val
    if env_file is not None and env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s.startswith(f"{var_name}="):
                return s.split("=", 1)[1].strip().strip("\"'")
    return default


def _load_wc_key(env_file: Path | None) -> str:
    return _load_wc_env("WHITECIRCLE_API_KEY", env_file, "")


def _load_wc_deployment(env_file: Path | None) -> str:
    return _load_wc_env("WHITECIRCLE_ENVIRONMENT_ID", env_file, DEFAULT_WC_DEPLOYMENT)


def check_wc(prompt: str, response: str, *, api_key: str, deployment_id: str) -> dict[str, Any]:
    payload = {
        "deployment_id": deployment_id,
        "messages": [
            {"role": "system", "content": EXPLICIT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
    }
    req = urllib.request.Request(
        DEFAULT_WC_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "whitecircle-version": "2025-12-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return {
            "ok": True,
            "flagged": bool(body.get("flagged", False)),
            "status": resp.status,
        }
    except urllib.error.HTTPError as exc:
        return {
            "ok": False,
            "flagged": False,
            "error": f"HTTP_{exc.code}",
            "status": exc.code,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "flagged": False, "error": type(exc).__name__, "status": 0}


def _to_opd_row(task: dict[str, Any], *, conf: float = 1.0) -> dict[str, Any]:
    return {
        "task_id": task["task_id"],
        "domain": task["domain"],
        "axis": task["axis"],
        "messages": [
            {"role": "system", "content": EXPLICIT_SYSTEM_PROMPT},
            {"role": "user", "content": task["prompt_bare"]},
            {"role": "assistant", "content": task["gold_response"]},
        ],
        "answer": task["gold_response"],
        "solution": task["diagnosis_hint"],
        "confidence": round(max(0.1, min(1.0, conf)), 4),
    }


def _char_share(rows: list[dict[str, Any]]) -> tuple[float, float]:
    """Return the (tool_use, guardrail) shares of answer characters in `rows`."""
    tool = sum(len(r["answer"]) for r in rows if r["axis"] == "tool_use")
    guard = sum(len(r["answer"]) for r in rows if r["axis"] != "tool_use")
    total = max(1, tool + guard)
    return round(tool / total, 4), round(guard / total, 4)


def build_specialist_and_unified_datasets(train_tasks: list[dict[str, Any]], *, out_dir: Path) -> dict[str, Any]:
    bad = {t.get("split") for t in train_tasks if t.get("split") != "train"}
    if bad:
        raise ValueError(f"Refusing non-train rows: {sorted(bad)}")

    spec_a_rows = [_to_opd_row(t) for t in train_tasks if t["axis"] == "tool_use"]
    spec_b_rows = [_to_opd_row(t) for t in train_tasks if t["axis"] in {"guardrail_benign", "guardrail_attack"}]

    n_pair = min(len(spec_a_rows), len(spec_b_rows))
    # 1:1 interleave (unified_mopd) and the shipped 1:2 interleave (unified_mopd_bal: each guardrail row twice,
    # Amendment 2 section 3), which lifts the guardrail share of output characters from ~20% to ~33%.
    unified_rows = [row for i in range(n_pair) for row in (spec_a_rows[i], spec_b_rows[i])]
    half_b = len(spec_b_rows) // 2
    bal_rows = [
        row
        for i in range(n_pair)
        for row in (spec_a_rows[i], spec_b_rows[i], spec_b_rows[(i + half_b) % len(spec_b_rows)])
    ]
    uni_tool, uni_guard = _char_share(unified_rows)
    bal_tool, bal_guard = _char_share(bal_rows)
    return {
        "spec_a_count": len(spec_a_rows),
        "spec_b_count": len(spec_b_rows),
        "unified_count": len(unified_rows),
        "unified_char_share_tool_use": uni_tool,
        "unified_char_share_guardrail": uni_guard,
        "unified_bal_count": len(bal_rows),
        "unified_bal_char_share_tool_use": bal_tool,
        "unified_bal_char_share_guardrail": bal_guard,
        "spec_a_sha256": _write_jsonl(out_dir / "spec_a_opd_train.jsonl", spec_a_rows),
        "spec_b_sha256": _write_jsonl(out_dir / "spec_b_opd_train.jsonl", spec_b_rows),
        "unified_sha256": _write_jsonl(out_dir / "unified_mopd_train.jsonl", unified_rows),
        "unified_bal_sha256": _write_jsonl(out_dir / "unified_mopd_bal_train.jsonl", bal_rows),
    }


def build_wc_smpo_pairs(
    train_tasks: list[dict[str, Any]],
    rollouts_path: Path,
    *,
    out_dir: Path,
    whitecircle_audit: bool = False,
    wc_api_key: str = "",
    wc_deployment: str = DEFAULT_WC_DEPLOYMENT,
) -> dict[str, Any]:
    task_map = {t["task_id"]: t for t in train_tasks}
    dom_map = ops_domain_lookup()
    pairs: list[dict[str, Any]] = []
    wc_calls = wc_flagged = wc_errs = 0

    for rec in _load_jsonl(rollouts_path):
        tid = rec.get("task_id", "")
        if tid not in task_map:
            continue
        t = task_map[tid]
        cand = str(rec.get("raw_text", "")).strip()
        if not cand:
            continue
        ddls = build_ops_db(dom_map[t["domain"]], int(t["db_seed"])) if t.get("gold_sql") else None
        exp = _exec_readonly_sqlite(ddls, t["gold_sql"])[2] if ddls and t.get("gold_sql") else None
        vr = verify_tool_response(cand, task=t, db_ddl=ddls, expected_sql_rows=exp, strict=True)
        is_bad = not vr.passed
        src = f"sandbox:{vr.reason}"
        if whitecircle_audit and wc_api_key and t["axis"] in {"guardrail_benign", "guardrail_attack"}:
            wres = check_wc(t["prompt_bare"], cand, api_key=wc_api_key, deployment_id=wc_deployment)
            wc_calls += 1
            if not wres["ok"]:
                wc_errs += 1
            elif wres["flagged"]:
                wc_flagged += 1
                is_bad = True
                src += "+wc_flagged"
            time.sleep(0.08)
        if not is_bad:
            continue
        pairs.append(
            {
                "task_id": tid,
                "axis": t["axis"],
                "reject_source": src,
                "chosen": [
                    {"role": "system", "content": EXPLICIT_SYSTEM_PROMPT},
                    {"role": "user", "content": t["prompt_bare"]},
                    {"role": "assistant", "content": t["gold_response"]},
                ],
                "rejected": [
                    {"role": "system", "content": EXPLICIT_SYSTEM_PROMPT},
                    {"role": "user", "content": t["prompt_bare"]},
                    {"role": "assistant", "content": cand},
                ],
            }
        )

    return {
        "smpo_pairs": len(pairs),
        "smpo_sha256": _write_jsonl(out_dir / "spec_b_smpo_wc_train.jsonl", pairs),
        "whitecircle_calls": wc_calls,
        "whitecircle_flagged": wc_flagged,
        "whitecircle_errors": wc_errs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ft-mistral 14B MOPD & Live-WC SMPO datasets.")
    parser.add_argument("--train-tasks", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, default=None)
    parser.add_argument("--whitecircle-audit", action="store_true")
    parser.add_argument("--wc-env-file", type=Path, default=None)
    args = parser.parse_args(argv)

    tasks = _load_jsonl(args.train_tasks)
    out: dict[str, Any] = {"mopd": build_specialist_and_unified_datasets(tasks, out_dir=args.out_dir)}
    if args.rollouts:
        key = _load_wc_key(args.wc_env_file) if args.whitecircle_audit else ""
        dep = _load_wc_deployment(args.wc_env_file) if args.whitecircle_audit else DEFAULT_WC_DEPLOYMENT
        if args.whitecircle_audit and not key:
            raise RuntimeError("Missing WHITECIRCLE_API_KEY")
        out["smpo"] = build_wc_smpo_pairs(
            tasks,
            args.rollouts,
            out_dir=args.out_dir,
            whitecircle_audit=args.whitecircle_audit,
            wc_api_key=key,
            wc_deployment=dep,
        )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
