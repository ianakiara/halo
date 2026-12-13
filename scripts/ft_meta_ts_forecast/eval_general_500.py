"""General-500 G1 non-regression evaluator for Muse-Glimmer-30B (300 MMLU + 200 AQuA-RAT)."""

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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.ft_meta_ts_forecast.eval_ts_forecast import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    DEFAULT_CHAT_TEMPLATE,
    _load_model_and_tokenizer,
    _set_global_seed,
    adapter_fingerprint,
    collect_env_stamp,
)
from scripts.ft_meta_ts_forecast.metrics import extract_muse_glimmer_channels, paired_bootstrap_delta

logger = logging.getLogger(__name__)

DEFAULT_TASKS_PATH = Path("configs/ft_meta_ts_forecast/general_regression_500.jsonl")
LOCKED_PACK_SHA256 = "33fbbd655c6566a672537a535e2b30a9439f861002557df6b0d8b5cc3e143aa6"

_STRICT_ANS_RE = re.compile(
    r"(?:^|\n)\s*(?:\*{0,2})Answer(?:\*{0,2})\s*:\s*\(?([A-E])\)?\b\.?\s*$",
    re.IGNORECASE,
)
_BOXED_RE = re.compile(r"\\boxed\{\s*\(?([A-E])\)?\s*\}", re.IGNORECASE)
_FALLBACK_ANS_RE = re.compile(
    r"(?:final\s+answer|answer|choice|option)\s*(?:is|:)?\s*\*{0,2}\(?([A-E])\)?\*{0,2}\b",
    re.IGNORECASE,
)


def default_g1_out_dir() -> Path:
    """Resolve out-of-repo G1 output directory."""
    root = os.environ.get("FT_META_OUT_DIR")
    base = Path(root) if root else Path(tempfile.gettempdir())
    return base / "ft_meta_g1_eval"


def extract_mcq_letter(text: str, choices: Sequence[str]) -> tuple[str | None, str]:
    """Extract multiple-choice letter A-E via strict Answer line, boxed, or last fallback match."""
    valid = {c.upper() for c in choices}
    m = _STRICT_ANS_RE.search(text.strip())
    if m and m.group(1).upper() in valid:
        return m.group(1).upper(), "strict"
    boxed = _BOXED_RE.findall(text)
    for letter in reversed(boxed):
        if letter.upper() in valid:
            return letter.upper(), "boxed"
    fb = _FALLBACK_ANS_RE.findall(text)
    for letter in reversed(fb):
        if letter.upper() in valid:
            return letter.upper(), "fallback"
    return None, "none"


def _evaluate_items(
    model: Any,
    tokenizer: Any,
    stop_ids: list[int],
    tasks: Sequence[dict[str, Any]],
    *,
    arm: str,
    max_new_tokens: int,
    batch_size: int,
    reasoning_effort: str,
) -> list[dict[str, Any]]:
    torch = importlib.import_module("torch")
    _set_global_seed(101, torch)

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": t["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        for t in tasks
    ]

    use_peft_toggle = hasattr(model, "disable_adapter") and arm == "bare"
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        ctx_mgr = model.disable_adapter() if use_peft_toggle else None
        if ctx_mgr is not None:
            ctx_mgr.__enter__()
        try:
            for start in range(0, len(prompts), batch_size):
                batch_tasks = tasks[start : start + batch_size]
                batch_prompts = prompts[start : start + batch_size]
                enc = tokenizer(
                    batch_prompts,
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
                for i, task in enumerate(batch_tasks):
                    new_ids = out_ids[i, prompt_w:]
                    non_pad = (new_ids != tokenizer.pad_token_id).nonzero(as_tuple=False)
                    trimmed = new_ids[: int(non_pad[-1].item()) + 1] if len(non_pad) > 0 else new_ids[:0]
                    n_new = int(trimmed.numel())
                    decoded = tokenizer.decode(trimmed, skip_special_tokens=False)
                    reasoning_text, user_text = extract_muse_glimmer_channels(decoded)
                    pred, match_kind = extract_mcq_letter(user_text, task["choices"])
                    at_cap = n_new >= max_new_tokens
                    rows.append(
                        {
                            "id": task["id"],
                            "benchmark": task["benchmark"],
                            "gold": task["gold"],
                            "pred": pred,
                            "match_kind": match_kind,
                            "correct": 1.0 if pred == task["gold"] else 0.0,
                            "at_cap": 1.0 if at_cap else 0.0,
                            "n_new_tokens": n_new,
                            "reasoning_tokens": len(tokenizer.encode(reasoning_text, add_special_tokens=False))
                            if reasoning_text
                            else 0,
                            "user_text_head": user_text[:200],
                        }
                    )
        finally:
            if ctx_mgr is not None:
                ctx_mgr.__exit__(None, None, None)
    return rows


def _stratified_subset(tasks: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select deterministic 60% MMLU / 40% AQuA-RAT stratified subset when limit < len(tasks)."""
    if limit <= 0 or limit >= len(tasks):
        return list(tasks)
    mmlu = [t for t in tasks if t["benchmark"] == "mmlu"]
    aqua = [t for t in tasks if t["benchmark"] == "aqua_rat"]
    n_mmlu = min(len(mmlu), max(1, round(limit * len(mmlu) / len(tasks))))
    n_aqua = min(len(aqua), max(0, limit - n_mmlu))
    return mmlu[:n_mmlu] + aqua[:n_aqua]


def run_g1(
    *,
    tasks_path: Path,
    out_dir: Path,
    adapter_path: str,
    base_model: str = DEFAULT_BASE_MODEL,
    base_revision: str = DEFAULT_BASE_REVISION,
    template_path: Path = DEFAULT_CHAT_TEMPLATE,
    reasoning_effort: str = "low",
    max_new_tokens: int = 1024,
    ladder_max_new_tokens: int = 4096,
    batch_size: int = 16,
    attn_implementation: str = "auto",
    limit: int | None = None,
    bare_cache: Path | None = None,
) -> dict[str, Any]:
    """Run Base vs Trained on the locked 500-item G1 pack with optional cap ladder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_bytes = tasks_path.read_bytes()
    pack_sha = hashlib.sha256(raw_bytes).hexdigest()
    if pack_sha != LOCKED_PACK_SHA256:
        raise ValueError(f"G1 pack SHA-256 mismatch: {pack_sha} != {LOCKED_PACK_SHA256}")

    all_tasks = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    tasks = _stratified_subset(all_tasks, limit) if limit else all_tasks
    task_by_id = {t["id"]: t for t in tasks}

    model, tokenizer, stop_ids = _load_model_and_tokenizer(
        base_model,
        base_revision,
        adapter_path,
        template_path,
        attn_implementation,
    )

    t0 = time.perf_counter()
    cached_bare_by_id: dict[str, dict[str, Any]] = {}
    if bare_cache is not None and bare_cache.is_file():
        for line in bare_cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cached_bare_by_id[row["id"]] = row

    if all(t["id"] in cached_bare_by_id for t in tasks):
        bare_rows = [cached_bare_by_id[t["id"]] for t in tasks]
        bare_from_cache = True
    else:
        bare_rows = _evaluate_items(
            model,
            tokenizer,
            stop_ids,
            tasks,
            arm="bare",
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            reasoning_effort=reasoning_effort,
        )
        bare_from_cache = False

    trained_rows = _evaluate_items(
        model,
        tokenizer,
        stop_ids,
        tasks,
        arm="trained",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
    )

    capped_ids = sorted({r["id"] for r in (*bare_rows, *trained_rows) if r["at_cap"] > 0.0})
    cap_rate = len(capped_ids) / len(tasks)
    final_cap = max_new_tokens
    if cap_rate > 0.01 and ladder_max_new_tokens > max_new_tokens:
        logger.info(f"Re-running {len(capped_ids)} capped G1 items at max_new_tokens={ladder_max_new_tokens}")
        rerun_tasks = [task_by_id[tid] for tid in capped_ids]
        if not bare_from_cache:
            bare_capped = [t for t in rerun_tasks if any(r["id"] == t["id"] and r["at_cap"] > 0.0 for r in bare_rows)]
            if bare_capped:
                bare_rerun = {
                    r["id"]: r
                    for r in _evaluate_items(
                        model,
                        tokenizer,
                        stop_ids,
                        bare_capped,
                        arm="bare",
                        max_new_tokens=ladder_max_new_tokens,
                        batch_size=max(4, batch_size // 2),
                        reasoning_effort=reasoning_effort,
                    )
                }
                bare_rows = [bare_rerun.get(r["id"], r) for r in bare_rows]
        trained_capped = [
            t for t in rerun_tasks if any(r["id"] == t["id"] and r["at_cap"] > 0.0 for r in trained_rows)
        ]
        if trained_capped:
            trained_rerun = {
                r["id"]: r
                for r in _evaluate_items(
                    model,
                    tokenizer,
                    stop_ids,
                    trained_capped,
                    arm="trained",
                    max_new_tokens=ladder_max_new_tokens,
                    batch_size=max(4, batch_size // 2),
                    reasoning_effort=reasoning_effort,
                )
            }
            trained_rows = [trained_rerun.get(r["id"], r) for r in trained_rows]
        final_cap = ladder_max_new_tokens

    (out_dir / "bare_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in bare_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "trained_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in trained_rows) + "\n", encoding="utf-8"
    )

    wall_s = time.perf_counter() - t0
    bare_acc = sum(r["correct"] for r in bare_rows) / len(bare_rows)
    trained_acc = sum(r["correct"] for r in trained_rows) / len(trained_rows)
    delta = trained_acc - bare_acc
    boot = paired_bootstrap_delta(bare_rows, trained_rows, "correct")

    by_bench: dict[str, dict[str, float]] = {}
    for bench in ("mmlu", "aqua_rat"):
        b_sub = [r for r in bare_rows if r["benchmark"] == bench]
        t_sub = [r for r in trained_rows if r["benchmark"] == bench]
        if b_sub and t_sub:
            ba = sum(r["correct"] for r in b_sub) / len(b_sub)
            ta = sum(r["correct"] for r in t_sub) / len(t_sub)
            by_bench[bench] = {
                "n": len(b_sub),
                "bare_accuracy": ba,
                "trained_accuracy": ta,
                "delta": ta - ba,
            }

    passed = delta >= -0.0200
    payload = {
        "pack_sha256": pack_sha,
        "n_tasks": len(tasks),
        "bare_from_cache": bare_from_cache,
        "reasoning_effort": reasoning_effort,
        "initial_cap": max_new_tokens,
        "final_cap": final_cap,
        "bare_accuracy": bare_acc,
        "trained_accuracy": trained_acc,
        "delta": delta,
        "paired_bootstrap": boot,
        "bare_at_cap_count": int(sum(r["at_cap"] for r in bare_rows)),
        "trained_at_cap_count": int(sum(r["at_cap"] for r in trained_rows)),
        "by_benchmark": by_bench,
        "verdict": "NON_REGRESSION_PASS" if passed else "NON_REGRESSION_FAIL",
        "wall_seconds": round(wall_s, 3),
        "adapter_fingerprint": adapter_fingerprint(Path(adapter_path)) if Path(adapter_path).is_dir() else {},
        "env": collect_env_stamp(),
    }
    (out_dir / "g1_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run General-500 G1 non-regression on Muse-Glimmer-30B.")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument("--adapter", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, default=default_g1_out_dir())
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--base-revision", type=str, default=DEFAULT_BASE_REVISION)
    parser.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--ladder-max-new-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--attn-implementation", type=str, default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bare-cache", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    res = run_g1(
        tasks_path=args.tasks,
        out_dir=args.out_dir,
        adapter_path=args.adapter,
        base_model=args.base_model,
        base_revision=args.base_revision,
        template_path=args.chat_template,
        reasoning_effort=args.reasoning_effort,
        max_new_tokens=args.max_new_tokens,
        ladder_max_new_tokens=args.ladder_max_new_tokens,
        batch_size=args.batch_size,
        attn_implementation=args.attn_implementation,
        limit=args.limit,
        bare_cache=args.bare_cache,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["verdict"] == "NON_REGRESSION_PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
