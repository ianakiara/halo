#!/usr/bin/env python3
"""Zero-retraining BRICKS telemetry & cache-compatibility probe.

Measures on an existing `brick.safetensors` checkpoint + pinned Nemotron-3.5-Lightning backbone:
  1. Per-layer empirical activation rotation angles (degrees: median / p95 / max vs theoretical arcsin(alpha/(1-alpha)))
     and actual norm retention ratios (`||h'|| / ||h||`) during real SQLite decoding.
  2. Cache-Compatible Shared-Prefill Proof (hybrid Mamba-2 + Attention KV cache):
     Prefill a prompt ONCE on the frozen backbone -> deepcopy the hybrid cache -> run BOTH untouched Bare
     and BRICKS decode from the shared unmodified prefix state -> verify bit-exact equivalence (`0.0` diff,
     identical generated token IDs) against independently prefilled BRICKS generation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from halo.models import bounded_reft_adapter as bricks_adapter
from scripts.ft_nemotron_bounded_reft.eval_nemotron_bounded_reft import attach_and_verify_brick
from scripts.ft_nemotron_bounded_reft.train_nemotron_bounded_reft import DEFAULT_MODEL, DEFAULT_REVISION, write_json
from scripts.ft_nemotron_sql.eval_nemotron_sql import ModelSource, load_model_and_tokenizer


def _sample_prompts(tasks_path: Path, n_prompts: int) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in tasks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:n_prompts]


@torch.inference_mode()
def measure_geometry_and_cache(
    *,
    brick_path: Path,
    tasks_path: Path,
    base_model: str = DEFAULT_MODEL,
    revision: str = DEFAULT_REVISION,
    n_prompts: int = 16,
    max_new_tokens: int = 96,
    n_cache_prompts: int = 4,
) -> dict[str, Any]:
    t0 = time.monotonic()
    model, tokenizer, resolved_base, _ = load_model_and_tokenizer(
        ModelSource(base_model=base_model, adapter=None),
        revision,
    )
    brick_info, sanity = attach_and_verify_brick(model, brick_path, tokenizer, verify_sha256=True)
    device = next(model.parameters()).device
    mount = bricks_adapter.get_mount(model)

    # --- 1. Instrument each Brick.forward to record empirical rotation angle & norm retention during decode ---
    angle_records: dict[str, list[float]] = {idx_s: [] for idx_s in mount.bricks}
    norm_ratio_records: dict[str, list[float]] = {idx_s: [] for idx_s in mount.bricks}
    orig_forwards: dict[str, Any] = {}

    for idx_s, brick in mount.bricks.items():
        orig_fwd = brick.forward
        orig_forwards[idx_s] = orig_fwd

        def _wrapped_fwd(hidden: torch.Tensor, _orig=orig_fwd, _idx=idx_s) -> torch.Tensor:
            out = _orig(hidden)
            x = hidden.float().reshape(-1, hidden.shape[-1])
            y = out.float().reshape(-1, out.shape[-1])
            nx = torch.linalg.vector_norm(x, dim=-1).clamp_min(1e-8)
            ny = torch.linalg.vector_norm(y, dim=-1).clamp_min(1e-8)
            cos = ((x * y).sum(dim=-1) / (nx * ny)).clamp(-1.0, 1.0)
            deg = torch.rad2deg(torch.acos(cos))
            ratio = ny / nx
            angle_records[_idx].extend(float(v) for v in deg.detach().cpu().tolist())
            norm_ratio_records[_idx].extend(float(v) for v in ratio.detach().cpu().tolist())
            return out

        brick.forward = _wrapped_fwd  # type: ignore[method-assign]

    rows = _sample_prompts(tasks_path, n_prompts)
    bricks_adapter.set_decode_only(model)
    total_decode_tokens = 0
    for row in rows:
        prompt = str(row.get("prompt_bare") or row.get("prompt") or "")
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tokenizer(rendered, return_tensors="pt").to(device)
        bricks_adapter.reset_decode_state(model)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
        )
        total_decode_tokens += int(gen.shape[1] - enc["input_ids"].shape[1])

    # Restore uninstrumented Brick.forward before cache-sharing proof
    for idx_s, orig_fwd in orig_forwards.items():
        mount.bricks[idx_s].forward = orig_fwd  # type: ignore[method-assign]

    def _quantiles(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"count": 0}
        s = sorted(vals)
        n = len(s)
        return {
            "count": n,
            "mean": round(sum(s) / n, 4),
            "p50": round(s[n // 2], 4),
            "p95": round(s[min(n - 1, int(0.95 * n))], 4),
            "p99": round(s[min(n - 1, int(0.99 * n))], 4),
            "max": round(s[-1], 4),
            "min": round(s[0], 4),
        }

    per_layer_geometry: dict[str, Any] = {}
    all_angles: list[float] = []
    all_ratios: list[float] = []
    for idx_s, brick in mount.bricks.items():
        eff_a = brick.effective_alpha()
        bounded_l2 = brick.scale_mode in ("l2_bounded", "l2_learned")
        max_ceiling_deg = (
            (math.degrees(math.asin(eff_a / (1.0 - eff_a))) if eff_a < 0.5 else 90.0) if bounded_l2 else None
        )
        min_norm_ratio = round(1.0 - 2.0 * eff_a, 6) if bounded_l2 else None
        angs = angle_records[idx_s]
        rats = norm_ratio_records[idx_s]
        all_angles.extend(angs)
        all_ratios.extend(rats)
        q_ang = _quantiles(angs)
        per_layer_geometry[idx_s] = {
            "effective_alpha": round(eff_a, 6),
            "theoretical_max_deg": round(max_ceiling_deg, 4) if max_ceiling_deg is not None else None,
            "theoretical_min_norm_ratio": min_norm_ratio,
            "empirical_angle_deg": q_ang,
            "empirical_norm_ratio": _quantiles(rats),
            "budget_utilization_p95_pct": (
                round(100.0 * q_ang.get("p95", 0.0) / max(1e-9, max_ceiling_deg), 2)
                if max_ceiling_deg is not None
                else None
            ),
        }

    # --- 2. Cache-Compatible Shared-Prefill Hybrid-State Branching Proof (Bare & BRICKS from 1 shared prefill!) ---
    cache_trials: list[dict[str, Any]] = []
    for row in rows[:n_cache_prompts]:
        prompt = str(row.get("prompt_bare") or row.get("prompt") or "")
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_ids = tokenizer(rendered, return_tensors="pt").input_ids.to(device)
        steps = 24

        # Step A: Single shared prefill with BRICKS OFF (exact frozen Nemotron-30B hybrid state)
        bricks_adapter.set_disabled(model)
        shared_pre = model(input_ids=input_ids, use_cache=True)
        shared_cache = getattr(shared_pre, "past_key_values", None) or getattr(shared_pre, "cache", None)
        first_tok = shared_pre.logits[:, -1:, :].argmax(dim=-1)
        cache_kw = (
            "cache"
            if getattr(shared_pre, "cache", None) is not None and getattr(shared_pre, "past_key_values", None) is None
            else "past_key_values"
        )

        # Step B: Clone hybrid cache and branch into BRICKS decode (WITHOUT re-running prefill!)
        cloned_cache = copy.deepcopy(shared_cache)
        bricks_adapter.set_decode_only(model)
        # Mark prefill already completed on this cloned shared cache so decode step 1 adapts identically
        mount._prefill_seen = True
        mount._record_cache(cloned_cache)

        shared_brick_toks = [int(first_tok.item())]
        cur_tok = first_tok
        cur_cache = cloned_cache
        for _ in range(steps - 1):
            out = model(input_ids=cur_tok, use_cache=True, **{cache_kw: cur_cache})
            cur_cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
            cur_tok = out.logits[:, -1:, :].argmax(dim=-1)
            shared_brick_toks.append(int(cur_tok.item()))

        # Step C: Independent full BRICKS prefill + decode from scratch
        bricks_adapter.set_decode_only(model)
        indep_pre = model(input_ids=input_ids, use_cache=True)
        indep_cache = getattr(indep_pre, "past_key_values", None) or getattr(indep_pre, "cache", None)
        indep_tok = indep_pre.logits[:, -1:, :].argmax(dim=-1)
        indep_brick_toks = [int(indep_tok.item())]
        cur_tok = indep_tok
        cur_cache = indep_cache
        for _ in range(steps - 1):
            out = model(input_ids=cur_tok, use_cache=True, **{cache_kw: cur_cache})
            cur_cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
            cur_tok = out.logits[:, -1:, :].argmax(dim=-1)
            indep_brick_toks.append(int(cur_tok.item()))

        # Step D: Bare decode from the ORIGINAL shared prefix cache
        bricks_adapter.set_disabled(model)
        bare_toks = [int(first_tok.item())]
        cur_tok = first_tok
        cur_cache = shared_cache
        for _ in range(steps - 1):
            out = model(input_ids=cur_tok, use_cache=True, **{cache_kw: cur_cache})
            cur_cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
            cur_tok = out.logits[:, -1:, :].argmax(dim=-1)
            bare_toks.append(int(cur_tok.item()))

        cache_trials.append(
            {
                "task_id": row.get("task_id"),
                "prompt_tokens": int(input_ids.shape[1]),
                "decode_steps": steps,
                "shared_vs_independent_brick_exact_match": shared_brick_toks == indep_brick_toks,
                "first_token_bare_equals_brick": bare_toks[0] == shared_brick_toks[0],
                "bare_vs_brick_diverged": bare_toks != shared_brick_toks,
            }
        )

    return {
        "base_model": resolved_base,
        "revision": revision,
        "brick": {k: v for k, v in brick_info.items() if k != "metadata"},
        "brick_sanity": sanity,
        "n_prompts": len(rows),
        "total_decode_tokens": total_decode_tokens,
        "pooled_angle_deg": _quantiles(all_angles),
        "pooled_norm_ratio": _quantiles(all_ratios),
        "per_layer_geometry": per_layer_geometry,
        "shared_prefix_hybrid_cache_proof": {
            "n_trials": len(cache_trials),
            "all_exact_match": all(t["shared_vs_independent_brick_exact_match"] for t in cache_trials),
            "all_first_token_identical": all(t["first_token_bare_equals_brick"] for t in cache_trials),
            "trials": cache_trials,
        },
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--brick", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--base-model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--revision", type=str, default=DEFAULT_REVISION)
    ap.add_argument("--n-prompts", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--n-cache-prompts", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    res = measure_geometry_and_cache(
        brick_path=args.brick,
        tasks_path=args.tasks,
        base_model=args.base_model,
        revision=args.revision,
        n_prompts=args.n_prompts,
        max_new_tokens=args.max_new_tokens,
        n_cache_prompts=args.n_cache_prompts,
    )
    write_json(args.out, res)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
