"""Paired latency (tok/s) and peak VRAM benchmark: Bare vs Full LoRA vs BRICKS on Nemotron-H."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.models import bounded_reft_adapter as bricks_adapter
from halo.models.families.nemotron_h import apply_nemotron_h_patches


def _time_generate(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    warmup: int = 1,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    rendered = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for p in prompts
    ]
    enc = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    in_len = int(input_ids.shape[1])

    with torch.no_grad():
        for _ in range(warmup):
            _ = model.generate(
                input_ids=input_ids[:2],
                attention_mask=attention_mask[:2],
                max_new_tokens=16,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    gen = out[:, in_len:]
    eos_id = tokenizer.eos_token_id
    tok_counts: list[int] = []
    for row in gen.tolist():
        if eos_id in row:
            tok_counts.append(row.index(eos_id) + 1)
        else:
            tok_counts.append(len(row))
    total_gen_tokens = sum(tok_counts)
    return {
        "batch_size": len(prompts),
        "prompt_tokens_padded": in_len,
        "total_gen_tokens": total_gen_tokens,
        "mean_gen_tokens": round(total_gen_tokens / max(1, len(prompts)), 2),
        "wall_seconds": round(wall_s, 3),
        "gen_tok_per_sec": round(total_gen_tokens / max(1e-6, wall_s), 2),
        "peak_vram_gb": round(peak_gb, 3),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
    ap.add_argument("--revision", default="a9904d24bcc1d289a1950fa9d2b978c47cf903b9")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--brick", type=Path, required=True)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--n-prompts", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    apply_nemotron_h_patches()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    rows = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = [str(r.get("prompt_bare") or r.get("prompt") or "") for r in rows[: args.n_prompts]]

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    ).eval()

    # Load BRICKS onto the same model instance so Bare (OFF) vs BRICKS (decode_only) is strictly paired!
    brick_meta = bricks_adapter.load_brick(model, args.brick, verify_sha256=True, attach_if_needed=True, freeze=True)

    paired: dict[str, list[dict[str, Any]]] = {"bare": [], "bricks": []}
    for rep in range(args.repeats):
        order = ("bare", "bricks") if rep % 2 == 0 else ("bricks", "bare")
        for arm in order:
            if arm == "bare":
                bricks_adapter.set_disabled(model)
            else:
                bricks_adapter.set_decode_only(model)
            res = _time_generate(
                model,
                tokenizer,
                prompts,
                max_new_tokens=args.max_new_tokens,
                warmup=1 if rep == 0 else 0,
            )
            paired[arm].append(res)

    bricks_adapter.detach(model)
    lora_runs: list[dict[str, Any]] = []
    if args.lora is not None and args.lora.exists():
        peft_model = PeftModel.from_pretrained(model, str(args.lora), is_trainable=False).eval()
        for rep in range(args.repeats):
            lora_runs.append(
                _time_generate(
                    peft_model,
                    tokenizer,
                    prompts,
                    max_new_tokens=args.max_new_tokens,
                    warmup=1 if rep == 0 else 0,
                )
            )
        del peft_model

    def _agg(xs: list[dict[str, Any]]) -> dict[str, Any]:
        tps = sorted(x["gen_tok_per_sec"] for x in xs)
        ws = sorted(x["wall_seconds"] for x in xs)
        vr = sorted(x["peak_vram_gb"] for x in xs)
        mid = len(xs) // 2
        return {
            "repeats": len(xs),
            "median_gen_tok_per_sec": tps[mid],
            "median_wall_seconds": ws[mid],
            "median_peak_vram_gb": vr[mid],
            "runs": xs,
        }

    bare_agg = _agg(paired["bare"])
    bricks_agg = _agg(paired["bricks"])
    report: dict[str, Any] = {
        "model": args.model,
        "revision": args.revision,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_prompts": len(prompts),
        "max_new_tokens": args.max_new_tokens,
        "brick_sha256": brick_meta["sha256"],
        "brick_trainable_params": sum(p.numel() for p in bricks_adapter.get_mount(model).parameters())
        if hasattr(model, "_brick_mount")
        else brick_meta.get("trainable_parameters"),
        "bare": bare_agg,
        "bricks": bricks_agg,
        "bricks_vs_bare_tok_s_ratio": round(
            bricks_agg["median_gen_tok_per_sec"] / max(1e-6, bare_agg["median_gen_tok_per_sec"]), 4
        ),
        "bricks_vs_bare_vram_delta_gb": round(bricks_agg["median_peak_vram_gb"] - bare_agg["median_peak_vram_gb"], 3),
    }
    if lora_runs:
        lora_agg = _agg(lora_runs)
        report["lora_v31"] = lora_agg
        report["lora_vs_bare_tok_s_ratio"] = round(
            lora_agg["median_gen_tok_per_sec"] / max(1e-6, bare_agg["median_gen_tok_per_sec"]), 4
        )
        report["lora_vs_bare_vram_delta_gb"] = round(
            lora_agg["median_peak_vram_gb"] - bare_agg["median_peak_vram_gb"], 3
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
