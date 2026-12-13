#!/usr/bin/env python3
"""P40b5c: where SM120 FA4 varlen breaks, whether a per-segment route avoids it, and how often the five published forms
that missed the P40b5 kernel bound miss it again on fresh seeds.

Reuses fa4_parity.py (P40b5, unchanged: the reference, the rule, the capture of the FA4 call) and the locked
``_run_fa4_direct``. Three parts, each per distinct attention layer of Muse-Glimmer-30B:

1. Segment-domain map: one-row varlen batches with the segment layouts below go through the locked call; the captured
   FA4 varlen call is judged at the kernel level (out, dq, dk, dv, loss vs the fp32 SDPA reference, P40b5's rule).
2. Candidate guard routes on the same captured q, k, v and the same reference: each segment as its own one-row dense
   FA4 call (``flash_attn_func``, same scale, causal, deterministic and window), and each segment through PyTorch's
   SDPA (default backend; an explicit window mask only where the window bites).
3. Seeds: P40b5's five published forms over the kernel bound (v1 2048x1 varlen, v1 4096x1 varlen, v1 2048x5 dense,
   v1 2048x5 dense_row, v0 4096x2 dense_row), five fresh seeds each, both levels as in P40b5.

Characterization, not a gate: the output names the layouts that fail, the routes that pass on all of them, and the
per-form count of seeds over the bound. Exit 0 = measured, 2 = environment refused, 4 = incomplete.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fa4_parity as P  # noqa: E402

LAYOUTS = {
    "1seg_aligned_1024": (1024,),
    "1seg_odd_1000": (1000,),
    "1seg_odd_1031": (1031,),
    "1seg_odd_4097": (4097,),
    "2seg_aligned_512": (512, 512),
    "2seg_aligned_2048": (2048, 2048),
    "2seg_odd": (549, 475),
    "3seg_ragged_1024": (549, 245, 230),
    "8seg_aligned": (128,) * 8,
    "8seg_odd": (97, 131, 160, 65, 200, 111, 150, 110),
    "2seg_len1_first": (1, 1023),
}
MARGINAL = (  # (variant index, seq, batch, form) from P40b5 VERDICT.txt
    (1, 2048, 1, "varlen"),
    (1, 4096, 1, "varlen"),
    (1, 2048, 5, "dense"),
    (1, 2048, 5, "dense_row"),
    (0, 4096, 2, "dense_row"),
)
SEEDS = (5001, 5002, 5003, 5004, 5005)


def route_dense_per_segment(fa4, q, k, v, kwargs):
    """Each varlen segment as a one-row dense FA4 call with the varlen call's scale, causal, deterministic, window."""
    cu = kwargs["cu_seqlens_q"].tolist()
    dense = {key: kwargs[key] for key in ("softmax_scale", "causal", "deterministic", "window_size") if key in kwargs}
    outs = []
    for start, end in zip(cu[:-1], cu[1:]):
        o = fa4.flash_attn_func(q[start:end].unsqueeze(0), k[start:end].unsqueeze(0), v[start:end].unsqueeze(0), **dense)
        outs.append((o[0] if isinstance(o, tuple) else o).squeeze(0))
    return torch.cat(outs)


def route_sdpa_per_segment(fa4, q, k, v, kwargs):
    """Each varlen segment through PyTorch's SDPA (default backend), GQA by repeated kv heads; causal by flag, and an
    explicit mask only where the sliding window is shorter than the segment."""
    cu = kwargs["cu_seqlens_q"].tolist()
    scale, causal = kwargs["softmax_scale"], kwargs["causal"]
    left, right = P.window_of(kwargs)
    group = q.shape[1] // k.shape[1]
    outs = []
    for start, end in zip(cu[:-1], cu[1:]):
        length = end - start
        qs = q[start:end].transpose(0, 1).unsqueeze(0)
        ks = k[start:end].repeat_interleave(group, 1).transpose(0, 1).unsqueeze(0)
        vs = v[start:end].repeat_interleave(group, 1).transpose(0, 1).unsqueeze(0)
        if causal and (left < 0 or length <= left + 1):  # causal: the right edge never bites; a window >= the segment is moot
            o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=scale)
        else:
            mask = P.allowed_mask(length, causal, left, right, q.device)
            o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask, scale=scale)
        outs.append(o.squeeze(0).transpose(0, 1))
    return torch.cat(outs)


ROUTES = {"dense_per_segment": route_dense_per_segment, "sdpa_per_segment": route_sdpa_per_segment}


def judge_impl(fn, q, k, v, d_tok, ref, base) -> dict:
    lq, lk, lv = (t.detach().clone().requires_grad_() for t in (q, k, v))
    out = fn(lq, lk, lv)
    out.backward(d_tok)
    got = (out, lq.grad, lk.grad, lv.grad)
    level = {name: P.compare(g, r, b) for name, g, r, b in zip(("out", "dq", "dk", "dv"), got, ref, base)}
    level["loss"] = P.compare_loss(out, ref[0], base[0], d_tok)
    return level


def worst(level: dict) -> float:
    ratios = [v["max_abs_fa4"] / v["bound"] if v["bound"] else math.inf for k, v in level.items() if k != "loss"]
    return max(ratios) if ratios else math.nan


def domain_case(mg, fa4, attn, name, segments, seed, device) -> dict:
    """The locked call on a one-row varlen batch with ``segments``; then the captured FA4 call and both routes judged
    against one reference."""
    seq = sum(segments)
    heads, kv_heads, dim = attn.config.num_attention_heads, attn.config.num_key_value_heads, attn.head_dim
    gen = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)

    qp, kp, vp = (randn(1, seq, n * dim).requires_grad_() for n in (heads, kv_heads, kv_heads))
    hidden = torch.empty(1, seq, 1, device=device, dtype=torch.bfloat16)
    form = {"form": name, "rows": 1, "segments": segments, "published": False, "fa4_fn": "flash_attn_varlen_func"}
    kwargs = P.form_kwargs(form, seq, device)
    record = {"layout": name, "segments": list(segments), "seq": seq}
    calls: list = []
    with P.capture_fa4(fa4, calls):
        result = mg._run_fa4_direct(attn, qp, kp, vp, hidden, None, None, kwargs)
    if result is None or len(calls) != 1:
        record["path"] = "refused" if result is None else f"{len(calls)} FA4 calls"
        record["path_ok"] = False
        return record
    call = calls[0]
    record["path"], record["path_ok"] = call["fn"], call["fn"] == "flash_attn_varlen_func"
    record["fa4_kwargs"] = P.describe_kwargs(call["kwargs"])
    flash_kwargs = call["kwargs"]
    cu = flash_kwargs["cu_seqlens_q"].tolist()
    segs = list(zip(cu[:-1], cu[1:]))
    scale, causal, window = flash_kwargs["softmax_scale"], flash_kwargs["causal"], P.window_of(flash_kwargs)
    record["window"] = list(window)
    q, k, v = call["q"], call["k"], call["v"]
    d_tok = randn(*q.shape)
    ref = P.reference_attention(q, k, v, d_tok, segs, scale, causal, window, torch.float32)
    base = P.reference_attention(q, k, v, d_tok, segs, scale, causal, window, torch.bfloat16)

    def varlen(lq, lk, lv):
        o = fa4.flash_attn_varlen_func(lq, lk, lv, *call["args"], **flash_kwargs)
        return o[0] if isinstance(o, tuple) else o

    impls = {"fa4_varlen": varlen}
    impls.update({key: (lambda lq, lk, lv, fn=fn: fn(fa4, lq, lk, lv, flash_kwargs)) for key, fn in ROUTES.items()})
    for key, fn in impls.items():
        try:
            level = judge_impl(fn, q, k, v, d_tok, ref, base)
            record[key] = {"ok": P.judge(level), "worst": worst(level), "level": level,
                           "failing": [n for n, x in level.items() if not x["ok"]]}
        except Exception as exc:  # noqa: BLE001 - a route that raises is a result
            record[key] = {"ok": False, "error": repr(exc)}
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--fa4-expect", default="4.0.0b37")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    import transformers  # noqa: PLC0415

    env = {"torch": torch.__version__, "transformers": transformers.__version__, "flash_attn_4": P.fa4_version(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None}
    print(f"[p40b5c] env {json.dumps(env)}", flush=True)
    if not torch.cuda.is_available() or env["capability"][0] != 12 or env["flash_attn_4"] != args.fa4_expect:
        (out_dir / "VERDICT.txt").write_text(f"REFUSED env {json.dumps(env)}\n")
        return 2
    from transformers import AutoConfig  # noqa: PLC0415
    from transformers.models.muse_glimmer import modeling_muse_glimmer as hf  # noqa: PLC0415

    from halo.models.families import muse_glimmer as mg  # noqa: PLC0415

    fa4 = mg._load_fa4()
    text_config = AutoConfig.from_pretrained(P.MODEL, revision=P.REVISION).get_text_config()
    text_config._attn_implementation = "flash_attention_4"
    variants = P.attention_variants(hf, text_config)
    device = torch.device("cuda")
    summary = {"env": env, "variants": [{k: v for k, v in var.items() if k != "attn"} for var in variants],
               "domain": [], "seeds": []}
    errors = 0

    def save(state):
        (out_dir / "results.json").write_text(json.dumps({**summary, "state": state}, indent=1, default=str) + "\n")

    seed = 7000
    for vi, var in enumerate(variants):
        for name, segments in LAYOUTS.items():
            seed += 1
            t0 = time.time()
            try:
                record = domain_case(mg, fa4, var["attn"], name, segments, seed, device)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                record = {"layout": name, "error": repr(exc), "traceback": traceback.format_exc()[-2000:]}
            record.update(variant=vi, seconds=round(time.time() - t0, 2))
            summary["domain"].append(record)
            routes = " ".join(f"{k}={'ok' if record.get(k, {}).get('ok') else 'FAIL'}"
                              f"({record.get(k, {}).get('worst', float('nan')):.2f})"
                              for k in ("fa4_varlen", *ROUTES))
            print(f"[p40b5c] domain v{vi} {name:<18} {record.get('path', record.get('error', '-'))[:24]:<24} {routes}",
                  flush=True)
            save("partial")
            torch.cuda.empty_cache()
    for vi, seq, batch, form_name in MARGINAL:
        form = next(f for f in P.forms(seq, batch) if f["form"] == form_name)
        for s in SEEDS:
            t0 = time.time()
            try:
                record = P.run_case(mg, fa4, variants[vi]["attn"], seq, form, s, device)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                record = {"error": repr(exc), "traceback": traceback.format_exc()[-2000:]}
            record.update(variant=vi, point=f"{seq}x{batch}", form=form_name, seed=s, seconds=round(time.time() - t0, 2))
            for lvl in ("kernel", "path_level"):
                if lvl in record:
                    record[f"{lvl}_worst"] = worst(record[lvl])
            summary["seeds"].append(record)
            print(f"[p40b5c] seed v{vi} {seq}x{batch} {form_name:<9} seed {s} kernel_ok={record.get('kernel_ok')} "
                  f"({record.get('kernel_worst', float('nan')):.3f}) path_ok={record.get('path_level_ok')} "
                  f"({record.get('path_level_worst', float('nan')):.3f})", flush=True)
            save("partial")
            torch.cuda.empty_cache()

    lines = []
    failing_layouts = sorted({(r["variant"], r["layout"]) for r in summary["domain"]
                              if not r.get("fa4_varlen", {}).get("ok")})
    lines.append(f"DOMAIN fa4_varlen fails on {len(failing_layouts)}/{len(summary['domain'])} (variant, layout): "
                 + ", ".join(f"v{v}:{n}" for v, n in failing_layouts))
    for key in ROUTES:
        bad = [f"v{r['variant']}:{r['layout']}" for r in summary["domain"] if not r.get(key, {}).get("ok")]
        lines.append(f"ROUTE {key}: {'passes every layout' if not bad else 'fails on ' + ', '.join(bad)}")
    for vi, seq, batch, form_name in MARGINAL:
        rows = [r for r in summary["seeds"] if r.get("variant") == vi and r.get("point") == f"{seq}x{batch}"
                and r.get("form") == form_name]
        over = sum(1 for r in rows if not r.get("kernel_ok"))
        lines.append(f"SEEDS v{vi} {seq}x{batch} {form_name}: kernel over bound {over}/{len(rows)} "
                     f"(worst {max((r.get('kernel_worst', math.nan) for r in rows), default=math.nan):.3f}); "
                     f"path level over {sum(1 for r in rows if not r.get('path_level_ok'))}/{len(rows)}")
    for r in summary["domain"]:
        lines.append(f"v{r['variant']} {r['layout']} segs={r.get('segments')} path={r.get('path', r.get('error'))} "
                     + " ".join(f"{k}:{'ok' if r.get(k, {}).get('ok') else 'FAIL'}"
                                f"[{','.join(r.get(k, {}).get('failing', [])) or r.get(k, {}).get('error', '')}]"
                                f"({r.get(k, {}).get('worst', float('nan')):.2f})"
                                for k in ("fa4_varlen", *ROUTES)))
    summary["verdict"] = {"errors": errors, "wall_seconds": round(time.time() - started, 1), "lines": lines[:8]}
    save("complete" if errors == 0 else "incomplete")
    (out_dir / "VERDICT.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]), flush=True)
    return 0 if errors == 0 else 4


if __name__ == "__main__":
    sys.exit(main())
