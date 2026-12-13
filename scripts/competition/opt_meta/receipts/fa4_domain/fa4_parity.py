#!/usr/bin/env python3
"""P40b5: gradient parity of opt-meta's direct FA4 attention path on SM120 against an fp32 SDPA reference.

For every published opt-meta point (results/muse-glimmer-30b-sft-lora-1gpu/result.json at the lock: 1k1 1k8 2k1 2k5
4k1 4k2 8k1 16k1 32k1) and every distinct attention layer of Muse-Glimmer-30B, the locked
``halo.models.families.muse_glimmer._run_fa4_direct`` is called on random bf16 projection outputs with the kwargs the
published batch hands it: a one-row batch carries ``cu_seq_lens = [0, S]`` (``single_row_varlen_kwargs``, emitted by
scripts/training/sft.py), a multi-row batch carries none and runs dense. The call itself decides the path; the kit
records it and captures the exact FA4 call (function and kwargs).

Two parity levels, each against an fp32 reference and, as the error yardstick, the same reference run in bf16 (both
through PyTorch's math SDPA with an explicit causal / sliding-window mask, GQA by head index):
  kernel: out, dq, dk, dv of the captured FA4 call on the very q, k, v it received;
  path:   out and the gradients of the q/k/v projection outputs through ``_run_fa4_direct`` (qk_norm included), the
          gradients the LoRA adapters of q_proj, k_proj and v_proj receive.
A tensor passes when FA4's max-abs error <= 2 x the bf16 reference's max-abs error + 2 x the fp32 rounding at the
reference's scale (flash-attn's own test rule); the loss L = sum(out * dout) passes when its error relative to
sum(|out_ref * dout|) <= 2 x the bf16 reference's + 1e-5. Exit 0 = measured (VERDICT.txt says PASS or FAIL),
2 = environment refused, 4 = incomplete (a case raised).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

POINTS = ((1024, 1), (1024, 8), (2048, 1), (2048, 5), (4096, 1), (4096, 2), (8192, 1), (16384, 1), (32768, 1))
MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
RTOL = 2.0
LOSS_FLOOR = 1e-5
REF_BYTES = int(os.environ.get("P40B5_REF_BYTES", str(40 * 1024**3)))


# ----------------------------------------------------------------------------------------------- forms of a point
def forms(seq: int, batch: int) -> list[dict]:
    """The attention inputs a published point produces, then disclosed extras (published=False).

    A one-row batch: ``single_row_varlen_kwargs`` gives one varlen segment [0, S] (published). Extra: three ragged
    segments summing to S, the "ragged varlen" case PR #2 names. A multi-row batch: no cu_seq_lens, dense over all
    rows (published) and dense over one row, the slice the trainer's row split runs (published when it splits)."""
    if batch == 1:
        ragged = (seq // 2 + min(37, seq // 8), seq // 4 - min(11, seq // 16))  # odd lengths, none a tile multiple
        ragged += (seq - sum(ragged),)
        return [
            {"form": "varlen", "rows": 1, "segments": (seq,), "published": True, "fa4_fn": "flash_attn_varlen_func"},
            {"form": "varlen_ragged", "rows": 1, "segments": ragged, "published": False,
             "fa4_fn": "flash_attn_varlen_func"},
        ]
    return [
        {"form": "dense", "rows": batch, "segments": None, "published": True, "fa4_fn": "flash_attn_func"},
        {"form": "dense_row", "rows": 1, "segments": None, "published": True, "fa4_fn": "flash_attn_func"},
    ]


def form_kwargs(form: dict, seq: int, device) -> dict:
    """The attention kwargs of ``form``, as the batch reaches the attention (tensors on ``device``)."""
    rows = form["rows"]
    if form["segments"] is None:
        return {"position_ids": torch.arange(seq, device=device).unsqueeze(0).expand(rows, seq)}
    lengths = form["segments"]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=device)
    positions = torch.cat([torch.arange(n, device=device) for n in lengths]).unsqueeze(0)
    return {
        "position_ids": positions,
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": max(lengths),
        "max_length_k": max(lengths),
    }


# ----------------------------------------------------------------------------------------------- reference attention
def allowed_mask(length: int, causal: bool, left: int, right: int, device) -> torch.Tensor:
    """(length, length) bool, True where query i may read key j: causal, and a (left, right) window when >= 0."""
    i = torch.arange(length, device=device).unsqueeze(1)
    j = torch.arange(length, device=device).unsqueeze(0)
    ok = torch.ones(length, length, dtype=torch.bool, device=device)
    if causal:
        ok &= j <= i
    if left >= 0:
        ok &= j >= i - left
    if right >= 0:
        ok &= j <= i + right
    return ok


def reference_attention(q, k, v, dout, segments, scale, causal, window, dtype, budget=REF_BYTES):
    """Attention of token-major q (T, H, D), k/v (T, Hk, D) over ``segments`` [(start, end)] computed in ``dtype``
    by math SDPA, one head chunk at a time; returns out (T, H, D) and dq, dk, dv, all in ``dtype``."""
    left, right = window
    qd, kd, vd = (t.detach().to(dtype).requires_grad_() for t in (q, k, v))
    total, heads, dim = q.shape
    group = heads // k.shape[1]
    out = torch.empty(total, heads, dim, dtype=dtype, device=q.device)
    for start, end in segments:
        length = end - start
        mask = allowed_mask(length, causal, left, right, q.device)
        chunk = max(1, min(heads, budget // max(1, 24 * length * length)))
        for h0 in range(0, heads, chunk):
            h1 = min(heads, h0 + chunk)
            kv = torch.arange(h0, h1, device=q.device) // group
            qs = qd[start:end, h0:h1].transpose(0, 1)
            ks = kd[start:end].index_select(1, kv).transpose(0, 1)
            vs = vd[start:end].index_select(1, kv).transpose(0, 1)
            with sdpa_kernel(SDPBackend.MATH):
                o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask, scale=scale)
            o.backward(dout[start:end, h0:h1].transpose(0, 1).to(dtype))
            out[start:end, h0:h1] = o.detach().transpose(0, 1)
        del mask
    return out, qd.grad, kd.grad, vd.grad


# ----------------------------------------------------------------------------------------------- the rule
def compare(got, ref, base) -> dict:
    g, r, b = got.detach().float(), ref.detach().float(), base.detach().float()
    finite = bool(torch.isfinite(g).all())
    e_got = (g - r).abs().max().item() if finite else math.inf
    e_base = (b - r).abs().max().item()
    atol = 2 * ((r + 0.3 - 0.3) - r).abs().max().item()
    norm = r.norm().clamp_min(1e-30)
    return {
        "max_abs_fa4": e_got,
        "max_abs_bf16_ref": e_base,
        "bound": RTOL * e_base + atol,
        "rel_l2_fa4": ((g - r).norm() / norm).item() if finite else math.inf,
        "rel_l2_bf16_ref": ((b - r).norm() / norm).item(),
        "max_abs_ref": r.abs().max().item(),
        "finite": finite,
        "ok": finite and e_got <= RTOL * e_base + atol,
    }


def compare_loss(out, out_ref, out_base, dout) -> dict:
    d = dout.detach().double()
    terms = out_ref.detach().double() * d
    scale = terms.abs().sum().clamp_min(1e-300)
    loss_ref = terms.sum()
    loss = (out.detach().double() * d).sum()
    loss_base = (out_base.detach().double() * d).sum()
    finite = bool(torch.isfinite(loss))
    err = ((loss - loss_ref).abs() / scale).item() if finite else math.inf
    err_base = ((loss_base - loss_ref).abs() / scale).item()
    return {
        "loss_ref": loss_ref.item(),
        "loss_fa4": loss.item(),
        "loss_bf16_ref": loss_base.item(),
        "rel_err_fa4": err,
        "rel_err_bf16_ref": err_base,
        "bound": RTOL * err_base + LOSS_FLOOR,
        "ok": finite and err <= RTOL * err_base + LOSS_FLOOR,
    }


def judge(level: dict) -> bool:
    return all(v["ok"] for v in level.values())


# ----------------------------------------------------------------------------------------------- capture of the FA4 call
@contextmanager
def capture_fa4(module, calls: list):
    """Record every FA4 call ``module`` (flash_attn.cute) serves while active: function name, the q/k/v it received
    and its kwargs; the call itself runs unchanged."""
    saved = {}
    for name in ("flash_attn_func", "flash_attn_varlen_func"):
        original = getattr(module, name)
        saved[name] = original

        def wrapper(q, k, v, *args, __name=name, __original=original, **kwargs):
            calls.append({"fn": __name, "q": q, "k": k, "v": v, "args": args, "kwargs": dict(kwargs)})
            return __original(q, k, v, *args, **kwargs)

        setattr(module, name, wrapper)
    try:
        yield
    finally:
        for name, original in saved.items():
            setattr(module, name, original)


def describe_kwargs(kwargs: dict) -> dict:
    out = {}
    for key, value in kwargs.items():
        if torch.is_tensor(value):
            out[key] = {"dtype": str(value.dtype), "device": str(value.device), "values": value.tolist()[:16]}
        else:
            out[key] = value
    return out


def window_of(kwargs: dict) -> tuple[int, int]:
    window = kwargs.get("window_size")
    if window is None:
        return -1, -1
    left, right = window
    return (-1 if left is None else int(left)), (-1 if right is None else int(right))


# ----------------------------------------------------------------------------------------------- one case
def run_case(mg, fa4, attn, seq, form, seed, device) -> dict:
    rows = form["rows"]
    heads, kv_heads, dim = attn.config.num_attention_heads, attn.config.num_key_value_heads, attn.head_dim
    gen = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)

    qp = randn(rows, seq, heads * dim).requires_grad_()
    kp = randn(rows, seq, kv_heads * dim).requires_grad_()
    vp = randn(rows, seq, kv_heads * dim).requires_grad_()
    dout = randn(rows, seq, heads * dim)
    hidden = torch.empty(rows, seq, 1, device=device, dtype=torch.bfloat16)  # _run_fa4_direct reads shape and device
    kwargs = form_kwargs(form, seq, device)
    record = {"rows": rows, "seq": seq, "form": form["form"], "published": form["published"],
              "segments": list(form["segments"]) if form["segments"] else None}
    record["metadata"] = (
        "refused" if (meta := mg._fa4_sequence_metadata(hidden.shape[:-1], None, kwargs)) is None
        else ("varlen" if meta[0] is not None else "dense")
    )

    calls: list = []
    with capture_fa4(fa4, calls):
        result = mg._run_fa4_direct(attn, qp, kp, vp, hidden, None, None, kwargs)
    if result is None:
        record["path"] = "refused (direct FA4 returned None: the model would take the HF attention path)"
        record["path_ok"] = False
        return record
    out, _ = result
    out.backward(dout)
    if len(calls) != 1:
        record["path"] = f"{len(calls)} FA4 calls"
        record["path_ok"] = False
        return record
    call = calls[0]
    flash_kwargs = call["kwargs"]
    record["path"] = call["fn"]
    record["path_ok"] = call["fn"] == form["fa4_fn"]
    record["fa4_kwargs"] = describe_kwargs(flash_kwargs)

    # Token-major layout and segments of the captured call.
    if call["fn"] == "flash_attn_varlen_func":
        cu = flash_kwargs["cu_seqlens_q"].tolist()
        segments = list(zip(cu[:-1], cu[1:]))
        q4, k4, v4 = call["q"], call["k"], call["v"]
    else:
        segments = [(r * seq, (r + 1) * seq) for r in range(rows)]
        q4, k4, v4 = (t.reshape(rows * seq, t.shape[-2], t.shape[-1]) for t in (call["q"], call["k"], call["v"]))
    scale, causal, window = flash_kwargs["softmax_scale"], flash_kwargs["causal"], window_of(flash_kwargs)
    record["window"] = list(window)

    # Kernel level: the captured call again on fresh leaves of the same q, k, v, and the references.
    kq, kk, kv = (t.detach().clone().requires_grad_() for t in (call["q"], call["k"], call["v"]))
    kernel_dout = randn(*call["q"].shape)
    kernel_out = getattr(fa4, call["fn"])(kq, kk, kv, *call["args"], **flash_kwargs)
    kernel_out = kernel_out[0] if isinstance(kernel_out, tuple) else kernel_out
    kernel_out.backward(kernel_dout)
    flat = lambda t: t.reshape(-1, t.shape[-2], t.shape[-1])  # noqa: E731
    d_tok = flat(kernel_dout)
    ref = reference_attention(q4, k4, v4, d_tok, segments, scale, causal, window, torch.float32)
    base = reference_attention(q4, k4, v4, d_tok, segments, scale, causal, window, torch.bfloat16)
    got = (flat(kernel_out), flat(kq.grad), flat(kk.grad), flat(kv.grad))
    kernel = {name: compare(g, r, b) for name, g, r, b in zip(("out", "dq", "dk", "dv"), got, ref, base)}
    kernel["loss"] = compare_loss(got[0], ref[0], base[0], d_tok)
    record["kernel"] = kernel
    record["kernel_ok"] = judge(kernel)
    del ref, base, got, kq, kk, kv, kernel_out

    # Path level: gradients of the projection outputs through _run_fa4_direct (qk_norm, scale factor, FA4).
    def path_reference(dtype):
        q32, k32, v32 = (t.detach().to(dtype).requires_grad_() for t in (qp, kp, vp))
        qn = attn.qk_norm(q32.view(rows, seq, heads, dim)) * attn.qk_scale_factor
        kn = attn.qk_norm(k32.view(rows, seq, kv_heads, dim))
        tok = lambda t: t.reshape(rows * seq, t.shape[-2], dim)  # noqa: E731
        do = dout.view(rows * seq, heads, dim)
        o, dq, dk, dv = reference_attention(tok(qn), tok(kn), tok(v32.view(rows, seq, kv_heads, dim)), do, segments,
                                            scale, causal, window, dtype)
        torch.autograd.backward([qn, kn], [dq.view_as(qn), dk.view_as(kn)])
        return o.reshape(rows, seq, -1), q32.grad, k32.grad, dv.reshape(rows, seq, -1)

    ref = path_reference(torch.float32)
    base = path_reference(torch.bfloat16)
    got = (out, qp.grad, kp.grad, vp.grad)
    path = {name: compare(g, r, b) for name, g, r, b in zip(("out", "dq_proj", "dk_proj", "dv_proj"), got, ref, base)}
    path["loss"] = compare_loss(out, ref[0], base[0], dout)
    record["path_level"] = path
    record["path_level_ok"] = judge(path)
    return record


# ----------------------------------------------------------------------------------------------- driver
def attention_variants(hf, text_config) -> list[dict]:
    """One entry per distinct attention layer (heads, kv heads, head dim, scaling, window, qk scale) and its layers."""
    variants: dict[tuple, dict] = {}
    with torch.device("meta"):
        for idx in range(text_config.num_hidden_layers):
            attn = hf.MuseGlimmerTextAttention(text_config, idx)
            key = (text_config.num_attention_heads, text_config.num_key_value_heads, attn.head_dim, attn.scaling,
                   attn.sliding_window, attn.qk_scale_factor, attn.qk_norm.eps)
            entry = variants.setdefault(key, {"layers": [], "module": attn})
            entry["layers"].append(idx)
    out = []
    for key, entry in variants.items():
        attn = entry["module"]
        attn.train()
        out.append({
            "attn": attn,
            "layers": entry["layers"],
            "heads": key[0], "kv_heads": key[1], "head_dim": key[2], "scaling": key[3],
            "sliding_window": key[4], "qk_scale_factor": key[5], "qk_norm_eps": key[6],
        })
    return out


def fa4_version() -> str | None:
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        if name in ("flash-attn-4", "flash-attn-cute"):
            return dist.version
    try:
        import flash_attn.cute as cute  # noqa: PLC0415

        return getattr(cute, "__version__", None)
    except ImportError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--points", default="all", help="all or <seq>x<batch>,...")
    parser.add_argument("--fa4-expect", default=os.environ.get("FA4_EXPECT", "4.0.0b37"))
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "flash_attn_4": fa4_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    }
    import transformers  # noqa: PLC0415

    env["transformers"] = transformers.__version__
    print(f"[p40b5] env {json.dumps(env)}", flush=True)
    refusal = None
    if not torch.cuda.is_available() or env["capability"][0] != 12:
        refusal = f"needs an SM120 GPU, got {env['gpu']} capability {env['capability']}"
    elif env["flash_attn_4"] != args.fa4_expect:
        refusal = f"flash-attn-4 {env['flash_attn_4']} != expected {args.fa4_expect} (Dockerfile pin; FA4_EXPECT overrides)"
    if refusal:
        (out_dir / "VERDICT.txt").write_text(f"REFUSED {refusal}\n")
        print(f"[p40b5] REFUSED {refusal}", flush=True)
        return 2

    from transformers import AutoConfig  # noqa: PLC0415
    from transformers.models.muse_glimmer import modeling_muse_glimmer as hf  # noqa: PLC0415

    from halo.models.attention.selection import flash_attention_deterministic  # noqa: PLC0415
    from halo.models.families import muse_glimmer as mg  # noqa: PLC0415

    fa4 = mg._load_fa4()
    if fa4 is None:
        (out_dir / "VERDICT.txt").write_text("REFUSED flash_attn.cute does not import\n")
        return 2
    text_config = AutoConfig.from_pretrained(MODEL, revision=REVISION).get_text_config()
    text_config._attn_implementation = "flash_attention_4"
    variants = attention_variants(hf, text_config)
    env["deterministic_default"] = bool(flash_attention_deterministic())
    env["halo_file"] = mg.__file__
    points = POINTS if args.points == "all" else tuple(
        (int(s), int(b)) for s, b in (p.split("x") for p in args.points.split(","))
    )
    summary = {"env": env, "points": [f"{s}x{b}" for s, b in points], "rule": {
        "tensor": f"max|fa4-ref| <= {RTOL} * max|bf16ref-ref| + 2 * max|(ref+0.3-0.3)-ref|",
        "loss": f"|L_fa4-L_ref|/sum|out_ref*dout| <= {RTOL} * same for bf16 ref + {LOSS_FLOOR}",
    }, "variants": [{k: v for k, v in var.items() if k != "attn"} for var in variants], "cases": []}
    for var in variants:
        if not mg._supports_fa4_direct(var["attn"]):
            summary["cases"].append({"variant_layers": var["layers"], "error": "_supports_fa4_direct is False"})
    device = torch.device("cuda")
    errors = 0
    seed = 1000
    for var_index, var in enumerate(variants):
        for seq, batch in points:
            for form in forms(seq, batch):
                seed += 1
                t0 = time.time()
                try:
                    record = run_case(mg, fa4, var["attn"], seq, form, seed, device)
                except Exception as exc:  # noqa: BLE001 - every case is reported, the run goes on
                    errors += 1
                    record = {"rows": form["rows"], "seq": seq, "form": form["form"], "error": repr(exc),
                              "traceback": traceback.format_exc()[-2000:]}
                record["variant"] = var_index
                record["point"] = f"{seq}x{batch}"
                record["seconds"] = round(time.time() - t0, 2)
                summary["cases"].append(record)
                state = (
                    "ERROR" if "error" in record
                    else ("PATH-MISMATCH" if not record.get("path_ok")
                          else ("ok" if record["kernel_ok"] and record["path_level_ok"] else "FAIL"))
                )
                print(f"[p40b5] v{var_index} {seq}x{batch} {form['form']:<13} {record.get('path', '-'):<24} "
                      f"{state} {record['seconds']}s", flush=True)
                partial = {**summary, "verdict": {"verdict": "PARTIAL (run still going or stopped)"}}
                (out_dir / "results.json").write_text(json.dumps(partial, indent=1, default=str) + "\n")
                torch.cuda.empty_cache()

    cases = [c for c in summary["cases"] if "point" in c]
    published = [c for c in cases if c.get("published")]
    complete = errors == 0 and all("error" not in c for c in summary["cases"])
    paths_ok = all(c.get("path_ok") for c in cases)
    parity_ok = all(c.get("kernel_ok") and c.get("path_level_ok") for c in cases)
    published_ok = all(c.get("path_ok") and c.get("kernel_ok") and c.get("path_level_ok") for c in published)
    if not complete:
        verdict = "INCOMPLETE"
    elif not paths_ok:
        verdict = "PATH-MISMATCH"
    elif parity_ok:
        verdict = "PASS"
    else:
        verdict = "FAIL"
    summary["verdict"] = {"verdict": verdict, "published_forms_ok": published_ok, "cases": len(cases),
                          "errors": errors, "wall_seconds": round(time.time() - started, 1)}
    (out_dir / "results.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    lines = [f"{verdict} published_forms_ok={published_ok} cases={len(cases)} errors={errors}"]
    for c in cases:
        if "error" in c:
            lines.append(f"v{c['variant']} {c['point']} {c['form']} ERROR {c['error'][:200]}")
            continue
        worst = max(
            (lvl[name]["max_abs_fa4"] / lvl[name]["bound"] if lvl[name]["bound"] else math.inf)
            for lvl in (c.get("kernel", {}), c.get("path_level", {}))
            for name in lvl if name != "loss"
        ) if c.get("path_ok") else math.nan
        lines.append(
            f"v{c['variant']} {c['point']} {c['form']} published={c['published']} path={c['path']} "
            f"kernel_ok={c.get('kernel_ok')} path_level_ok={c.get('path_level_ok')} worst_err/bound={worst:.3f}"
        )
    (out_dir / "VERDICT.txt").write_text("\n".join(lines) + "\n")
    print(f"[p40b5] VERDICT {lines[0]}", flush=True)
    return 0 if complete else 4


if __name__ == "__main__":
    sys.exit(main())
