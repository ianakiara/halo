"""Rowwise FP8 E4M3 frozen-base projections with BF16 LoRA adapters and optional fused activation recompute."""

from __future__ import annotations

import functools
import logging
from contextlib import nullcontext
from typing import NamedTuple

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import lora_fused_philox_dropout
from halo.kernels.fused_glu import _as_rows, fused_glu_enabled, silu_mul_eager
from halo.kernels.gated_sigmoid import _gated_sigmoid_bwd_raw, _gated_sigmoid_fwd_raw
from halo.kernels.lora_addmm import (
    apply_lora_b_slices,
    cublas_2d,
    grad_h_and_wb,
    has_module_call_hooks,
    is_noop_dropout,
    is_philox_dropout,
)
from halo.kernels.lora_philox import (
    next_philox_seed,
    philox_lora_a_fwd,
    philox_lora_dwa,
    philox_lora_dx_add_,
    supports_philox_lora,
)
from halo.kernels.rounded_swiglu import _backward as _swiglu_bwd
from halo.kernels.rounded_swiglu import _forward as _swiglu_fwd

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

E4M3_MAX = 448.0
_AMAX_FLOOR = 1e-30
_FP8_ACT_DTYPES = (torch.bfloat16, torch.float16)
_FP8_WEIGHT_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_DEQUANT_MAX_TEMP_BYTES = 32 << 20  # <= 32 MiB fp32 temporary per chunk during dequantization/fallback


def _require_fp8_weight(w_fwd: torch.Tensor) -> None:
    """Guard in-place ``.float().mul_()`` dequantization so ``w_fwd`` is never aliased and mutated."""
    if w_fwd.dtype not in _FP8_WEIGHT_DTYPES:
        raise TypeError(f"Expected float8 weight in {_FP8_WEIGHT_DTYPES}, got {w_fwd.dtype}")


class FP8FrozenWeight(NamedTuple):
    """Frozen linear base weight quantized rowwise to FP8 E4M3 for forward and backward GEMMs."""

    w_fwd: torch.Tensor  # [N, K], float8_e4m3fn, contiguous
    scale_fwd: torch.Tensor  # [1, N], float32, contiguous
    w_bwd: torch.Tensor  # [K, N], float8_e4m3fn, contiguous
    scale_bwd: torch.Tensor  # [1, K], float32, contiguous
    act_dtype: torch.dtype
    use_fast_accum: bool = False


if _HAS_TRITON and triton is not None:

    @triton.jit(
        do_not_specialize=["rows", "cols", "x_stride"],
        do_not_specialize_on_alignment=["X", "OUT", "SCALE", "x_stride"],
    )
    def _rowwise_fp8_quant_kernel(X, OUT, SCALE, rows, cols, x_stride, BLOCK: tl.constexpr):
        """Two-pass L1-resident per-row FP8 E4M3 quantization with zero-row protection."""
        row = tl.program_id(0).to(tl.int64)
        if row >= rows:
            return
        x_row = X + row * x_stride
        o_row = OUT + row * cols
        amax = tl.full((), 0.0, tl.float32)
        for c0 in range(0, cols, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            v = tl.load(x_row + col, mask=col < cols, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
        is_zero = amax == 0.0
        safe_amax = tl.where(is_zero, 448.0, tl.maximum(amax, 1e-30))
        tl.store(SCALE + row, safe_amax * (1.0 / 448.0))
        inv_scale = tl.where(is_zero, 0.0, 448.0 / safe_amax)
        for c0 in range(0, cols, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            mask = col < cols
            v = tl.load(x_row + col, mask=mask, other=0.0).to(tl.float32)
            tl.store(o_row + col, tl.minimum(tl.maximum(v * inv_scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask)

    @triton.jit(
        do_not_specialize=["rows", "w0", "w1", "w2", "w3", "s0", "s1", "s2", "s3"],
        do_not_specialize_on_alignment=["G0", "G1", "G2", "G3", "OUT", "SCALE", "s0", "s1", "s2", "s3"],
    )
    def _rowwise_fp8_quant_cat4_kernel(
        G0, G1, G2, G3, OUT, SCALE, rows, w0, w1, w2, w3, s0, s1, s2, s3, BLOCK: tl.constexpr
    ):
        """Fused 4-slice concat + rowwise FP8 E4M3 quant (eliminates ``torch.cat`` in QKV+Gate backward)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= rows:
            return
        p0, p1, p2, p3 = G0 + row * s0, G1 + row * s1, G2 + row * s2, G3 + row * s3
        o_row = OUT + row * (w0 + w1 + w2 + w3)
        amax = tl.full((), 0.0, tl.float32)
        for c0 in range(0, w0, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            amax = tl.maximum(amax, tl.max(tl.abs(tl.load(p0 + col, mask=col < w0, other=0.0).to(tl.float32)), axis=0))
        for c0 in range(0, w1, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            amax = tl.maximum(amax, tl.max(tl.abs(tl.load(p1 + col, mask=col < w1, other=0.0).to(tl.float32)), axis=0))
        for c0 in range(0, w2, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            amax = tl.maximum(amax, tl.max(tl.abs(tl.load(p2 + col, mask=col < w2, other=0.0).to(tl.float32)), axis=0))
        for c0 in range(0, w3, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            amax = tl.maximum(amax, tl.max(tl.abs(tl.load(p3 + col, mask=col < w3, other=0.0).to(tl.float32)), axis=0))
        is_zero = amax == 0.0
        safe_amax = tl.where(is_zero, 448.0, tl.maximum(amax, 1e-30))
        tl.store(SCALE + row, safe_amax * (1.0 / 448.0))
        inv_scale = tl.where(is_zero, 0.0, 448.0 / safe_amax)
        off1, off2, off3 = w0, w0 + w1, w0 + w1 + w2
        for c0 in range(0, w0, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            mask = col < w0
            v = tl.load(p0 + col, mask=mask, other=0.0).to(tl.float32)
            tl.store(o_row + col, tl.minimum(tl.maximum(v * inv_scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask)
        for c0 in range(0, w1, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            mask = col < w1
            v = tl.load(p1 + col, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                o_row + off1 + col, tl.minimum(tl.maximum(v * inv_scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask
            )
        for c0 in range(0, w2, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            mask = col < w2
            v = tl.load(p2 + col, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                o_row + off2 + col, tl.minimum(tl.maximum(v * inv_scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask
            )
        for c0 in range(0, w3, BLOCK):
            col = c0 + tl.arange(0, BLOCK)
            mask = col < w3
            v = tl.load(p3 + col, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                o_row + off3 + col, tl.minimum(tl.maximum(v * inv_scale, -448.0), 448.0).to(tl.float8e4nv), mask=mask
            )


def quantize_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor rowwise to ``float8_e4m3fn``, returning ``(q [M, K], scale [M, 1] fp32)``."""
    rows, cols = x.shape
    if x.is_cuda and _HAS_TRITON and triton is not None and rows > 0 and cols > 0 and x.stride(1) == 1:
        out = torch.empty((rows, cols), device=x.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
        block = 2048 if cols >= 2048 else 1024
        with torch.cuda.device(x.device) if x.device.index != torch.cuda.current_device() else nullcontext():
            _rowwise_fp8_quant_kernel[(rows,)](x, out, scale, rows, cols, x.stride(0), BLOCK=block, num_warps=8)
        return out, scale
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    is_zero = amax == 0.0
    safe_amax = torch.where(is_zero, torch.full_like(amax, E4M3_MAX), amax.clamp_min(_AMAX_FLOOR))
    scale = (safe_amax * (1.0 / E4M3_MAX)).contiguous()
    inv_scale = torch.where(is_zero, torch.zeros_like(amax), E4M3_MAX / safe_amax)
    q = (xf * inv_scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return q, scale


def quantize_rowwise_fp8_cat(slices: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused last-dim concat + rowwise FP8 E4M3 quantization over 2D slices sharing row count."""
    if (
        len(slices) == 4
        and _HAS_TRITON
        and triton is not None
        and slices[0].is_cuda
        and slices[0].size(0) > 0
        and all(t.is_cuda and t.device == slices[0].device and t.stride(1) == 1 for t in slices)
    ):
        rows = slices[0].size(0)
        w = tuple(t.size(1) for t in slices)
        device = slices[0].device
        out = torch.empty((rows, sum(w)), device=device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((rows, 1), device=device, dtype=torch.float32)
        with torch.cuda.device(device) if device.index != torch.cuda.current_device() else nullcontext():
            _rowwise_fp8_quant_cat4_kernel[(rows,)](
                slices[0],
                slices[1],
                slices[2],
                slices[3],
                out,
                scale,
                rows,
                w[0],
                w[1],
                w[2],
                w[3],
                slices[0].stride(0),
                slices[1].stride(0),
                slices[2].stride(0),
                slices[3].stride(0),
                BLOCK=1024,
                num_warps=8,
            )
        return out, scale
    return quantize_rowwise_fp8(torch.cat(slices, dim=-1))


@torch.no_grad()
def quantize_frozen_weight_fp8(weight: torch.Tensor, *, use_fast_accum: bool = False) -> FP8FrozenWeight:
    """Quantize a frozen ``[N, K]`` weight into rowwise forward ``[N, K]`` and backward ``[K, N]`` FP8 E4M3."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    w_fwd, s_fwd = quantize_rowwise_fp8(weight.contiguous())
    w_bwd, s_bwd = quantize_rowwise_fp8(weight.t().contiguous())
    return FP8FrozenWeight(
        w_fwd=w_fwd,
        scale_fwd=s_fwd.t().contiguous(),
        w_bwd=w_bwd,
        scale_bwd=s_bwd.t().contiguous(),
        act_dtype=weight.dtype,
        use_fast_accum=use_fast_accum,
    )


def _dequant_chunk_rows(rows: int, cols: int, *, chunk_rows: int = 0) -> int:
    """Row chunk size keeping transient float32 dequantization buffers within ``_DEQUANT_MAX_TEMP_BYTES``."""
    if chunk_rows > 0:
        return min(rows, chunk_rows)
    if rows <= 0 or cols <= 0:
        return max(rows, 1)
    return min(rows, max(1, _DEQUANT_MAX_TEMP_BYTES // (cols * 4)))


@torch.no_grad()
def dequantize_fp8_tensors(
    w_fwd: torch.Tensor, scale_fwd: torch.Tensor, act_dtype: torch.dtype, *, chunk_rows: int = 0
) -> torch.Tensor:
    """Reconstruct an approximate ``act_dtype`` ``[N, K]`` weight in bounded-memory row chunks."""
    _require_fp8_weight(w_fwd)
    rows, cols = w_fwd.shape
    out = torch.empty((rows, cols), device=w_fwd.device, dtype=act_dtype)
    if rows == 0 or cols == 0:
        return out
    scale_col = scale_fwd.t()
    step = _dequant_chunk_rows(rows, cols, chunk_rows=chunk_rows)
    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        out[r0:r1].copy_(w_fwd[r0:r1].float().mul_(scale_col[r0:r1]).to(act_dtype))
    return out


@torch.no_grad()
def dequantize_fp8_weight(fp8_w: FP8FrozenWeight, *, chunk_rows: int = 0) -> torch.Tensor:
    """Reconstruct an approximate ``act_dtype`` ``[N, K]`` weight from ``fp8_w.w_fwd`` and ``fp8_w.scale_fwd``."""
    return dequantize_fp8_tensors(fp8_w.w_fwd, fp8_w.scale_fwd, fp8_w.act_dtype, chunk_rows=chunk_rows)


@functools.cache
@torch.no_grad()
def supports_fp8_rowwise_scaled_mm(device: torch.device, dtype: torch.dtype) -> tuple[bool, bool]:
    """Probe SM 8.9+ rowwise ``torch._scaled_mm`` once per ``(device, dtype)``, returning ``(ok, use_fast_accum)``."""
    if device.type != "cuda" or not torch.cuda.is_available() or dtype not in _FP8_ACT_DTYPES:
        return False, False
    if torch.cuda.get_device_capability(device) < (8, 9):
        return False, False
    if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return False, False
    a = torch.ones((32, 64), device=device, dtype=torch.float8_e4m3fn)
    b = torch.ones((32, 64), device=device, dtype=torch.float8_e4m3fn)
    sa = torch.ones((32, 1), device=device, dtype=torch.float32)
    sb = torch.ones((1, 32), device=device, dtype=torch.float32)
    for fast_accum in (False, True):
        try:
            out = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=dtype, use_fast_accum=fast_accum)
            if (
                isinstance(out, torch.Tensor)
                and out.shape == (32, 32)
                and out.dtype == dtype
                and torch.isfinite(out).all()
                and float(out[0, 0].item()) == 64.0
            ):
                return True, fast_accum
        except Exception:
            continue
    logger.warning("Rowwise torch._scaled_mm probe failed on %s (%s); keeping BF16 base weights.", device, dtype)
    return False, False


def _scaled_mm_quantized(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w_fp8: torch.Tensor,
    scale_w: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    use_fast_accum: bool,
) -> torch.Tensor:
    if xq.is_cuda:
        rows = xq.size(0)
        rem = rows & 15
        if rem != 0:
            pad = 16 - rem
            xq_pad = torch.zeros((rows + pad, xq.size(1)), device=xq.device, dtype=xq.dtype)
            xq_pad[:rows].copy_(xq)
            xs_pad = torch.ones((rows + pad, 1), device=xs.device, dtype=xs.dtype)
            xs_pad[:rows].copy_(xs)
            out_pad = torch._scaled_mm(
                xq_pad,
                w_fp8.t(),
                scale_a=xs_pad,
                scale_b=scale_w,
                out_dtype=out_dtype,
                use_fast_accum=use_fast_accum,
            )
            return out_pad[:rows].contiguous()
        return torch._scaled_mm(
            xq, w_fp8.t(), scale_a=xs, scale_b=scale_w, out_dtype=out_dtype, use_fast_accum=use_fast_accum
        )
    return ((xq.float() @ w_fp8.float().t()) * xs * scale_w).to(out_dtype)


def fp8_scaled_mm(
    x_2d: torch.Tensor, w_fp8: torch.Tensor, scale_w: torch.Tensor, *, use_fast_accum: bool = False
) -> torch.Tensor:
    """Rowwise FP8 GEMM ``x_2d @ w_fp8.t()`` producing ``x_2d.dtype`` output."""
    xq, xs = quantize_rowwise_fp8(x_2d)
    return _scaled_mm_quantized(xq, xs, w_fp8, scale_w, out_dtype=x_2d.dtype, use_fast_accum=use_fast_accum)


@torch.library.custom_op("halo::fp8_frozen_mm", mutates_args=())
def fp8_frozen_mm(
    x_2d: torch.Tensor, w_fwd: torch.Tensor, scale_fwd: torch.Tensor, use_fast_accum: bool
) -> torch.Tensor:
    """Frozen-base rowwise FP8 GEMM exposed as an opaque custom op for selective recompute caching."""
    return fp8_scaled_mm(x_2d, w_fwd, scale_fwd, use_fast_accum=use_fast_accum)


@fp8_frozen_mm.register_fake
def _fp8_frozen_mm_fake(x_2d: torch.Tensor, w_fwd: torch.Tensor, scale_fwd: torch.Tensor, use_fast_accum: bool):
    return x_2d.new_empty((x_2d.size(0), w_fwd.size(0)))


@torch.library.custom_op("halo::fp8_packed_lora_projection", mutates_args=())
def fp8_packed_lora_projection(
    x_2d: torch.Tensor,
    w_fwd: torch.Tensor,
    scale_fwd: torch.Tensor,
    h_list: list[torch.Tensor],
    w_b_list: list[torch.Tensor],
    widths: list[int],
    scales: list[float],
    frozen_tail_width: int,
    use_fast_accum: bool,
) -> torch.Tensor:
    """Rowwise FP8 frozen packed base GEMM plus LoRA-B adds, exposed as one op for selective recompute."""
    base = fp8_scaled_mm(x_2d, w_fwd, scale_fwd, use_fast_accum=use_fast_accum)
    return apply_lora_b_slices(base, tuple(h_list), tuple(w_b_list), tuple(widths), tuple(scales), inplace=True)


@fp8_packed_lora_projection.register_fake
def _fp8_packed_lora_projection_fake(
    x_2d: torch.Tensor,
    w_fwd: torch.Tensor,
    scale_fwd: torch.Tensor,
    h_list: list[torch.Tensor],
    w_b_list: list[torch.Tensor],
    widths: list[int],
    scales: list[float],
    frozen_tail_width: int,
    use_fast_accum: bool,
):
    return x_2d.new_empty((x_2d.size(0), w_fwd.size(0)))


def _swiglu_fwd_2d(rows2d: torch.Tensor) -> torch.Tensor:
    width = rows2d.size(1) // 2
    if rows2d.is_cuda and fused_glu_enabled():
        return _swiglu_fwd(rows2d[:, :width], rows2d[:, width:])
    return silu_mul_eager(rows2d[:, :width], rows2d[:, width:])


def _swiglu_bwd_2d(rows2d: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    width = rows2d.size(1) // 2
    if rows2d.is_cuda and fused_glu_enabled():
        grad = torch.empty_like(rows2d)
        _swiglu_bwd(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:])
        return grad
    with torch.enable_grad():
        g_in = rows2d.detach().requires_grad_(True)
        out = silu_mul_eager(g_in[:, :width], g_in[:, width:])
        (grad,) = torch.autograd.grad(out, g_in, grad_out)
    return grad


class _FP8LoRALinear(torch.autograd.Function):
    """Unified single/packed rowwise FP8 frozen base + BF16 LoRA (Philox or no-dropout) + optional fused activation."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        act_gate: torch.Tensor | None,
        act_kind: str | None,
        w_fwd: torch.Tensor,
        scale_fwd: torch.Tensor,
        w_bwd: torch.Tensor,
        scale_bwd: torch.Tensor,
        use_fast_accum: bool,
        widths: tuple[int, ...],
        frozen_tail_width: int,
        scales: tuple[float, ...],
        dropout_p: float,
        use_philox: bool,
        split_outputs: bool,
        inplace_base: bool,
        save_output: bool,
        save_base: bool,
        *wa_wb: torch.Tensor,
    ):
        count = len(widths)
        w_a = wa_wb[:count]
        w_b = wa_wb[count:]
        k_dim = w_fwd.size(1)
        in_shape = x.shape

        if act_kind == "swiglu":
            rows2d = _as_rows(x)
            x_2d = _swiglu_fwd_2d(rows2d)
            x_shape = (*in_shape[:-1], k_dim)
            saved_act = (rows2d,)
            g_stride = None
        elif act_kind == "gated_sigmoid":
            gated, x_c, g_saved, g_stride = _gated_sigmoid_fwd_raw(x, act_gate)
            x_2d = gated.reshape(-1, k_dim)
            x_shape = in_shape
            saved_act = (x_c, g_saved)
        else:
            x_2d = x.reshape(-1, k_dim)
            x_shape = in_shape
            saved_act = (x_2d,)
            g_stride = None

        seed = None
        if use_philox:
            seed = next_philox_seed(x_2d.device)
            h_list = philox_lora_a_fwd(x_2d, w_a, seed, dropout_p)
        elif count == 1:
            h_list = (torch.mm(x_2d, w_a[0].t()),)
        else:
            ranks = tuple(w.size(0) for w in w_a)
            h_list = torch.mm(x_2d, torch.cat(w_a, dim=0).t()).split(ranks, dim=-1)

        if save_output and not split_outputs:
            packed = fp8_packed_lora_projection(
                x_2d,
                w_fwd,
                scale_fwd,
                list(h_list),
                list(w_b),
                list(widths),
                list(scales),
                frozen_tail_width,
                use_fast_accum,
            )
        else:
            base_2d = (
                fp8_frozen_mm(x_2d, w_fwd, scale_fwd, use_fast_accum)
                if save_base
                else fp8_scaled_mm(x_2d, w_fwd, scale_fwd, use_fast_accum=use_fast_accum)
            )
            packed = apply_lora_b_slices(base_2d, h_list, w_b, widths, scales, inplace=inplace_base and not save_base)

        ctx.save_for_backward(*saved_act, w_bwd, scale_bwd, *w_a, *w_b, *h_list)
        ctx.meta = (
            in_shape,
            x_shape,
            act_kind,
            len(saved_act),
            g_stride,
            use_fast_accum,
            widths,
            frozen_tail_width,
            scales,
            dropout_p,
            use_philox,
            seed,
            split_outputs,
        )
        if not split_outputs:
            return packed.view(*x_shape[:-1], packed.size(-1))
        all_widths = (*widths, frozen_tail_width) if frozen_tail_width > 0 else widths
        return tuple(
            s.view(*x_shape[:-1], w) for s, w in zip(packed.split(all_widths, dim=-1), all_widths, strict=True)
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: torch.Tensor):
        (
            in_shape,
            x_shape,
            act_kind,
            n_act,
            g_stride,
            use_fast_accum,
            widths,
            frozen_tail_width,
            scales,
            dropout_p,
            use_philox,
            seed,
            split_outputs,
        ) = ctx.meta
        count = len(widths)
        saved = ctx.saved_tensors
        saved_act = saved[:n_act]
        w_bwd, scale_bwd = saved[n_act], saved[n_act + 1]
        off = n_act + 2
        w_a = saved[off : off + count]
        w_b = saved[off + count : off + 2 * count]
        h_list = saved[off + 2 * count : off + 3 * count]

        needs = ctx.needs_input_grad
        need_x = needs[0]
        need_gate = act_kind == "gated_sigmoid" and needs[1]
        need_act_in = need_x or need_gate
        need_wa = needs[17 : 17 + count]
        need_wb = needs[17 + count : 17 + 2 * count]
        any_wa = any(need_wa)

        rows = h_list[0].size(0)
        all_widths = (*widths, frozen_tail_width) if frozen_tail_width > 0 else widths
        if split_outputs:
            d_slices = tuple(
                cublas_2d(g, rows, w) if g is not None else h_list[0].new_zeros((rows, w))
                for g, w in zip(grad_outs, all_widths, strict=True)
            )
            d_q, d_s = quantize_rowwise_fp8_cat(d_slices) if need_act_in else (None, None)
        else:
            d_packed = cublas_2d(grad_outs[0], rows, sum(all_widths))
            d_slices = d_packed.split(all_widths, dim=-1) if len(all_widths) > 1 else (d_packed,)
            d_q, d_s = quantize_rowwise_fp8(d_packed) if need_act_in else (None, None)

        need_dh = tuple(need_act_in or nw for nw in need_wa)
        d_h_list, d_wb_list = grad_h_and_wb(d_slices[:count], h_list, w_b, scales, need_dh, need_wb)

        d_x_2d = (
            _scaled_mm_quantized(d_q, d_s, w_bwd, scale_bwd, out_dtype=h_list[0].dtype, use_fast_accum=use_fast_accum)
            if need_act_in
            else None
        )

        x_2d = None
        if any_wa:
            if act_kind == "swiglu":
                x_2d = _swiglu_fwd_2d(saved_act[0])
            elif act_kind == "gated_sigmoid":
                x_2d = _gated_sigmoid_fwd_raw(saved_act[0], saved_act[1])[0].reshape(rows, -1)
            else:
                x_2d = saved_act[0]

        if use_philox:
            if need_act_in:
                philox_lora_dx_add_(d_x_2d, d_h_list, w_a, seed, dropout_p)
            if any_wa:
                raw_dwa = philox_lora_dwa(x_2d, d_h_list, seed, dropout_p)
                d_wa_list = tuple(g if nw else None for g, nw in zip(raw_dwa, need_wa, strict=True))
            else:
                d_wa_list = (None,) * count
        else:
            if need_act_in:
                if count == 1:
                    d_x_2d.addmm_(d_h_list[0], w_a[0])
                else:
                    d_x_2d.addmm_(torch.cat(d_h_list, dim=-1), torch.cat(w_a, dim=0))
            d_wa_list = tuple(torch.mm(dh.t(), x_2d) if nw else None for dh, nw in zip(d_h_list, need_wa, strict=True))

        grad_x = grad_gate = None
        if act_kind == "swiglu":
            if need_x:
                grad_x = _swiglu_bwd_2d(saved_act[0], d_x_2d).view(in_shape)
        elif act_kind == "gated_sigmoid":
            if need_act_in:
                dx, dg = _gated_sigmoid_bwd_raw(saved_act[0], saved_act[1], g_stride, d_x_2d.view(x_shape))
                grad_x = dx if need_x else None
                grad_gate = dg if need_gate else None
        elif need_x:
            grad_x = d_x_2d.view(x_shape)

        return (grad_x, grad_gate, *(None,) * 15, *d_wa_list, *d_wb_list)


def _valid_fp8_dims(rows: int, k: int, n: int, *, is_cuda: bool) -> bool:
    return rows > 0 and k > 0 and n > 0 and (not is_cuda or (k % 16 == 0 and n % 16 == 0))


def _validate_adapter(module: LoraLinear, name: str, device: torch.device, dtype: torch.dtype, k_dim: int):
    if (
        module.merged
        or module.disable_adapters
        or module.active_adapters != [name]
        or name not in module.lora_A
        or has_module_call_hooks(module)
    ):
        return None
    lora_a, lora_b = module.lora_A[name], module.lora_B[name]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or has_module_call_hooks(lora_a)
        or has_module_call_hooks(lora_b)
        or lora_a.weight.device != device
        or lora_b.weight.device != device
        or lora_a.weight.dtype != dtype
        or lora_b.weight.dtype != dtype
        or lora_a.in_features != k_dim
        or lora_a.out_features != lora_b.in_features
    ):
        return None
    return lora_a, lora_b, module.lora_dropout[name], float(module.scaling[name])


def fp8_lora_linear(
    x: torch.Tensor,
    fp8_weight: FP8FrozenWeight,
    adapters: tuple[tuple[LoraLinear, str], ...],
    *,
    split_outputs: bool = False,
    inplace_base: bool = True,
    save_output: bool = False,
    save_base: bool = False,
    frozen_tail_width: int = 0,
    act_kind: str | None = None,
    act_gate: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
    """Single or packed rowwise FP8 frozen base + BF16 LoRA linear, with optional fused SwiGLU/GatedSigmoid."""
    k_dim, total_n = fp8_weight.w_fwd.size(1), fp8_weight.w_fwd.size(0)
    expected_in = 2 * k_dim if act_kind == "swiglu" else k_dim
    if (
        not adapters
        or torch.compiler.is_compiling()
        or torch._C._are_functorch_transforms_active()
        or type(x) is not torch.Tensor
        or x.ndim < 2
        or x.size(-1) != expected_in
        or x.dtype != fp8_weight.act_dtype
        or x.device != fp8_weight.w_fwd.device
        or x.layout != torch.strided
        or x.is_nested
        or not x.is_contiguous()
    ):
        return None
    if act_kind == "gated_sigmoid" and (
        type(act_gate) is not torch.Tensor
        or act_gate.shape != x.shape
        or act_gate.dtype != x.dtype
        or act_gate.device != x.device
        or act_gate.layout != torch.strided
        or act_gate.is_neg()
        or x.is_neg()
    ):
        return None
    rows = x.shape[:-1].numel()
    if not _valid_fp8_dims(rows, k_dim, total_n, is_cuda=x.is_cuda):
        return None

    w_a_list: list[torch.Tensor] = []
    w_b_list: list[torch.Tensor] = []
    widths: list[int] = []
    scales: list[float] = []
    dropouts: list[nn.Module] = []
    for module, name in adapters:
        checked = _validate_adapter(module, name, x.device, x.dtype, k_dim)
        if checked is None:
            return None
        lora_a, lora_b, dropout, scale = checked
        w_a_list.append(lora_a.weight)
        w_b_list.append(lora_b.weight)
        widths.append(lora_b.out_features)
        scales.append(scale)
        dropouts.append(dropout)
    if sum(widths) + frozen_tail_width != total_n:
        return None

    training = any(m.training for m, _ in adapters)
    if all(is_noop_dropout(d) or not training for d in dropouts):
        use_philox, dropout_p = False, 0.0
    elif (
        lora_fused_philox_dropout()
        and len(dropouts) <= 3
        and all(is_philox_dropout(d) for d in dropouts)
        and len({float(d.p) for d in dropouts}) == 1
        and supports_philox_lora(rows, k_dim, tuple(w.size(0) for w in w_a_list), x.dtype, x.device)
    ):
        use_philox, dropout_p = True, float(dropouts[0].p)
    else:
        return None

    return _FP8LoRALinear.apply(
        x,
        act_gate,
        act_kind,
        fp8_weight.w_fwd,
        fp8_weight.scale_fwd,
        fp8_weight.w_bwd,
        fp8_weight.scale_bwd,
        fp8_weight.use_fast_accum,
        tuple(widths),
        frozen_tail_width,
        tuple(scales),
        dropout_p,
        use_philox,
        split_outputs,
        inplace_base,
        save_output,
        save_base,
        *w_a_list,
        *w_b_list,
    )


def _fp8_chunked_linear_fwd(
    x_2d: torch.Tensor,
    w_fwd: torch.Tensor,
    scale_fwd: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Transient chunked-dequant linear forward ``x @ W.T + bias`` with bounded temporary memory."""
    _require_fp8_weight(w_fwd)
    n_dim, k_dim = w_fwd.shape
    out_dtype = x_2d.dtype
    scale_col = scale_fwd.t()
    step = _dequant_chunk_rows(n_dim, k_dim)
    if n_dim == 0 or x_2d.size(0) == 0:
        return x_2d.new_empty((x_2d.size(0), n_dim))
    if n_dim <= step:
        w_chunk = w_fwd.float().mul_(scale_col).to(out_dtype)
        b_cast = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
        out_2d = F.linear(x_2d, w_chunk, b_cast)
        del w_chunk
        return out_2d
    out_2d = torch.empty((x_2d.size(0), n_dim), device=x_2d.device, dtype=out_dtype)
    for r0 in range(0, n_dim, step):
        r1 = min(r0 + step, n_dim)
        w_chunk = w_fwd[r0:r1].float().mul_(scale_col[r0:r1]).to(out_dtype)
        b_chunk = None if bias is None else bias[r0:r1]
        if b_chunk is not None and b_chunk.dtype != out_dtype:
            b_chunk = b_chunk.to(out_dtype)
        out_2d[:, r0:r1].copy_(F.linear(x_2d, w_chunk, b_chunk))
        del w_chunk
    return out_2d


def _fp8_chunked_linear_bwd_x(
    grad_output: torch.Tensor,
    w_fwd: torch.Tensor,
    scale_fwd: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Transient chunked-dequant linear input gradient ``grad_output @ W`` with bounded temporary memory."""
    _require_fp8_weight(w_fwd)
    n_dim, k_dim = w_fwd.shape
    go_2d = (
        grad_output.reshape(-1, n_dim) if grad_output.is_contiguous() else grad_output.contiguous().reshape(-1, n_dim)
    )
    rows = go_2d.size(0)
    if rows == 0 or n_dim == 0:
        return torch.zeros((*grad_output.shape[:-1], k_dim), device=go_2d.device, dtype=out_dtype)
    go_cast = go_2d if go_2d.dtype == out_dtype else go_2d.to(out_dtype)
    scale_col = scale_fwd.t()
    step = _dequant_chunk_rows(n_dim, k_dim)
    if n_dim <= step:
        w_chunk = w_fwd.float().mul_(scale_col).to(out_dtype)
        grad_x_2d = torch.mm(go_cast, w_chunk)
        del w_chunk
        return grad_x_2d.view(*grad_output.shape[:-1], k_dim)
    grad_x_acc = torch.zeros((rows, k_dim), device=go_2d.device, dtype=torch.float32)
    for r0 in range(0, n_dim, step):
        r1 = min(r0 + step, n_dim)
        w_chunk = w_fwd[r0:r1].float().mul_(scale_col[r0:r1]).to(out_dtype)
        grad_x_acc.add_(torch.mm(go_cast[:, r0:r1], w_chunk))
        del w_chunk
    return grad_x_acc.to(out_dtype).view(*grad_output.shape[:-1], k_dim)


class _FP8FrozenLinearFallback(torch.autograd.Function):
    """Autograd-safe fallback for frozen FP8 linear layers that never pins dequantized BF16 weights."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_fwd: torch.Tensor,
        scale_fwd: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(w_fwd, scale_fwd)
        ctx.x_dtype = x.dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return _fp8_chunked_linear_fwd(x, w_fwd, scale_fwd, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        w_fwd, scale_fwd = ctx.saved_tensors
        grad_x = None
        grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_x = _fp8_chunked_linear_bwd_x(grad_output, w_fwd, scale_fwd, ctx.x_dtype)
        if ctx.has_bias and ctx.needs_input_grad[3]:
            go_2d = grad_output.reshape(-1, w_fwd.size(0))
            grad_bias = go_2d.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
        return grad_x, None, None, grad_bias


def fp8_linear_fallback(
    x: torch.Tensor, fp8_weight: FP8FrozenWeight, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Eval/training fallback for a frozen FP8 linear layer without pinning dequantized BF16 weights."""
    if not torch.is_grad_enabled():
        if (
            bias is None
            and x.is_contiguous()
            and _valid_fp8_dims(
                x.shape[:-1].numel(), fp8_weight.w_fwd.size(1), fp8_weight.w_fwd.size(0), is_cuda=x.is_cuda
            )
        ):
            return fp8_scaled_mm(
                x.reshape(-1, fp8_weight.w_fwd.size(1)),
                fp8_weight.w_fwd,
                fp8_weight.scale_fwd,
                use_fast_accum=fp8_weight.use_fast_accum,
            ).view(*x.shape[:-1], fp8_weight.w_fwd.size(0))
        linear = _fp8_chunked_linear_fwd
    else:
        linear = _FP8FrozenLinearFallback.apply
    # PEFT updates mixed-adapter rows in place. Restore the leading dimensions
    # outside the custom Function so autograd can track the writable view.
    x_2d = x.contiguous().view(-1, fp8_weight.w_fwd.size(1))
    out = linear(x_2d, fp8_weight.w_fwd, fp8_weight.scale_fwd, bias)
    return out.view(*x.shape[:-1], fp8_weight.w_fwd.size(0))
