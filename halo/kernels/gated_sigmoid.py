"""Fused sigmoid gating with eager dtype rounding and zero-copy row-strided gate support."""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

if triton is not None:

    @triton.jit(
        do_not_specialize=["numel"],
        do_not_specialize_on_alignment=["X", "G", "Y"],
    )
    def _gated_sigmoid_fwd(X, G, Y, numel, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        dtype: tl.constexpr = X.dtype.element_ty
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g).to(dtype).to(tl.float32)
        tl.store(Y + offs, (x * sig).to(dtype), mask=mask)

    @triton.jit(
        do_not_specialize=["numel"],
        do_not_specialize_on_alignment=["X", "G", "DY", "DX", "DG"],
    )
    def _gated_sigmoid_bwd(X, G, DY, DX, DG, numel, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        dtype: tl.constexpr = X.dtype.element_ty
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g).to(dtype).to(tl.float32)
        dx = (dy * sig).to(dtype)
        dsig = (dy * x).to(dtype).to(tl.float32)
        # ATen's CUDA sigmoid_backward, a * (1 - b) * b in the tensor's own dtype: each step rounds, in this order.
        one_minus = (1.0 - sig).to(dtype).to(tl.float32)
        dg = ((dsig * one_minus).to(dtype).to(tl.float32) * sig).to(dtype)
        tl.store(DX + offs, dx, mask=mask)
        tl.store(DG + offs, dg, mask=mask)

    @triton.jit(
        do_not_specialize=["rows", "cols", "g_stride"],
        do_not_specialize_on_alignment=["X", "G", "Y", "g_stride"],
    )
    def _gated_sigmoid_strided_fwd(X, G, Y, rows, cols, g_stride, BLOCK: tl.constexpr):
        """Row-strided gate forward: avoids copying a last-dim slice of packed ``[T, QKV+Gate]``."""
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = col < cols
        dtype: tl.constexpr = X.dtype.element_ty
        x_off = row * cols + col
        g_off = row * g_stride + col
        x = tl.load(X + x_off, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + g_off, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g).to(dtype).to(tl.float32)
        tl.store(Y + x_off, (x * sig).to(dtype), mask=mask)

    @triton.jit(
        do_not_specialize=["rows", "cols", "g_stride"],
        do_not_specialize_on_alignment=["X", "G", "DY", "DX", "DG", "g_stride"],
    )
    def _gated_sigmoid_strided_bwd(X, G, DY, DX, DG, rows, cols, g_stride, BLOCK: tl.constexpr):
        """Row-strided gate backward producing contiguous ``DX`` and ``DG`` directly from strided ``G``."""
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = col < cols
        dtype: tl.constexpr = X.dtype.element_ty
        x_off = row * cols + col
        g_off = row * g_stride + col
        x = tl.load(X + x_off, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + g_off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + x_off, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g).to(dtype).to(tl.float32)
        dx = (dy * sig).to(dtype)
        dsig = (dy * x).to(dtype).to(tl.float32)
        one_minus = (1.0 - sig).to(dtype).to(tl.float32)
        dg = ((dsig * one_minus).to(dtype).to(tl.float32) * sig).to(dtype)
        tl.store(DX + x_off, dx, mask=mask)
        tl.store(DG + x_off, dg, mask=mask)


def _row_strided_stride(t: torch.Tensor) -> int | None:
    """Return uniform row stride when ``t`` has unit last-dim stride and uniform outer row stride (e.g. a split view
    of a 2D/3D packed projection), else ``None``."""
    if t.ndim < 2 or t.stride(-1) != 1:
        return None
    row_stride = t.stride(-2)
    if row_stride < t.size(-1):
        return None
    expected = row_stride
    for dim in range(t.ndim - 2, 0, -1):
        expected *= t.size(dim)
        if t.size(dim - 1) > 1 and t.stride(dim - 1) != expected:
            return None
    return row_stride


def _gated_sigmoid_fwd_raw(
    x: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int | None]:
    """Run forward gated sigmoid kernel and return ``(out, x_c, g_saved, g_stride)``."""
    x_c = x.contiguous()
    g_stride = None if gate.is_contiguous() else _row_strided_stride(gate)
    if triton is None or not x_c.is_cuda:
        g_saved = gate if g_stride is not None else gate.contiguous()
        return x_c * torch.sigmoid(g_saved), x_c, g_saved, g_stride
    out = torch.empty_like(x_c)
    block = 1024
    if g_stride is not None:
        g_saved = gate
        cols = x_c.size(-1)
        rows = x_c.numel() // cols
        with torch.cuda.device(x_c.device) if x_c.device.index != torch.cuda.current_device() else nullcontext():
            _gated_sigmoid_strided_fwd[(rows, (cols + block - 1) // block)](
                x_c, g_saved, out, rows, cols, g_stride, BLOCK=block, num_warps=4, enable_fp_fusion=False
            )
    else:
        g_saved = gate.contiguous()
        numel = x_c.numel()
        with torch.cuda.device(x_c.device) if x_c.device.index != torch.cuda.current_device() else nullcontext():
            _gated_sigmoid_fwd[((numel + block - 1) // block,)](
                x_c, g_saved, out, numel, BLOCK=block, num_warps=4, enable_fp_fusion=False
            )
    return out, x_c, g_saved, g_stride


def _gated_sigmoid_bwd_raw(
    x_c: torch.Tensor, g_saved: torch.Tensor, g_stride: int | None, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run backward gated sigmoid kernel returning ``(dx, dg)``."""
    if triton is None or not x_c.is_cuda:
        sig = torch.sigmoid(g_saved)
        return grad_out * sig, ((grad_out * x_c).float() * (1.0 - sig.float()) * sig.float()).to(x_c.dtype)
    dy = grad_out.contiguous()
    dx = torch.empty_like(x_c)
    dg = torch.empty_like(x_c)
    block = 1024
    if g_stride is not None:
        cols = x_c.size(-1)
        rows = x_c.numel() // cols
        with torch.cuda.device(x_c.device) if x_c.device.index != torch.cuda.current_device() else nullcontext():
            _gated_sigmoid_strided_bwd[(rows, (cols + block - 1) // block)](
                x_c, g_saved, dy, dx, dg, rows, cols, g_stride, BLOCK=block, num_warps=4, enable_fp_fusion=False
            )
    else:
        numel = x_c.numel()
        with torch.cuda.device(x_c.device) if x_c.device.index != torch.cuda.current_device() else nullcontext():
            _gated_sigmoid_bwd[((numel + block - 1) // block,)](
                x_c, g_saved, dy, dx, dg, numel, BLOCK=block, num_warps=4, enable_fp_fusion=False
            )
    return dx, dg


class _GatedSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        out, x_c, g_saved, g_stride = _gated_sigmoid_fwd_raw(x, gate)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_c, g_saved)
            ctx.g_stride = g_stride
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_g = ctx.needs_input_grad
        if not (needs_x or needs_g):
            return None, None
        x_c, g_saved = ctx.saved_tensors
        dx, dg = _gated_sigmoid_bwd_raw(x_c, g_saved, ctx.g_stride, grad_out)
        return dx if needs_x else None, dg if needs_g else None


def fused_gated_sigmoid(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``x * torch.sigmoid(gate)`` in one kernel without saving ``sigmoid(gate)``."""
    if (
        triton is not None
        and not torch.compiler.is_compiling()
        and type(x) is torch.Tensor
        and type(gate) is torch.Tensor
        and x.is_cuda
        and x.device == gate.device
        and x.dtype == gate.dtype
        and x.dtype in _DTYPES
        and x.shape == gate.shape
        and x.numel() > 0
        and x.layout == gate.layout == torch.strided
        and not (x.is_neg() or gate.is_neg())
    ):
        return _GatedSigmoid.apply(x, gate)
    return x * torch.sigmoid(gate)
