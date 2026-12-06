"""Fused sigmoid gating with eager dtype rounding."""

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


class _GatedSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        g_c = gate.contiguous()
        out = torch.empty_like(x_c)
        numel = x_c.numel()
        block = 1024
        with torch.cuda.device(x_c.device) if x_c.device.index != torch.cuda.current_device() else nullcontext():
            _gated_sigmoid_fwd[((numel + block - 1) // block,)](
                x_c, g_c, out, numel, BLOCK=block, num_warps=4, enable_fp_fusion=False
            )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_c, g_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_g = ctx.needs_input_grad
        if not (needs_x or needs_g):
            return None, None
        x_c, g_c = ctx.saved_tensors
        dy = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        numel = x_c.numel()
        block = 1024
        with torch.cuda.device(x_c.device) if x_c.device.index != torch.cuda.current_device() else nullcontext():
            _gated_sigmoid_bwd[((numel + block - 1) // block,)](
                x_c, g_c, dy, dx, dg, numel, BLOCK=block, num_warps=4, enable_fp_fusion=False
            )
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
