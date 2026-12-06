"""Row-wise centered RMSNorm with optional residual-add fusion."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit(
        do_not_specialize=["stride", "residual_stride"],
        do_not_specialize_on_alignment=["X", "R", "stride", "residual_stride"],
    )
    def _rows(
        X, W, Y, D, DW, R, U, DU, stride, residual_stride, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        valid = col < N
        offset = row * N + col
        x = tl.load(X + row * stride + col, valid, 0).to(tl.float32)
        if U is not None:
            residual = tl.load(R + row * residual_stride + col, valid, 0).to(tl.float32)
            x = (residual + x).to(X.dtype.element_ty).to(tl.float32)
            tl.store(U + offset, x, valid)
        w = tl.load(W + col, valid, 0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / N) + EPS)
        normalized = x * inv_rms
        scale = 1.0 + w
        result = normalized * scale
        if D is not None:
            dy = tl.load(D + offset, valid, 0).to(tl.float32)
            dn = dy * scale
            dr = tl.sum(tl.where(valid, dn * x, 0.0), 0)
            dmean = (-0.5 * dr) * (inv_rms * inv_rms * inv_rms)
            result = dn * inv_rms + (2.0 * x) * (dmean * (1.0 / N))
            if DW is not None:
                tl.store(DW + offset, dy * normalized, valid)
            if DU is not None:
                # Accumulate the bypass gradient after the norm's input-dtype cast.
                result = tl.load(DU + offset, valid, 0).to(tl.float32) + result.to(X.dtype.element_ty).to(tl.float32)
        elif R is not None and U is None:
            residual = tl.load(R + row * residual_stride + col, valid, 0).to(tl.float32)
            result = residual + result.to(X.dtype.element_ty).to(tl.float32)
        tl.store(Y + offset, result, valid)


def _run(x, weight, eps, grad=None, dw=None, *, residual=None, updated=None, updated_grad=None):
    device = x.device
    width = x.shape[-1]
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    stride = x.stride(0) if x.ndim == 2 else width
    residual_stride = residual.stride(0) if residual is not None and residual.ndim == 2 else width
    block = 1 << (width - 1).bit_length()
    with torch.cuda.device(device) if device.index != torch.cuda.current_device() else nullcontext():
        _rows[(x.numel() // width,)](
            x,
            weight,
            out,
            grad,
            dw,
            residual,
            updated,
            updated_grad,
            stride,
            residual_stride,
            width,
            eps,
            block,
            num_warps=16 if block >= 8192 else (8 if block >= 4096 else 4),
            enable_fp_fusion=False,
        )
    return out


def _backward(x, weight, eps, grad, needs_dw, updated_grad=None):
    dw = torch.empty_like(x, dtype=torch.float32, memory_format=torch.contiguous_format) if needs_dw else None
    dx = _run(x, weight, eps, grad.contiguous(), dw, updated_grad=updated_grad)
    return dx, dw.view(-1, weight.numel()).sum(0).to(weight.dtype) if dw is not None else None


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, residual):
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x, weight)
            ctx.eps = eps
        return _run(x, weight, eps, residual=residual)

    @staticmethod
    def backward(ctx, grad):
        dx = dw = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dx, dw = _CenteredRMSNorm._norm_backward(ctx, grad)
        return dx, dw, None, grad if ctx.needs_input_grad[3] else None

    @staticmethod
    @once_differentiable
    def _norm_backward(ctx, grad):
        x, weight = ctx.saved_tensors
        return _backward(x, weight, ctx.eps, grad, ctx.needs_input_grad[1])


class _ResidualCenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        updated = torch.empty_like(x, memory_format=torch.contiguous_format)
        normed = _run(x, weight, eps, residual=residual, updated=updated)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(updated, weight)
        ctx.eps = eps
        return updated, normed

    @staticmethod
    @once_differentiable
    def backward(ctx, updated_grad, norm_grad):
        if norm_grad is None:
            return updated_grad, updated_grad, None, None
        updated, weight = ctx.saved_tensors
        bypass = updated_grad.contiguous() if updated_grad is not None else None
        dx, dw = _backward(updated, weight, ctx.eps, norm_grad, ctx.needs_input_grad[2], bypass)
        return dx, dx, dw, None


def _has_row_layout(x):
    return x.stride(-1) == 1 and (x.ndim == 2 or x.is_contiguous())


def _supports_rows(x, weight):
    return (
        triton is not None
        and not torch.compiler.is_compiling()
        and type(x) is torch.Tensor
        and type(weight) in (torch.Tensor, nn.Parameter)
        and x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.ndim
        and x.numel()
        and x.shape[-1] <= 8192
        and weight.shape == x.shape[-1:]
        and weight.is_contiguous()
        and _has_row_layout(x)
    )


def _supports_residual(x, residual):
    return (
        type(residual) is torch.Tensor
        and residual.device == x.device
        and residual.dtype == x.dtype
        and residual.shape == x.shape
        and residual.layout == torch.strided
        and not residual.is_neg()
        and _has_row_layout(residual)
    )


def fused_centered_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, residual: torch.Tensor | None = None
) -> torch.Tensor:
    """Normalize and scale in FP32, round to the input dtype, then add the optional residual."""
    if _supports_rows(x, weight):
        if residual is None or _supports_residual(x, residual):
            return _CenteredRMSNorm.apply(x, weight, eps, residual)
        normed = _CenteredRMSNorm.apply(x, weight, eps, None)
    else:
        xf = x.float()
        normed = ((xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)) * (1.0 + weight.float())).to(x.dtype)
    return normed if residual is None else residual + normed


def fused_residual_centered_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the rounded residual sum and its centered RMSNorm without mutating either input."""
    if _supports_rows(x, weight) and _supports_residual(x, residual):
        return _ResidualCenteredRMSNorm.apply(x, residual, weight, eps)
    updated = residual + x
    return updated, fused_centered_rmsnorm(updated, weight, eps)
