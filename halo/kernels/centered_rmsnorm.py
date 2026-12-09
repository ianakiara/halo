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
        X, W, Y, D, DW, R, U, DU, INV, stride, residual_stride, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr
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
        if D is not None and INV is not None:
            inv_rms = tl.load(INV + row)
        else:
            inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / N) + EPS)
            if D is None and INV is not None:
                tl.store(INV + row, inv_rms)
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

    @triton.jit(
        do_not_specialize=["x_stride", "r_stride"],
        do_not_specialize_on_alignment=["X", "R", "x_stride", "r_stride"],
    )
    def _sandwich_fwd(
        X,
        R,
        W1,
        W2,
        U,
        Y,
        INV1,
        INV2,
        x_stride,
        r_stride,
        N: tl.constexpr,
        EPS1: tl.constexpr,
        EPS2: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused ``post_attn_norm(x) + residual -> pre_ff_norm`` preserving exact intermediate input-dtype rounding."""
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        valid = col < N
        offset = row * N + col
        dtype: tl.constexpr = X.dtype.element_ty

        x = tl.load(X + row * x_stride + col, valid, 0).to(tl.float32)
        w1 = tl.load(W1 + col, valid, 0).to(tl.float32)
        inv1 = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / N) + EPS1)
        tl.store(INV1 + row, inv1)
        post = ((x * inv1) * (1.0 + w1)).to(dtype).to(tl.float32)

        r = tl.load(R + row * r_stride + col, valid, 0).to(tl.float32)
        res = (r + post).to(dtype).to(tl.float32)
        tl.store(U + offset, res, valid)

        w2 = tl.load(W2 + col, valid, 0).to(tl.float32)
        inv2 = tl.rsqrt(tl.sum(res * res, 0) * (1.0 / N) + EPS2)
        tl.store(INV2 + row, inv2)
        ff_in = (res * inv2) * (1.0 + w2)
        tl.store(Y + offset, ff_in, valid)

    @triton.jit(
        do_not_specialize=["x_stride"],
        do_not_specialize_on_alignment=["X", "x_stride"],
    )
    def _sandwich_bwd(
        X,
        U,
        W1,
        W2,
        INV1,
        INV2,
        DU,
        DY,
        DX,
        DR,
        DW1,
        DW2,
        x_stride,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused backward through ``pre_ff_norm``, residual branch, and ``post_attn_norm`` using saved ``inv_rms``."""
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        valid = col < N
        offset = row * N + col
        dtype: tl.constexpr = X.dtype.element_ty

        if DY is not None:
            res = tl.load(U + offset, valid, 0).to(tl.float32)
            w2 = tl.load(W2 + col, valid, 0).to(tl.float32)
            inv2 = tl.load(INV2 + row)
            dy = tl.load(DY + offset, valid, 0).to(tl.float32)
            scale2 = 1.0 + w2
            dn2 = dy * scale2
            dr2 = tl.sum(tl.where(valid, dn2 * res, 0.0), 0)
            dmean2 = (-0.5 * dr2) * (inv2 * inv2 * inv2)
            d_res = dn2 * inv2 + (2.0 * res) * (dmean2 * (1.0 / N))
            if DW2 is not None:
                tl.store(DW2 + offset, dy * (res * inv2), valid)
            if DU is not None:
                d_res = tl.load(DU + offset, valid, 0).to(tl.float32) + d_res.to(dtype).to(tl.float32)
        else:
            d_res = tl.load(DU + offset, valid, 0).to(tl.float32)

        d_res_cast = d_res.to(dtype)
        tl.store(DR + offset, d_res_cast, valid)

        x = tl.load(X + row * x_stride + col, valid, 0).to(tl.float32)
        w1 = tl.load(W1 + col, valid, 0).to(tl.float32)
        inv1 = tl.load(INV1 + row)
        d_post = d_res_cast.to(tl.float32)
        scale1 = 1.0 + w1
        dn1 = d_post * scale1
        dr1 = tl.sum(tl.where(valid, dn1 * x, 0.0), 0)
        dmean1 = (-0.5 * dr1) * (inv1 * inv1 * inv1)
        d_x = dn1 * inv1 + (2.0 * x) * (dmean1 * (1.0 / N))
        if DW1 is not None:
            tl.store(DW1 + offset, d_post * (x * inv1), valid)
        tl.store(DX + offset, d_x, valid)

    @triton.jit(
        do_not_specialize=["rows", "tok_stride"],
        do_not_specialize_on_alignment=["X", "Y", "INV", "tok_stride"],
    )
    def _weightless_fwd(
        X,
        Y,
        INV,
        rows,
        tok_stride,
        heads: tl.constexpr,
        width: tl.constexpr,
        eps,
        scale,
        HAS_SCALE: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        col = tl.arange(0, BLOCK)
        valid_r = row < rows
        valid = valid_r[:, None] & (col[None, :] < width)
        dtype: tl.constexpr = X.dtype.element_ty
        x_offset = (row // heads) * tok_stride + (row % heads) * width
        x = tl.load(X + x_offset[:, None] + col[None, :], valid, 0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / width) + eps)
        tl.store(INV + row, inv_rms, valid_r)
        normed = (x * inv_rms[:, None]).to(dtype)
        if HAS_SCALE:
            normed = (normed.to(tl.float32) * scale).to(dtype)
        tl.store(Y + row[:, None] * width + col[None, :], normed, valid)

    @triton.jit(
        do_not_specialize=["rows", "tok_stride"],
        do_not_specialize_on_alignment=["X", "DY", "INV", "DX", "tok_stride"],
    )
    def _weightless_bwd(
        X,
        DY,
        INV,
        DX,
        rows,
        tok_stride,
        heads: tl.constexpr,
        width: tl.constexpr,
        scale,
        HAS_SCALE: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        col = tl.arange(0, BLOCK)
        valid_r = row < rows
        valid = valid_r[:, None] & (col[None, :] < width)
        dtype: tl.constexpr = X.dtype.element_ty
        x_offset = (row // heads) * tok_stride + (row % heads) * width
        x = tl.load(X + x_offset[:, None] + col[None, :], valid, 0.0).to(tl.float32)
        dy = tl.load(DY + row[:, None] * width + col[None, :], valid, 0.0).to(tl.float32)
        if HAS_SCALE:
            dy = (dy * scale).to(dtype).to(tl.float32)
        inv_rms = tl.load(INV + row, valid_r, 0.0)
        dot = tl.sum(dy * x, axis=1)
        coeff = dot * (inv_rms * inv_rms * inv_rms) * (1.0 / width)
        dx = dy * inv_rms[:, None] - x * coeff[:, None]
        tl.store(DX + row[:, None] * width + col[None, :], dx.to(dtype), valid)


def _run(x, weight, eps, grad=None, dw=None, *, residual=None, updated=None, updated_grad=None, inv_rms=None):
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
            inv_rms,
            stride,
            residual_stride,
            width,
            eps,
            block,
            num_warps=16 if block >= 8192 else (8 if block >= 4096 else 4),
            enable_fp_fusion=False,
        )
    return out


def _backward(x, weight, eps, grad, needs_dw, updated_grad=None, inv_rms=None):
    dw = torch.empty_like(x, dtype=torch.float32, memory_format=torch.contiguous_format) if needs_dw else None
    dx = _run(x, weight, eps, grad.contiguous(), dw, updated_grad=updated_grad, inv_rms=inv_rms)
    return dx, dw.view(-1, weight.numel()).sum(0).to(weight.dtype) if dw is not None else None


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, residual):
        need_bwd = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        inv_rms = torch.empty(x.numel() // x.shape[-1], device=x.device, dtype=torch.float32) if need_bwd else None
        out = _run(x, weight, eps, residual=residual, inv_rms=inv_rms)
        if need_bwd:
            ctx.save_for_backward(x, weight, inv_rms)
            ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad):
        dx = dw = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dx, dw = _CenteredRMSNorm._norm_backward(ctx, grad)
        return dx, dw, None, grad if ctx.needs_input_grad[3] else None

    @staticmethod
    @once_differentiable
    def _norm_backward(ctx, grad):
        x, weight, inv_rms = ctx.saved_tensors
        return _backward(x, weight, ctx.eps, grad, ctx.needs_input_grad[1], inv_rms=inv_rms)


class _ResidualCenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        updated = torch.empty_like(x, memory_format=torch.contiguous_format)
        inv_rms = torch.empty(x.numel() // x.shape[-1], device=x.device, dtype=torch.float32)
        normed = _run(x, weight, eps, residual=residual, updated=updated, inv_rms=inv_rms)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(updated, weight, inv_rms)
        ctx.eps = eps
        return updated, normed

    @staticmethod
    @once_differentiable
    def backward(ctx, updated_grad, norm_grad):
        if norm_grad is None:
            return updated_grad, updated_grad, None, None
        updated, weight, inv_rms = ctx.saved_tensors
        bypass = updated_grad.contiguous() if updated_grad is not None else None
        dx, dw = _backward(updated, weight, ctx.eps, norm_grad, ctx.needs_input_grad[2], bypass, inv_rms=inv_rms)
        return dx, dx, dw, None


class _SandwichCenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, w1, eps1, w2, eps2):
        device = x.device
        width = x.shape[-1]
        n_rows = x.numel() // width
        updated = torch.empty_like(x, memory_format=torch.contiguous_format)
        normed = torch.empty_like(x, memory_format=torch.contiguous_format)
        inv1 = torch.empty(n_rows, device=device, dtype=torch.float32)
        inv2 = torch.empty(n_rows, device=device, dtype=torch.float32)
        x_stride = x.stride(0) if x.ndim == 2 else width
        r_stride = residual.stride(0) if residual.ndim == 2 else width
        block = 1 << (width - 1).bit_length()
        with torch.cuda.device(device) if device.index != torch.cuda.current_device() else nullcontext():
            _sandwich_fwd[(n_rows,)](
                x,
                residual,
                w1,
                w2,
                updated,
                normed,
                inv1,
                inv2,
                x_stride,
                r_stride,
                width,
                eps1,
                eps2,
                block,
                num_warps=16 if block >= 8192 else (8 if block >= 4096 else 4),
                enable_fp_fusion=False,
            )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, updated, w1, w2, inv1, inv2)
        return updated, normed

    @staticmethod
    @once_differentiable
    def backward(ctx, updated_grad, norm_grad):
        if updated_grad is None and norm_grad is None:
            return None, None, None, None, None, None
        x, updated, w1, w2, inv1, inv2 = ctx.saved_tensors
        device = x.device
        width = x.shape[-1]
        n_rows = x.numel() // width
        x_stride = x.stride(0) if x.ndim == 2 else width
        block = 1 << (width - 1).bit_length()
        du = updated_grad.contiguous() if updated_grad is not None else None
        dy = norm_grad.contiguous() if norm_grad is not None else None
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        dr = torch.empty_like(x, memory_format=torch.contiguous_format)
        dw1_buf = (
            torch.empty_like(x, dtype=torch.float32, memory_format=torch.contiguous_format)
            if ctx.needs_input_grad[2]
            else None
        )
        dw2_buf = (
            torch.empty_like(x, dtype=torch.float32, memory_format=torch.contiguous_format)
            if ctx.needs_input_grad[4] and dy is not None
            else None
        )
        with torch.cuda.device(device) if device.index != torch.cuda.current_device() else nullcontext():
            _sandwich_bwd[(n_rows,)](
                x,
                updated,
                w1,
                w2,
                inv1,
                inv2,
                du,
                dy,
                dx,
                dr,
                dw1_buf,
                dw2_buf,
                x_stride,
                width,
                block,
                num_warps=16 if block >= 8192 else (8 if block >= 4096 else 4),
                enable_fp_fusion=False,
            )
        dw1 = dw1_buf.view(-1, w1.numel()).sum(0).to(w1.dtype) if dw1_buf is not None else None
        dw2 = (
            dw2_buf.view(-1, w2.numel()).sum(0).to(w2.dtype)
            if dw2_buf is not None
            else (torch.zeros_like(w2) if ctx.needs_input_grad[4] else None)
        )
        return dx, dr, dw1, None, dw2, None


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


def fused_sandwich_centered_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    pre_weight: torch.Tensor,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``post_norm(x) + residual -> (updated, pre_norm(updated))`` without materializing ``post_norm(x)``."""
    if _supports_rows(x, post_weight) and _supports_rows(x, pre_weight) and _supports_residual(x, residual):
        return _SandwichCenteredRMSNorm.apply(x, residual, post_weight, float(post_eps), pre_weight, float(pre_eps))
    post = fused_centered_rmsnorm(x, post_weight, post_eps)
    return fused_residual_centered_rmsnorm(post, residual, pre_weight, pre_eps)


class _WeightlessRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float, scale: float, heads: int, tok_stride: int) -> torch.Tensor:
        width = x.shape[-1]
        rows = x.numel() // width
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        inv_rms = torch.empty(rows, device=x.device, dtype=torch.float32)
        block = 1 << (width - 1).bit_length()
        rows_per_cta = 8 if block <= 256 else 4
        with torch.cuda.device(x.device) if x.device.index != torch.cuda.current_device() else nullcontext():
            _weightless_fwd[((rows + rows_per_cta - 1) // rows_per_cta,)](
                x,
                out,
                inv_rms,
                rows,
                tok_stride,
                heads,
                width,
                eps,
                scale,
                HAS_SCALE=scale != 1.0,
                ROWS=rows_per_cta,
                BLOCK=block,
                num_warps=4,
                enable_fp_fusion=False,
            )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(x, inv_rms)
            ctx.heads, ctx.tok_stride = heads, tok_stride
            ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, inv_rms = ctx.saved_tensors
        dy = grad_out.contiguous()
        width = x.shape[-1]
        rows = x.numel() // width
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        block = 1 << (width - 1).bit_length()
        rows_per_cta = 8 if block <= 256 else 4
        with torch.cuda.device(x.device) if x.device.index != torch.cuda.current_device() else nullcontext():
            _weightless_bwd[((rows + rows_per_cta - 1) // rows_per_cta,)](
                x,
                dy,
                inv_rms,
                dx,
                rows,
                ctx.tok_stride,
                ctx.heads,
                width,
                ctx.scale,
                HAS_SCALE=ctx.scale != 1.0,
                ROWS=rows_per_cta,
                BLOCK=block,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return dx, None, None, None, None


def _weightless_layout(x: torch.Tensor) -> tuple[int, int] | None:
    width = x.size(-1)
    if x.ndim in (3, 4) and x.stride(-1) == 1 and x.stride(-2) == width:
        heads, tok_stride = x.size(-2), x.stride(-3)
        if tok_stride >= heads * width and (x.ndim == 3 or x.size(0) == 1 or x.stride(0) == x.size(1) * tok_stride):
            return heads, tok_stride
    return (1, width) if x.is_contiguous() else None


def fused_weightless_rmsnorm(x: torch.Tensor, eps: float, scale: float = 1.0) -> torch.Tensor:
    """Weightless FP32 RMSNorm with optional output scale, saving BF16 input rather than FP32 intermediates."""
    if (
        triton is not None
        and not torch.compiler.is_compiling()
        and type(x) is torch.Tensor
        and x.is_cuda
        and x.layout == torch.strided
        and not (x.is_nested or x.is_neg())
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.ndim >= 1
        and x.numel() > 0
        and 0 < x.shape[-1] <= 1024
        and (layout := _weightless_layout(x)) is not None
    ):
        return _WeightlessRMSNorm.apply(x, float(eps), float(scale), *layout)
    xf = x.float()
    out = (xf * (xf.square().mean(-1, keepdim=True) + eps).pow(-0.5)).to(x.dtype)
    return out if scale == 1.0 else out * scale
