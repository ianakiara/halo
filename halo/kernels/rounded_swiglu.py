"""SwiGLU that rounds SiLU to the projection dtype before the multiply, as the eager ``silu(gate) * up`` does in
bf16/fp16. One row-strided Triton kernel pair serves a separate ``gate`` and ``up`` (:func:`rounded_swiglu`) or a fused
``[gate | up]`` projection read in place (:func:`rounded_swiglu_packed`), which returns its gradient as one buffer."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp

from halo.kernels.fused_glu import _as_rows, _glu_launch, fused_glu_enabled, silu_mul_eager


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        activated = tl.div_rn(gate, 1.0 + exp(-gate))
        # The eager activation rounds to the gate dtype before the promoted multiply.
        activated = activated.to(gate_ptr.dtype.element_ty).to(tl.float32)
        tl.store(out_ptr + row * width + cols, activated * up, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        denom = 1.0 + exp(-gate)
        sigmoid = tl.div_rn(1.0, denom)
        activated = tl.div_rn(gate, denom)
        activation_grad = tl.fma(gate, 1.0 - sigmoid, 1.0)
        dactivated = dout * up
        activated = activated.to(gate_ptr.dtype.element_ty).to(tl.float32)
        dactivated = dactivated.to(gate_ptr.dtype.element_ty).to(tl.float32)
        dactivated = dactivated * sigmoid
        dgate = dactivated * activation_grad
        dup = dout * activated
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


def _forward(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=torch.promote_types(gate.dtype, up.dtype))
    if n_rows == 0:
        return out
    grid, tile = _glu_launch(n_rows, width)
    with torch.cuda.device(gate.device):
        _fwd_kernel[grid](gate, up, out, n_rows, width, gate.stride(0), up.stride(0), **tile)
    return out


def _backward(
    gate: torch.Tensor, up: torch.Tensor, grad_out: torch.Tensor, dgate: torch.Tensor, dup: torch.Tensor
) -> None:
    n_rows, width = gate.shape
    if n_rows == 0:
        return
    grid, tile = _glu_launch(n_rows, width)
    strides = gate.stride(0), up.stride(0), dgate.stride(0), dup.stride(0)
    dout = grad_out.contiguous().view(n_rows, width)
    with torch.cuda.device(gate.device):
        _bwd_kernel[grid](gate, up, dout, dgate, dup, n_rows, width, *strides, **tile)


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.shape = shape
        return _forward(gate2d, up2d).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _backward(gate, up, grad_out, dgate, dup)
        return dgate.view(ctx.shape), dup.view(ctx.shape)


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.shape = shape
        out = _forward(rows2d[:, :width], rows2d[:, width:])
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:])
        return grad.view(ctx.shape)


def rounded_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``silu(gate) * up`` with SiLU rounded to the gate dtype. ``gate`` and ``up`` share a dtype in Muse's caller; any
    other pair, and any case the kernel does not cover, runs the eager combine."""
    if (
        type(gate) is torch.Tensor
        and type(up) is torch.Tensor
        and gate.is_cuda
        and fused_glu_enabled()
        and not torch.compiler.is_compiling()
        and gate.dtype == up.dtype
    ):
        return _FusedGLU.apply(gate, up)
    return silu_mul_eager(gate, up)


def rounded_swiglu_packed(gate_up: torch.Tensor) -> torch.Tensor:
    """:func:`rounded_swiglu` over a ``[..., 2M]`` ``[gate | up]`` projection, read in place."""
    if type(gate_up) is torch.Tensor and gate_up.is_cuda and fused_glu_enabled() and not torch.compiler.is_compiling():
        return _FusedPackedGLU.apply(gate_up)
    return silu_mul_eager(*gate_up.chunk(2, dim=-1))
