"""Native addmm epilogue for standard PEFT linear adapters."""

import math
from collections.abc import Callable
from types import MethodType

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn.modules import module as module_hooks

from halo.env import lora_fused_philox_dropout
from halo.kernels.lora_philox import (
    HAS_TRITON as _HAS_TRITON,
)
from halo.kernels.lora_philox import (
    next_philox_seed,
    philox_lora_a_fwd,
    philox_lora_dwa,
    philox_lora_dx_add_,
    supports_philox_lora,
)

_LINEAR_FORWARD = nn.Linear.forward
_DROPOUT_FORWARD = nn.Dropout.forward
_IDENTITY_FORWARD = nn.Identity.forward
peft_lora_reference = LoraLinear.forward
_ALPHA_LIMITS = torch.finfo(torch.float32)
_ADDMM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_zero_scalar_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _cached_zero_scalar(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    zero = _zero_scalar_cache.get(key)
    if zero is None:
        zero = torch.zeros(1, device=device, dtype=dtype)
        _zero_scalar_cache[key] = zero
    return zero


def _is_philox_dropout(dropout: nn.Module) -> bool:
    return (
        type(dropout) is nn.Dropout
        and dropout.training
        and 0.0 < dropout.p < 1.0
        and not dropout.inplace
        and getattr(dropout.forward, "__func__", None) is _DROPOUT_FORWARD
        and "forward" not in vars(dropout)
        and dropout._compiled_call_impl is None
        and not has_module_call_hooks(dropout)
    )


is_philox_dropout = _is_philox_dropout


# Set by ``halo.models.selective_recompute`` when it is imported (kernels may not import models). Until then no
# selective-checkpoint mode exists, so a dispatch mode on the stack may keep the frozen GEMM output.
_frozen_mm_saved_probe: Callable[[torch.Tensor], bool] | None = None


def register_frozen_mm_saved_probe(probe: Callable[[torch.Tensor], bool]) -> None:
    global _frozen_mm_saved_probe
    _frozen_mm_saved_probe = probe


def _is_frozen_mm_saved_safe(weight: torch.Tensor) -> bool:
    if not (torch._C._len_torch_dispatch_stack() or torch._ops._len_torch_dispatch_stack_pre_dispatch()):
        return False
    probe = _frozen_mm_saved_probe
    return True if probe is None else probe(weight)


class _SingleLoRALinearPhilox(torch.autograd.Function):
    """Fused frozen base linear + Philox zero-memory LoRA (``o_proj``, ``down_proj``)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
        p: float,
        inplace_base: bool,
    ):
        rows = math.prod(x.shape[:-1])
        x_2d = x.reshape(rows, x.shape[-1]).contiguous()
        seed = next_philox_seed(x_2d.device)
        base_out = torch.mm(x_2d, base_weight.t())
        h = philox_lora_a_fwd(x_2d, (w_a,), seed, p)[0]
        if inplace_base:
            base_out.addmm_(h, w_b.t(), beta=1.0, alpha=scale)
            out = base_out
        else:
            out = torch.addmm(base_out, h, w_b.t(), beta=1.0, alpha=scale)
        need_x, _, need_wa, need_wb, _, _, _ = ctx.needs_input_grad
        ctx.save_for_backward(
            x_2d if need_wa else None,
            base_weight if need_x else None,
            w_a if need_x else None,
            h if need_wb else None,
            w_b if (need_x or need_wa) else None,
        )
        ctx.meta = (x.shape, scale, p, seed, need_x, need_wa, need_wb)
        return out.view(*x.shape[:-1], base_weight.size(0))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, base_weight, w_a, h, w_b = ctx.saved_tensors
        x_shape, scale, p, seed, need_x, need_wa, need_wb = ctx.meta
        rows = math.prod(x_shape[:-1])
        go_2d = _cublas_2d(grad_out, rows, grad_out.shape[-1])
        need_h = need_x or need_wa
        d_hs, d_wbs = _grad_h_and_wb((go_2d,), (h,), (w_b,), (scale,), (need_h,), (need_wb,))
        d_h, d_wb = d_hs[0], d_wbs[0]
        dx = None
        if need_x:
            dx_2d = torch.mm(go_2d, base_weight)
            if d_h is not None:
                philox_lora_dx_add_(dx_2d, (d_h,), (w_a,), seed, p)
            dx = dx_2d.view(x_shape)
        d_wa = philox_lora_dwa(x_2d, (d_h,), seed, p)[0] if (need_wa and d_h is not None) else None
        return dx, None, d_wa, d_wb, None, None, None


def _try_single_philox_lora(module: LoraLinear, name: str, x: torch.Tensor) -> torch.Tensor | None:
    if (
        not _HAS_TRITON
        or not lora_fused_philox_dropout()
        or not torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or type(x) is not torch.Tensor
        or not x.is_cuda
        or x.ndim < 2
        or x.numel() == 0
        or x.is_nested
        or x.layout != torch.strided
        or torch._C._are_functorch_transforms_active()
        or (torch.is_autocast_enabled("cuda") and x.dtype != torch.get_autocast_dtype("cuda"))
    ):
        return None
    base = module.base_layer
    if (
        type(base) is not nn.Linear
        or base.bias is not None
        or getattr(base.forward, "__func__", None) is not _LINEAR_FORWARD
        or "forward" in vars(base)
        or base._compiled_call_impl is not None
        or has_module_call_hooks(base)
        or type(base_weight := base.weight) is not nn.Parameter
        or hasattr(base_weight, "device_mesh")
        or base_weight.requires_grad
        or not base_weight.is_contiguous()
        or base_weight.device != x.device
        or base_weight.dtype != x.dtype
    ):
        return None
    a, b = module.lora_A[name], module.lora_B[name]
    dropout, scale = module.lora_dropout[name], module.scaling[name]
    if (
        not _is_philox_dropout(dropout)
        or type(a) is not nn.Linear
        or type(b) is not nn.Linear
        or a.bias is not None
        or b.bias is not None
        or getattr(a.forward, "__func__", None) is not _LINEAR_FORWARD
        or getattr(b.forward, "__func__", None) is not _LINEAR_FORWARD
        or "forward" in vars(a)
        or "forward" in vars(b)
        or a._compiled_call_impl is not None
        or b._compiled_call_impl is not None
        or has_module_call_hooks(a)
        or has_module_call_hooks(b)
        or type(a.weight) is not nn.Parameter
        or type(b.weight) is not nn.Parameter
        or a.weight.device != x.device
        or b.weight.device != x.device
        or a.weight.dtype != x.dtype
        or b.weight.dtype != x.dtype
        or not isinstance(scale, (int, float))
        or not (_ALPHA_LIMITS.tiny <= abs(scale) <= _ALPHA_LIMITS.max)
    ):
        return None
    rows = math.prod(x.shape[:-1])
    if not supports_philox_lora(rows, x.shape[-1], (a.out_features,), x.dtype, x.device):
        return None
    inplace_base = not _is_frozen_mm_saved_safe(base_weight)
    return _SingleLoRALinearPhilox.apply(
        x, base_weight, a.weight, b.weight, float(scale), float(dropout.p), inplace_base
    )


class _LoRAAddmm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, h, weight_b, scale):
        out_features, rank = weight_b.shape
        rows = math.prod(base.shape[:-1])
        # Record the reshape for differentiation through the weight gradient.
        with torch.enable_grad():
            h_2d = h.reshape(rows, rank)
        ctx.save_for_backward(
            h_2d if ctx.needs_input_grad[2] else None,
            weight_b if ctx.needs_input_grad[1] else None,
        )
        ctx.rows, ctx.h_shape, ctx.scale = rows, h.shape, scale
        return torch.addmm(base.reshape(rows, out_features), h_2d, weight_b.t(), beta=1.0, alpha=scale).view_as(base)

    @staticmethod
    def backward(ctx, grad_out):
        needs_base, needs_h, needs_weight, _ = ctx.needs_input_grad
        d_base = grad_out if needs_base else None
        if not (needs_h or needs_weight):
            return d_base, None, None, None
        h_2d, weight_b = ctx.saved_tensors
        go_2d = grad_out.reshape(ctx.rows, grad_out.shape[-1])
        if needs_h and needs_weight and not go_2d.is_contiguous():
            rows, width = go_2d.shape
            row_stride, col_stride = go_2d.stride()
            # Share the layout copy when neither stride can serve as a cuBLAS leading dimension.
            if not (row_stride == 1 and col_stride >= rows or col_stride == 1 and row_stride >= width):
                go_2d = go_2d.contiguous()
        scale = ctx.scale
        magnitude = abs(scale)
        ordinary_backward = (
            not torch.is_grad_enabled()
            and type(go_2d) is torch.Tensor
            and not torch.is_autocast_enabled(go_2d.device.type)
        )
        if (
            ordinary_backward
            and go_2d.device.type == "cuda"
            and go_2d.dtype in _ADDMM_DTYPES
            and _ALPHA_LIMITS.tiny <= magnitude <= _ALPHA_LIMITS.max
        ):
            zero = _cached_zero_scalar(go_2d.device, go_2d.dtype)
            d_h = d_weight = None
            if needs_h:
                bias = zero.expand(ctx.rows, weight_b.size(1))
                d_h = torch.addmm(bias, go_2d, weight_b, beta=0.0, alpha=scale).view(ctx.h_shape)
            if needs_weight:
                bias = zero.expand(go_2d.size(1), h_2d.size(1))
                d_weight = torch.addmm(bias, go_2d.t(), h_2d, beta=0.0, alpha=scale)
        elif (
            needs_h
            and needs_weight
            and ordinary_backward
            and type(h_2d) is torch.Tensor
            and type(weight_b) in (torch.Tensor, nn.Parameter)
            # A normal power of two survives the foreach scalar cast exactly.
            and math.frexp(magnitude)[0] == 0.5
            and (limits := torch.finfo(go_2d.dtype)).tiny <= magnitude <= limits.max
        ):
            d_h = torch.mm(go_2d, weight_b).view(ctx.h_shape)
            d_weight = torch.mm(go_2d.t(), h_2d)
            torch._foreach_mul_((d_h, d_weight), scale)
        else:
            d_h = (torch.mm(go_2d, weight_b) * scale).view(ctx.h_shape) if needs_h else None
            d_weight = torch.mm(go_2d.t(), h_2d) * scale if needs_weight else None
        return d_base, d_h, d_weight, None


def has_module_call_hooks(module: nn.Module) -> bool:
    """Return whether bypassing a module call would skip local or global hooks."""
    return bool(
        module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
        or module_hooks._global_forward_pre_hooks
        or module_hooks._global_forward_hooks
        or module_hooks._global_backward_pre_hooks
        or module_hooks._global_backward_hooks
    )


def _is_noop_identity(module: nn.Module) -> bool:
    return (
        type(module) is nn.Identity
        and nn.Identity.forward is _IDENTITY_FORWARD
        and "forward" not in vars(module)
        and module._compiled_call_impl is None
        and not has_module_call_hooks(module)
    )


def lora_addmm(base: torch.Tensor, h: torch.Tensor, lora_b: nn.Module, scale: float) -> torch.Tensor:
    """Add a scaled B projection to the base output, using addmm on eligible CUDA tensors."""
    if (
        not torch.compiler.is_compiling()
        and type(base) is type(h) is torch.Tensor
        and type(lora_b) is nn.Linear
        and type(weight_b := lora_b.weight) is nn.Parameter
        and lora_b.bias is None
        and base.is_cuda
        and h.device == base.device == weight_b.device
        and base.dtype == h.dtype == weight_b.dtype
        and base.dtype in _ADDMM_DTYPES
        and base.layout == h.layout == weight_b.layout == torch.strided
        and not (base.is_nested or h.is_nested or weight_b.is_nested)
        and not torch._C._are_functorch_transforms_active()
        and not has_module_call_hooks(lora_b)
        and "forward" not in vars(lora_b)
        and getattr(lora_b.forward, "__func__", None) is _LINEAR_FORWARD
        and nn.Linear.forward is _LINEAR_FORWARD
        and lora_b._compiled_call_impl is None
        and (not torch.is_autocast_enabled("cuda") or base.dtype == torch.get_autocast_dtype("cuda"))
        # GEMM uses a float32 alpha and can suppress non-finites when alpha rounds to zero.
        and isinstance(scale, (int, float))
        and _ALPHA_LIMITS.tiny <= abs(scale) <= _ALPHA_LIMITS.max
        and base.numel() > 0
        and h.shape[:-1] == base.shape[:-1]
        and h.shape[-1:] == (lora_b.in_features,)
        and base.shape[-1:] == (lora_b.out_features,)
        and weight_b.shape == (lora_b.out_features, lora_b.in_features)
    ):
        return _LoRAAddmm.apply(base, h, weight_b, float(scale))
    return base + lora_b(h) * scale


def find_lora_addmm_adapter(module: nn.Module) -> str | None:
    """Return the active adapter when the projection opts into the vanilla LoRA epilogue."""
    if type(module) is not LoraLinear or module.disable_adapters or module.merged:
        return None
    if (
        (getattr(module, "lora_addmm_enabled", False) or getattr(module.base_layer, "lora_addmm_enabled", False))
        and len(adapters := module.active_adapters) == 1
        and (name := adapters[0]) in module.lora_A
        and not module.use_dora.get(name, False)
        and name not in module.lora_variant
    ):
        return name
    return None


def add_lora_adapter(module: LoraLinear, name: str, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Run one vanilla adapter against its original input and add it to its base projection."""
    a, b = module.lora_A[name], module.lora_B[name]
    dropout, scale = module.lora_dropout[name], module.scaling[name]
    inp = module._cast_input_dtype(x, a.weight.dtype)
    if not _is_noop_identity(dropout):
        inp = dropout(inp)
    h = a(inp)
    return lora_addmm(base, h, b, scale).to(base.dtype)


def peft_lora_forward(self, x, *args, **kwargs):
    """Run a single opted-in vanilla adapter with the native LoRA epilogue."""
    if args or kwargs or torch.compiler.is_compiling() or (name := find_lora_addmm_adapter(self)) is None:
        return peft_lora_reference(self, x, *args, **kwargs)
    fused = _try_single_philox_lora(self, name, x)
    if fused is not None:
        return fused
    return add_lora_adapter(self, name, x, self.base_layer(x))


def install_fast_peft_lora(model: nn.Module) -> None:
    """Enable the guarded addmm epilogue on the model's standard PEFT linears."""
    forward = LoraLinear.forward
    if forward not in (peft_lora_reference, peft_lora_forward):
        return
    for module in model.modules():
        if type(module) is LoraLinear and "forward" not in vars(module) and module._compiled_call_impl is None:
            module.lora_addmm_enabled = True
            if forward is peft_lora_reference:
                module.forward = MethodType(peft_lora_forward, module)


def _cublas_2d(tensor: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    mat = tensor.reshape(rows, cols)
    if mat.is_contiguous():
        return mat
    row_stride, col_stride = mat.stride()
    if (row_stride == 1 and col_stride >= rows) or (col_stride == 1 and row_stride >= cols):
        return mat
    return mat.contiguous()


cublas_2d = _cublas_2d


def _apply_lora_b_slices(
    base_out: torch.Tensor,
    h_slices: tuple[torch.Tensor, ...],
    w_b_list: tuple[torch.Tensor, ...],
    widths: tuple[int, ...],
    scales: tuple[float, ...],
    *,
    inplace: bool,
) -> torch.Tensor:
    out = base_out if inplace else base_out.clone()
    is_cuda = out.is_cuda
    offset = 0
    for width, h, wb, scale in zip(widths, h_slices, w_b_list, scales, strict=True):
        dst = out.narrow(-1, offset, width)
        if is_cuda:
            # In-place addmm_ keeps self and result as the same TensorImpl so ATen skips the D2D self-copy.
            dst.addmm_(h, wb.t(), beta=1.0, alpha=scale)
        else:
            dst.copy_(dst + torch.mm(h, wb.t()) * scale)
        offset += width
    return out


apply_lora_b_slices = _apply_lora_b_slices


@torch.library.custom_op("halo::packed_lora_projection", mutates_args=())
def packed_lora_projection(
    x_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    h_slices: list[torch.Tensor],
    w_b_list: list[torch.Tensor],
    widths: list[int],
    scales: list[float],
) -> torch.Tensor:
    """The packed frozen GEMM with each LoRA B slice added in place, as one op: a selective checkpoint that saves it
    keeps the finished projection, so its replay runs neither the GEMM nor the add."""
    base_out = torch.mm(x_2d, packed_weight.t())
    return _apply_lora_b_slices(base_out, tuple(h_slices), tuple(w_b_list), tuple(widths), tuple(scales), inplace=True)


@packed_lora_projection.register_fake
def _packed_lora_projection_fake(
    x_2d: torch.Tensor,
    packed_weight: torch.Tensor,
    h_slices: list[torch.Tensor],
    w_b_list: list[torch.Tensor],
    widths: list[int],
    scales: list[float],
) -> torch.Tensor:
    return x_2d.new_empty((x_2d.size(0), packed_weight.size(0)))


def _grad_h_and_wb(
    d_slices: tuple[torch.Tensor, ...],
    h_slices: tuple[torch.Tensor | None, ...],
    w_b_list: tuple[torch.Tensor | None, ...],
    scales: tuple[float, ...],
    need_h: tuple[bool, ...],
    need_wb: tuple[bool, ...],
    *,
    d_h_out: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
    d_hs: list[torch.Tensor | None] = [None] * len(d_slices)
    d_wbs: list[torch.Tensor | None] = [None] * len(d_slices)
    first_d = d_slices[0]
    rows = first_d.size(0)
    can_addmm = (
        not torch.is_grad_enabled()
        and type(first_d) is torch.Tensor
        and first_d.is_cuda
        and not torch.is_autocast_enabled(first_d.device.type)
        and first_d.dtype in _ADDMM_DTYPES
    )
    zero = _cached_zero_scalar(first_d.device, first_d.dtype) if can_addmm else None
    h_offset = 0
    for idx, (d_i, h_i, wb, scale, want_h, want_wb) in enumerate(
        zip(d_slices, h_slices, w_b_list, scales, need_h, need_wb, strict=True)
    ):
        magnitude = abs(scale)
        use_addmm = can_addmm and _ALPHA_LIMITS.tiny <= magnitude <= _ALPHA_LIMITS.max
        if want_h:
            rank = wb.size(1)
            if d_h_out is not None:
                dst = d_h_out.narrow(-1, h_offset, rank)
                if use_addmm and d_i.dtype == wb.dtype == d_h_out.dtype:
                    bias = zero.expand(rows, rank)
                    torch.addmm(bias, d_i, wb, beta=0.0, alpha=scale, out=dst)
                else:
                    dst.copy_(torch.mm(d_i.to(wb.dtype), wb) * scale)
                d_hs[idx] = dst
            elif use_addmm and d_i.dtype == wb.dtype:
                bias = zero.expand(rows, rank)
                d_hs[idx] = torch.addmm(bias, d_i, wb, beta=0.0, alpha=scale)
            else:
                d_hs[idx] = torch.mm(d_i.to(wb.dtype), wb) * scale
            h_offset += rank
        elif d_h_out is not None:
            h_offset += wb.size(1)
        if want_wb:
            if use_addmm and h_i.dtype == d_i.dtype:
                bias = zero.expand(d_i.size(1), h_i.size(1))
                d_wbs[idx] = torch.addmm(bias, d_i.t(), h_i, beta=0.0, alpha=scale)
            else:
                d_wbs[idx] = torch.mm(d_i.t().to(h_i.dtype), h_i) * scale
    return d_hs, d_wbs


grad_h_and_wb = _grad_h_and_wb


def _fused_dx_packed(
    d_packed: torch.Tensor,
    packed_weight: torch.Tensor,
    d_h_cat: torch.Tensor | None,
    w_a_cat: torch.Tensor | None,
) -> torch.Tensor:
    in_place_addmm = (
        not torch.is_grad_enabled()
        and packed_weight.is_cuda
        and not torch.is_autocast_enabled("cuda")
        and packed_weight.dtype in _ADDMM_DTYPES
    )
    dx = torch.mm(d_packed, packed_weight)
    if d_h_cat is not None and w_a_cat is not None:
        if in_place_addmm and dx.dtype == d_h_cat.dtype == w_a_cat.dtype:
            dx.addmm_(d_h_cat, w_a_cat)
        else:
            dx = dx + torch.mm(d_h_cat.to(w_a_cat.dtype), w_a_cat).to(dx.dtype)
    return dx


def _packed_grads(grad_outs, widths, rows, split_outputs, need_x):
    if split_outputs:
        if not need_x:
            return tuple(_cublas_2d(g, rows, w) for g, w in zip(grad_outs, widths, strict=True)), None
        d_packed = torch.cat([g.reshape(rows, w) for g, w in zip(grad_outs, widths, strict=True)], dim=-1)
    else:
        d_packed = _cublas_2d(grad_outs[0], rows, sum(widths))
    return d_packed.split(widths, dim=-1), d_packed


class _PackedLoRALinearFusedA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        widths: tuple[int, ...],
        ranks: tuple[int, ...],
        scales: tuple[float, ...],
        split_outputs: bool,
        inplace_base: bool,
        save_output: bool,
        frozen_tail_width: int,
        w_a_cat: torch.Tensor,
        *params: torch.Tensor,
    ):
        count = len(widths)
        w_b_list = params[count:]
        rows = math.prod(x.shape[:-1])
        x_2d = x.reshape(rows, x.shape[-1])
        if save_output:
            h_cat = torch.mm(x_2d, w_a_cat.t())
            out = packed_lora_projection(
                x_2d, packed_weight, list(h_cat.split(ranks, dim=-1)), list(w_b_list), list(widths), list(scales)
            )
        else:
            base_out = torch.mm(x_2d, packed_weight.t())
            h_cat = torch.mm(x_2d, w_a_cat.t())
            out = _apply_lora_b_slices(
                base_out, h_cat.split(ranks, dim=-1), w_b_list, widths, scales, inplace=inplace_base
            )
        need_x = ctx.needs_input_grad[0]
        need_wa = tuple(ctx.needs_input_grad[10 : 10 + count])
        need_wb = tuple(ctx.needs_input_grad[10 + count :])
        ctx.save_for_backward(
            x_2d if any(need_wa) else None,
            packed_weight if need_x else None,
            w_a_cat if need_x else None,
            h_cat if any(need_wb) else None,
            *w_b_list,
        )
        ctx.a_dtype = w_a_cat.dtype
        out_widths = (*widths, frozen_tail_width) if frozen_tail_width > 0 else widths
        ctx.meta = (x.shape, widths, out_widths, ranks, scales, split_outputs, need_x, need_wa, need_wb)
        if split_outputs:
            return tuple(
                t.view(*x.shape[:-1], w) for t, w in zip(out.split(out_widths, dim=-1), out_widths, strict=True)
            )
        return out.view(*x.shape[:-1], sum(out_widths))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs):
        x_2d, packed_weight, w_a_cat, h_cat, *w_b_list = ctx.saved_tensors
        x_shape, widths, out_widths, ranks, scales, split_outputs, need_x, need_wa, need_wb = ctx.meta
        rows = math.prod(x_shape[:-1])
        count = len(widths)
        d_all_slices, d_packed = _packed_grads(grad_outs, out_widths, rows, split_outputs, need_x)
        d_slices = d_all_slices[:count]
        h_slices = h_cat.split(ranks, dim=-1) if h_cat is not None else (None,) * count
        need_h = tuple(need_x or nw for nw in need_wa)
        if any(need_h) and len(ranks) > 1:
            d_h_cat = (
                d_slices[0].new_empty(rows, sum(ranks)) if all(need_h) else d_slices[0].new_zeros(rows, sum(ranks))
            )
            d_hs, d_wbs = _grad_h_and_wb(d_slices, h_slices, tuple(w_b_list), scales, need_h, need_wb, d_h_out=d_h_cat)
        else:
            d_hs, d_wbs = _grad_h_and_wb(d_slices, h_slices, tuple(w_b_list), scales, need_h, need_wb)
            d_h_cat = d_hs[0] if any(need_h) else None
        dx = _fused_dx_packed(d_packed, packed_weight, d_h_cat, w_a_cat).view(x_shape) if need_x else None
        if any(need_wa):
            d_wa_all = torch.mm(d_h_cat.t().to(x_2d.dtype), x_2d).split(ranks, dim=0)
            d_was = tuple(dw.to(ctx.a_dtype) if want else None for dw, want in zip(d_wa_all, need_wa, strict=True))
        else:
            d_was = (None,) * count
        return (dx, None, None, None, None, None, None, None, None, None, *d_was, *d_wbs)


class _PackedLoRALinearPhilox(torch.autograd.Function):
    """Packed frozen base linear + fused Philox zero-memory multi-adapter LoRA (``q/k/v``, ``gate/up``)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        widths: tuple[int, ...],
        scales: tuple[float, ...],
        p: float,
        split_outputs: bool,
        inplace_base: bool,
        save_output: bool,
        frozen_tail_width: int,
        *params: torch.Tensor,
    ):
        count = len(widths)
        w_a_list = params[:count]
        w_b_list = params[count:]
        rows = math.prod(x.shape[:-1])
        x_2d = x.reshape(rows, x.shape[-1]).contiguous()
        seed = next_philox_seed(x_2d.device)
        h_list = philox_lora_a_fwd(x_2d, w_a_list, seed, p)
        if save_output:
            out = packed_lora_projection(x_2d, packed_weight, list(h_list), list(w_b_list), list(widths), list(scales))
        else:
            base_out = torch.mm(x_2d, packed_weight.t())
            out = _apply_lora_b_slices(base_out, h_list, w_b_list, widths, scales, inplace=inplace_base)
        need_x = ctx.needs_input_grad[0]
        need_wa = tuple(ctx.needs_input_grad[9 : 9 + count])
        need_wb = tuple(ctx.needs_input_grad[9 + count :])
        need_h = tuple(need_x or nw for nw in need_wa)
        ctx.save_for_backward(
            x_2d if any(need_wa) else None,
            packed_weight if need_x else None,
            *(w if need_x else None for w in w_a_list),
            *(h if want else None for h, want in zip(h_list, need_wb, strict=True)),
            *(wb if want else None for wb, want in zip(w_b_list, need_h, strict=True)),
        )
        out_widths = (*widths, frozen_tail_width) if frozen_tail_width > 0 else widths
        ctx.meta = (x.shape, widths, out_widths, scales, p, seed, split_outputs, need_x, need_wa, need_wb, need_h)
        if split_outputs:
            return tuple(
                t.view(*x.shape[:-1], w) for t, w in zip(out.split(out_widths, dim=-1), out_widths, strict=True)
            )
        return out.view(*x.shape[:-1], sum(out_widths))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs):
        saved = ctx.saved_tensors
        x_shape, widths, out_widths, scales, p, seed, split_outputs, need_x, need_wa, need_wb, need_h = ctx.meta
        count = len(widths)
        x_2d = saved[0]
        packed_weight = saved[1]
        w_a_list = saved[2 : 2 + count]
        h_list = saved[2 + count : 2 + 2 * count]
        w_b_list = saved[2 + 2 * count :]
        rows = math.prod(x_shape[:-1])
        d_all_slices, d_packed = _packed_grads(grad_outs, out_widths, rows, split_outputs, need_x)
        d_slices = d_all_slices[:count]
        d_hs, d_wbs = _grad_h_and_wb(d_slices, h_list, w_b_list, scales, need_h, need_wb)
        d_hs_filled = None
        if any(dh is not None for dh in d_hs):
            first_dh = next(dh for dh in d_hs if dh is not None)
            d_hs_filled = tuple(dh if dh is not None else torch.zeros_like(first_dh) for dh in d_hs)
        dx = None
        if need_x:
            dx_2d = torch.mm(d_packed, packed_weight)
            if d_hs_filled is not None:
                philox_lora_dx_add_(dx_2d, d_hs_filled, w_a_list, seed, p)
            dx = dx_2d.view(x_shape)
        if any(need_wa) and d_hs_filled is not None:
            d_wa_all = philox_lora_dwa(x_2d, d_hs_filled, seed, p)
            d_was = tuple(dw if want else None for dw, want in zip(d_wa_all, need_wa, strict=True))
        else:
            d_was = (None,) * count
        return (dx, None, None, None, None, None, None, None, None, *d_was, *d_wbs)


class _PackedLoRALinearWithH(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        widths: tuple[int, ...],
        scales: tuple[float, ...],
        split_outputs: bool,
        inplace_base: bool,
        save_output: bool,
        frozen_tail_width: int,
        *h_and_wb: torch.Tensor,
    ):
        count = len(widths)
        h_list = h_and_wb[:count]
        w_b_list = h_and_wb[count:]
        rows = math.prod(x.shape[:-1])
        x_2d = x.reshape(rows, x.shape[-1])
        if save_output:
            h_2ds = tuple(h.reshape(rows, h.shape[-1]) for h in h_list)
            out = packed_lora_projection(x_2d, packed_weight, list(h_2ds), list(w_b_list), list(widths), list(scales))
        else:
            base_out = torch.mm(x_2d, packed_weight.t())
            h_2ds = tuple(h.reshape(rows, h.shape[-1]) for h in h_list)
            out = _apply_lora_b_slices(base_out, h_2ds, w_b_list, widths, scales, inplace=inplace_base)
        need_x = ctx.needs_input_grad[0]
        need_h = tuple(ctx.needs_input_grad[8 : 8 + count])
        need_wb = tuple(ctx.needs_input_grad[8 + count :])
        ctx.save_for_backward(
            packed_weight if need_x else None,
            *(h_2d if want else None for h_2d, want in zip(h_2ds, need_wb, strict=True)),
            *(wb if want else None for wb, want in zip(w_b_list, need_h, strict=True)),
        )
        out_widths = (*widths, frozen_tail_width) if frozen_tail_width > 0 else widths
        ctx.meta = (
            x.shape,
            tuple(h.shape for h in h_list),
            widths,
            out_widths,
            scales,
            split_outputs,
            need_x,
            need_h,
            need_wb,
        )
        if split_outputs:
            return tuple(
                t.view(*x.shape[:-1], w) for t, w in zip(out.split(out_widths, dim=-1), out_widths, strict=True)
            )
        return out.view(*x.shape[:-1], sum(out_widths))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs):
        saved = ctx.saved_tensors
        x_shape, h_shapes, widths, out_widths, scales, split_outputs, need_x, need_h, need_wb = ctx.meta
        count = len(widths)
        packed_weight = saved[0]
        h_2ds = saved[1 : 1 + count]
        w_b_list = saved[1 + count :]
        rows = math.prod(x_shape[:-1])
        d_all_slices, d_packed = _packed_grads(grad_outs, out_widths, rows, split_outputs, need_x)
        d_slices = d_all_slices[:count]
        d_hs, d_wbs = _grad_h_and_wb(d_slices, h_2ds, w_b_list, scales, need_h, need_wb)
        d_hs_shaped = tuple(
            dh.view(h_shape) if dh is not None else None for dh, h_shape in zip(d_hs, h_shapes, strict=True)
        )
        dx = torch.mm(d_packed, packed_weight).view(x_shape) if need_x else None
        return (dx, None, None, None, None, None, None, None, *d_hs_shaped, *d_wbs)


def _is_noop_dropout(dropout: nn.Module) -> bool:
    return (
        (type(dropout) is nn.Identity and nn.Identity.forward is _IDENTITY_FORWARD)
        or (type(dropout) is nn.Dropout and dropout.p == 0.0)
    ) and not (has_module_call_hooks(dropout) or "forward" in vars(dropout) or dropout._compiled_call_impl is not None)


is_noop_dropout = _is_noop_dropout


def packed_lora_linear(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    adapters: tuple[tuple[LoraLinear, str], ...],
    *,
    split_outputs: bool,
    inplace_base: bool = False,
    save_output: bool = False,
    frozen_tail_width: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
    """Run packed base linear + per-slice LoRA with fused backward ``dx``, or return ``None`` if ineligible.

    ``save_output`` runs the GEMM and the B-slice adds as one ``packed_lora_projection`` op, so a selective checkpoint
    that saves it keeps the projection after the adapter add; ``inplace_base`` then has no effect."""
    if (
        not adapters
        or x.numel() == 0
        or x.dtype not in _ADDMM_DTYPES
        or torch._C._are_functorch_transforms_active()
        or (torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type))
    ):
        return None
    a_modules, b_modules, dropouts, scales, widths, ranks = [], [], [], [], [], []
    for module, name in adapters:
        a, b = module.lora_A[name], module.lora_B[name]
        if (
            type(a) is not nn.Linear
            or type(b) is not nn.Linear
            or a.weight.dtype != x.dtype
            or b.weight.dtype != x.dtype
            or a.bias is not None
            or b.bias is not None
            or getattr(a.forward, "__func__", None) is not _LINEAR_FORWARD
            or getattr(b.forward, "__func__", None) is not _LINEAR_FORWARD
            or "forward" in vars(a)
            or "forward" in vars(b)
            or a._compiled_call_impl is not None
            or b._compiled_call_impl is not None
            or has_module_call_hooks(a)
            or has_module_call_hooks(b)
            or not isinstance(scale := module.scaling[name], (int, float))
            or not (_ALPHA_LIMITS.tiny <= abs(scale) <= _ALPHA_LIMITS.max)
        ):
            return None
        a_modules.append(a)
        b_modules.append(b)
        dropouts.append(module.lora_dropout[name])
        scales.append(float(scale))
        widths.append(b.out_features)
        ranks.append(a.out_features)

    widths_t, ranks_t, scales_t = tuple(widths), tuple(ranks), tuple(scales)
    if sum(widths_t) + frozen_tail_width != packed_weight.size(0):
        return None
    if all(_is_noop_dropout(d) for d in dropouts):
        w_a_list = tuple(a.weight for a in a_modules)
        w_b_list = tuple(b.weight for b in b_modules)
        w_a_cat = torch.cat([w.detach() for w in w_a_list], dim=0)
        return _PackedLoRALinearFusedA.apply(
            x,
            packed_weight,
            widths_t,
            ranks_t,
            scales_t,
            split_outputs,
            inplace_base,
            save_output,
            frozen_tail_width,
            w_a_cat,
            *w_a_list,
            *w_b_list,
        )

    if (
        _HAS_TRITON
        and lora_fused_philox_dropout()
        and torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and all(_is_philox_dropout(d) for d in dropouts)
        and len({float(d.p) for d in dropouts}) == 1
        and supports_philox_lora(math.prod(x.shape[:-1]), x.shape[-1], ranks_t, x.dtype, x.device)
    ):
        return _PackedLoRALinearPhilox.apply(
            x,
            packed_weight,
            widths_t,
            scales_t,
            float(dropouts[0].p),
            split_outputs,
            inplace_base,
            save_output,
            frozen_tail_width,
            *(a.weight for a in a_modules),
            *(b.weight for b in b_modules),
        )

    h_list = [
        a(drop(module._cast_input_dtype(x, a.weight.dtype)))
        for (module, _name), a, drop in zip(adapters, a_modules, dropouts, strict=True)
    ]
    return _PackedLoRALinearWithH.apply(
        x,
        packed_weight,
        widths_t,
        scales_t,
        split_outputs,
        inplace_base,
        save_output,
        frozen_tail_width,
        *h_list,
        *(b.weight for b in b_modules),
    )
