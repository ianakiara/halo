"""Native addmm epilogue for standard PEFT linear adapters."""

import math

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn.modules import module as module_hooks

_LINEAR_FORWARD = nn.Linear.forward
_IDENTITY_FORWARD = nn.Identity.forward
_PEFT_FORWARD = LoraLinear.forward
_ALPHA_LIMITS = torch.finfo(torch.float32)
_ADDMM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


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
            zero = go_2d.new_zeros(1)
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
        return _PEFT_FORWARD(self, x, *args, **kwargs)
    return add_lora_adapter(self, name, x, self.base_layer(x))


def _cublas_2d(tensor: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    mat = tensor.reshape(rows, cols)
    if mat.is_contiguous():
        return mat
    row_stride, col_stride = mat.stride()
    if (row_stride == 1 and col_stride >= rows) or (col_stride == 1 and row_stride >= cols):
        return mat
    return mat.contiguous()


def _apply_lora_b_slices(
    base_out: torch.Tensor,
    h_slices: tuple[torch.Tensor, ...],
    w_b_list: tuple[torch.Tensor, ...],
    widths: tuple[int, ...],
    scales: tuple[float, ...],
    *,
    inplace: bool,
) -> torch.Tensor:
    out = base_out if inplace else torch.empty_like(base_out)
    for base, dst, h, wb, scale in zip(
        base_out.split(widths, dim=-1), out.split(widths, dim=-1), h_slices, w_b_list, scales, strict=True
    ):
        if base.is_cuda:
            torch.addmm(base, h, wb.t(), beta=1.0, alpha=scale, out=dst)
        else:
            dst.copy_(base + torch.mm(h, wb.t()) * scale)
    return out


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
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
    d_hs: list[torch.Tensor | None] = [None] * len(d_slices)
    d_wbs: list[torch.Tensor | None] = [None] * len(d_slices)
    first_d = d_slices[0]
    rows = first_d.size(0)
    can_addmm = (
        not torch.is_grad_enabled()
        and first_d.is_cuda
        and not torch.is_autocast_enabled(first_d.device.type)
        and first_d.dtype in _ADDMM_DTYPES
    )
    zero = first_d.new_zeros(1) if can_addmm else None
    for idx, (d_i, h_i, wb, scale, want_h, want_wb) in enumerate(
        zip(d_slices, h_slices, w_b_list, scales, need_h, need_wb, strict=True)
    ):
        magnitude = abs(scale)
        use_addmm = can_addmm and _ALPHA_LIMITS.tiny <= magnitude <= _ALPHA_LIMITS.max
        if want_h:
            if use_addmm and d_i.dtype == wb.dtype:
                bias = zero.expand(rows, wb.size(1))
                d_hs[idx] = torch.addmm(bias, d_i, wb, beta=0.0, alpha=scale)
            else:
                d_hs[idx] = torch.mm(d_i.to(wb.dtype), wb) * scale
        if want_wb:
            if use_addmm and h_i.dtype == d_i.dtype:
                bias = zero.expand(d_i.size(1), h_i.size(1))
                d_wbs[idx] = torch.addmm(bias, d_i.t(), h_i, beta=0.0, alpha=scale)
            else:
                d_wbs[idx] = torch.mm(d_i.t().to(h_i.dtype), h_i) * scale
    return d_hs, d_wbs


def _packed_grads(grad_outs, widths, rows, split_outputs, need_x):
    if split_outputs:
        if not need_x:
            return tuple(_cublas_2d(g, rows, w) for g, w in zip(grad_outs, widths, strict=True)), None
        d_packed = torch.cat([g.reshape(rows, w) for g, w in zip(grad_outs, widths, strict=True)], dim=-1)
    else:
        d_packed = _cublas_2d(grad_outs[0], rows, sum(widths))
    return d_packed.split(widths, dim=-1), d_packed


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
        need_h = tuple(ctx.needs_input_grad[7 : 7 + count])
        need_wb = tuple(ctx.needs_input_grad[7 + count :])
        ctx.save_for_backward(
            packed_weight if need_x else None,
            *(h_2d if want else None for h_2d, want in zip(h_2ds, need_wb, strict=True)),
            *(wb if want else None for wb, want in zip(w_b_list, need_h, strict=True)),
        )
        ctx.meta = (x.shape, tuple(h.shape for h in h_list), widths, scales, split_outputs, need_x, need_h, need_wb)
        if split_outputs:
            return tuple(t.view(*x.shape[:-1], w) for t, w in zip(out.split(widths, dim=-1), widths, strict=True))
        return out.view(*x.shape[:-1], sum(widths))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs):
        saved = ctx.saved_tensors
        x_shape, h_shapes, widths, scales, split_outputs, need_x, need_h, need_wb = ctx.meta
        count = len(widths)
        packed_weight = saved[0]
        h_2ds = saved[1 : 1 + count]
        w_b_list = saved[1 + count :]
        rows = math.prod(x_shape[:-1])
        d_slices, d_packed = _packed_grads(grad_outs, widths, rows, split_outputs, need_x)
        d_hs, d_wbs = _grad_h_and_wb(d_slices, h_2ds, w_b_list, scales, need_h, need_wb)
        d_hs_shaped = tuple(
            dh.view(h_shape) if dh is not None else None for dh, h_shape in zip(d_hs, h_shapes, strict=True)
        )
        dx = torch.mm(d_packed, packed_weight).view(x_shape) if need_x else None
        return (dx, None, None, None, None, None, None, *d_hs_shaped, *d_wbs)


def packed_lora_linear(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    adapters: tuple[tuple[LoraLinear, str], ...],
    *,
    split_outputs: bool,
    inplace_base: bool = False,
    save_output: bool = False,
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
    a_modules, b_modules, dropouts, scales, widths = [], [], [], [], []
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

    h_list = [
        a(drop(module._cast_input_dtype(x, a.weight.dtype)))
        for (module, _name), a, drop in zip(adapters, a_modules, dropouts, strict=True)
    ]
    return _PackedLoRALinearWithH.apply(
        x,
        packed_weight,
        tuple(widths),
        tuple(scales),
        split_outputs,
        inplace_base,
        save_output,
        *h_list,
        *(b.weight for b in b_modules),
    )
