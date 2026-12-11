"""Decoder operations and the frozen-head loss for Muse Glimmer."""

import gc
import logging
import math
import threading
import weakref
from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial, wraps
from typing import NamedTuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModelForCausalLM
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.utils._python_dispatch import is_in_torch_dispatch_mode
from transformers import TrainerCallback
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.activations import SiLUActivation
from transformers.integrations import flash_attention as hf_flash
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.muse_glimmer import modeling_muse_glimmer as hf
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration
from transformers.utils.deprecation import deprecate_kwarg

from halo.env import (
    env_flag,
    lora_fused_philox_dropout,
    muse_glimmer_activation_offload,
    muse_glimmer_cuda_graphs,
    muse_glimmer_device_reserve_bytes,
    muse_glimmer_fp8_base,
    muse_glimmer_long_device_reserve_bytes,
    muse_glimmer_offload_settings,
    muse_glimmer_packed_token_limit,
    muse_glimmer_park_embedding,
    muse_glimmer_park_vision,
    muse_glimmer_rope_fa4_save,
    muse_glimmer_save_lora_output,
    muse_glimmer_selective_token_limits,
    selective_recompute_enabled,
)
from halo.kernels import lora_philox as _lora_philox
from halo.kernels.centered_rmsnorm import (
    fused_centered_rmsnorm,
    fused_residual_centered_rmsnorm,
    fused_sandwich_centered_rmsnorm,
)
from halo.kernels.fp8_frozen_lora import (
    FP8FrozenWeight,
    dequantize_fp8_tensors,
    fp8_linear_fallback,
    fp8_lora_linear,
    quantize_frozen_weight_fp8,
    quantize_rowwise_fp8,
    supports_fp8_rowwise_scaled_mm,
)
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.fused_rope import fused_rotary_pos_emb, fused_weightless_rmsnorm_rope
from halo.kernels.fused_softcap_ce import fused_chunked_softcap_cross_entropy, supports_frozen_bf16_softcap_ce
from halo.kernels.gated_sigmoid import fused_gated_sigmoid
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_addmm import (
    add_lora_adapter,
    find_lora_addmm_adapter,
    has_module_call_hooks,
    is_philox_dropout,
    packed_lora_linear,
    peft_lora_forward,
)
from halo.kernels.lora_philox import supports_philox_lora
from halo.kernels.rounded_swiglu import rounded_swiglu, rounded_swiglu_packed
from halo.models.activation_offload import BoundaryOffloader, TensorOffloader
from halo.models.attention.fa4_entry_points import fa4_varlen_fwd, replay_fa4_fwd, supports_fa4_saved_fwd
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.families.muse_glimmer_graph import MuseGlimmerDecoderGraphRunner
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import MuseHeadTransform
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.selective_recompute import (
    SKIP_CHECKPOINT,
    LayerMemoryCost,
    SavedOpRule,
    SelectiveFrozenMMController,
    has_attention_dropout,
    install_layer_selective_recompute,
    is_frozen_mm_saved,
    is_op_saved_by_active_policy,
    suspend_selective_checkpoint_dispatch,
)
from halo.models.upstream.upstream_guard import verify_upstream_parameters

logger = logging.getLogger(__name__)

_STOCK_FORWARD = MuseGlimmerForConditionalGeneration.forward
_TEXT_MODEL_FORWARD = hf.MuseGlimmerTextModel.forward
_CENTERED_FORWARD = hf.MuseGlimmerTextCenteredRMSNorm.forward
_DECODER_INIT = hf.MuseGlimmerTextDecoderLayer.__init__
_DECODER_FORWARD = hf.MuseGlimmerTextDecoderLayer.forward
_ROTARY_FORWARD = hf.apply_rotary_pos_emb
_ROTARY_EMB_FORWARD = hf.MuseGlimmerTextRotaryEmbedding.forward
_ATTENTION_FORWARD = hf.MuseGlimmerTextAttention.forward
_QK_NORM_FORWARD = hf.MuseGlimmerRMSNorm.forward
_MLP_FORWARD = hf.MuseGlimmerTextMLP.forward
_SILU_FORWARD = SiLUActivation.forward
_LOW_PRECISION = (torch.bfloat16, torch.float16)
_LINEAR_FORWARD = nn.Linear.forward
_QKV_PROJECTIONS = ("q_proj", "k_proj", "v_proj")
_QKV_GATE_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "gate_proj")
_GATE_UP_PROJECTIONS = ("gate_proj", "up_proj")
_PROJECTION_MEMORY_MARGIN = 2560 * 1024**2
_LAYER_BYPASS_TOKEN_LIMIT = 16 * 1024
_rope_cache_local = threading.local()
_graph_local = threading.local()
_GRAPH_SAFE_KWARGS = frozenset({"return_dict", "num_items_in_batch", "output_attentions", "output_hidden_states"})
_TEXT_INPUTS = frozenset({"input_ids", "labels", "attention_mask", "position_ids", "use_cache"})
_VARLEN_INPUTS = frozenset({"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"})
_DIRECT_FA4_INPUTS = _VARLEN_INPUTS | {
    "position_ids",
    "is_causal",
    "deterministic",
    "output_attentions",
    "output_hidden_states",
    "num_items_in_batch",
}
_LAYER_BYPASS_INPUTS = _TEXT_INPUTS | _DIRECT_FA4_INPUTS | {"cache", "past_key_values", "return_dict"}
_MEDIA_INPUTS = frozenset(
    {"pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "mm_encoder_outputs"}
)
# The frozen media modules a text-only LoRA run never calls.
_VISION_MODULES = ("vision_tower", "vision_adapter", "vision_projection")
# Planners whose run left the vision weights on the host; a later configure call restores them first.
_parked_vision: "weakref.WeakKeyDictionary[nn.Module, _MuseGlimmerSelectiveRecompute]" = weakref.WeakKeyDictionary()
_parked_embedding: "weakref.WeakKeyDictionary[nn.Module, _MuseGlimmerSelectiveRecompute]" = weakref.WeakKeyDictionary()
_parked_fp8: "weakref.WeakKeyDictionary[nn.Module, _MuseGlimmerSelectiveRecompute]" = weakref.WeakKeyDictionary()
_LORA_VARIANTS = (
    "use_dora",
    "use_rslora",
    "use_qalora",
    "alora_invocation_tokens",
    "use_bdlora",
    "lora_bias",
    "trainable_token_indices",
)


class _ProjectionAdapter(NamedTuple):
    module: LoraLinear
    name: str
    weight: nn.Parameter


class _PackedGroup(NamedTuple):
    adapters: tuple[_ProjectionAdapter, ...]
    weight: torch.Tensor
    frozen_tail_width: int = 0


class _FP8PackedGroupState(NamedTuple):
    owner: nn.Module
    names: tuple[str, ...]
    adapters: tuple[_ProjectionAdapter, ...]
    tail_module: nn.Linear | None
    tail_weight: nn.Parameter | None
    fp8_weight: FP8FrozenWeight
    widths: tuple[int, ...]
    frozen_tail_width: int
    param_ptrs: tuple[int, ...]


class _FP8SingleState(NamedTuple):
    owner: nn.Module
    field: str
    module: LoraLinear
    name: str
    base_weight: nn.Parameter
    fp8_weight: FP8FrozenWeight
    param_ptr: int


class _ActiveGraphContext(NamedTuple):
    text_model: nn.Module
    runner: MuseGlimmerDecoderGraphRunner
    plan_signature: tuple
    min_free_bytes: int = 0


def _frozen_linear_weight(projection) -> nn.Parameter | None:
    base = projection.base_layer if type(projection) is LoraLinear else projection
    if (
        type(base) is nn.Linear
        and (
            (getattr(base.forward, "__func__", None) is _LINEAR_FORWARD and "forward" not in vars(base))
            or getattr(base.forward, "func", None) is _fp8_base_slice_forward
        )
        and base._compiled_call_impl is None
        and not has_module_call_hooks(base)
        and base.bias is None
        and type(weight := base.weight) is nn.Parameter
        and not hasattr(weight, "device_mesh")
        and not weight.requires_grad
        and weight.is_floating_point()
        and weight.layout == torch.strided
        and not weight.is_nested
        and weight.shape == (base.out_features, base.in_features)
        and weight.numel() > 0
        and weight.is_contiguous()
    ):
        return weight
    return None


def _projection_adapters(owner, names) -> tuple[_ProjectionAdapter, ...] | None:
    if owner._compiled_call_impl is not None:
        return None
    adapters = []
    for field in names:
        module = getattr(owner, field, None)
        if (
            (name := find_lora_addmm_adapter(module)) is None
            or getattr(module.forward, "__func__", None) is not peft_lora_forward
            or "forward" in vars(module)
            or module._compiled_call_impl is not None
            or has_module_call_hooks(module)
            or (weight := _frozen_linear_weight(module)) is None
        ):
            return None
        adapters.append(_ProjectionAdapter(module, name, weight))
    first = adapters[0].weight
    if all(
        a.weight.device == first.device and a.weight.dtype == first.dtype and a.weight.size(1) == first.size(1)
        for a in adapters
    ):
        return tuple(adapters)
    return None


def _projection_group_members(owner, names) -> tuple[tuple[_ProjectionAdapter, ...], nn.Parameter | None] | None:
    if names == _QKV_GATE_PROJECTIONS:
        adapters = _projection_adapters(owner, _QKV_PROJECTIONS)
        if adapters is None:
            return None
        gate_mod = getattr(owner, "gate_proj", None)
        if type(gate_mod) is not nn.Linear or (gate_weight := _frozen_linear_weight(gate_mod)) is None:
            return None
        first = adapters[0].weight
        if (
            gate_weight.device != first.device
            or gate_weight.dtype != first.dtype
            or gate_weight.size(1) != first.size(1)
        ):
            return None
        return adapters, gate_weight
    adapters = _projection_adapters(owner, names)
    return (adapters, None) if adapters is not None else None


def _view_packed_weight(
    adapters: tuple[_ProjectionAdapter, ...], tail_weight: nn.Parameter | None = None
) -> torch.Tensor | None:
    weights = (*(a.weight for a in adapters), *((tail_weight,) if tail_weight is not None else ()))
    first = weights[0]
    pointer = first.untyped_storage().data_ptr()
    offset = 0
    for weight in weights:
        if (
            weight.data_ptr() != pointer + offset * weight.element_size()
            or weight.untyped_storage().data_ptr() != pointer
        ):
            return None
        offset += weight.numel()
    # Only the original parameters own storage, so moves or replacement cannot leave an old packing alive.
    return first.as_strided((offset // first.size(1), first.size(1)), first.stride())


def _pack_lora_projections(owner, names, *, scratch_bytes: int | None = None) -> torch.Tensor | None:
    members = _projection_group_members(owner, names)
    if members is None:
        return None
    adapters, tail_weight = members
    if (packed := _view_packed_weight(adapters, tail_weight)) is not None:
        owner._packed_projection_token_limit = muse_glimmer_packed_token_limit()
        owner._packed_save_lora_output = muse_glimmer_save_lora_output()
        return packed
    weights = (*(adapter.weight for adapter in adapters), *((tail_weight,) if tail_weight is not None else ()))
    if any(w.storage_offset() or w.untyped_storage().nbytes() != w.nbytes for w in weights):
        return None
    if len({w.data_ptr() for w in weights}) != len(weights):
        return None
    if scratch_bytes is not None and sum(w.nbytes for w in weights) > scratch_bytes:
        return None
    try:
        packed = torch.cat(weights, dim=0)
    except torch.OutOfMemoryError:
        return None
    widths = tuple(w.size(0) for w in weights)
    for weight, view in zip(weights, packed.split(widths), strict=True):
        weight.data = view
    owner._packed_projection_token_limit = muse_glimmer_packed_token_limit()
    owner._packed_save_lora_output = muse_glimmer_save_lora_output()
    return packed


def _resolve_packed_group(owner, names) -> _PackedGroup | None:
    members = _projection_group_members(owner, names)
    if members is None:
        return None
    adapters, tail_weight = members
    if (weight := _view_packed_weight(adapters, tail_weight)) is None:
        return None
    return _PackedGroup(adapters, weight, tail_weight.size(0) if tail_weight is not None else 0)


def _resolve_fp8_packed(owner, names) -> _FP8PackedGroupState | None:
    states = getattr(owner, "_fp8_packed_groups", None)
    if not states or (state := states.get(names)) is None:
        return None
    weights = (*(a.weight for a in state.adapters), *((state.tail_weight,) if state.tail_weight is not None else ()))
    if tuple(w.data_ptr() for w in weights) != state.param_ptrs:
        return None
    if any(w.requires_grad or w.dtype != torch.float8_e4m3fn for w in weights):
        return None
    return state


def _resolve_fp8_single(owner, field: str) -> _FP8SingleState | None:
    states = getattr(owner, "_fp8_single_projs", None)
    if not states or (state := states.get(field)) is None:
        return None
    w = state.base_weight
    if w.data_ptr() != state.param_ptr or w.requires_grad or w.dtype != torch.float8_e4m3fn:
        return None
    return state


def _fp8_base_slice_forward(fp8_w: FP8FrozenWeight, start: int, end: int, x: torch.Tensor) -> torch.Tensor:
    """FP8-safe fallback for direct ``base_layer(x)`` / eval / non-contiguous calls on quantized weights."""
    slice_w = FP8FrozenWeight(
        w_fwd=fp8_w.w_fwd[start:end],
        scale_fwd=fp8_w.scale_fwd[:, start:end],
        w_bwd=fp8_w.w_bwd,
        scale_bwd=fp8_w.scale_bwd,
        act_dtype=fp8_w.act_dtype,
        use_fast_accum=fp8_w.use_fast_accum,
    )
    return fp8_linear_fallback(x, slice_w)


def _fp8_single_forward(state: _FP8SingleState, x: torch.Tensor, *args, **kwargs):
    if not args and not kwargs and _resolve_fp8_single(state.owner, state.field) is state:
        saved = is_frozen_mm_saved(state.fp8_weight.w_fwd)
        out = fp8_lora_linear(
            x,
            state.fp8_weight,
            ((state.module, state.name),),
            split_outputs=False,
            inplace_base=not saved,
            save_base=saved,
        )
        if out is not None:
            return out
    base = fp8_linear_fallback(x, state.fp8_weight)
    return add_lora_adapter(state.module, state.name, x, base)


def _quantize_packed_group_fp8(owner, names, *, use_fast_accum: bool) -> _FP8PackedGroupState | None:
    members = _projection_group_members(owner, names)
    if members is None:
        return None
    adapters, tail_weight = members
    packed = _view_packed_weight(adapters, tail_weight)
    if packed is None or packed.dtype not in _LOW_PRECISION or packed.size(0) % 16 or packed.size(1) % 16:
        return None
    fp8_w = quantize_frozen_weight_fp8(packed, use_fast_accum=use_fast_accum)
    widths = tuple(a.weight.size(0) for a in adapters)
    tail_width = tail_weight.size(0) if tail_weight is not None else 0
    tail_mod = getattr(owner, "gate_proj", None) if tail_weight is not None else None
    all_widths = (*widths, tail_width) if tail_width > 0 else widths
    weights = (*(a.weight for a in adapters), *((tail_weight,) if tail_weight is not None else ()))
    base_mods = (*(a.module.base_layer for a in adapters), *((tail_mod,) if tail_mod is not None else ()))
    offset = 0
    for weight, view, base_mod, width in zip(
        weights, fp8_w.w_fwd.split(all_widths, dim=0), base_mods, all_widths, strict=True
    ):
        weight.data = view
        base_mod.forward = partial(_fp8_base_slice_forward, fp8_w, offset, offset + width)
        offset += width
    state = _FP8PackedGroupState(
        owner=owner,
        names=names,
        adapters=adapters,
        tail_module=tail_mod,
        tail_weight=tail_weight,
        fp8_weight=fp8_w,
        widths=widths,
        frozen_tail_width=tail_width,
        param_ptrs=tuple(w.data_ptr() for w in weights),
    )
    groups = getattr(owner, "_fp8_packed_groups", None)
    if groups is None:
        groups = {}
        owner._fp8_packed_groups = groups
    groups[names] = state
    return state


def _quantize_single_proj_fp8(owner, field: str, *, use_fast_accum: bool) -> _FP8SingleState | None:
    adapters = _projection_adapters(owner, (field,))
    if adapters is None:
        return None
    adapter = adapters[0]
    w = adapter.weight
    if w.dtype not in _LOW_PRECISION or w.size(0) % 16 or w.size(1) % 16:
        return None
    fp8_w = quantize_frozen_weight_fp8(w, use_fast_accum=use_fast_accum)
    w.data = fp8_w.w_fwd
    state = _FP8SingleState(
        owner=owner,
        field=field,
        module=adapter.module,
        name=adapter.name,
        base_weight=w,
        fp8_weight=fp8_w,
        param_ptr=w.data_ptr(),
    )
    projs = getattr(owner, "_fp8_single_projs", None)
    if projs is None:
        projs = {}
        owner._fp8_single_projs = projs
    projs[field] = state
    adapter.module.base_layer.forward = partial(_fp8_base_slice_forward, fp8_w, 0, w.size(0))
    adapter.module.forward = partial(_fp8_single_forward, state)
    return state


def _restore_fp8_state(state: _FP8PackedGroupState | _FP8SingleState) -> None:
    if isinstance(state, _FP8PackedGroupState):
        groups = getattr(state.owner, "_fp8_packed_groups", None)
        if groups is not None:
            groups.pop(state.names, None)
        all_widths = (*state.widths, state.frozen_tail_width) if state.frozen_tail_width > 0 else state.widths
        weights = (
            *(a.weight for a in state.adapters),
            *((state.tail_weight,) if state.tail_weight is not None else ()),
        )
        base_mods = (
            *(a.module.base_layer for a in state.adapters),
            *((state.tail_module,) if state.tail_module is not None else ()),
        )
        for base_mod in base_mods:
            if "forward" in vars(base_mod):
                del base_mod.forward
        w_fwd = state.fp8_weight.w_fwd
        scale_fwd = state.fp8_weight.scale_fwd
        act_dtype = state.fp8_weight.act_dtype
        # Drop state & w_bwd/scale_bwd references before allocating restored BF16 slices.
        del state, base_mods
        offset = 0
        for weight, width in zip(weights, all_widths, strict=True):
            if weight.dtype == torch.float8_e4m3fn:
                weight.data = dequantize_fp8_tensors(
                    w_fwd[offset : offset + width], scale_fwd[:, offset : offset + width], act_dtype
                )
            offset += width
        del w_fwd, scale_fwd, weights
    else:
        projs = getattr(state.owner, "_fp8_single_projs", None)
        if projs is not None:
            projs.pop(state.field, None)
        if "forward" in vars(state.module):
            del state.module.forward
        if "forward" in vars(state.module.base_layer):
            del state.module.base_layer.forward
        base_weight = state.base_weight
        w_fwd = state.fp8_weight.w_fwd
        scale_fwd = state.fp8_weight.scale_fwd
        act_dtype = state.fp8_weight.act_dtype
        # Drop state & w_bwd/scale_bwd references before allocating restored BF16 weight.
        del state
        if base_weight.dtype == torch.float8_e4m3fn:
            base_weight.data = dequantize_fp8_tensors(w_fwd, scale_fwd, act_dtype)
        del w_fwd, scale_fwd, base_weight


def _packed_projection_outputs(
    owner, names, x, *, split_outputs: bool = True, save_output: bool = False
) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
    if (
        torch.compiler.is_compiling()
        or not owner.training
        or not torch.is_grad_enabled()
        or torch._C._are_functorch_transforms_active()
        or type(x) is not torch.Tensor
        or x.layout != torch.strided
        or x.is_nested
        or not x.is_contiguous()
        or x.ndim < 2
        or x.shape[:-1].numel() >= getattr(owner, "_packed_projection_token_limit", 0)
    ):
        return None
    fp8_state = _resolve_fp8_packed(owner, names)
    if fp8_state is not None:
        w_fwd = fp8_state.fp8_weight.w_fwd
        if x.device == w_fwd.device and x.dtype == fp8_state.fp8_weight.act_dtype and x.size(-1) == w_fwd.size(1):
            saved = is_frozen_mm_saved(w_fwd)
            save_out = save_output and saved and getattr(owner, "_packed_save_lora_output", False)
            out = fp8_lora_linear(
                x,
                fp8_state.fp8_weight,
                tuple((a.module, a.name) for a in fp8_state.adapters),
                split_outputs=split_outputs,
                inplace_base=not saved,
                save_output=save_out,
                save_base=saved and not save_out,
                frozen_tail_width=fp8_state.frozen_tail_width,
            )
            if out is not None:
                return out
        return None
    state = _resolve_packed_group(owner, names)
    if state is None:
        return None
    weight = state.weight
    if x.device != weight.device or x.dtype != weight.dtype or x.size(-1) != weight.size(1):
        return None
    saved = is_frozen_mm_saved(weight)
    # A save of the frozen GEMM can keep the projection after the LoRA add instead, so the replay skips both. Both
    # passes of a checkpoint answer ``saved`` alike, so the replay calls the op the forward saved.
    save_output = save_output and saved and getattr(owner, "_packed_save_lora_output", False)
    return _run_packed_projection_group(
        state, x, split_outputs=split_outputs, inplace_base=not saved, save_output=save_output
    )


def _run_packed_projection_group(state, x, *, split_outputs, inplace_base, save_output=False):
    adapters, weight, frozen_tail_width = state
    result = packed_lora_linear(
        x,
        weight,
        tuple((a.module, a.name) for a in adapters),
        split_outputs=split_outputs,
        inplace_base=inplace_base,
        save_output=save_output,
        frozen_tail_width=frozen_tail_width,
    )
    if result is not None:
        return result
    widths = tuple(adapter.weight.size(0) for adapter in adapters)
    split_widths = (*widths, frozen_tail_width) if frozen_tail_width > 0 else widths
    bases = F.linear(x, weight).split(split_widths, dim=-1)
    outputs = tuple(
        add_lora_adapter(a.module, a.name, x, base) for a, base in zip(adapters, bases[: len(adapters)], strict=True)
    )
    if frozen_tail_width > 0:
        outputs = (*outputs, bases[-1])
    return outputs if split_outputs else torch.cat(outputs, dim=-1)


def _centered_forward(self, x):
    return (
        _CENTERED_FORWARD(self, x) if has_module_call_hooks(self) else fused_centered_rmsnorm(x, self.weight, self.eps)
    )


@wraps(_ROTARY_FORWARD)
def _rotary_forward(q, k, cos, sin, unsqueeze_dim=1):
    with suspend_selective_checkpoint_dispatch():
        return fused_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim, fallback=_ROTARY_FORWARD)


def _is_standard_arange_positions(position_ids: torch.Tensor) -> bool:
    memo = getattr(position_ids, "_halo_is_arange", None)
    if memo is not None and memo[0] == position_ids._version:
        return memo[1]
    seq_len = position_ids.size(-1)
    arange = torch.arange(seq_len, device=position_ids.device, dtype=position_ids.dtype)
    if position_ids.size(0) == 1:
        ok = bool(torch.equal(position_ids[0], arange))
    else:
        ok = bool(torch.equal(position_ids, arange.unsqueeze(0).expand_as(position_ids)))
    position_ids._halo_is_arange = (position_ids._version, ok)
    return ok


@wraps(_ROTARY_EMB_FORWARD)
def _rotary_emb_forward(self, x, position_ids):
    if (
        getattr(_rope_cache_local, "standard", False)
        and not torch.compiler.is_compiling()
        and self.rope_type == "default"
        and not self.inv_freq.is_inference()
        and type(position_ids) is torch.Tensor
        and position_ids.ndim == 2
        and position_ids.shape == (x.size(0), x.size(-2))
        and position_ids.device == x.device
        and _is_standard_arange_positions(position_ids)
    ):
        cache = getattr(self, "_halo_rope_cache", None)
        if cache is None:
            cache = {}
            self._halo_rope_cache = cache
        key = (x.device, x.dtype, x.size(-2), self.inv_freq.data_ptr(), self.inv_freq._version, self.attention_scaling)
        cached = cache.get(key)
        if cached is None:
            with torch.no_grad():
                cos, sin = _ROTARY_EMB_FORWARD(self, x[:1], position_ids[:1])
            cached = (cos.detach(), sin.detach())
            if len(cache) >= 16:
                cache.clear()
            cache[key] = cached
        if x.size(0) == 1:
            return cached
        bsz = x.size(0)
        return cached[0].expand(bsz, -1, -1), cached[1].expand(bsz, -1, -1)
    return _ROTARY_EMB_FORWARD(self, x, position_ids)


@lru_cache(maxsize=1)
def _load_fa4():
    try:
        import flash_attn.cute as cute  # noqa: PLC0415 — optional, Blackwell-only dependency

        return cute
    except ImportError:
        return None


_warned_sm120_gqa_shapes: set[tuple[str, tuple]] = set()


def _is_sm120_plus(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 12


def _warn_sm120_gqa_once(reason: str, shape: tuple, detail: str) -> None:
    key = (reason, shape)
    if key in _warned_sm120_gqa_shapes:
        return
    _warned_sm120_gqa_shapes.add(key)
    logger.warning(
        "Muse Glimmer FA4 SM120 GQA guard triggered (reason=%s, shape=%s): %s",
        reason,
        shape,
        detail,
    )


def _has_unaligned_multidoc_cu(cu_q: torch.Tensor, cu_k: torch.Tensor) -> bool:
    """Return True when multi-document varlen ``cu_seqlens`` contains any entry not divisible by 64."""
    if cu_q.numel() <= 2 and cu_k.numel() <= 2:
        return False
    return bool(((cu_q & 63) != 0).any().item() or ((cu_k & 63) != 0).any().item())


def _cu_seqlens_from_position_ids(position_ids: torch.Tensor, seq_len: int) -> torch.Tensor | None:
    """Extract 1D ``int32`` cumulative doc lengths from packed ``(1, S)`` ``position_ids`` when multi-doc."""
    if position_ids.ndim != 2 or position_ids.size(0) != 1 or position_ids.size(1) != seq_len or seq_len <= 1:
        return None
    pos = position_ids[0]
    restarts = (pos[1:] <= pos[:-1]).nonzero(as_tuple=False).squeeze(-1) + 1
    if restarts.numel() == 0:
        return None
    zero = torch.zeros(1, device=position_ids.device, dtype=torch.int32)
    end = torch.tensor([seq_len], device=position_ids.device, dtype=torch.int32)
    return torch.cat((zero, restarts.to(torch.int32), end), dim=0)


def _sdpa_causal_window_mask(
    lq: int, lk: int, *, causal: bool, sliding_window: int | None, device: torch.device
) -> torch.Tensor | None:
    """Build a boolean ``[lq, lk]`` attention mask only when sliding window or non-square causal requires one."""
    need_window = sliding_window is not None and (lq > sliding_window or lk > sliding_window)
    if not need_window and (not causal or lq == lk):
        return None
    q_pos = torch.arange(lq, device=device).unsqueeze(1)
    k_pos = torch.arange(lk, device=device).unsqueeze(0)
    if causal:
        diff = (q_pos + (lk - lq)) - k_pos
        if need_window:
            return (diff >= 0) & (diff < sliding_window)
        return diff >= 0
    return (q_pos - k_pos).abs() < sliding_window


def _run_per_doc_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    *,
    scaling: float,
    causal: bool,
    sliding_window: int | None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Per-document SDPA with explicit KV expansion, zero ``O(S^2)`` mask when ``doc_len <= window``, zero cross-doc leak."""
    total_q, n_q, head_dim = q.shape
    n_kv = k.size(1)
    n_groups = n_q // n_kv if n_q != n_kv else 1
    cu_q_list = [int(x) for x in cu_q.tolist()]
    cu_k_list = [int(x) for x in cu_k.tolist()]
    chunks: list[torch.Tensor] = []
    covered = 0
    for qs, qe, ks, ke in zip(cu_q_list[:-1], cu_q_list[1:], cu_k_list[:-1], cu_k_list[1:], strict=True):
        if qs > covered:
            chunks.append(q.new_zeros((qs - covered, n_q, head_dim)))
        lq, lk = qe - qs, ke - ks
        covered = max(covered, qe)
        if lq <= 0:
            continue
        if lk <= 0:
            chunks.append(q.new_zeros((lq, n_q, head_dim)))
            continue
        q_i = q[qs:qe].transpose(0, 1).unsqueeze(0)
        k_i = k[ks:ke].transpose(0, 1).unsqueeze(0)
        v_i = v[ks:ke].transpose(0, 1).unsqueeze(0)
        if n_groups > 1:
            k_i = k_i.repeat_interleave(n_groups, dim=1)
            v_i = v_i.repeat_interleave(n_groups, dim=1)
        attn_mask = _sdpa_causal_window_mask(lq, lk, causal=causal, sliding_window=sliding_window, device=q.device)
        o_i = F.scaled_dot_product_attention(
            q_i,
            k_i,
            v_i,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=causal and attn_mask is None,
            scale=scaling,
        )
        chunks.append(o_i.squeeze(0).transpose(0, 1))
    if covered < total_q:
        chunks.append(q.new_zeros((total_q - covered, n_q, head_dim)))
    return torch.cat(chunks, dim=0) if chunks else q.new_zeros((total_q, n_q, head_dim))


def _run_padded_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    scaling: float,
    causal: bool,
    sliding_window: int | None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Guarded SDPA for SM120 padded ``batch > 1`` GQA where HF FA4 unpads into unaligned multi-doc varlen."""
    bsz, n_q, lq, head_dim = query.shape
    n_kv, lk = key.size(1), key.size(2)
    n_groups = n_q // n_kv if n_q != n_kv else 1
    k_exp = key.repeat_interleave(n_groups, dim=1) if n_groups > 1 else key
    v_exp = value.repeat_interleave(n_groups, dim=1) if n_groups > 1 else value
    key_valid = attention_mask.bool()
    q_pos = torch.arange(lq, device=query.device).unsqueeze(1)
    k_pos = torch.arange(lk, device=query.device).unsqueeze(0)
    if causal:
        diff = (q_pos + (lk - lq)) - k_pos
        base_mask = (diff >= 0) & (diff < sliding_window) if sliding_window is not None else (diff >= 0)
    elif sliding_window is not None:
        base_mask = (q_pos - k_pos).abs() < sliding_window
    else:
        base_mask = torch.ones((lq, lk), device=query.device, dtype=torch.bool)
    mask_4d = base_mask.unsqueeze(0).unsqueeze(0) & key_valid[:, None, None, :]
    # Prevent all-False rows on padded queries from producing NaN in softmax, then zero padded outputs.
    empty_q = ~mask_4d.any(dim=-1, keepdim=True)
    safe_mask = mask_4d.clone()
    if empty_q.any():
        safe_mask[..., 0:1] = safe_mask[..., 0:1] | empty_q
    out = F.scaled_dot_product_attention(
        query,
        k_exp,
        v_exp,
        attn_mask=safe_mask,
        dropout_p=dropout_p,
        is_causal=False,
        scale=scaling,
    )
    if key_valid.size(1) == lq:
        out = out * key_valid[:, None, :, None].to(out.dtype)
    return out.transpose(1, 2).contiguous()


def _is_all_ones_mask(attention_mask, shape) -> bool:
    if attention_mask is None:
        return True
    if type(attention_mask) is not torch.Tensor or attention_mask.shape != shape or attention_mask.is_inference():
        return False
    memo = getattr(attention_mask, "_halo_all_ones", None)
    if memo is None or memo[0] != attention_mask._version:
        memo = (attention_mask._version, bool((attention_mask == 1).all()))
        attention_mask._halo_all_ones = memo
    return memo[1]


def _no_position_restarts(position_ids, batch_size: int) -> bool:
    if position_ids is None or batch_size != 1:
        return True
    if type(position_ids) is not torch.Tensor or position_ids.ndim != 2 or position_ids.is_inference():
        return False
    memo = getattr(position_ids, "_halo_no_restart", None)
    if memo is None or memo[0] != position_ids._version:
        memo = (position_ids._version, not bool(flash_utils._is_packed_sequence(position_ids, batch_size)))
        position_ids._halo_no_restart = memo
    return memo[1]


def _fa4_sequence_metadata(hidden_shape, attention_mask, kwargs):
    # Transformers unpads any explicit mask before considering supplied lengths or positions.
    if attention_mask is not None:
        return None
    cu_q, cu_k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
    mq, mk = kwargs.get("max_length_q"), kwargs.get("max_length_k")
    if all(x is None for x in (cu_q, cu_k, mq, mk)):
        if _no_position_restarts(kwargs.get("position_ids"), hidden_shape[0]):
            return None, None, hidden_shape[-1], hidden_shape[-1]
    elif (
        all(type(cu) is torch.Tensor and cu.ndim == 1 and cu.dtype == torch.int32 for cu in (cu_q, cu_k))
        and cu_q.numel() == cu_k.numel() >= 2
        and all(
            type(m) is int or (type(m) is torch.Tensor and m.ndim == 0 and m.dtype in (torch.int32, torch.int64))
            for m in (mq, mk)
        )
    ):
        return cu_q, cu_k, mq, mk
    return None


def _uses_fa4_per_segment(cu_seqlens, device) -> bool:
    """Whether a varlen batch runs each segment as its own dense FA4 call: more than one segment on SM120, where FA4's
    varlen backward returns dk and dv tens of times off an fp32 reference when a segment boundary is not a multiple
    of 128 tokens."""
    return cu_seqlens is not None and cu_seqlens.numel() > 2 and runs_fa4_varlen_per_segment(device)


def _run_fa4_per_segment(fa4, q, k, v, cu_q, cu_k, flash_kwargs):
    """Each segment of a ``[tokens, heads, head_dim]`` varlen batch through ``flash_attn_func`` as a one-row batch
    with the batch's scale, causal flag, determinism and window; the outputs concatenated in token order."""
    bounds_q, bounds_k = cu_q.tolist(), cu_k.tolist()
    outputs = []
    for q0, q1, k0, k1 in zip(bounds_q[:-1], bounds_q[1:], bounds_k[:-1], bounds_k[1:], strict=True):
        if q1 > q0:
            output = fa4.flash_attn_func(q[None, q0:q1], k[None, k0:k1], v[None, k0:k1], **flash_kwargs)
            outputs.append((output[0] if isinstance(output, tuple) else output)[0])
    return torch.cat(outputs)


def _supports_fa4_direct(attn) -> bool:
    norm = attn.qk_norm
    return (
        attn.config._attn_implementation == "flash_attention_4"
        and (not attn.training or attn.attention_dropout == 0.0)
        and not has_module_call_hooks(attn)
        and type(norm) is hf.MuseGlimmerRMSNorm
        and getattr(norm, "weight", None) is None
        and not norm.with_scale
        and getattr(norm.forward, "__func__", None) is _QK_NORM_FORWARD
        and "forward" not in vars(norm)
        and "_norm" not in vars(norm)
        and norm._compiled_call_impl is None
        and not has_module_call_hooks(norm)
    )


def _run_fa4_direct(self, q_proj, k_proj, v_proj, hidden_states, position_embeddings, attention_mask, kwargs):
    bs = hidden_states.shape[:-1]
    if (
        len(bs) != 2
        or not bs.numel()
        or torch.compiler.is_compiling()
        or not hidden_states.is_cuda
        or not q_proj.dtype == k_proj.dtype == v_proj.dtype
        or q_proj.dtype not in _LOW_PRECISION
        or (position_embeddings is not None and any(t.dtype != q_proj.dtype for t in position_embeddings))
        or kwargs.keys() - _DIRECT_FA4_INPUTS
        or kwargs.get("output_attentions")
        or not _supports_fa4_direct(self)
        or (metadata := _fa4_sequence_metadata(bs, attention_mask, kwargs)) is None
        or (fa4 := _load_fa4()) is None
    ):
        return None
    cu_q, cu_k, mq, mk = metadata
    is_varlen = cu_q is not None
    if is_varlen:
        if cu_q.device != q_proj.device or cu_k.device != q_proj.device:
            return None
        mq, mk = int(mq), int(mk)
        if not (0 < mq <= bs.numel() and 0 < mk <= bs.numel()):
            return None
    causal = kwargs.get("is_causal")
    causal = self.is_causal if causal is None else causal
    deterministic = kwargs.get("deterministic")
    deterministic = flash_attention_deterministic() if deterministic is None else deterministic
    if type(causal) is not bool or type(deterministic) is not bool:
        return None
    causal = causal and not (hf_flash._use_top_left_mask and bs[-1] == 1)

    q4 = q_proj.view(*bs, -1, self.head_dim)
    k4 = k_proj.view(*bs, -1, self.head_dim)
    v = v_proj.view(*bs, -1, self.head_dim)
    with suspend_selective_checkpoint_dispatch():
        if position_embeddings is None:
            q, k = fused_weightless_rmsnorm_rope(q4, k4, None, None, self.qk_norm.eps, self.qk_scale_factor)
        else:
            q, k = fused_weightless_rmsnorm_rope(
                q4, k4, *position_embeddings, self.qk_norm.eps, self.qk_scale_factor, unsqueeze_dim=2
            )
    window = self.sliding_window
    if is_varlen and q.size(-2) != k.size(-2) and _is_sm120_plus(q.device) and _has_unaligned_multidoc_cu(cu_q, cu_k):
        _warn_sm120_gqa_once(
            "sm120_varlen_gqa_unaligned",
            (tuple(bs), int(cu_q.numel() - 1), q.size(-2), k.size(-2)),
            "unaligned (% 64 != 0) multi-doc varlen GQA on SM120+; routing to per-doc SDPA.",
        )
        q_flat, k_flat, v_flat = (t.view(-1, t.size(-2), self.head_dim) for t in (q, k, v))
        output = _run_per_doc_sdpa(
            q_flat,
            k_flat,
            v_flat,
            cu_q,
            cu_k,
            scaling=self.scaling,
            causal=causal,
            sliding_window=window,
        )
        return output.view(*bs, -1), None
    flash_kwargs = {"softmax_scale": self.scaling, "causal": causal, "deterministic": deterministic}
    window_left = window - 1 if (window is not None and bs[-1] > window) else -1
    if window_left >= 0:
        flash_kwargs["window_size"] = (window_left, window_left)
    if is_varlen:
        q, k, v = (t.view(-1, t.size(-2), self.head_dim) for t in (q, k, v))
        if _uses_fa4_per_segment(cu_q, q.device):
            return _run_fa4_per_segment(fa4, q, k, v, cu_q, cu_k, flash_kwargs).view(*bs, -1), None
        flash_fn = fa4.flash_attn_varlen_func
        flash_kwargs.update(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=mq, max_seqlen_k=mk)
    else:
        flash_fn = fa4.flash_attn_func

    replay = nullcontext()
    if torch.is_grad_enabled():
        op_args = (q, k, v, cu_q, cu_k, mq, mk, self.scaling, causal, deterministic)
        layer_id = self.layer_idx
        if is_op_saved_by_active_policy(
            torch.ops.halo.fa4_varlen_fwd.default, *op_args, layer_id=layer_id, window_left=window_left
        ) and supports_fa4_saved_fwd(q.device, q.dtype, heads=q.size(-2), kv_heads=k.size(-2), head_dim=self.head_dim):
            with torch.no_grad():
                cached_out, cached_lse, verified = fa4_varlen_fwd(*op_args, layer_id=layer_id, window_left=window_left)
            if verified:
                replay = replay_fa4_fwd(cached_out, cached_lse)
                flash_kwargs["return_lse"] = True
    with replay:
        output = flash_fn(q, k, v, **flash_kwargs)
    if isinstance(output, tuple):
        output = output[0]
    return output.view(*bs, -1), None


def _supports_fused_norm(module):
    return (
        type(module) is hf.MuseGlimmerTextCenteredRMSNorm
        and type(module).forward is _centered_forward
        and "forward" not in vars(module)
        and module._compiled_call_impl is None
        and not has_module_call_hooks(module)
    )


@wraps(_TEXT_MODEL_FORWARD)
@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _text_model_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    inputs_embeds=None,
    use_cache=None,
    **kwargs,
):
    graph_ctx: _ActiveGraphContext | None = getattr(_graph_local, "active", None)
    if (
        graph_ctx is not None
        and graph_ctx.text_model is self
        and cache is None
        and use_cache is False
        and self.config._attn_implementation == "flash_attention_4"
        and not self.config.output_hidden_states
        and not self.config.output_attentions
        and not (kwargs.keys() - _GRAPH_SAFE_KWARGS)
        and not kwargs.get("output_attentions")
        and not kwargs.get("output_hidden_states")
        and kwargs.get("return_dict", True) is not False
        and not has_module_call_hooks(self)
        and self._compiled_call_impl is None
        and (input_ids is None) ^ (inputs_embeds is None)
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        if (
            attention_mask is None or _is_all_ones_mask(attention_mask, inputs_embeds.shape[:2])
        ) and _no_position_restarts(position_ids, inputs_embeds.size(0)):
            position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
            layers = tuple(self.layers[: self.config.num_hidden_layers])
            rope_flags = tuple(bool(self.config.layer_rope_theta[i]) for i in range(len(layers)))

            def _run_stack(h: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
                pe = (c, s)
                for layer, has_rope in zip(layers, rope_flags, strict=True):
                    h = layer(h, attention_mask=None, position_embeddings=pe if has_rope else None, cache=None)
                return self.norm(h)

            out = graph_ctx.runner.run(
                layers,
                self.norm,
                _run_stack,
                inputs_embeds,
                position_embeddings[0],
                position_embeddings[1],
                plan_signature=graph_ctx.plan_signature,
                min_free_bytes=graph_ctx.min_free_bytes,
            )
            return BaseModelOutputWithPast(last_hidden_state=out, cache=None)
        return _TEXT_MODEL_FORWARD(
            self,
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
    return _TEXT_MODEL_FORWARD(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )


@wraps(_DECODER_FORWARD)
@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _decoder_forward(
    self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
):
    pre_ff = self.pre_feedforward_layernorm
    if torch.compiler.is_compiling() or not _supports_fused_norm(pre_ff):
        return _DECODER_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache, **kwargs
        )

    attn_out, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    post_attn_norm = self.post_attention_layernorm
    if _supports_fused_norm(post_attn_norm):
        residual, ff_in = fused_sandwich_centered_rmsnorm(
            attn_out, hidden_states, post_attn_norm.weight, post_attn_norm.eps, pre_ff.weight, pre_ff.eps
        )
    else:
        post_attn = post_attn_norm(attn_out)
        residual, ff_in = fused_residual_centered_rmsnorm(post_attn, hidden_states, pre_ff.weight, pre_ff.eps)
    post_ff = self.post_feedforward_layernorm
    mlp_out = self.mlp(ff_in)
    if _supports_fused_norm(post_ff):
        return fused_centered_rmsnorm(mlp_out, post_ff.weight, post_ff.eps, residual=residual)
    return residual + post_ff(mlp_out)


@wraps(_ATTENTION_FORWARD)
@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _attention_forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
    gate = None
    if cache is None:
        qkv_gate = _packed_projection_outputs(self, _QKV_GATE_PROJECTIONS, hidden_states, save_output=True)
        if qkv_gate is not None:
            qkv, gate = qkv_gate[:3], qkv_gate[3]
        else:
            qkv = _packed_projection_outputs(self, _QKV_PROJECTIONS, hidden_states)
    else:
        qkv = None
    if qkv is None:
        return _ATTENTION_FORWARD(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)

    direct = _run_fa4_direct(self, *qkv, hidden_states, position_embeddings, attention_mask, kwargs)
    if direct is not None:
        output, weights = direct
        if gate is None:
            gate = self.gate_proj(hidden_states)
        if not is_in_torch_dispatch_mode() and (o_state := _resolve_fp8_single(self, "o_proj")) is not None:
            fused = fp8_lora_linear(
                output,
                o_state.fp8_weight,
                ((o_state.module, o_state.name),),
                act_kind="gated_sigmoid",
                act_gate=gate,
            )
            if fused is not None:
                return fused, weights
        return self.o_proj(fused_gated_sigmoid(output, gate)), weights

    hidden_shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    query, key, value = (state.view(hidden_shape).transpose(1, 2) for state in qkv)
    query = self.qk_norm(query) * self.qk_scale_factor
    key = self.qk_norm(key)
    if position_embeddings is not None:
        query, key = hf.apply_rotary_pos_emb(query, key, *position_embeddings)
    dropout_p = self.attention_dropout if self.training else 0.0
    guarded_output = None
    if (
        self.config._attn_implementation == "flash_attention_4"
        and query.size(1) != key.size(1)
        and _is_sm120_plus(query.device)
        and not kwargs.get("output_attentions")
    ):
        causal = kwargs.get("is_causal")
        causal = self.is_causal if causal is None else bool(causal)
        cu_q, cu_k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
        if (
            torch.is_tensor(cu_q)
            and torch.is_tensor(cu_k)
            and cu_q.ndim == 1
            and cu_k.ndim == 1
            and _has_unaligned_multidoc_cu(cu_q, cu_k)
        ):
            _warn_sm120_gqa_once(
                "sm120_varlen_gqa_unaligned",
                (tuple(hidden_states.shape[:-1]), int(cu_q.numel() - 1), query.size(1), key.size(1)),
                "unaligned (% 64 != 0) multi-doc varlen GQA on SM120+ fallback; routing to per-doc SDPA.",
            )
            guarded_output = _run_per_doc_sdpa(
                query.transpose(1, 2).reshape(-1, query.size(1), self.head_dim),
                key.transpose(1, 2).reshape(-1, key.size(1), self.head_dim),
                value.transpose(1, 2).reshape(-1, value.size(1), self.head_dim),
                cu_q,
                cu_k,
                scaling=self.scaling,
                causal=causal,
                sliding_window=self.sliding_window,
                dropout_p=dropout_p,
            )
        elif (
            attention_mask is None
            and query.size(0) == 1
            and torch.is_tensor(pos_ids := kwargs.get("position_ids"))
            and (packed_cu := _cu_seqlens_from_position_ids(pos_ids, query.size(2))) is not None
            and _has_unaligned_multidoc_cu(packed_cu, packed_cu)
        ):
            _warn_sm120_gqa_once(
                "sm120_varlen_gqa_unaligned",
                (tuple(hidden_states.shape[:-1]), int(packed_cu.numel() - 1), query.size(1), key.size(1)),
                "unaligned (% 64 != 0) packed position_ids GQA on SM120+; routing to per-doc SDPA.",
            )
            guarded_output = _run_per_doc_sdpa(
                query.transpose(1, 2).reshape(-1, query.size(1), self.head_dim),
                key.transpose(1, 2).reshape(-1, key.size(1), self.head_dim),
                value.transpose(1, 2).reshape(-1, value.size(1), self.head_dim),
                packed_cu,
                packed_cu,
                scaling=self.scaling,
                causal=causal,
                sliding_window=self.sliding_window,
                dropout_p=dropout_p,
            )
        elif (
            torch.is_tensor(attention_mask)
            and attention_mask.ndim == 2
            and query.size(0) > 1
            and not _is_all_ones_mask(attention_mask, tuple(hidden_states.shape[:-1]))
            and bool(((attention_mask.sum(dim=-1) & 63) != 0).any().item())
        ):
            _warn_sm120_gqa_once(
                "sm120_padded_gqa_unaligned",
                (tuple(hidden_states.shape[:-1]), query.size(1), key.size(1)),
                "unaligned (% 64 != 0) padded batch > 1 GQA on SM120+; routing to masked SDPA.",
            )
            guarded_output = _run_padded_sdpa(
                query,
                key,
                value,
                attention_mask,
                scaling=self.scaling,
                causal=causal,
                sliding_window=self.sliding_window,
                dropout_p=dropout_p,
            )
    if guarded_output is not None:
        output, weights = guarded_output, None
    else:
        attention = hf.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, hf.eager_attention_forward
        )
        output, weights = attention(
            self,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout_p,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
    output = output.reshape(*hidden_states.shape[:-1], -1).contiguous()
    if gate is None:
        gate = self.gate_proj(hidden_states)
    return self.o_proj(fused_gated_sigmoid(output, gate)), weights


def _supports_fused_silu(act):
    return (
        type(act) is SiLUActivation
        and getattr(act.forward, "__func__", None) is _SILU_FORWARD
        and "forward" not in vars(act)
        and act._compiled_call_impl is None
        and not has_module_call_hooks(act)
    )


def _mlp_forward(self, x):
    act = self.act_fn
    if torch.compiler.is_compiling() or not _supports_fused_silu(act):
        return _MLP_FORWARD(self, x)
    fused_glu = x.is_cuda and x.dtype in _LOW_PRECISION
    if fused_glu:
        packed_single = _packed_projection_outputs(
            self, _GATE_UP_PROJECTIONS, x, split_outputs=False, save_output=True
        )
        if packed_single is not None and packed_single.shape[-1] == 2 * self.intermediate_size:
            if (
                not is_in_torch_dispatch_mode()
                and fused_glu_enabled()
                and (down_state := _resolve_fp8_single(self, "down_proj")) is not None
            ):
                fused = fp8_lora_linear(
                    packed_single,
                    down_state.fp8_weight,
                    ((down_state.module, down_state.name),),
                    act_kind="swiglu",
                )
                if fused is not None:
                    return fused
            return self.down_proj(rounded_swiglu_packed(packed_single))
    packed = _packed_projection_outputs(self, _GATE_UP_PROJECTIONS, x, split_outputs=True, save_output=True)
    if packed is None and not fused_glu:
        return _MLP_FORWARD(self, x)
    gate, up = packed if packed is not None else (self.gate_proj(x), self.up_proj(x))
    full_width = gate.shape == up.shape and gate.shape[-1:] == (self.intermediate_size,)
    if fused_glu and full_width and type(gate) is type(up) is torch.Tensor and gate.dtype == up.dtype == x.dtype:
        return self.down_proj(rounded_swiglu(gate, up))
    return self.down_proj(act(gate) * up)


def _decoder_init(self, config, layer_idx):
    _DECODER_INIT(self, config, layer_idx)
    for module in self.modules():
        if type(module) is nn.Linear:
            module.lora_addmm_enabled = True


def apply_muse_glimmer_patches() -> None:
    verify_upstream_parameters(
        _ATTENTION_FORWARD,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_attention_forward",
    )
    verify_upstream_parameters(
        _TEXT_MODEL_FORWARD,
        ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
        "_text_model_forward",
    )
    patch_layer_forward(hf.MuseGlimmerTextModel, _text_model_forward)
    patch_layer_forward(hf.MuseGlimmerTextCenteredRMSNorm, _centered_forward)
    patch_layer_forward(hf.MuseGlimmerTextAttention, _attention_forward)
    patch_layer_forward(hf.MuseGlimmerTextMLP, _mlp_forward)
    hf.MuseGlimmerTextDecoderLayer.__init__ = _decoder_init
    patch_layer_forward(hf.MuseGlimmerTextDecoderLayer, _decoder_forward)
    if hf.apply_rotary_pos_emb is _ROTARY_FORWARD:
        hf.apply_rotary_pos_emb = _rotary_forward
    patch_layer_forward(hf.MuseGlimmerTextRotaryEmbedding, _rotary_emb_forward)
    patch_layer_forward(LoraLinear, peft_lora_forward)
    register_kernel_warmup(_warm_muse_glimmer_ops)


class MuseGlimmerLoss(NamedTuple):
    loss: torch.Tensor
    correct_tokens: torch.Tensor
    entropy_sum: torch.Tensor


def _find_muse_glimmer_lora(model) -> MuseGlimmerForConditionalGeneration | None:
    if type(model) is not PeftModelForCausalLM or len(model.peft_config) != 1:
        return None
    peft_forward = getattr(model, "_original_forward", model.forward)
    if getattr(peft_forward, "__func__", None) is not PeftModelForCausalLM.forward:
        return None
    base = model.get_base_model()
    if type(base) is not MuseGlimmerForConditionalGeneration or "forward" in vars(base):
        return None
    if type(base).forward is not _STOCK_FORWARD:
        return None
    adapter = model.active_peft_config
    if type(adapter) is not LoraConfig or any(getattr(adapter, name, None) for name in _LORA_VARIANTS):
        return None
    if adapter.modules_to_save or adapter.bias != "none" or getattr(base, "is_quantized", False):
        return None
    return base


class _MuseGlimmerSelectiveRecompute(TrainerCallback):
    def __init__(
        self,
        layers,
        layer_tiers,
        device,
        *,
        text_model=None,
        unpacked_layer_tiers=None,
        long_layer_tiers=None,
        very_long_layer_tiers=None,
        layer_costs=(),
        vision=None,
        embedding=None,
        fp8_owner=None,
        fp8_states=(),
        plan=True,
    ):
        self._layers = layers
        self._text_model = text_model
        # False: no selective plan to make; the callback only parks the frozen media weights on text-only steps.
        self._plan = plan
        self._layer_indices = {layer: index for index, layer in enumerate(layers)}
        self._layer_costs = (
            layer_costs if any(layer_costs) and env_flag("HALO_MUSE_GLIMMER_LAYER_BYPASS", True) else ()
        )
        self._device = device
        self._controller = SelectiveFrozenMMController(layer_tiers)
        self._long_controller = (
            self._controller if long_layer_tiers is None else SelectiveFrozenMMController(long_layer_tiers)
        )
        self._very_long_controller = (
            self._long_controller
            if very_long_layer_tiers is None
            else SelectiveFrozenMMController(very_long_layer_tiers)
        )
        self._unpacked_controller = (
            self._controller if unpacked_layer_tiers is None else SelectiveFrozenMMController(unpacked_layer_tiers)
        )
        self._long_tier_tokens, self._selective_token_limit = muse_glimmer_selective_token_limits()
        self._packed_token_limit = muse_glimmer_packed_token_limit()
        self._offload_min_tokens = muse_glimmer_offload_settings().min_tokens
        self._offloader = BoundaryOffloader(device)
        self._tensor_offloader = TensorOffloader(device)
        self._baselines = {}
        self._stock_starts = {}
        self._logged_shapes = set()
        self._warmup_until = 2
        self._selected = (0, {})
        self._offload_batch = (0, None)
        self._tensor_offload_batch = (0, None)
        self._param_storage_ptrs: frozenset[int] = frozenset()
        self._selective_installed = False
        self._steady_caps: dict[tuple, int] = {}
        self._device_total: int | None = None
        self._graph_runner = MuseGlimmerDecoderGraphRunner()
        self._fp8_owner = fp8_owner
        self._fp8_states: list[_FP8PackedGroupState | _FP8SingleState] = list(fp8_states)
        if self._fp8_owner is not None and self._fp8_states:
            _parked_fp8[self._fp8_owner] = self
        self._device_reserve = muse_glimmer_device_reserve_bytes()
        self._long_device_reserve = muse_glimmer_long_device_reserve_bytes()
        # Per baseline key: this step's plan cap and the high-water marks before it, then the bytes past the cap
        # earlier plans reached, which later budgets give back.
        self._planned = {}
        self._overshoot = {}
        # (owner, tower, parameters): the frozen vision weights held on the host while no media batch needs them.
        self._vision = vision
        self._vision_hook = None
        self._vision_logged = False
        # (owner, module): the frozen input embedding, whose rows each step gathers from a pinned host table instead.
        self._embedding = embedding
        self._embedding_forward = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._warmup_until = state.global_step + 2
        self._baselines.clear()
        self._stock_starts.clear()
        self._planned.clear()
        self._overshoot.clear()
        self._steady_caps.clear()
        self._logged_shapes.clear()
        self._offloader.close()
        self._offloader = BoundaryOffloader(self._device)
        self._tensor_offloader.close()
        self._tensor_offloader = TensorOffloader(self._device)
        self._param_storage_ptrs = frozenset()
        self._selective_installed = False
        self._graph_runner.reset()
        self._offload_min_tokens = muse_glimmer_offload_settings().min_tokens
        self._device_reserve = muse_glimmer_device_reserve_bytes()
        self._long_device_reserve = muse_glimmer_long_device_reserve_bytes()
        # After accelerate's prepare, which can move the whole model back to the device.
        self._park_vision()
        self._park_embedding()

    def on_step_end(self, args, state, control, **kwargs):
        self._tensor_offloader.drain_inflight()
        had_overshoot = False
        if not (self._stock_starts or self._planned):
            self._graph_runner.on_step_end(overshoot=False)
            return
        # Efficiency metrics reset the CUDA high-water marks at the next step's start.
        peak = torch.cuda.max_memory_allocated(self._device)
        reserved_peak = torch.cuda.max_memory_reserved(self._device)
        for key, (cap, peak_before, reserved_before) in self._planned.items():
            # Only a mark this step raised is its own. Past the cap, the plan under-priced what it saved.
            excess = max(peak - max(cap, peak_before), reserved_peak - max(cap, reserved_before))
            if excess > 0:
                had_overshoot = True
                self._steady_caps.pop(key, None)
                self._overshoot[key] = self._overshoot.get(key, 0) + excess
                logger.warning(
                    "Muse Glimmer selective recompute shape=%s passed its %.2f GiB cap by %.2f GiB; later budgets for "
                    "it give that back.",
                    tuple(key[0]),
                    cap / (1 << 30),
                    excess / (1 << 30),
                )
        self._planned.clear()
        for shape, allocated in self._stock_starts.items():
            self._baselines[shape] = (allocated, peak)
        self._stock_starts.clear()
        self._graph_runner.on_step_end(overshoot=had_overshoot)

    def on_train_end(self, args, state, control, **kwargs):
        self._graph_runner.reset()
        self._offloader.close()
        self._tensor_offloader.close()
        self._restore_fp8()
        self._restore_vision()
        self._restore_embedding()

    def _restore_fp8(self) -> None:
        states, self._fp8_states = self._fp8_states, []
        if self._fp8_owner is not None:
            _parked_fp8.pop(self._fp8_owner, None)
        self._graph_runner.reset()
        self._selected = (0, {})
        self._offload_batch = (0, None)
        self._tensor_offload_batch = (0, None)
        # Drop selective-recompute controllers first so their _layer_tiers/_policies release all w_fwd refs.
        empty_ctrl = SelectiveFrozenMMController(())
        self._controller = empty_ctrl
        self._long_controller = empty_ctrl
        self._very_long_controller = empty_ctrl
        self._unpacked_controller = empty_ctrl
        self._param_storage_ptrs = frozenset()
        self._baselines.clear()
        self._stock_starts.clear()
        self._planned.clear()
        self._steady_caps.clear()
        if not states:
            return
        gc.collect()
        if self._device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        while states:
            _restore_fp8_state(states.pop())
        gc.collect()
        if self._device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def recommended_row_split_target_tokens(self) -> int:
        """Pick 4096 when full-bypass fits in GPU budget without host offload, else 2048."""
        if not self._layer_costs or self._device.type != "cuda":
            return 2048
        if self._device_total is None:
            _, self._device_total = torch.cuda.mem_get_info(self._device)
        allocated = torch.cuda.memory_allocated(self._device)
        est_budget = self._device_total - self._device_reserve - allocated - _PROJECTION_MEMORY_MARGIN
        cost_4k = sum(4096 * c.bytes_per_token + c.fixed_bytes for c in self._layer_costs if c is not None)
        return 4096 if (0 < cost_4k <= est_budget) else 2048

    def _park_vision(self) -> None:
        if self._vision is None or self._vision_hook is not None or not muse_glimmer_park_vision():
            return
        owner, tower, params = self._vision
        if not self._vision_logged:
            self._vision_logged = True
            logger.info(
                "Muse Glimmer holds its %d frozen media parameters (%.2f GiB) in host memory during text-only steps; "
                "HALO_MUSE_GLIMMER_PARK_VISION=0 keeps them on the device.",
                len(params),
                sum(param.numel() * param.element_size() for param in params) / (1 << 30),
            )
        _move_parameters(params, torch.device("cpu"))
        # Eval and other forwards outside for_batch restore at the tower's first call.
        self._vision_hook = tower.register_forward_pre_hook(lambda *_: self._restore_vision())
        _parked_vision[owner] = self

    def _restore_vision(self) -> None:
        hook, self._vision_hook = self._vision_hook, None
        if hook is None:
            return
        hook.remove()
        owner, _tower, params = self._vision
        _move_parameters(params, self._device)
        _parked_vision.pop(owner, None)
        # Every baseline priced a step without these weights on the device: measure each shape again before planning.
        self._graph_runner.reset()
        self._baselines.clear()
        self._stock_starts.clear()
        self._planned.clear()
        self._steady_caps.clear()

    def _park_embedding(self) -> None:
        if self._embedding is None or self._embedding_forward is not None or not muse_glimmer_park_embedding():
            return
        owner, module = self._embedding
        weight = module.weight
        pin = self._device.type == "cuda" and torch.cuda.is_available()
        logger.info(
            "Muse Glimmer holds its frozen input embedding (%.2f GiB) in %s host memory and gathers each step's rows; "
            "HALO_MUSE_GLIMMER_PARK_EMBEDDING=0 keeps it on the device.",
            weight.numel() * weight.element_size() / (1 << 30),
            "pinned" if pin else "pageable",
        )
        table = torch.empty(weight.shape, dtype=weight.dtype, pin_memory=pin)
        table.copy_(weight.detach())
        weight.data = table
        # An instance forward keeps nn.Module.__call__, and with it PEFT's input-require-grads hook on the output.
        self._embedding_forward = (module.__dict__.get("forward"),)
        module.forward = partial(_parked_embedding_forward, module)
        _parked_embedding[owner] = self

    def _restore_embedding(self) -> None:
        saved, self._embedding_forward = self._embedding_forward, None
        if saved is None:
            return
        owner, module = self._embedding
        if saved[0] is None:
            del module.forward
        else:
            module.forward = saved[0]
        _move_parameters((module.weight,), self._device)
        _parked_embedding.pop(owner, None)
        self._graph_runner.reset()
        self._baselines.clear()
        self._stock_starts.clear()
        self._planned.clear()
        self._steady_caps.clear()

    def policy_for_layer(self, layer, tokens: int):
        planned_tokens, policies = self._selected
        return policies.get(self._layer_indices.get(layer)) if tokens == planned_tokens else None

    def offload_hooks_for_tokens(self, tokens: int):
        planned_tokens, batch = self._offload_batch
        return batch.hooks() if batch is not None and tokens == planned_tokens else None

    def tensor_offload_for_layer(self, layer, tokens: int):
        planned_tokens, batch = self._tensor_offload_batch
        if batch is None or tokens != planned_tokens:
            return None
        layer_idx = self._layer_indices.get(layer)
        return (batch, layer_idx) if layer_idx is not None else None

    def _prewarm_tensor_offload(self, tokens: int) -> None:
        """Pre-allocate pinned host slots during the final warmup step so the first measured step pays zero cudaHostAlloc."""
        if not muse_glimmer_activation_offload() or not self._layers or self._device.type != "cuda":
            return
        layer0 = self._layers[0]
        mlp0 = getattr(layer0, "mlp", None)
        inter_size = getattr(mlp0, "intermediate_size", 0)
        if inter_size <= 0:
            return
        elem_size = layer0.input_layernorm.weight.element_size()
        gate_up_bytes = tokens * 2 * inter_size * elem_size
        swiglu_bytes = tokens * inter_size * elem_size
        fused_down = _resolve_fp8_single(mlp0, "down_proj") is not None
        num_layers = len(self._layers)
        if 2048 < tokens <= 4096:
            count = max(0, num_layers - 2)
            self._tensor_offloader.preallocate(count, gate_up_bytes)
            if not fused_down:
                self._tensor_offloader.preallocate(count, swiglu_bytes)
        elif tokens >= 8192 and gate_up_bytes >= (256 << 20):
            keep_gpu = 6 if tokens < 16384 else 2
            self._tensor_offloader.preallocate(max(0, num_layers - keep_gpu), gate_up_bytes)

    def _plan_tensor_offload(self, tokens: int, budget: int, can_bypass: bool):
        """Plan async pinned-host offloading for large activations when GPU budget alone would force recompute."""
        if tokens <= 2048 or not muse_glimmer_activation_offload() or not self._layers or self._device.type != "cuda":
            return None, None, None, 0
        host_avail = self._tensor_offloader.available_host_bytes()
        if host_avail <= 0:
            return None, None, None, 0
        layer0 = self._layers[0]
        mlp0 = getattr(layer0, "mlp", None)
        inter_size = getattr(mlp0, "intermediate_size", 0)
        if inter_size <= 0:
            return None, None, None, 0
        elem_size = layer0.input_layernorm.weight.element_size()
        gate_up_bytes = tokens * 2 * inter_size * elem_size
        swiglu_bytes = tokens * inter_size * elem_size
        fused_down = _resolve_fp8_single(mlp0, "down_proj") is not None
        num_layers = len(self._layers)

        if not self._param_storage_ptrs:
            ptrs = {p.untyped_storage().data_ptr() for layer in self._layers for p in layer.parameters()}
            for st in self._fp8_states:
                ptrs.add(st.fp8_weight.w_fwd.untyped_storage().data_ptr())
                ptrs.add(st.fp8_weight.w_bwd.untyped_storage().data_ptr())
            self._param_storage_ptrs = frozenset(ptrs)
        # Medium context (e.g. 4096): selectively offload gate_up (and swiglu_out if BF16) on early bypassed layers.
        if can_bypass and self._layer_costs and 2048 < tokens <= 4096:
            total_full = sum(tokens * c.bytes_per_token + c.fixed_bytes for c in self._layer_costs if c is not None)
            if total_full > budget:
                per_layer_offload = gate_up_bytes if fused_down else (gate_up_bytes + swiglu_bytes)
                staging = 3 * per_layer_offload
                # Credit slightly below the cost multiplier so GPU peak stays comfortably inside cap.
                credit_per_layer = (105 if fused_down else 110) * per_layer_offload // 100
                needed_layers = (total_full - (budget - staging) + credit_per_layer - 1) // credit_per_layer
                max_by_host = host_avail // (per_layer_offload + (4 << 20))
                n_offload = min(max(0, needed_layers), num_layers - 2, max_by_host)
                if n_offload > 0 and budget > staging:
                    min_bytes = gate_up_bytes - (16 << 20) if fused_down else max(64 << 20, swiglu_bytes - (8 << 20))
                    batch = self._tensor_offloader.prepare(
                        min_bytes=min_bytes,
                        max_layers=n_offload,
                        max_bytes_per_layer=per_layer_offload + (8 << 20),
                        excluded_storage_ptrs=self._param_storage_ptrs,
                    )
                    if batch is not None:
                        return batch, None, (n_offload, credit_per_layer), staging

        # Long context (>= 8192): SAC mode offloading gate_up (624 MiB @ 8k, 1.25 GiB @ 16k, 2.5 GiB @ 32k) on
        # early layers so all 52 layers save every heavy GEMM and FA4 with 0ms PCIe stall.
        if tokens >= 8192 and gate_up_bytes >= (256 << 20):
            keep_gpu = 6 if tokens < 16384 else 2
            staging = (3 if tokens < 32768 else 2) * gate_up_bytes
            max_by_host = host_avail // (gate_up_bytes + (4 << 20))
            n_offload = min(max(0, num_layers - keep_gpu), max_by_host)
            if n_offload > 0 and budget > staging:
                min_bytes = gate_up_bytes - (16 << 20)
                batch = self._tensor_offloader.prepare(
                    min_bytes=min_bytes,
                    max_layers=n_offload,
                    max_bytes_per_layer=gate_up_bytes + (16 << 20),
                    excluded_storage_ptrs=self._param_storage_ptrs,
                )
                if batch is not None:
                    return batch, (n_offload, min_bytes), None, staging
        return None, None, None, 0

    @contextmanager
    def for_batch(self, inputs, step: int, *, allow_cuda_graph: bool = True):
        media = any(inputs.get(name) is not None for name in _MEDIA_INPUTS)
        if media:
            if self._vision_hook is not None:
                self._restore_vision()
        else:
            # Every text-only step runs parked, one after a media batch included, whether or not a plan follows.
            self._park_vision()
        ids = inputs.get("input_ids")
        if (
            not self._plan
            or not torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or not isinstance(ids, torch.Tensor)
            or ids.ndim != 2
            or not 0 < (tokens := ids.numel()) <= self._selective_token_limit
            or media
        ):
            yield
            return

        prev_rope = getattr(_rope_cache_local, "standard", False)
        cache_free = inputs.get("use_cache") is False and all(
            inputs.get(key) is None for key in ("cache", "past_key_values")
        )
        _rope_cache_local.standard = cache_free
        previous_batch = self._offload_batch
        offload = None
        try:
            if self._layers:
                layer = self._layers[0]
                offload = self._offloader.prepare(
                    tokens, layer.hidden_size, layer.input_layernorm.weight.dtype, len(self._layers)
                )
            self._offload_batch = (tokens, offload)
            if offload is not None and not self._selective_installed:
                installed = install_layer_selective_recompute(
                    self._layers,
                    self.policy_for_layer,
                    offload_hooks_for_tokens=self.offload_hooks_for_tokens,
                    tensor_offload_for_layer=self.tensor_offload_for_layer,
                )
                if installed == len(self._layers) and installed > 0:
                    self._selective_installed = True
            allocated = torch.cuda.memory_allocated(self._device)
            baseline_key = (ids.shape, offload.slot_count if offload is not None else 0)
            baseline = self._baselines.get(baseline_key)
            # Wait for a stock step of this shape/offload residency and for the optimizer's first two steps.
            if baseline is None or step < self._warmup_until:
                self._stock_starts[baseline_key] = min(self._stock_starts.get(baseline_key, allocated), allocated)
                if step == self._warmup_until - 1 and tokens > 2048:
                    self._prewarm_tensor_offload(tokens)
                yield
                return

            budget, cap = self._available_budget(allocated, baseline, tokens, baseline_key)
            budget -= self._overshoot.get(baseline_key, 0)
            can_replay = 4096 <= tokens < min(24 * 1024, self._packed_token_limit)
            if tokens >= self._packed_token_limit:
                controller = self._unpacked_controller
            elif tokens < 4096 or (tokens < self._long_tier_tokens and self._long_controller is self._controller):
                controller = self._controller
            elif tokens < 2 * self._long_tier_tokens:
                controller = self._long_controller
            else:
                controller = self._very_long_controller
            can_bypass = (
                bool(self._layer_costs)
                and tokens < min(_LAYER_BYPASS_TOKEN_LIMIT, self._long_tier_tokens, self._packed_token_limit)
                and offload is None
                and (not self._offload_min_tokens or tokens < self._offload_min_tokens)
                and not (inputs.keys() - _LAYER_BYPASS_INPUTS)
                and not inputs.get("output_attentions")
                and not is_in_torch_dispatch_mode()
            )
            direct_fa4 = (
                (can_replay or can_bypass)
                and cache_free
                and _is_all_ones_mask(inputs.get("attention_mask"), ids.shape)
                and (metadata := _fa4_sequence_metadata(ids.shape, None, inputs)) is not None
                # A batch split into dense FA4 calls neither replays the varlen forward nor keeps its memory profile.
                and not _uses_fa4_per_segment(metadata[0], ids.device)
            )
            t_batch, sac_off_spec, bypass_off_spec, off_staging = self._plan_tensor_offload(
                tokens, budget, can_bypass and direct_fa4
            )
            plan_budget = budget - off_staging
            policies = controller.layer_policies_for_budget(
                tokens,
                plan_budget,
                allow_saved_ops=can_replay and direct_fa4,
                layer_costs=self._layer_costs if can_bypass and direct_fa4 else (),
                sac_offload_spec=sac_off_spec,
                bypass_offload_spec=bypass_off_spec,
            )
            if not policies:
                yield
                return
            if ids.shape not in self._logged_shapes:
                self._logged_shapes.add(ids.shape)
                bypassed = sum(1 for policy in policies.values() if policy is SKIP_CHECKPOINT)
                sac = len(policies) - bypassed
                off_desc = (
                    f", tensor_offload={t_batch.max_layers}L>={t_batch.min_bytes >> 20}MiB"
                    if t_batch is not None
                    else ""
                )
                logger.info(
                    "Muse Glimmer selective recompute shape=%s budget=%.2f GiB: %d bypassed, %d SAC, %d plain%s.",
                    tuple(ids.shape),
                    plan_budget / (1 << 30),
                    bypassed,
                    sac,
                    len(self._layers) - len(policies),
                    off_desc,
                )
            if offload is None and not self._selective_installed:
                installed = install_layer_selective_recompute(
                    self._layers,
                    self.policy_for_layer,
                    offload_hooks_for_tokens=self.offload_hooks_for_tokens,
                    tensor_offload_for_layer=self.tensor_offload_for_layer,
                )
                if installed == len(self._layers) and installed > 0:
                    self._selective_installed = True
            planned = self._planned.setdefault(
                baseline_key,
                [cap, torch.cuda.max_memory_allocated(self._device), torch.cuda.max_memory_reserved(self._device)],
            )
            planned[0] = max(planned[0], cap)
            previous, self._selected = self._selected, (tokens, policies)
            previous_t_batch, self._tensor_offload_batch = self._tensor_offload_batch, (tokens, t_batch)
            bypass_eligible = (
                self._text_model is not None
                and len(policies) == len(self._layers)
                and all(policy is SKIP_CHECKPOINT for policy in policies.values())
                and offload is None
                and t_batch is None
                and direct_fa4
                and muse_glimmer_cuda_graphs()
            )
            if bypass_eligible and not allow_cuda_graph:
                self._graph_runner.warn_skip_once(
                    "multi_chunk",
                    tuple(ids.shape),
                    "multi-chunk row-split step; staying eager to avoid cross-chunk stream/VRAM conflicts.",
                )
            all_bypassed = allow_cuda_graph and bypass_eligible
            previous_graph = getattr(_graph_local, "active", None)
            if all_bypassed:
                plan_sig = ("bypass_all", len(self._layers), bool(self._fp8_states), lora_fused_philox_dropout())
                est_graph_bytes = sum(
                    tokens * c.bytes_per_token + c.fixed_bytes for c in self._layer_costs if c is not None
                )
                min_free_bytes = (int(est_graph_bytes * 1.25) + (4 << 30)) if est_graph_bytes > 0 else 0
                _graph_local.active = _ActiveGraphContext(
                    self._text_model, self._graph_runner, plan_sig, min_free_bytes
                )
            else:
                _graph_local.active = None
            try:
                yield
            finally:
                _graph_local.active = previous_graph
                self._selected = previous
                self._tensor_offload_batch = previous_t_batch
        finally:
            _rope_cache_local.standard = prev_rope
            self._offload_batch = previous_batch
            if offload is not None:
                offload.close()

    def _available_budget(self, allocated, baseline, tokens, baseline_key=None):
        """The bytes a plan may save, and the device cap it plans under: the device less a fixed reserve, a larger one
        from the long-tier token count on."""
        cap = self._steady_caps.get(baseline_key) if (baseline_key is not None and not self._overshoot) else None
        if cap is None:
            free, total = torch.cuda.mem_get_info(self._device)
            self._device_total = total
            reserve = self._device_reserve
            if tokens >= self._long_tier_tokens:
                reserve = max(reserve, self._long_device_reserve)
            cap = min(total - reserve, free + torch.cuda.memory_reserved(self._device))
            if baseline_key is not None and not self._overshoot:
                self._steady_caps[baseline_key] = cap
        start, peak = baseline
        return cap - max(peak, allocated + max(0, peak - start)) - _PROJECTION_MEMORY_MARGIN, cap


def _move_parameters(params, device: torch.device) -> None:
    """Move frozen parameters in place, keeping each ``nn.Parameter`` object its modules hold."""
    for param in params:
        param.data = param.data.to(device)


def _parkable_vision(model, base):
    """``(owner, tower, parameters)`` of the frozen media modules, unless a trained or shared weight rules it out.
    The model's first parameter stays on the device, as ``model.device`` reads it."""
    modules = [getattr(base.model, name, None) for name in _VISION_MODULES]
    if modules[0] is None:
        return None
    params = [param for module in modules if module is not None for param in module.parameters()]
    text = {id(param) for module in (base.model.language_model, base.lm_head) for param in module.parameters()}
    if not params or any(param.requires_grad or id(param) in text for param in params):
        return None
    first = next(model.parameters(), None)
    return base, modules[0], tuple(param for param in params if param is not first)


def _parkable_embedding(model, base):
    """``(owner, module)`` of the frozen input embedding, unless it trains, ties the LM head, is the model's first
    parameter (``model.device`` reads it) or is not the stock normed embedding the parked forward reproduces."""
    module = getattr(base.model.language_model, "embed_tokens", None)
    if type(module) is not hf.MuseGlimmerTextNormedEmbedding or module.max_norm is not None:
        return None
    weight = module.weight
    if weight.requires_grad or any(param is weight for param in base.lm_head.parameters()):
        return None
    if next(model.parameters(), None) is weight:
        return None
    return base, module


def _parked_embedding_forward(module, input_ids):
    """The stock forward with the rows gathered on the host: an exact copy, then the same weight-less norm on the
    ids' device."""
    table = module.weight
    cpu_memo = getattr(input_ids, "_halo_cpu_ids", None)
    flat_cpu = (
        cpu_memo[1].reshape(-1)
        if (cpu_memo is not None and cpu_memo[0] == input_ids._version)
        else input_ids.reshape(-1).cpu()
    )
    n_rows, hidden_dim = flat_cpu.numel(), table.size(1)
    if table.is_pinned() and input_ids.is_cuda:
        staging = getattr(module, "_halo_embed_staging", None)
        if staging is None:
            staging = []
            module._halo_embed_staging = staging
        slot = next(
            ((buf, ev) for buf, ev in staging if ev.query() and buf.size(0) >= n_rows and buf.size(1) == hidden_dim),
            None,
        )
        if slot is None:
            buf = torch.empty((n_rows, hidden_dim), dtype=table.dtype, pin_memory=True)
            ev = torch.cuda.Event()
            slot = (buf, ev)
            if len(staging) < 2:
                staging.append(slot)
        buf, ev = slot
        rows = buf[:n_rows]
        torch.index_select(table, 0, flat_cpu, out=rows)
        hidden = rows.to(input_ids.device, non_blocking=True).view(*input_ids.shape, hidden_dim)
        ev.record(torch.cuda.current_stream(input_ids.device))
        return module.embed_norm(hidden)
    rows = torch.empty((n_rows, hidden_dim), dtype=table.dtype, pin_memory=table.is_pinned())
    torch.index_select(table, 0, flat_cpu, out=rows)
    hidden = rows.to(input_ids.device, non_blocking=True).view(*input_ids.shape, hidden_dim)
    return module.embed_norm(hidden)


def _activation_dtype(weight: torch.Tensor) -> torch.dtype:
    return torch.bfloat16 if weight.dtype == torch.float8_e4m3fn else weight.dtype


def _full_layer_memory_cost(layer, qkv, gate_up) -> LayerMemoryCost | None:
    """Price the saved tensors of a packed, frozen-base FA4 decoder layer."""
    attn, mlp = layer.self_attn, layer.mlp
    norms = (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.post_feedforward_layernorm,
    )
    if qkv is None or gate_up is None:
        return None
    act_dtype = _activation_dtype(qkv)
    if (
        act_dtype not in _LOW_PRECISION
        or _activation_dtype(gate_up) != act_dtype
        or not _supports_fa4_direct(attn)
        or not _supports_fused_silu(mlp.act_fn)
        or not all(
            _supports_fused_norm(n) and not n.weight.requires_grad and n.weight.dtype == act_dtype for n in norms
        )
        or _frozen_linear_weight(attn.gate_proj) is None
        or has_module_call_hooks(layer)
        or has_attention_dropout(layer)
    ):
        return None

    element_size = torch.empty((), dtype=act_dtype).element_size()
    fp8_fused_o = _resolve_fp8_single(attn, "o_proj") is not None
    fp8_fused_down = _resolve_fp8_single(mlp, "down_proj") is not None
    rank_output_bytes = packed_a_bytes = dropout_bytes = 0
    known_dropouts: set[nn.Module] = set()
    for owner, names, packed in (
        (attn, _QKV_PROJECTIONS, True),
        (mlp, _GATE_UP_PROJECTIONS, True),
        (attn, ("o_proj",), False),
        (mlp, ("down_proj",), False),
    ):
        fp8_single = _resolve_fp8_single(owner, names[0]) if not packed else None
        if fp8_single is not None:
            adapters = (_ProjectionAdapter(fp8_single.module, fp8_single.name, fp8_single.base_weight),)
        elif (adapters := _projection_adapters(owner, names)) is None:
            return None
        for module, name, base in adapters:
            a, b = module.lora_A[name], module.lora_B[name]
            if a.weight.dtype != act_dtype or b.weight.dtype != act_dtype or _activation_dtype(base) != act_dtype:
                return None
            drop = module.lora_dropout[name]
            if isinstance(drop, nn.Dropout):
                known_dropouts.add(drop)
                if drop.p > 0:
                    # Fused Philox dropout regenerates masks on the fly in registers (0 bytes saved).
                    dev = torch.device("cuda") if a.weight.device.type == "meta" else a.weight.device
                    use_philox = (
                        lora_fused_philox_dropout()
                        and not drop.inplace
                        and supports_philox_lora(256, a.in_features, (a.out_features,), a.weight.dtype, dev)
                    )
                    dropout_bytes += 0 if use_philox else a.in_features * (element_size + 1)
                elif packed:
                    packed_a_bytes += a.weight.nbytes
            elif isinstance(drop, nn.Identity):
                if packed:
                    packed_a_bytes += a.weight.nbytes
            else:
                return None
            rank_output_bytes += a.out_features * element_size

    if any(isinstance(m, nn.Dropout) and m.p > 0 and m not in known_dropouts for m in layer.modules()):
        return None

    heads, kv_heads = attn.config.num_attention_heads, attn.config.num_key_value_heads
    q, k = heads * attn.head_dim, kv_heads * attn.head_dim
    rotary = 2 * attn.head_dim if attn.config.layer_rope_theta[attn.layer_idx] else 0
    # When gate_proj is packed into QKV+Gate, gate is a strided view inside the packed allocation.
    # Fused gated_sigmoid+o_proj drops saved gated_out (-q); fused swiglu+down_proj drops saved swiglu_out (-inter).
    gate_packed = qkv.size(0) == q + 2 * k + q
    extra_q = (1 if fp8_fused_o else 2) if gate_packed else (2 if fp8_fused_o else 3)
    attention = qkv.size(0) + q + k + extra_q * q + rotary
    # Count the input boundary, two LoRA inputs, O/down outputs, and the pre-MLP residual.
    hidden = 6 * layer.hidden_size
    mlp_activations = gate_up.size(0) + (0 if fp8_fused_down else mlp.intermediate_size)
    row_stats = (2 * heads + kv_heads + 4) * torch.float32.itemsize
    activations = (attention + hidden + mlp_activations) * element_size + row_stats + rank_output_bytes + dropout_bytes
    margin = 110 if (fp8_fused_o or fp8_fused_down) else 115
    return LayerMemoryCost((margin * activations + 99) // 100, (margin * packed_a_bytes + 99) // 100)


def _fa4_nope_rule(layer, qkv) -> SavedOpRule | None:
    attn = layer.self_attn
    if qkv is None:
        return None
    act_dtype = _activation_dtype(qkv)
    if (
        act_dtype not in _LOW_PRECISION
        or attn.sliding_window is not None
        or attn.config.layer_rope_theta[attn.layer_idx]
        or attn.attention_dropout != 0.0
        or not _supports_fa4_direct(attn)
    ):
        return None
    heads, kv_heads = attn.config.num_attention_heads, attn.config.num_key_value_heads
    if not supports_fa4_saved_fwd(qkv.device, act_dtype, heads=heads, kv_heads=kv_heads, head_dim=attn.head_dim):
        return None
    bytes_per_token = heads * (
        attn.head_dim * torch.empty((), dtype=act_dtype).element_size() + torch.float32.itemsize
    )
    return SavedOpRule(torch.ops.halo.fa4_varlen_fwd.default, attn.layer_idx, bytes_per_token)


def _fa4_rope_rule(layer, qkv) -> SavedOpRule | None:
    if not muse_glimmer_rope_fa4_save() or qkv is None:
        return None
    attn = layer.self_attn
    act_dtype = _activation_dtype(qkv)
    if (
        act_dtype not in _LOW_PRECISION
        or (attn.sliding_window is None and not attn.config.layer_rope_theta[attn.layer_idx])
        or attn.attention_dropout != 0.0
        or not _supports_fa4_direct(attn)
    ):
        return None
    heads, kv_heads = attn.config.num_attention_heads, attn.config.num_key_value_heads
    if not supports_fa4_saved_fwd(qkv.device, act_dtype, heads=heads, kv_heads=kv_heads, head_dim=attn.head_dim):
        return None
    bytes_per_token = heads * (
        attn.head_dim * torch.empty((), dtype=act_dtype).element_size() + torch.float32.itemsize
    )
    return SavedOpRule(torch.ops.halo.fa4_varlen_fwd.default, attn.layer_idx, bytes_per_token)


def _is_gate_packed_in_qkv(attn, qkv) -> bool:
    if qkv is None:
        return False
    gate_weight = _frozen_linear_weight(attn.gate_proj)
    return gate_weight is not None and qkv.untyped_storage().data_ptr() == gate_weight.untyped_storage().data_ptr()


def _projection_tiers(layer, qkv, gate_up):
    attn, mlp = layer.self_attn, layer.mlp
    level1 = [_frozen_linear_weight(mlp.down_proj)]
    level2 = [] if _is_gate_packed_in_qkv(attn, qkv) else [_frozen_linear_weight(attn.gate_proj)]
    if qkv is None:
        level1.extend((_frozen_linear_weight(attn.k_proj), _frozen_linear_weight(attn.v_proj)))
        level2.append(_frozen_linear_weight(attn.q_proj))
    else:
        level1.append(qkv)
    if gate_up is None:
        level2.extend((_frozen_linear_weight(mlp.gate_proj), _frozen_linear_weight(mlp.up_proj)))
    else:
        level2.append(gate_up)
    level3 = [_frozen_linear_weight(attn.o_proj)]
    return tuple(tuple(w for w in tier if w is not None) for tier in (level1, level2, level3))


def _long_projection_tiers(layer, qkv, gate_up, *, fa4_first: bool = False):
    attn, mlp = layer.self_attn, layer.mlp
    down_tier = [_frozen_linear_weight(mlp.down_proj)]
    fa4_rule = _fa4_nope_rule(layer, qkv)
    fa4_tier = [fa4_rule] if fa4_rule is not None else []
    fa4_rope = _fa4_rope_rule(layer, qkv)
    fa4_rope_tier = [fa4_rope] if fa4_rope is not None else []
    qkv_tier = [qkv] if qkv is not None else [_frozen_linear_weight(attn.k_proj), _frozen_linear_weight(attn.v_proj)]
    level2 = [] if _is_gate_packed_in_qkv(attn, qkv) else [_frozen_linear_weight(attn.gate_proj)]
    if qkv is None:
        level2.append(_frozen_linear_weight(attn.q_proj))
    if gate_up is None:
        level2.extend((_frozen_linear_weight(mlp.gate_proj), _frozen_linear_weight(mlp.up_proj)))
    else:
        level2.append(gate_up)
    level3 = [_frozen_linear_weight(attn.o_proj)]
    tiers = (
        (fa4_tier, down_tier, qkv_tier, level2, fa4_rope_tier, level3)
        if fa4_first
        else (down_tier, fa4_tier, qkv_tier, level2, fa4_rope_tier, level3)
    )
    return tuple(tuple(item for item in tier if item is not None) for tier in tiers)


def _warm_philox_lora_specializations(
    device: torch.device, dtype: torch.dtype, specs: set[tuple[int, int, int]]
) -> None:
    """Compile every reachable ``(BM, SPLIT_K)``, ``SPLIT_M``, and ``USE_SEED_PTR`` Triton specialization for
    ``lora_philox`` using tiny 16 KiB buffers so post-warmup training compiles zero kernels."""
    if not specs or not _lora_philox.HAS_TRITON or device.type != "cuda" or not torch.cuda.is_available():
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    num_sms = _lora_philox._device_sm_count(dev_idx)
    m_probe, k_probe = 64, 128
    sample_m_blocks = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512)
    fwd_keys: set[tuple[int, int, int, int]] = set()
    dwa_keys: set[tuple[int, int, int]] = set()
    dx_keys: set[tuple[int, int]] = set()
    for g, r, k in sorted(specs):
        dx_keys.add((g, r))
        for bm in (32, 64):
            for mb in sample_m_blocks:
                sk = _lora_philox._select_split_k(mb * bm, k, bm, 64, num_sms)
                fwd_keys.add((g, r, bm, sk))
        for mb in sample_m_blocks:
            sm = _lora_philox._select_split_m(mb * 64, k, 64, 64, num_sms)
            dwa_keys.add((g, r, sm))

    x_d = torch.zeros((m_probe, k_probe), device=device, dtype=dtype)
    dx_d = torch.zeros((m_probe, k_probe), device=device, dtype=dtype)
    seed_buf = torch.zeros(1, device=device, dtype=torch.int32)
    thresh16 = _lora_philox._philox_thresh16(0.05)
    scale = 1.0 / 0.95
    ctx = torch.cuda.device(device) if dev_idx != torch.cuda.current_device() else nullcontext()
    with ctx:
        for g, r in sorted(dx_keys):
            w_d = torch.zeros((g, r, k_probe), device=device, dtype=dtype)
            gh_d = torch.zeros((g, m_probe, r), device=device, dtype=dtype)
            wa0, wa1, wa2 = w_d[0], w_d[1] if g >= 2 else w_d[0], w_d[2] if g >= 3 else w_d[0]
            gh0, gh1, gh2 = gh_d[0], gh_d[1] if g >= 2 else gh_d[0], gh_d[2] if g >= 3 else gh_d[0]
            for use_seed_ptr in (False, True):
                s_ptr = seed_buf if use_seed_ptr else dx_d
                _lora_philox._philox_lora_dx_add_kernel[(1, 1)](
                    dx_d,
                    gh0,
                    gh1,
                    gh2,
                    wa0,
                    wa1,
                    wa2,
                    m_probe,
                    k_probe,
                    dx_d.stride(0),
                    dx_d.stride(1),
                    gh0.stride(0),
                    gh0.stride(1),
                    wa0.stride(0),
                    wa0.stride(1),
                    s_ptr,
                    0,
                    thresh16,
                    scale,
                    G=g,
                    R=r,
                    BM=64,
                    BK=128,
                    N_ROUNDS=_lora_philox._PHILOX_ROUNDS,
                    USE_SEED_PTR=use_seed_ptr,
                    num_warps=4,
                    num_stages=2,
                )
        for g, r, bm, sk in sorted(fwd_keys):
            w_d = torch.zeros((g, r, k_probe), device=device, dtype=dtype)
            wa0, wa1, wa2 = w_d[0], w_d[1] if g >= 2 else w_d[0], w_d[2] if g >= 3 else w_d[0]
            h_buf = (
                torch.empty((g, m_probe, r), device=device, dtype=dtype)
                if sk == 1
                else torch.empty((g, sk, m_probe, r), device=device, dtype=torch.float32)
            )
            h0, h1, h2 = h_buf[0], h_buf[1] if g >= 2 else h_buf[0], h_buf[2] if g >= 3 else h_buf[0]
            for use_seed_ptr in (False, True):
                s_ptr = seed_buf if use_seed_ptr else x_d
                _lora_philox._philox_lora_a_fwd_kernel[(m_probe // bm, sk)](
                    x_d,
                    wa0,
                    wa1,
                    wa2,
                    h0,
                    h1,
                    h2,
                    m_probe,
                    k_probe,
                    x_d.stride(0),
                    x_d.stride(1),
                    wa0.stride(0),
                    wa0.stride(1),
                    r,
                    1,
                    s_ptr,
                    0,
                    thresh16,
                    scale,
                    G=g,
                    R=r,
                    BM=bm,
                    BK=64,
                    SPLIT_K=sk,
                    N_ROUNDS=_lora_philox._PHILOX_ROUNDS,
                    USE_SEED_PTR=use_seed_ptr,
                    num_warps=4,
                    num_stages=3,
                )
        for g, r, sm in sorted(dwa_keys):
            gh_d = torch.zeros((g, m_probe, r), device=device, dtype=dtype)
            gh0, gh1, gh2 = gh_d[0], gh_d[1] if g >= 2 else gh_d[0], gh_d[2] if g >= 3 else gh_d[0]
            dw_buf = (
                torch.empty((g, r, k_probe), device=device, dtype=dtype)
                if sm == 1
                else torch.empty((g, sm, r, k_probe), device=device, dtype=torch.float32)
            )
            d0, d1, d2 = dw_buf[0], dw_buf[1] if g >= 2 else dw_buf[0], dw_buf[2] if g >= 3 else dw_buf[0]
            for use_seed_ptr in (False, True):
                s_ptr = seed_buf if use_seed_ptr else x_d
                _lora_philox._philox_lora_dwa_kernel[(k_probe // 64, sm)](
                    x_d,
                    gh0,
                    gh1,
                    gh2,
                    d0,
                    d1,
                    d2,
                    m_probe,
                    k_probe,
                    x_d.stride(0),
                    x_d.stride(1),
                    gh0.stride(0),
                    gh0.stride(1),
                    s_ptr,
                    0,
                    thresh16,
                    scale,
                    G=g,
                    R=r,
                    BM=64,
                    BK=64,
                    SPLIT_M=sm,
                    N_ROUNDS=_lora_philox._PHILOX_ROUNDS,
                    USE_SEED_PTR=use_seed_ptr,
                    num_warps=4,
                    num_stages=3,
                )


def _adapter_grad_params(adapters) -> tuple[torch.Tensor, ...]:
    params: list[torch.Tensor] = []
    for a in adapters:
        for p in (a.module.lora_A[a.name].weight, a.module.lora_B[a.name].weight):
            if p.requires_grad:
                params.append(p)
    return tuple(params)


def _collect_philox_spec(
    adapters, k_dim: int, dtype: torch.dtype, device: torch.device
) -> tuple[int, int, int] | None:
    if not adapters or not lora_fused_philox_dropout():
        return None
    if not all(is_philox_dropout(a.module.lora_dropout[a.name]) for a in adapters):
        return None
    ranks = tuple(a.module.lora_A[a.name].weight.size(0) for a in adapters)
    if supports_philox_lora(256, k_dim, ranks, dtype, device):
        return (len(adapters), ranks[0], k_dim)
    return None


def _warm_packed_muse_glimmer_ops(groups, device, fp8_states=()):
    warm_rows = 256
    philox_specs: dict[torch.dtype, set[tuple[int, int, int]]] = {}
    warmed_fp8_quant_dtypes: set[torch.dtype] = set()
    with torch.random.fork_rng(devices=[device]), torch.inference_mode(False), torch.enable_grad():
        for owner, names in groups:
            fp8_state = _resolve_fp8_packed(owner, names)
            if fp8_state is not None:
                w_fwd = fp8_state.fp8_weight.w_fwd
                act_dtype = fp8_state.fp8_weight.act_dtype
                warmed_fp8_quant_dtypes.add(act_dtype)
                spec = _collect_philox_spec(fp8_state.adapters, w_fwd.size(1), act_dtype, device)
                if spec is not None:
                    philox_specs.setdefault(act_dtype, set()).add(spec)
                x = torch.zeros((1, warm_rows, w_fwd.size(1)), device=device, dtype=act_dtype, requires_grad=True)
                grad_inputs = (x, *_adapter_grad_params(fp8_state.adapters))
                qkv = names in (_QKV_PROJECTIONS, _QKV_GATE_PROJECTIONS)
                out = fp8_lora_linear(
                    x,
                    fp8_state.fp8_weight,
                    tuple((a.module, a.name) for a in fp8_state.adapters),
                    split_outputs=qkv,
                    frozen_tail_width=fp8_state.frozen_tail_width,
                )
                if out is not None:
                    if not qkv:
                        loss = rounded_swiglu_packed(out).sum()
                        torch.autograd.grad(loss, grad_inputs, allow_unused=True)
                    elif act_dtype in _LOW_PRECISION and _supports_fa4_direct(owner):
                        q, k, v = out[:3]
                        shape = (*x.shape[:-1], -1, owner.head_dim)
                        q4, k4 = q.view(shape), k.view(shape)
                        cos = torch.ones((1, warm_rows, owner.head_dim), device=device, dtype=act_dtype)
                        sin = torch.zeros_like(cos)
                        qn, kn = fused_weightless_rmsnorm_rope(
                            q4, k4, None, None, owner.qk_norm.eps, owner.qk_scale_factor
                        )
                        qr, kr = fused_weightless_rmsnorm_rope(
                            q4, k4, cos, sin, owner.qk_norm.eps, owner.qk_scale_factor, unsqueeze_dim=2
                        )
                        outputs = (qn, kn, qr, kr, v)
                        if len(out) == 4:
                            gate = out[3]
                            gated = fused_gated_sigmoid(qn.reshape_as(gate), gate)
                            outputs = (*outputs, gated)
                        grads = tuple(torch.ones_like(t, memory_format=torch.contiguous_format) for t in outputs)
                        torch.autograd.grad(outputs, grad_inputs, grads, allow_unused=True)
                        # Also warm ROWS=16 specialization (tokens >= 512) of fused_weightless_rmsnorm_rope.
                        q512 = torch.zeros(
                            (1, 512, q4.size(-2), owner.head_dim), device=device, dtype=act_dtype, requires_grad=True
                        )
                        k512 = torch.zeros(
                            (1, 512, k4.size(-2), owner.head_dim), device=device, dtype=act_dtype, requires_grad=True
                        )
                        cos512 = torch.ones((1, 512, owner.head_dim), device=device, dtype=act_dtype)
                        sin512 = torch.zeros_like(cos512)
                        qn5, kn5 = fused_weightless_rmsnorm_rope(
                            q512, k512, None, None, owner.qk_norm.eps, owner.qk_scale_factor
                        )
                        qr5, kr5 = fused_weightless_rmsnorm_rope(
                            q512, k512, cos512, sin512, owner.qk_norm.eps, owner.qk_scale_factor, unsqueeze_dim=2
                        )
                        torch.autograd.grad(
                            (qn5, kn5, qr5, kr5),
                            (q512, k512),
                            (q512.detach(), k512.detach(), q512.detach(), k512.detach()),
                        )
                    else:
                        loss = sum(t.sum() for t in out) if isinstance(out, tuple) else out.sum()
                        torch.autograd.grad(loss, grad_inputs, allow_unused=True)
                continue
            state = _resolve_packed_group(owner, names)
            if state is None:
                continue
            weight = state.weight
            spec = _collect_philox_spec(state.adapters, weight.size(1), weight.dtype, device)
            if spec is not None:
                philox_specs.setdefault(weight.dtype, set()).add(spec)
            x = weight.new_zeros((1, warm_rows, weight.size(1)), requires_grad=True)
            grad_inputs = (x, *_adapter_grad_params(state.adapters))
            qkv = names in (_QKV_PROJECTIONS, _QKV_GATE_PROJECTIONS)
            for inplace in (False, True):
                out = _run_packed_projection_group(state, x, split_outputs=qkv, inplace_base=inplace)
                if not qkv:
                    loss = rounded_swiglu_packed(out).sum()
                    torch.autograd.grad(loss, grad_inputs, allow_unused=True)
                elif weight.dtype in _LOW_PRECISION and _supports_fa4_direct(owner):
                    q, k, v = out[:3]
                    shape = (*x.shape[:-1], -1, owner.head_dim)
                    q4, k4 = q.view(shape), k.view(shape)
                    cos = weight.new_ones((1, warm_rows, owner.head_dim))
                    sin = weight.new_zeros((1, warm_rows, owner.head_dim))
                    qn, kn = fused_weightless_rmsnorm_rope(
                        q4, k4, None, None, owner.qk_norm.eps, owner.qk_scale_factor
                    )
                    qr, kr = fused_weightless_rmsnorm_rope(
                        q4, k4, cos, sin, owner.qk_norm.eps, owner.qk_scale_factor, unsqueeze_dim=2
                    )
                    outputs = (qn, kn, qr, kr, v)
                    if len(out) == 4:
                        gate = out[3]
                        gated = fused_gated_sigmoid(qn.reshape_as(gate), gate)
                        outputs = (*outputs, gated)
                    grads = tuple(torch.ones_like(t, memory_format=torch.contiguous_format) for t in outputs)
                    torch.autograd.grad(outputs, grad_inputs, grads, allow_unused=True)
                    if not inplace:
                        q512 = weight.new_zeros((1, 512, q4.size(-2), owner.head_dim), requires_grad=True)
                        k512 = weight.new_zeros((1, 512, k4.size(-2), owner.head_dim), requires_grad=True)
                        cos512 = weight.new_ones((1, 512, owner.head_dim))
                        sin512 = weight.new_zeros((1, 512, owner.head_dim))
                        qn5, kn5 = fused_weightless_rmsnorm_rope(
                            q512, k512, None, None, owner.qk_norm.eps, owner.qk_scale_factor
                        )
                        qr5, kr5 = fused_weightless_rmsnorm_rope(
                            q512, k512, cos512, sin512, owner.qk_norm.eps, owner.qk_scale_factor, unsqueeze_dim=2
                        )
                        torch.autograd.grad(
                            (qn5, kn5, qr5, kr5),
                            (q512, k512),
                            (q512.detach(), k512.detach(), q512.detach(), k512.detach()),
                        )
                else:
                    loss = sum(t.sum() for t in out)
                    torch.autograd.grad(loss, grad_inputs, allow_unused=True)
        seen_single: set[tuple] = set()
        for st in fp8_states:
            if not isinstance(st, _FP8SingleState):
                continue
            w_fwd = st.fp8_weight.w_fwd
            act_dtype = st.fp8_weight.act_dtype
            warmed_fp8_quant_dtypes.add(act_dtype)
            spec = _collect_philox_spec((st,), w_fwd.size(1), act_dtype, device)
            if spec is not None:
                philox_specs.setdefault(act_dtype, set()).add(spec)
            skey = (st.field, w_fwd.shape, act_dtype)
            if skey in seen_single:
                continue
            seen_single.add(skey)
            act_kind = "swiglu" if st.field == "down_proj" else ("gated_sigmoid" if st.field == "o_proj" else None)
            in_dim = 2 * w_fwd.size(1) if act_kind == "swiglu" else w_fwd.size(1)
            x = torch.zeros((1, warm_rows, in_dim), device=device, dtype=act_dtype, requires_grad=True)
            a_params = _adapter_grad_params((st,))
            if act_kind == "gated_sigmoid":
                # Warm both strided (real packed QKV+Gate view) and contiguous gate paths.
                gate_buf = torch.zeros(
                    (1, warm_rows, in_dim + 128), device=device, dtype=act_dtype, requires_grad=True
                )
                gate_strided = gate_buf[..., :in_dim]
                gate_contig = torch.zeros_like(x, requires_grad=True)
                for gate_var, gate_leaf in ((gate_strided, gate_buf), (gate_contig, gate_contig)):
                    out = fp8_lora_linear(
                        x, st.fp8_weight, ((st.module, st.name),), act_kind=act_kind, act_gate=gate_var
                    )
                    if out is not None:
                        torch.autograd.grad(out.sum(), (x, gate_leaf, *a_params), allow_unused=True)
            else:
                out = fp8_lora_linear(x, st.fp8_weight, ((st.module, st.name),), act_kind=act_kind)
                if out is not None:
                    torch.autograd.grad(out.sum(), (x, *a_params), allow_unused=True)
        for act_dtype in warmed_fp8_quant_dtypes:
            # Ensure both BLOCK=1024 (cols < 2048) and BLOCK=2048 (cols >= 2048) FP8 quant kernels are warm.
            quantize_rowwise_fp8(torch.zeros((16, 1024), device=device, dtype=act_dtype))
            quantize_rowwise_fp8(torch.zeros((16, 2048), device=device, dtype=act_dtype))
        for act_dtype, specs in philox_specs.items():
            _warm_philox_lora_specializations(device, act_dtype, specs)


def configure_muse_glimmer_lora(model, *, gradient_checkpointing: bool) -> _MuseGlimmerSelectiveRecompute | None:
    """Pack plain frozen LoRA projections on a single CUDA device and prepare optional checkpoint policies."""
    base = _find_muse_glimmer_lora(model)
    if base is None or model._compiled_call_impl is not None or base._compiled_call_impl is not None:
        return None
    if (parked := _parked_fp8.get(base)) is not None:
        parked._restore_fp8()
    if (parked := _parked_vision.get(base)) is not None:
        parked._restore_vision()
    if (parked := _parked_embedding.get(base)) is not None:
        parked._restore_embedding()
    text = base.model.language_model
    device = text.embed_tokens.weight.device
    if device.type != "cuda" or any(p.device != device or hasattr(p, "device_mesh") for p in model.parameters()):
        return None
    layers = tuple(text.layers)
    if not layers or any(type(layer) is not hf.MuseGlimmerTextDecoderLayer for layer in layers):
        return None

    free, _ = torch.cuda.mem_get_info(device)
    scratch = (
        free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) - _PROJECTION_MEMORY_MARGIN
    )
    act_dtype = layers[0].input_layernorm.weight.dtype
    fp8_ok, fp8_fast_accum = (
        supports_fp8_rowwise_scaled_mm(device, act_dtype) if muse_glimmer_fp8_base() else (False, False)
    )
    selective = gradient_checkpointing and selective_recompute_enabled()
    layer_tiers, long_layer_tiers, very_long_layer_tiers, unpacked_layer_tiers = [], [], [], []
    layer_costs = []
    fp8_states: list[_FP8PackedGroupState | _FP8SingleState] = []
    packed_groups = 0
    warm_groups = {}
    for layer in layers:
        attn, mlp = layer.self_attn, layer.mlp
        qkv = gate_up = None
        qkv_names = _QKV_GATE_PROJECTIONS
        if type(attn) is hf.MuseGlimmerTextAttention and getattr(attn.forward, "__func__", None) is _attention_forward:
            qkv = _pack_lora_projections(attn, _QKV_GATE_PROJECTIONS, scratch_bytes=scratch)
            if qkv is None:
                qkv_names = _QKV_PROJECTIONS
                qkv = _pack_lora_projections(attn, _QKV_PROJECTIONS, scratch_bytes=scratch)
        if type(mlp) is hf.MuseGlimmerTextMLP and getattr(mlp.forward, "__func__", None) is _mlp_forward:
            gate_up = _pack_lora_projections(mlp, _GATE_UP_PROJECTIONS, scratch_bytes=scratch)
        if fp8_ok:
            if qkv is not None and (st := _quantize_packed_group_fp8(attn, qkv_names, use_fast_accum=fp8_fast_accum)):
                fp8_states.append(st)
                qkv = st.fp8_weight.w_fwd
            if gate_up is not None and (
                st := _quantize_packed_group_fp8(mlp, _GATE_UP_PROJECTIONS, use_fast_accum=fp8_fast_accum)
            ):
                fp8_states.append(st)
                gate_up = st.fp8_weight.w_fwd
            if (st := _quantize_single_proj_fp8(attn, "o_proj", use_fast_accum=fp8_fast_accum)) is not None:
                fp8_states.append(st)
            if (st := _quantize_single_proj_fp8(mlp, "down_proj", use_fast_accum=fp8_fast_accum)) is not None:
                fp8_states.append(st)
        packed_groups += int(qkv is not None) + int(gate_up is not None)
        if qkv is not None:
            key = (qkv_names, qkv.dtype, qkv.shape, attn.head_dim, attn.config.num_attention_heads)
            warm_groups.setdefault(key, (attn, qkv_names))
        if gate_up is not None:
            warm_groups.setdefault((_GATE_UP_PROJECTIONS, gate_up.dtype, gate_up.shape), (mlp, _GATE_UP_PROJECTIONS))
        if selective:
            tiers = unpacked = ((), (), ())
            long_tiers = very_long_tiers = ((), (), (), (), (), ())
            if type(attn) is hf.MuseGlimmerTextAttention and type(mlp) is hf.MuseGlimmerTextMLP:
                tiers = _projection_tiers(layer, qkv, gate_up)
                long_tiers = _long_projection_tiers(layer, qkv, gate_up, fa4_first=False)
                very_long_tiers = _long_projection_tiers(layer, qkv, gate_up, fa4_first=True)
                unpacked = _projection_tiers(layer, None, None) if qkv is not None or gate_up is not None else tiers
            layer_tiers.append(tiers)
            long_layer_tiers.append(long_tiers)
            very_long_layer_tiers.append(very_long_tiers)
            unpacked_layer_tiers.append(unpacked)
            layer_costs.append(_full_layer_memory_cost(layer, qkv, gate_up) if fused_glu_enabled() else None)
    if packed_groups or fp8_states:
        _warm_packed_muse_glimmer_ops(warm_groups.values(), device, fp8_states=fp8_states)
        logger.info(
            "Packed %d of %d Muse Glimmer projection groups (%d rowwise FP8 frozen base tensors).",
            packed_groups,
            2 * len(layers),
            len(fp8_states),
        )
    return _recompute_callback(
        layers,
        layer_tiers,
        device,
        _parkable_vision(model, base),
        embedding=_parkable_embedding(model, base),
        text_model=text,
        fp8_owner=base,
        fp8_states=fp8_states,
        unpacked_layer_tiers=unpacked_layer_tiers if packed_groups else None,
        long_layer_tiers=long_layer_tiers,
        very_long_layer_tiers=very_long_layer_tiers,
        layer_costs=tuple(layer_costs),
    )


def _recompute_callback(
    layers, layer_tiers, device, vision, embedding=None, **planner_kwargs
) -> _MuseGlimmerSelectiveRecompute | None:
    """The selective planner; with no tier to plan (checkpointing off, reentrant or offloaded, or nothing eligible) a
    callback that only parks the frozen media weights on text-only steps, input embedding, or FP8 base weights; ``None``
    when none applies."""
    if any(weights for tiers in layer_tiers for weights in tiers):
        return _MuseGlimmerSelectiveRecompute(
            layers, layer_tiers, device, vision=vision, embedding=embedding, **planner_kwargs
        )
    parks_vision = vision is not None and muse_glimmer_park_vision()
    has_fp8 = bool(planner_kwargs.get("fp8_states"))
    if not parks_vision and (embedding is None or not muse_glimmer_park_embedding()) and not has_fp8:
        return None
    return _MuseGlimmerSelectiveRecompute(
        layers,
        layer_tiers,
        device,
        vision=vision,
        embedding=embedding,
        text_model=planner_kwargs.get("text_model"),
        fp8_owner=planner_kwargs.get("fp8_owner"),
        fp8_states=planner_kwargs.get("fp8_states", ()),
        plan=False,
    )


def find_frozen_muse_glimmer(model) -> MuseGlimmerForConditionalGeneration | None:
    base = _find_muse_glimmer_lora(model)
    if base is None:
        return None
    head = base.lm_head
    if type(head) is not nn.Linear or head.bias is not None or head.weight.requires_grad:
        return None
    if (
        getattr(head.forward, "__func__", None) is not _LINEAR_FORWARD
        or not supports_frozen_bf16_softcap_ce(head.weight)
        or base.loss_function is not ForCausalLMLoss
        or head.out_features != base.config.text_config.vocab_size
        or base.config.output_hidden_states
        or base.config.output_attentions
        or not base.config.return_dict
    ):
        return None
    transform = MuseHeadTransform.transform(base.config)
    if not transform.softcap or transform.softcap < 0 or transform.logit_scale is None:
        return None
    return base if math.isfinite(transform.softcap) and math.isfinite(transform.logit_scale) else None


def _frozen_ce(
    base,
    hidden,
    targets,
    weight,
    num_items_in_batch=None,
    *,
    unit_grad_out: bool = False,
    kept_indices_cpu: torch.Tensor | None = None,
    kept_targets_cpu: torch.Tensor | None = None,
    targets_validated: bool = False,
    return_correct_count: bool = False,
):
    transform = MuseHeadTransform.transform(base.config)
    return fused_chunked_softcap_cross_entropy(
        hidden,
        weight,
        targets,
        softcap=transform.softcap,
        logit_scale=transform.logit_scale,
        chunk_size=2048,
        reduction="mean" if num_items_in_batch is None else "sum",
        num_items_in_batch=num_items_in_batch,
        return_entropy=True,
        unit_grad_out=unit_grad_out,
        kept_indices_cpu=kept_indices_cpu,
        kept_targets_cpu=kept_targets_cpu,
        targets_validated=targets_validated,
        return_correct_count=return_correct_count,
    )


def _frozen_head_forward(base, *, labels, unit_grad_out, num_items_in_batch=None, return_dict=None, **inputs):
    hidden = base.model(**inputs, return_dict=True).last_hidden_state
    shifted = F.pad(labels[:, 1:], (0, 1), value=LABEL_IGNORE_INDEX)
    kept_cpu = kept_targets_cpu = None
    targets_validated = False
    cpu_memo = getattr(labels, "_halo_cpu_labels", None)
    if cpu_memo is not None and cpu_memo[0] == labels._version:
        cpu_shifted = F.pad(cpu_memo[1][:, 1:], (0, 1), value=LABEL_IGNORE_INDEX).reshape(-1)
        kept_cpu = (cpu_shifted != LABEL_IGNORE_INDEX).nonzero().squeeze(1)
        if kept_cpu.numel() > 0:
            kept_targets_cpu = cpu_shifted.index_select(0, kept_cpu)
            vocab = base.lm_head.weight.size(0)
            targets_validated = int(kept_targets_cpu.min().item()) >= 0 and int(kept_targets_cpu.max().item()) < vocab
        else:
            kept_targets_cpu = cpu_shifted[:0]
            targets_validated = True
    loss, correct_tokens, entropy_sum = _frozen_ce(
        base,
        hidden,
        shifted,
        base.lm_head.weight,
        num_items_in_batch,
        unit_grad_out=unit_grad_out,
        kept_indices_cpu=kept_cpu,
        kept_targets_cpu=kept_targets_cpu,
        targets_validated=targets_validated,
        return_correct_count=True,
    )
    return MuseGlimmerLoss(loss, correct_tokens, entropy_sum)


@contextmanager
def muse_glimmer_loss_forward(
    model,
    inputs,
    num_items_in_batch,
    *,
    model_accepts_loss_kwargs: bool = True,
    unit_grad_out: bool = False,
    fixed_num_items_in_batch: int | None = None,
):
    """Use PEFT's normal call with a scoped loss-only Glimmer forward on eligible batches."""
    module = find_frozen_muse_glimmer(model)
    labels, ids = inputs.get("labels"), inputs.get("input_ids")
    if (
        module is None
        or (num_items_in_batch is not None and not model_accepts_loss_kwargs)
        or not model.training
        or not torch.is_grad_enabled()
        or inputs.keys() - _TEXT_INPUTS - _VARLEN_INPUTS - _MEDIA_INPUTS
        or any(inputs.get(key) is not None for key in _MEDIA_INPUTS)
        or not torch.is_tensor(labels)
        or not torch.is_tensor(ids)
        or labels.ndim != 2
        or labels.dtype != torch.long
        or labels.shape != ids.shape
        or any(inputs[key].numel() != 2 for key in ("cu_seq_lens_q", "cu_seq_lens_k") if key in inputs)
        or not _no_position_restarts(inputs.get("position_ids"), ids.size(0))
        or any(map(has_module_call_hooks, (model, model.base_model, module, module.lm_head)))
    ):
        yield
        return
    if fixed_num_items_in_batch is not None:

        def _fixed_forward(base, *, labels, unit_grad_out, num_items_in_batch=None, return_dict=None, **kw):
            return _frozen_head_forward(
                base,
                labels=labels,
                unit_grad_out=unit_grad_out,
                num_items_in_batch=fixed_num_items_in_batch,
                return_dict=return_dict,
                **kw,
            )

        module.forward = partial(_fixed_forward, module, unit_grad_out=unit_grad_out)
    else:
        module.forward = partial(_frozen_head_forward, module, unit_grad_out=unit_grad_out)
    try:
        yield
    finally:
        del module.forward


def runs_fa4_varlen_per_segment(device) -> bool:
    """Whether the direct path on ``device`` runs a varlen batch of several segments one segment at a time
    (:func:`_uses_fa4_per_segment`): SM120 only."""
    return torch.cuda.get_device_capability(device) == (12, 0)


def _warm_frozen_muse_glimmer_loss(model):
    if (base := find_frozen_muse_glimmer(model)) is not None:
        weight = base.lm_head.weight
        hidden = weight.new_zeros((1, weight.size(1)), requires_grad=True)
        targets = torch.zeros(1, device=weight.device, dtype=torch.long)
        for unit_grad_out in (False, True):
            for num_items in (None, 1):
                loss, _, _ = _frozen_ce(
                    base,
                    hidden,
                    targets,
                    weight,
                    num_items_in_batch=num_items,
                    unit_grad_out=unit_grad_out,
                    return_correct_count=True,
                )
                torch.autograd.grad(loss, hidden)


def _warm_muse_glimmer_rope(layer, device, dtype):
    config = layer.config
    dim = config.head_dim
    for unsqueeze_dim in (1, 2):
        q = torch.zeros((1, 4, config.num_attention_heads, dim), device=device, dtype=dtype)
        k = torch.zeros((1, 4, config.num_key_value_heads, dim), device=device, dtype=dtype)
        if unsqueeze_dim == 1:
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        cos = torch.ones((1, 4, dim), device=device, dtype=dtype)
        sin = torch.zeros_like(cos)
        values = (q.requires_grad_(), k.requires_grad_())
        rotated = fused_rotary_pos_emb(*values, cos, sin, unsqueeze_dim=unsqueeze_dim)
        torch.autograd.grad(rotated, values, (q.detach(), k.detach()))


def _warm_muse_glimmer_ops(model):
    layer = next((m for m in model.modules() if type(m) is hf.MuseGlimmerTextDecoderLayer), None)
    if layer is None:
        return
    pre_ff = layer.pre_feedforward_layernorm
    weight = pre_ff.weight.detach()
    if type(weight) is torch.Tensor and weight.is_cuda:
        if hf.apply_rotary_pos_emb is _rotary_forward:
            _warm_muse_glimmer_rope(layer, weight.device, weight.dtype)
        x = weight.new_zeros((1, weight.numel()), requires_grad=True)
        for trainable in (False, True):
            w = torch.zeros_like(weight, requires_grad=trainable)
            y = fused_residual_centered_rmsnorm(x, x.detach(), w, pre_ff.eps)
            inputs = (x, w) if trainable else (x,)
            torch.autograd.grad(y, inputs, (x.detach(), x.detach()), retain_graph=True)
            torch.autograd.grad(y[1], inputs, x.detach())
        post_attn = layer.post_attention_layernorm
        if type(post_attn) is hf.MuseGlimmerTextCenteredRMSNorm:
            w1 = torch.zeros_like(weight)
            w2 = torch.zeros_like(weight)
            ys = fused_sandwich_centered_rmsnorm(x, x.detach(), w1, post_attn.eps, w2, pre_ff.eps)
            torch.autograd.grad(ys, (x,), (x.detach(), x.detach()), retain_graph=True)
            torch.autograd.grad(ys[1], (x,), x.detach())
    seen_norms: set[tuple[torch.dtype, int, float]] = set()
    for norm in layer.modules():
        if type(norm) is not hf.MuseGlimmerTextCenteredRMSNorm:
            continue
        w = norm.weight.detach()
        if type(w) is not torch.Tensor or not w.is_cuda:
            continue
        key = (w.dtype, w.numel(), float(norm.eps))
        if key in seen_norms:
            continue
        seen_norms.add(key)
        x = torch.zeros((1, w.numel()), device=w.device, dtype=w.dtype, requires_grad=True)
        w_local = torch.zeros_like(w)
        torch.autograd.grad(fused_centered_rmsnorm(x, w_local, norm.eps), x, x.detach())
        w_grad = torch.zeros_like(w, requires_grad=True)
        torch.autograd.grad(fused_centered_rmsnorm(x, w_grad, norm.eps), (x, w_grad), x.detach())
    post_ff = layer.post_feedforward_layernorm
    if (
        type(post_ff) is hf.MuseGlimmerTextCenteredRMSNorm
        and type(w := post_ff.weight.detach()) is torch.Tensor
        and w.is_cuda
    ):
        x = w.new_zeros((1, w.numel()), requires_grad=True)
        res = w.new_zeros((1, w.numel()), requires_grad=True)
        torch.autograd.grad(fused_centered_rmsnorm(x, w, post_ff.eps, residual=res), (x, res), x.detach())
        fused_centered_rmsnorm(x.detach(), w, post_ff.eps, residual=res.detach())
    attn = layer.self_attn
    if type(weight) is torch.Tensor and weight.is_cuda and type(attn) is hf.MuseGlimmerTextAttention:
        q_dim = attn.head_dim
        heads, kv_heads = attn.config.num_attention_heads, attn.config.num_key_value_heads
        g_width = heads * q_dim
        g_in = torch.zeros((1, 4, g_width), device=weight.device, dtype=weight.dtype, requires_grad=True)
        g_gate = torch.zeros_like(g_in, requires_grad=True)
        torch.autograd.grad(fused_gated_sigmoid(g_in, g_gate), (g_in, g_gate), g_in.detach())
        g_buf = torch.zeros((1, 4, g_width + 128), device=weight.device, dtype=weight.dtype, requires_grad=True)
        torch.autograd.grad(fused_gated_sigmoid(g_in, g_buf[..., :g_width]), (g_in, g_buf), g_in.detach())
        if attn.config._attn_implementation == "flash_attention_4" and weight.dtype in _LOW_PRECISION:
            supports_fa4_saved_fwd(weight.device, weight.dtype, heads=heads, kv_heads=kv_heads, head_dim=q_dim)
    w = layer.mlp.gate_proj.weight.detach()
    if type(w) is torch.Tensor and w.is_cuda:
        act_dtype = w.dtype if w.dtype in _LOW_PRECISION else torch.bfloat16
        inter = layer.mlp.intermediate_size
        x = torch.zeros((1, inter), device=w.device, dtype=act_dtype, requires_grad=True)
        torch.autograd.grad(rounded_swiglu(x, x), x, x.detach())
        xp = torch.zeros((1, 2 * inter), device=w.device, dtype=act_dtype, requires_grad=True)
        torch.autograd.grad(rounded_swiglu_packed(xp), xp, x.detach())


register_kernel_warmup(_warm_frozen_muse_glimmer_loss)
