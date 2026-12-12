"""Decoder operations and the frozen-head loss for Muse Glimmer."""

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
from transformers.models.muse_glimmer import modeling_muse_glimmer as hf
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration
from transformers.utils.deprecation import deprecate_kwarg

from halo.env import (
    env_flag,
    lora_fused_philox_dropout,
    muse_glimmer_activation_offload,
    muse_glimmer_device_reserve_bytes,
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
from halo.kernels.centered_rmsnorm import (
    fused_centered_rmsnorm,
    fused_residual_centered_rmsnorm,
    fused_sandwich_centered_rmsnorm,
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
    packed_lora_linear,
    peft_lora_forward,
)
from halo.kernels.lora_philox import supports_philox_lora
from halo.kernels.rounded_swiglu import rounded_swiglu, rounded_swiglu_packed
from halo.models.activation_offload import BoundaryOffloader, TensorOffloader
from halo.models.attention.fa4_entry_points import fa4_varlen_fwd, replay_fa4_fwd, supports_fa4_saved_fwd
from halo.models.attention.selection import flash_attention_deterministic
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


def _frozen_linear_weight(projection) -> nn.Parameter | None:
    base = projection.base_layer if type(projection) is LoraLinear else projection
    if (
        type(base) is nn.Linear
        and getattr(base.forward, "__func__", None) is _LINEAR_FORWARD
        and "forward" not in vars(base)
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
    flash_kwargs = {"softmax_scale": self.scaling, "causal": causal, "deterministic": deterministic}
    window = self.sliding_window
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
        return self.o_proj(fused_gated_sigmoid(output, gate)), weights

    hidden_shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    query, key, value = (state.view(hidden_shape).transpose(1, 2) for state in qkv)
    query = self.qk_norm(query) * self.qk_scale_factor
    key = self.qk_norm(key)
    if position_embeddings is not None:
        query, key = hf.apply_rotary_pos_emb(query, key, *position_embeddings)
    attention = hf.ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, hf.eager_attention_forward)
    output, weights = attention(
        self,
        query,
        key,
        value,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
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
        unpacked_layer_tiers=None,
        long_layer_tiers=None,
        very_long_layer_tiers=None,
        layer_costs=(),
        vision=None,
        embedding=None,
        plan=True,
    ):
        self._layers = layers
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
        self._logged_shapes.clear()
        self._offloader.close()
        self._offloader = BoundaryOffloader(self._device)
        self._tensor_offloader.close()
        self._tensor_offloader = TensorOffloader(self._device)
        self._param_storage_ptrs = frozenset()
        self._offload_min_tokens = muse_glimmer_offload_settings().min_tokens
        self._device_reserve = muse_glimmer_device_reserve_bytes()
        self._long_device_reserve = muse_glimmer_long_device_reserve_bytes()
        # After accelerate's prepare, which can move the whole model back to the device.
        self._park_vision()
        self._park_embedding()

    def on_step_end(self, args, state, control, **kwargs):
        self._tensor_offloader.drain_inflight()
        if not (self._stock_starts or self._planned):
            return
        # Efficiency metrics reset the CUDA high-water marks at the next step's start.
        peak = torch.cuda.max_memory_allocated(self._device)
        reserved_peak = torch.cuda.max_memory_reserved(self._device)
        for key, (cap, peak_before, reserved_before) in self._planned.items():
            # Only a mark this step raised is its own. Past the cap, the plan under-priced what it saved.
            excess = max(peak - max(cap, peak_before), reserved_peak - max(cap, reserved_before))
            if excess > 0:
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

    def on_train_end(self, args, state, control, **kwargs):
        self._restore_vision()
        self._restore_embedding()
        self._offloader.close()
        self._tensor_offloader.close()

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
        self._baselines.clear()
        self._stock_starts.clear()
        self._planned.clear()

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
        self._baselines.clear()
        self._stock_starts.clear()
        self._planned.clear()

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
        num_layers = len(self._layers)
        if 2048 < tokens <= 4096:
            count = max(0, num_layers - 2)
            self._tensor_offloader.preallocate(count, gate_up_bytes)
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
        num_layers = len(self._layers)

        if not self._param_storage_ptrs:
            self._param_storage_ptrs = frozenset(
                p.untyped_storage().data_ptr() for layer in self._layers for p in layer.parameters()
            )
        # Medium context (e.g. 4096): selectively offload gate_up + swiglu_out on early bypassed layers so all 52
        # layers bypass recompute with 0ms PCIe stall (D2H < layer fwd compute).
        if can_bypass and self._layer_costs and 2048 < tokens <= 4096:
            total_full = sum(tokens * c.bytes_per_token + c.fixed_bytes for c in self._layer_costs if c is not None)
            if total_full > budget:
                per_layer_offload = gate_up_bytes + swiglu_bytes
                staging = 3 * per_layer_offload
                # Credit slightly below the 1.15x cost multiplier so GPU peak stays comfortably inside cap.
                credit_per_layer = (110 * per_layer_offload) // 100
                needed_layers = (total_full - (budget - staging) + credit_per_layer - 1) // credit_per_layer
                max_by_host = host_avail // (per_layer_offload + (4 << 20))
                n_offload = min(max(0, needed_layers), num_layers - 2, max_by_host)
                if n_offload > 0 and budget > staging:
                    min_bytes = max(64 << 20, swiglu_bytes - (8 << 20))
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
    def for_batch(self, inputs, step: int):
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
            if offload is not None:
                install_layer_selective_recompute(
                    self._layers,
                    self.policy_for_layer,
                    offload_hooks_for_tokens=self.offload_hooks_for_tokens,
                    tensor_offload_for_layer=self.tensor_offload_for_layer,
                )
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

            budget, cap = self._available_budget(allocated, baseline, tokens)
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
            if offload is None:
                install_layer_selective_recompute(
                    self._layers,
                    self.policy_for_layer,
                    offload_hooks_for_tokens=self.offload_hooks_for_tokens,
                    tensor_offload_for_layer=self.tensor_offload_for_layer,
                )
            planned = self._planned.setdefault(
                baseline_key,
                [cap, torch.cuda.max_memory_allocated(self._device), torch.cuda.max_memory_reserved(self._device)],
            )
            planned[0] = max(planned[0], cap)
            previous, self._selected = self._selected, (tokens, policies)
            previous_t_batch, self._tensor_offload_batch = self._tensor_offload_batch, (tokens, t_batch)
            try:
                yield
            finally:
                self._selected = previous
                self._tensor_offload_batch = previous_t_batch
        finally:
            _rope_cache_local.standard = prev_rope
            self._offload_batch = previous_batch
            if offload is not None:
                offload.close()

    def _available_budget(self, allocated, baseline, tokens):
        """The bytes a plan may save, and the device cap it plans under: the device less a fixed reserve, a larger one
        from the long-tier token count on."""
        free, total = torch.cuda.mem_get_info(self._device)
        reserve = self._device_reserve
        if tokens >= self._long_tier_tokens:
            reserve = max(reserve, self._long_device_reserve)
        cap = min(total - reserve, free + torch.cuda.memory_reserved(self._device))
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
    rows = torch.empty((flat_cpu.numel(), table.size(1)), dtype=table.dtype, pin_memory=table.is_pinned())
    torch.index_select(table, 0, flat_cpu, out=rows)
    hidden = rows.to(input_ids.device, non_blocking=True).view(*input_ids.shape, table.size(1))
    return module.embed_norm(hidden)


def _full_layer_memory_cost(layer, qkv, gate_up) -> LayerMemoryCost | None:
    """Price the saved tensors of a packed, frozen-base FA4 decoder layer."""
    attn, mlp = layer.self_attn, layer.mlp
    norms = (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.post_feedforward_layernorm,
    )
    if (
        qkv is None
        or gate_up is None
        or qkv.dtype not in _LOW_PRECISION
        or gate_up.dtype != qkv.dtype
        or not _supports_fa4_direct(attn)
        or not _supports_fused_silu(mlp.act_fn)
        or not all(
            _supports_fused_norm(n) and not n.weight.requires_grad and n.weight.dtype == qkv.dtype for n in norms
        )
        or _frozen_linear_weight(attn.gate_proj) is None
        or has_module_call_hooks(layer)
        or has_attention_dropout(layer)
    ):
        return None

    element_size = qkv.element_size()
    rank_output_bytes = packed_a_bytes = dropout_bytes = 0
    known_dropouts: set[nn.Module] = set()
    for owner, names, packed in (
        (attn, _QKV_PROJECTIONS, True),
        (mlp, _GATE_UP_PROJECTIONS, True),
        (attn, ("o_proj",), False),
        (mlp, ("down_proj",), False),
    ):
        if (adapters := _projection_adapters(owner, names)) is None:
            return None
        for module, name, base in adapters:
            a, b = module.lora_A[name], module.lora_B[name]
            if a.weight.dtype != qkv.dtype or b.weight.dtype != qkv.dtype or base.dtype != qkv.dtype:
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
    # When gate_proj is packed into QKV+Gate, gate is a strided view inside the packed allocation rather than a
    # separate tensor (qkv.size(0) already includes the gate width).
    gate_packed = qkv.size(0) == q + 2 * k + q
    attention = qkv.size(0) + q + k + (2 if gate_packed else 3) * q + rotary
    # Count the input boundary, two LoRA inputs, O/down outputs, and the pre-MLP residual.
    hidden = 6 * layer.hidden_size
    mlp_activations = gate_up.size(0) + mlp.intermediate_size
    row_stats = (2 * heads + kv_heads + 4) * torch.float32.itemsize
    activations = (attention + hidden + mlp_activations) * element_size + row_stats + rank_output_bytes + dropout_bytes
    return LayerMemoryCost((115 * activations + 99) // 100, (115 * packed_a_bytes + 99) // 100)


def _fa4_nope_rule(layer, qkv) -> SavedOpRule | None:
    attn = layer.self_attn
    if (
        qkv is None
        or qkv.dtype not in _LOW_PRECISION
        or attn.sliding_window is not None
        or attn.config.layer_rope_theta[attn.layer_idx]
        or attn.attention_dropout != 0.0
        or not _supports_fa4_direct(attn)
    ):
        return None
    heads, kv_heads = attn.config.num_attention_heads, attn.config.num_key_value_heads
    if not supports_fa4_saved_fwd(qkv.device, qkv.dtype, heads=heads, kv_heads=kv_heads, head_dim=attn.head_dim):
        return None
    bytes_per_token = heads * (attn.head_dim * qkv.element_size() + torch.float32.itemsize)
    return SavedOpRule(torch.ops.halo.fa4_varlen_fwd.default, attn.layer_idx, bytes_per_token)


def _fa4_rope_rule(layer, qkv) -> SavedOpRule | None:
    if not muse_glimmer_rope_fa4_save():
        return None
    attn = layer.self_attn
    if (
        qkv is None
        or qkv.dtype not in _LOW_PRECISION
        or (attn.sliding_window is None and not attn.config.layer_rope_theta[attn.layer_idx])
        or attn.attention_dropout != 0.0
        or not _supports_fa4_direct(attn)
    ):
        return None
    heads, kv_heads = attn.config.num_attention_heads, attn.config.num_key_value_heads
    if not supports_fa4_saved_fwd(qkv.device, qkv.dtype, heads=heads, kv_heads=kv_heads, head_dim=attn.head_dim):
        return None
    bytes_per_token = heads * (attn.head_dim * qkv.element_size() + torch.float32.itemsize)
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


def _warm_packed_muse_glimmer_ops(groups, device):
    with torch.random.fork_rng(devices=[device]), torch.inference_mode(False), torch.enable_grad():
        for owner, names in groups:
            state = _resolve_packed_group(owner, names)
            if state is None:
                continue
            weight = state.weight
            x = weight.new_zeros((1, 4, weight.size(1)), requires_grad=True)
            qkv = names in (_QKV_PROJECTIONS, _QKV_GATE_PROJECTIONS)
            for inplace in (False, True):
                out = _run_packed_projection_group(state, x, split_outputs=qkv, inplace_base=inplace)
                if not qkv:
                    loss = rounded_swiglu_packed(out).sum()
                    torch.autograd.grad(loss, x)
                elif weight.dtype in _LOW_PRECISION and _supports_fa4_direct(owner):
                    q, k, v = out[:3]
                    shape = (*x.shape[:-1], -1, owner.head_dim)
                    q4, k4 = q.view(shape), k.view(shape)
                    cos = weight.new_ones((1, 4, owner.head_dim))
                    sin = weight.new_zeros((1, 4, owner.head_dim))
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
                    torch.autograd.grad(outputs, x, grads)
                else:
                    loss = sum(t.sum() for t in out)
                    torch.autograd.grad(loss, x)


def configure_muse_glimmer_lora(model, *, gradient_checkpointing: bool) -> _MuseGlimmerSelectiveRecompute | None:
    """Pack plain frozen LoRA projections on a single CUDA device and prepare optional checkpoint policies."""
    base = _find_muse_glimmer_lora(model)
    if base is None or model._compiled_call_impl is not None or base._compiled_call_impl is not None:
        return None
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
    selective = gradient_checkpointing and selective_recompute_enabled()
    layer_tiers, long_layer_tiers, very_long_layer_tiers, unpacked_layer_tiers = [], [], [], []
    layer_costs = []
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
    if packed_groups:
        _warm_packed_muse_glimmer_ops(warm_groups.values(), device)
        logger.info(f"Packed {packed_groups} of {2 * len(layers)} Muse Glimmer projection groups.")
    return _recompute_callback(
        layers,
        layer_tiers,
        device,
        _parkable_vision(model, base),
        embedding=_parkable_embedding(model, base),
        unpacked_layer_tiers=unpacked_layer_tiers if packed_groups else None,
        long_layer_tiers=long_layer_tiers,
        very_long_layer_tiers=very_long_layer_tiers,
        layer_costs=tuple(layer_costs),
    )


def _recompute_callback(
    layers, layer_tiers, device, vision, embedding=None, **planner_kwargs
) -> _MuseGlimmerSelectiveRecompute | None:
    """The selective planner; with no tier to plan (checkpointing off, reentrant or offloaded, or nothing eligible) a
    callback that only parks the frozen media weights on text-only steps and the input embedding; ``None`` when
    neither applies."""
    if any(weights for tiers in layer_tiers for weights in tiers):
        return _MuseGlimmerSelectiveRecompute(
            layers, layer_tiers, device, vision=vision, embedding=embedding, **planner_kwargs
        )
    parks_vision = vision is not None and muse_glimmer_park_vision()
    if not parks_vision and (embedding is None or not muse_glimmer_park_embedding()):
        return None
    return _MuseGlimmerSelectiveRecompute(layers, layer_tiers, device, vision=vision, embedding=embedding, plan=False)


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


def _frozen_ce(base, hidden, targets, weight, num_items_in_batch=None, *, unit_grad_out: bool = False):
    transform = MuseHeadTransform.transform(base.config)
    return fused_chunked_softcap_cross_entropy(
        hidden,
        weight,
        targets,
        softcap=transform.softcap,
        logit_scale=transform.logit_scale,
        chunk_size=1280,
        reduction="mean" if num_items_in_batch is None else "sum",
        num_items_in_batch=num_items_in_batch,
        return_entropy=True,
        unit_grad_out=unit_grad_out,
    )


def _frozen_head_forward(base, *, labels, unit_grad_out, num_items_in_batch=None, return_dict=None, **inputs):
    hidden = base.model(**inputs, return_dict=True).last_hidden_state
    shifted = F.pad(labels[:, 1:], (0, 1), value=LABEL_IGNORE_INDEX)
    loss, predicted, entropy_sum = _frozen_ce(
        base, hidden, shifted, base.lm_head.weight, num_items_in_batch, unit_grad_out=unit_grad_out
    )
    return MuseGlimmerLoss(loss, (predicted == shifted).sum(), entropy_sum)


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
            loss, _, _ = _frozen_ce(base, hidden, targets, weight, unit_grad_out=unit_grad_out)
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
        x = w.new_zeros((1, w.numel()))
        fused_centered_rmsnorm(x, w, post_ff.eps, residual=x)
    attn = layer.self_attn
    if type(weight) is torch.Tensor and weight.is_cuda and type(attn) is hf.MuseGlimmerTextAttention:
        q_dim = attn.head_dim
        heads, kv_heads = attn.config.num_attention_heads, attn.config.num_key_value_heads
        g_in = torch.zeros((1, 4, heads * q_dim), device=weight.device, dtype=weight.dtype, requires_grad=True)
        g_gate = torch.zeros_like(g_in, requires_grad=True)
        torch.autograd.grad(fused_gated_sigmoid(g_in, g_gate), (g_in, g_gate), g_in.detach())
        if attn.config._attn_implementation == "flash_attention_4" and weight.dtype in _LOW_PRECISION:
            supports_fa4_saved_fwd(weight.device, weight.dtype, heads=heads, kv_heads=kv_heads, head_dim=q_dim)
    w = layer.mlp.gate_proj.weight.detach()
    if type(w) is torch.Tensor and w.is_cuda:
        act_dtype = w.dtype if w.dtype in _LOW_PRECISION else torch.bfloat16
        x = torch.zeros((1, layer.mlp.intermediate_size), device=w.device, dtype=act_dtype, requires_grad=True)
        torch.autograd.grad(rounded_swiglu(x, x), x, x.detach())


register_kernel_warmup(_warm_frozen_muse_glimmer_loss)
