"""Budget and cache selective checkpoint policies for frozen decoder projections."""

import functools
import inspect
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from functools import partial, wraps
from itertools import chain
from math import inf
from typing import NamedTuple

import torch
from torch import nn
from torch._ops import _len_torch_dispatch_stack_pre_dispatch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

from halo.kernels.fp8_frozen_lora import fp8_frozen_mm, fp8_packed_lora_projection
from halo.kernels.lora_addmm import packed_lora_projection, register_frozen_mm_saved_probe
from halo.models.gradient_checkpointing import _declares_non_reentrant, active_recompute_scope, in_backward_pass

_MM = torch.ops.aten.mm.default
# The packed GEMM plus its LoRA adds as one op; its frozen weight is args[1], untransposed.
_PACKED_LORA_PROJECTION = packed_lora_projection._opoverload
_FP8_FROZEN_MM = fp8_frozen_mm._opoverload
_FP8_PACKED_LORA_PROJECTION = fp8_packed_lora_projection._opoverload

SKIP_CHECKPOINT = object()


def _frozen_mm_policy(
    saved: frozenset[tuple[int, int, int]], saved_ops: tuple[tuple[object, Callable], ...] = ()
) -> Callable:
    def policy(_ctx, op, *args, **kwargs):
        if (
            op is _MM
            and not (weight := args[1]).requires_grad
            and type(weight) is torch.Tensor
            and (weight.data_ptr(), *weight.shape) in saved
        ):
            return CheckpointPolicy.MUST_SAVE
        if (
            op in (_PACKED_LORA_PROJECTION, _FP8_FROZEN_MM, _FP8_PACKED_LORA_PROJECTION)
            and not (weight := args[1]).requires_grad
            and type(weight) is torch.Tensor
            and (weight.data_ptr(), weight.size(1), weight.size(0)) in saved
        ):
            return CheckpointPolicy.MUST_SAVE
        for target_op, matcher in saved_ops:
            if op is target_op and matcher(args, kwargs):
                return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return policy


def build_frozen_mm_policy(
    weights: Iterable[torch.Tensor], saved_ops: Iterable[tuple[object, Callable]] = ()
) -> Callable:
    """Save only GEMMs against these frozen linear weights (bare, or as a packed LoRA projection) and any matched
    custom ops."""
    return _frozen_mm_policy(frozenset((w.data_ptr(), w.size(1), w.size(0)) for w in weights), tuple(saved_ops))


class _OffloadingSelectiveFwdContext:
    """Wrap a SAC caching dispatch mode to offload large saved tensors right after layer forward exits."""

    def __init__(self, mode, offload_batch, layer_idx: int, records: list):
        self._mode = mode
        self._batch = offload_batch
        self._layer_idx = layer_idx
        self._records = records

    def __enter__(self):
        return self._mode.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        res = self._mode.__exit__(exc_type, exc_val, exc_tb)
        if exc_type is None and self._batch is not None:
            self._batch.offload_sac_storage(self._layer_idx, self._mode.storage, self._records)
        return res


class _OffloadingSelectiveBwdContext:
    """Wrap a SAC cached dispatch mode to restore this layer's offloaded tensors and prefetch layer ``idx - 1``."""

    def __init__(self, mode, offload_batch, layer_idx: int, records: list):
        self._mode = mode
        self._batch = offload_batch
        self._layer_idx = layer_idx
        self._records = records

    def __enter__(self):
        if self._batch is not None:
            self._batch.restore_sac_storage(self._layer_idx, self._records)
            self._batch.prefetch_layer(self._layer_idx - 1)
        return self._mode.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._mode.__exit__(exc_type, exc_val, exc_tb)


def _selective_checkpoint_contexts(policy: Callable, offload_batch=None, layer_idx: int = -1):
    contexts = create_selective_checkpoint_contexts(policy)
    for mode in contexts:
        mode._halo_frozen_mm_policy = True
        mode._halo_policy_fn = policy
    if offload_batch is None or layer_idx < 0:
        return contexts
    records: list = []
    return (
        _OffloadingSelectiveFwdContext(contexts[0], offload_batch, layer_idx, records),
        _OffloadingSelectiveBwdContext(contexts[1], offload_batch, layer_idx, records),
    )


def _active_selective_dispatch_mode() -> TorchDispatchMode | None:
    if torch._C._len_torch_dispatch_stack() == 1 and not _len_torch_dispatch_stack_pre_dispatch():
        mode = torch._C._get_dispatch_stack_at(0)
        if getattr(mode, "_halo_frozen_mm_policy", False):
            return mode
    return None


def is_op_saved_by_active_policy(op, *args, **kwargs) -> bool:
    """Whether the active selective-checkpoint policy caches this op's output."""
    mode = _active_selective_dispatch_mode()
    policy = getattr(mode, "_halo_policy_fn", None) if mode is not None else None
    return policy is not None and policy(None, op, *args, **kwargs) is CheckpointPolicy.MUST_SAVE


def is_frozen_mm_saved(weight: torch.Tensor) -> bool:
    """Return whether dispatch may retain the frozen GEMM output."""
    if not (torch._C._len_torch_dispatch_stack() or _len_torch_dispatch_stack_pre_dispatch()):
        return False
    return _active_selective_dispatch_mode() is None or is_op_saved_by_active_policy(_MM, None, weight.t())


register_frozen_mm_saved_probe(is_frozen_mm_saved)


@contextmanager
def suspend_selective_checkpoint_dispatch():
    """Let an opaque, recomputed kernel run outside Halo's GEMM cache in both passes."""
    mode = _active_selective_dispatch_mode()
    if mode is None:
        yield
        return
    mode.__exit__(None, None, None)
    try:
        yield
    finally:
        TorchDispatchMode.__enter__(mode)


def _selective_checkpoint_func(
    inner: Callable,
    policy_for_tokens: Callable[[int], Callable | None],
    offload_hooks_for_tokens: Callable[[int], object | None] | None = None,
    tensor_offload_for_tokens: Callable[[int], tuple[object, int] | None] | None = None,
) -> Callable:
    @functools.wraps(inner)
    def selective(function, *args, **kwargs):
        if (
            not torch.compiler.is_compiling()
            and torch.is_grad_enabled()
            and "context_fn" not in kwargs
            and not kwargs.get("debug", False)
        ):
            hidden = args[0] if args else kwargs.get("hidden_states")
            if hidden is None and isinstance(function, functools.partial):
                hidden = function.keywords.get("hidden_states")
            if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                tokens = hidden.shape[:-1].numel()
                policy = policy_for_tokens(tokens)
                # The checkpoint frame owns this decision even after the forward's memory budget changes.
                if policy is not None:
                    t_off = tensor_offload_for_tokens(tokens) if tensor_offload_for_tokens is not None else None
                    if t_off is not None:
                        kwargs["context_fn"] = functools.partial(_selective_checkpoint_contexts, policy, *t_off)
                    else:
                        kwargs["context_fn"] = functools.partial(_selective_checkpoint_contexts, policy)
                if offload_hooks_for_tokens is not None and not in_backward_pass():
                    hooks = offload_hooks_for_tokens(tokens)
                    if hooks is not None:
                        with hooks:
                            return inner(function, *args, **kwargs)
        return inner(function, *args, **kwargs)

    selective._selective_recompute = True
    return selective


def install_selective_recompute(
    layers: Iterable[nn.Module],
    policy_for_tokens: Callable[[int], Callable | None],
    *,
    offload_hooks_for_tokens: Callable[[int], object | None] | None = None,
    tensor_offload_for_tokens: Callable[[int], tuple[object, int] | None] | None = None,
) -> int:
    """Install op-level policies on active non-reentrant checkpoints without replacing a caller's context."""
    installed = 0
    for layer in layers:
        inner = getattr(layer, "_gradient_checkpointing_func", None)
        if (
            not getattr(layer, "gradient_checkpointing", False)
            or inner is None
            or getattr(inner, "_selective_recompute", False)
            or not _declares_non_reentrant(inner)
        ):
            continue
        options = getattr(inspect.unwrap(inner), "keywords", {})
        if "context_fn" in options or options.get("debug", False):
            continue
        layer._gradient_checkpointing_func = _selective_checkpoint_func(
            inner, policy_for_tokens, offload_hooks_for_tokens, tensor_offload_for_tokens
        )
        installed += 1
    return installed


class SavedOpRule(NamedTuple):
    """One layer's custom-op output priced per token inside a recompute tier."""

    op: object
    layer_id: int
    bytes_per_token: int

    def matches(self, _args: tuple, kwargs: dict) -> bool:
        return kwargs.get("layer_id") == self.layer_id


class LayerMemoryCost(NamedTuple):
    """A bypassed layer's activation bytes per token and fixed saved-tensor bytes."""

    bytes_per_token: int
    fixed_bytes: int = 0


class _BudgetedPolicy(NamedTuple):
    used_bytes: int
    next_budget: int | float
    policy: Callable | dict[int, object] | None


def has_attention_dropout(layer: nn.Module) -> bool:
    """Whether a layer declares attention dropout."""
    attention = getattr(layer, "self_attn", None)
    return getattr(attention, "attention_dropout", 0.0) > 0


def has_checkpoint_dropout(layer: nn.Module) -> bool:
    """Whether a layer declares attention or module dropout."""
    return has_attention_dropout(layer) or any(
        isinstance(module, nn.Dropout) and module.p > 0 for module in layer.modules()
    )


def _preserves_rng_state(checkpoint_fn, kwargs) -> bool:
    if "preserve_rng_state" in kwargs:
        return bool(kwargs["preserve_rng_state"])
    fn = checkpoint_fn
    while fn is not None:
        if isinstance(fn, partial) and "preserve_rng_state" in fn.keywords:
            return bool(fn.keywords["preserve_rng_state"])
        fn = getattr(fn, "__wrapped__", None)
    return True


def _layer_checkpoint_func(
    checkpoint, layer, policy_for_tokens, offload_hooks_for_tokens, tensor_offload_for_tokens=None
):
    @wraps(checkpoint)
    def checkpoint_layer(function, *args, **kwargs):
        if not torch.compiler.is_compiling() and torch.is_grad_enabled() and "context_fn" not in kwargs:
            hidden = args[0] if args else kwargs.get("hidden_states")
            if hidden is None and isinstance(function, partial):
                hidden = function.keywords.get("hidden_states")
            if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                tokens = hidden.shape[:-1].numel()
                if (
                    policy_for_tokens(tokens) is SKIP_CHECKPOINT
                    and not in_backward_pass()
                    and active_recompute_scope() is None
                    and (offload_hooks_for_tokens is None or offload_hooks_for_tokens(tokens) is None)
                    and not has_attention_dropout(layer)
                    and (_preserves_rng_state(checkpoint, kwargs) or not has_checkpoint_dropout(layer))
                ):
                    t_off = tensor_offload_for_tokens(tokens) if tensor_offload_for_tokens is not None else None
                    if t_off is not None:
                        batch, layer_idx = t_off
                        with batch.bypass_hooks(layer_idx):
                            out = function(*args, **kwargs)
                        if 0 < layer_idx <= batch.max_layers:
                            target = out[0] if isinstance(out, tuple) else out
                            if isinstance(target, torch.Tensor) and target.requires_grad:
                                prev_layer = layer_idx - 1
                                target.register_hook(lambda _grad, _b=batch, _l=prev_layer: _b.prefetch_layer(_l))
                        return out
                    return function(*args, **kwargs)
        return checkpoint(function, *args, **kwargs)

    return checkpoint_layer


def _op_policy_for_tokens(policy_for_tokens, tokens):
    policy = policy_for_tokens(tokens)
    return None if policy is SKIP_CHECKPOINT else policy


def install_layer_selective_recompute(
    layers, policy_for_layer, *, offload_hooks_for_tokens=None, tensor_offload_for_layer=None
) -> int:
    """Install per-layer SAC policies with an eager, RNG-preserving checkpoint bypass."""
    installed = 0
    for layer in layers:
        resolve_policy = partial(policy_for_layer, layer)
        resolve_tensor_offload = (
            partial(tensor_offload_for_layer, layer) if tensor_offload_for_layer is not None else None
        )
        if install_selective_recompute(
            (layer,),
            partial(_op_policy_for_tokens, resolve_policy),
            offload_hooks_for_tokens=offload_hooks_for_tokens,
            tensor_offload_for_tokens=resolve_tensor_offload,
        ):
            layer._gradient_checkpointing_func = _layer_checkpoint_func(
                layer._gradient_checkpointing_func,
                layer,
                resolve_policy,
                offload_hooks_for_tokens,
                resolve_tensor_offload,
            )
            installed += 1
    return installed


def _item_bytes_per_token(item) -> int:
    if isinstance(item, SavedOpRule):
        return item.bytes_per_token
    # An FP8 frozen base weight still produces a BF16/FP16 (2 B/elem) activation when cached by SAC.
    elem_size = 2 if item.dtype == torch.float8_e4m3fn else item.element_size()
    return item.size(0) * elem_size


def _select_items_for_budget(
    layer_tiers,
    tokens: int,
    budget: int,
    layer_costs,
    *,
    sac_offload_spec: tuple[int, int] | None = None,
    bypass_offload_spec: tuple[int, int] | None = None,
):
    bypassed = set()
    selected: dict[int, list] = {}
    sac_bytes: dict[int, int] = {}
    used_bytes, next_budget = 0, inf
    # Allocate SAC tiers first (highest FLOPs saved per GiB) so bypass never starves layers into plain recompute.
    for layer, items, bytes_per_token in layer_tiers:
        if sac_offload_spec is not None and layer < sac_offload_spec[0]:
            min_off_bytes = sac_offload_spec[1]
            cost = sum(
                0 if tokens * _item_bytes_per_token(item) >= min_off_bytes else tokens * _item_bytes_per_token(item)
                for item in items
            )
        else:
            cost = tokens * bytes_per_token
        required = used_bytes + cost
        if required <= budget:
            selected.setdefault(layer, []).extend(items)
            sac_bytes[layer] = sac_bytes.get(layer, 0) + cost
            used_bytes = required
        else:
            next_budget = min(next_budget, required)
    # Upgrade SAC layers to full checkpoint bypass with leftover headroom, crediting each replaced layer's SAC bytes.
    min_budget = used_bytes
    if layer_costs and next_budget == inf:
        candidates = []
        for layer in reversed(range(len(layer_costs))):
            if (cost := layer_costs[layer]) is None:
                continue
            full = tokens * cost.bytes_per_token + cost.fixed_bytes
            if bypass_offload_spec is not None and layer < bypass_offload_spec[0]:
                full = max(0, full - bypass_offload_spec[1])
            candidates.append((layer, full - sac_bytes.get(layer, 0)))
        # Credit offloaded bypass layers that free GPU bytes relative to SAC first so later layers see that room.
        ordered = [item for item in candidates if item[1] <= 0] + [item for item in candidates if item[1] > 0]
        for layer, delta in ordered:
            required = used_bytes + delta
            if required <= budget:
                bypassed.add(layer)
                selected.pop(layer, None)
                used_bytes = required
                min_budget = max(min_budget, used_bytes)
            else:
                next_budget = min(next_budget, required)
    return bypassed, selected, min_budget, next_budget


def _build_policy(items) -> Callable:
    weights, saved_ops = [], []
    for item in items:
        if isinstance(item, SavedOpRule):
            saved_ops.append((item.op, item.matches))
        else:
            weights.append(item)
    return build_frozen_mm_policy(weights, saved_ops)


class SelectiveFrozenMMController:
    """Cache policies by token count and the budget interval that yields the same projection groups.

    Each weight identifies one projection per forward. Supply layers in forward order and groups
    within each layer in priority order.
    """

    def __init__(self, layer_tiers: Sequence[Sequence[Sequence[torch.Tensor | SavedOpRule]]]):
        # Backward reaches the last layers first, so their saved outputs have the shortest lifetime.
        layer_order = tuple(reversed(range(len(layer_tiers))))
        ordered = tuple(
            (layer, tuple(items))
            for tier in zip(*reversed(layer_tiers), strict=True)
            for layer, items in zip(layer_order, tier, strict=True)
            if items
        )
        projections = tuple(
            (layer, tuple(w for w in items if not isinstance(w, SavedOpRule))) for layer, items in ordered
        )
        self._layer_tiers = {
            allow_saved_ops: tuple(
                (layer, items, sum(_item_bytes_per_token(item) for item in items)) for layer, items in groups if items
            )
            for allow_saved_ops, groups in ((False, projections), (True, ordered))
        }
        self._policies: dict[tuple[int, bool, tuple | None], list[_BudgetedPolicy]] = {}

    def policy_for_budget(self, tokens: int, budget: int, *, allow_saved_ops: bool = True) -> Callable | None:
        """Return one shared SAC policy for token-only checkpoint callers."""
        return self._policy_for_budget(tokens, budget, allow_saved_ops, layer_costs=None)

    def layer_policies_for_budget(
        self,
        tokens: int,
        budget: int,
        *,
        allow_saved_ops: bool = True,
        layer_costs: tuple[LayerMemoryCost | None, ...] = (),
        sac_offload_spec: tuple[int, int] | None = None,
        bypass_offload_spec: tuple[int, int] | None = None,
    ) -> dict[int, object]:
        """Return decisions by forward layer index, funding SAC tiers before upgrading layers to bypass."""
        return self._policy_for_budget(
            tokens,
            budget,
            allow_saved_ops,
            layer_costs,
            sac_offload_spec=sac_offload_spec,
            bypass_offload_spec=bypass_offload_spec,
        )

    def _policy_for_budget(
        self,
        tokens,
        budget,
        allow_saved_ops,
        layer_costs,
        *,
        sac_offload_spec=None,
        bypass_offload_spec=None,
    ):
        if tokens <= 0 or budget <= 0:
            return None if layer_costs is None else {}
        key = (tokens, allow_saved_ops, layer_costs, sac_offload_spec, bypass_offload_spec)
        policies = self._policies.setdefault(key, [])
        for entry in policies:
            if entry.used_bytes <= budget < entry.next_budget:
                return entry.policy

        bypassed, selected, used_bytes, next_budget = _select_items_for_budget(
            self._layer_tiers[allow_saved_ops],
            tokens,
            budget,
            layer_costs or (),
            sac_offload_spec=sac_offload_spec,
            bypass_offload_spec=bypass_offload_spec,
        )
        if layer_costs is None:
            policy = _build_policy(chain.from_iterable(selected.values())) if selected else None
        else:
            policy = dict.fromkeys(bypassed, SKIP_CHECKPOINT)
            policy.update((layer, _build_policy(items)) for layer, items in selected.items())
        # The same groups fit until a chosen group is lost or a skipped group starts fitting.
        policies.append(_BudgetedPolicy(used_bytes, next_budget, policy))
        return policy
