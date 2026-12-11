"""Static-shape CUDA graph capture and zero-copy replay for full-bypass Muse Glimmer decoder stacks."""

from __future__ import annotations

import gc
import logging
import traceback
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from halo.env import muse_glimmer_cuda_graphs
from halo.kernels.lora_addmm import has_module_call_hooks
from halo.kernels.lora_philox import next_philox_seed, philox_graph_seed_context

logger = logging.getLogger(__name__)


@dataclass
class _CapturedDecoderGraph:
    key: tuple
    device: torch.device
    params: tuple[nn.Parameter, ...]
    param_ptrs: tuple[int, ...]
    static_in: torch.Tensor
    static_cos: torch.Tensor
    static_sin: torch.Tensor
    static_out: torch.Tensor
    static_grad_out: torch.Tensor
    static_grad_in: torch.Tensor | None
    static_dparams: tuple[torch.Tensor, ...]
    step_seed_buf: torch.Tensor
    fwd_graph: object
    bwd_graph: object
    grad_anchor: torch.Tensor
    in_flight: bool = False
    accum_slab: torch.Tensor | None = None
    accum_views: tuple[torch.Tensor, ...] | None = None
    layers_id: tuple[int, ...] = ()
    norm_id: int = 0
    watched_modules: tuple[nn.Module, ...] = ()


def _ensure_accum_views(entry: _CapturedDecoderGraph) -> tuple[torch.Tensor, ...] | None:
    """Lazily allocate one persistent flat gradient slab for multi-chunk / grad-accum steps."""
    if entry.accum_views is not None:
        return entry.accum_views
    dparams = entry.static_dparams
    if not dparams:
        return None
    first = dparams[0]
    if not all(g.dtype == first.dtype and g.device == first.device for g in dparams):
        return None
    slab = torch.empty(sum(g.numel() for g in dparams), device=first.device, dtype=first.dtype)
    views: list[torch.Tensor] = []
    offset = 0
    for param, grad in zip(entry.params, dparams, strict=True):
        n = grad.numel()
        views.append(slab[offset : offset + n].view(param.shape))
        offset += n
    entry.accum_slab = slab
    entry.accum_views = tuple(views)
    return entry.accum_views


def _detach_bound_grads(entry: _CapturedDecoderGraph) -> None:
    """Snapshot any ``p.grad`` directly aliasing ``static_dparams`` before replay overwrites or entry release."""
    params, dparams = entry.params, entry.static_dparams
    if not params or not any(p.grad is g for p, g in zip(params, dparams, strict=True)):
        return
    if all(p.grad is g for p, g in zip(params, dparams, strict=True)):
        views = _ensure_accum_views(entry)
        if views is not None:
            torch._foreach_copy_(list(views), list(dparams))
            for param, view in zip(params, views, strict=True):
                param.grad = view
            return
    for param, grad in zip(params, dparams, strict=True):
        if param.grad is grad:
            param.grad = grad.clone()


def _bind_or_accumulate_grads(entry: _CapturedDecoderGraph) -> None:
    """Bind ``p.grad = static_dparam`` with zero copy on single-chunk steps, or accumulate when already populated."""
    params, dparams = entry.params, entry.static_dparams
    if not params:
        return
    if all(p.grad is None for p in params):
        for param, grad in zip(params, dparams, strict=True):
            param.grad = grad
        return
    if all(p.grad is not None for p in params):
        torch._foreach_add_([p.grad for p in params], list(dparams))
        return
    for param, grad in zip(params, dparams, strict=True):
        if param.grad is None:
            param.grad = grad
        else:
            param.grad.add_(grad)


class _ReplayDecoderGraph(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden_states, cos, sin, entry: _CapturedDecoderGraph, fresh_seed: int, _grad_anchor: torch.Tensor
    ) -> torch.Tensor:
        entry.in_flight = True
        try:
            entry.static_in.detach().copy_(hidden_states.detach())
            entry.static_cos.copy_(cos.detach())
            entry.static_sin.copy_(sin.detach())
            entry.step_seed_buf.fill_(fresh_seed)
            # Detach any p.grad still aliasing static_dparams before fwd_graph replays into the shared pool.
            _detach_bound_grads(entry)
            entry.fwd_graph.replay()
            out = entry.static_out.clone()
        except Exception:
            entry.in_flight = False
            raise
        ctx.entry = entry
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        entry: _CapturedDecoderGraph = ctx.entry
        try:
            _detach_bound_grads(entry)
            entry.static_grad_out.copy_(grad_output.detach())
            entry.bwd_graph.replay()
            _bind_or_accumulate_grads(entry)
            grad_in = (
                entry.static_grad_in.clone()
                if (ctx.needs_input_grad[0] and entry.static_grad_in is not None)
                else None
            )
        finally:
            entry.in_flight = False
        return grad_in, None, None, None, None, None


def _capture_cuda_graph(
    run_stack: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    params: tuple[nn.Parameter, ...],
    key: tuple,
    init_seed: int,
) -> _CapturedDecoderGraph:
    device = hidden_states.device
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    static_in = hidden_states.detach().clone().requires_grad_(True)
    static_cos = cos.detach().clone()
    static_sin = sin.detach().clone()
    step_seed_buf = torch.tensor([init_seed], device=device, dtype=torch.int32)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(2):
            with philox_graph_seed_context(step_seed_buf, start_salt=0):
                w_out = run_stack(static_in, static_cos, static_sin)
                _ = torch.autograd.grad(w_out, (static_in, *params), torch.zeros_like(w_out))
        del w_out
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    pool = torch.cuda.graph_pool_handle()
    fwd_graph, bwd_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd_graph, pool=pool, stream=stream), philox_graph_seed_context(step_seed_buf, start_salt=0):
        captured_out = run_stack(static_in, static_cos, static_sin)
    with torch.cuda.stream(stream):
        static_grad_out = torch.zeros_like(captured_out.detach())
    with torch.cuda.graph(bwd_graph, pool=pool, stream=stream):
        captured_grads = torch.autograd.grad(captured_out, (static_in, *params), static_grad_out)

    entry = _CapturedDecoderGraph(
        key=key,
        device=device,
        params=params,
        param_ptrs=tuple(p.data_ptr() for p in params),
        static_in=static_in,
        static_cos=static_cos,
        static_sin=static_sin,
        static_out=captured_out.detach(),
        static_grad_out=static_grad_out,
        static_grad_in=captured_grads[0].detach() if captured_grads[0] is not None else None,
        static_dparams=tuple(g.detach() for g in captured_grads[1:]),
        step_seed_buf=step_seed_buf,
        fwd_graph=fwd_graph,
        bwd_graph=bwd_graph,
        grad_anchor=torch.empty(0, device=device, requires_grad=True),
    )
    del captured_out, captured_grads
    torch.cuda.current_stream(device).wait_stream(stream)
    return entry


def _collect_trainable_params(
    layers: tuple[nn.Module, ...], norm: nn.Module
) -> tuple[tuple[nn.Parameter, ...], tuple[nn.Module, ...]] | None:
    params: list[nn.Parameter] = []
    watched: list[nn.Module] = []
    seen: set[int] = set()
    for root in (*layers, norm):
        for mod in root.modules():
            if has_module_call_hooks(mod) or getattr(mod, "_compiled_call_impl", None) is not None:
                return None
            watched.append(mod)
        for p in root.parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            if (
                p._backward_hooks
                or getattr(p, "_post_accumulate_grad_hooks", None)
                or p.is_sparse
                or not p.is_contiguous()
            ):
                return None
            seen.add(id(p))
            params.append(p)
    return (tuple(params), tuple(watched)) if params else None


def _entry_still_valid(entry: _CapturedDecoderGraph, layers: tuple[nn.Module, ...], norm: nn.Module) -> bool:
    """Fast flat steady-state guard avoiding per-chunk ``root.modules()`` and ``root.parameters()`` walks."""
    if entry.norm_id != id(norm) or entry.layers_id != tuple(id(m) for m in layers):
        return False
    if (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    ):
        return False
    for m in entry.watched_modules:
        if (
            m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
            or m._compiled_call_impl is not None
        ):
            return False
    for p, ptr in zip(entry.params, entry.param_ptrs, strict=True):
        if (
            not p.requires_grad
            or p.data_ptr() != ptr
            or p._backward_hooks
            or getattr(p, "_post_accumulate_grad_hooks", None)
            or not p.is_contiguous()
        ):
            return False
    return True


def _has_capture_headroom(device: torch.device, min_free_bytes: int) -> bool:
    """Return True when ``device`` has at least ``min_free_bytes`` free + reclaimable for private graph capture."""
    if min_free_bytes <= 0 or device.type != "cuda" or not torch.cuda.is_available():
        return True
    free_bytes, _ = torch.cuda.mem_get_info(device)
    reclaimable = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    return free_bytes + reclaimable >= min_free_bytes


class MuseGlimmerDecoderGraphRunner:
    """Manages one static-shape captured forward+backward CUDA graph for Muse Glimmer's decoder stack."""

    def __init__(self, *, capture_fn=None, min_eager_steps: int = 1, require_cuda: bool = True):
        self._capture_fn = _capture_cuda_graph if capture_fn is None else capture_fn
        self._min_eager_steps = max(0, int(min_eager_steps))
        self._require_cuda = require_cuda
        self._entry: _CapturedDecoderGraph | None = None
        self._ready_counts: dict[tuple, int] = {}
        self._step_hit = False
        self._miss_streak = 0
        self._failed_keys: set[tuple] = set()
        self._warned_skips: set[tuple[str, tuple]] = set()

    def reset(self) -> None:
        self._release_entry()
        self._ready_counts.clear()
        self._step_hit = False
        self._miss_streak = 0
        self._failed_keys.clear()
        self._warned_skips.clear()

    def warn_skip_once(self, reason: str, shape: tuple[int, ...], detail: str) -> None:
        """Log at most one warning per ``(reason, shape)`` whenever CUDA graph capture/use is skipped."""
        shape_key = tuple(int(d) for d in shape)
        key = (reason, shape_key)
        if key in self._warned_skips:
            return
        self._warned_skips.add(key)
        logger.warning(
            "Muse Glimmer CUDA graph skipped (reason=%s, shape=%s): %s",
            reason,
            shape_key,
            detail,
        )

    def _release_entry(self) -> None:
        entry, self._entry = self._entry, None
        self._miss_streak = 0
        if entry is None:
            return
        _detach_bound_grads(entry)
        device = entry.device
        del entry
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

    def on_step_end(self, *, overshoot: bool = False) -> None:
        if self._entry is not None:
            self._entry.in_flight = False
        if overshoot:
            self._ready_counts.clear()
            self._release_entry()
        elif self._entry is not None:
            if self._step_hit:
                self._miss_streak = 0
            else:
                self._miss_streak += 1
                if self._miss_streak >= 2:
                    self._release_entry()
        self._step_hit = False

    def run(
        self,
        layers: tuple[nn.Module, ...],
        norm: nn.Module,
        run_stack: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        plan_signature: tuple = (),
        min_free_bytes: int = 0,
    ) -> torch.Tensor:
        """Execute ``run_stack`` via a captured graph when eligible, else transparently run eager."""
        if (
            not muse_glimmer_cuda_graphs()
            or not torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or is_in_torch_dispatch_mode()
            or torch._C._are_functorch_transforms_active()
            or (self._require_cuda and not hidden_states.is_cuda)
            or not hidden_states.is_contiguous()
            or not cos.is_contiguous()
            or not sin.is_contiguous()
            or hidden_states.ndim != 3
        ):
            return run_stack(hidden_states, cos, sin)

        fast_key = (
            tuple(hidden_states.shape),
            hidden_states.dtype,
            hidden_states.device,
            tuple(cos.shape),
            cos.dtype,
            tuple(sin.shape),
            sin.dtype,
            plan_signature,
        )
        entry = self._entry
        if entry is not None:
            if entry.key != fast_key or entry.in_flight:
                return run_stack(hidden_states, cos, sin)
            if not _entry_still_valid(entry, layers, norm):
                self._release_entry()
                entry = None

        if entry is None:
            if fast_key in self._failed_keys:
                return run_stack(hidden_states, cos, sin)
            collected = _collect_trainable_params(layers, norm)
            if collected is None:
                return run_stack(hidden_states, cos, sin)
            params, watched = collected
            # Never capture on a side stream when an earlier micro-chunk or GA step already populated
            # parameter grads on the default stream (AccumulateGrad stream mismatch -> capture error).
            if any(p.grad is not None for p in params):
                self.warn_skip_once(
                    "live_grads",
                    tuple(hidden_states.shape),
                    "trainable parameter grads already populated on default stream; staying eager.",
                )
                return run_stack(hidden_states, cos, sin)
            if not _has_capture_headroom(hidden_states.device, min_free_bytes):
                self.warn_skip_once(
                    "low_headroom",
                    tuple(hidden_states.shape),
                    f"free+reclaimable VRAM below capture threshold ({min_free_bytes / (1 << 30):.2f} GiB); staying eager.",
                )
                return run_stack(hidden_states, cos, sin)
            seen = self._ready_counts.get(fast_key, 0)
            if seen < self._min_eager_steps:
                self._ready_counts[fast_key] = seen + 1
                return run_stack(hidden_states, cos, sin)
            capture_err: str | None = None
            try:
                init_seed = int(next_philox_seed(hidden_states.device))
                entry = self._capture_fn(run_stack, hidden_states, cos, sin, params, fast_key, init_seed)
            except Exception as exc:
                capture_err = str(exc)
                traceback.clear_frames(exc.__traceback__)
                self._failed_keys.add(fast_key)
            if capture_err is not None:
                # Log string-only error and run cleanup + eager fallback OUTSIDE except so no
                # traceback/LogRecord can pin failed capture frames or private graph pools.
                logger.warning(
                    "Muse Glimmer CUDA graph capture failed for shape=%s (%s); staying eager.",
                    fast_key[0],
                    capture_err,
                )
                gc.collect()
                if hidden_states.is_cuda and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return run_stack(hidden_states, cos, sin)
            entry.layers_id = tuple(id(m) for m in layers)
            entry.norm_id = id(norm)
            entry.watched_modules = watched
            self._entry = entry
            logger.info(
                "Captured Muse Glimmer static decoder CUDA graph for shape=%s (%d params).", fast_key[0], len(params)
            )

        self._step_hit = True
        fresh_seed = int(next_philox_seed(hidden_states.device))
        return _ReplayDecoderGraph.apply(hidden_states, cos, sin, entry, fresh_seed, entry.grad_anchor)
