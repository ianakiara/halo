"""Wrapping flash-attn-4's two ``flash_attn.cute`` entry points together with transformers' cached references."""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable
from contextlib import contextmanager

import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.log import warn_once
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Each entry point, the module attribute transformers caches it under, and whether it is the varlen one.
_ENTRY_POINTS = (("flash_attn_varlen_func", "_flash_varlen_fn", True), ("flash_attn_func", "_flash_fn", False))
_replay_local = threading.local()
_saved_fwd_lock = threading.Lock()
_warned_abi_mismatch: set[tuple] = set()


@contextmanager
def _capture_fa4_returns():
    previous = getattr(_replay_local, "returns", None)
    returns = []
    _replay_local.returns = returns
    try:
        yield returns
    finally:
        _replay_local.returns = previous


def _is_b37_fwd_result(returns: list, public_result) -> bool:
    if len(returns) != 1 or not isinstance(public_result, tuple) or len(public_result) != 2:
        return False
    result = returns[0]
    return (
        isinstance(result, tuple)
        and len(result) == 5
        and all(extra is None for extra in result[2:])
        and all(
            isinstance(inner, torch.Tensor)
            and isinstance(outer, torch.Tensor)
            and inner.shape == outer.shape
            and inner.dtype == outer.dtype
            and inner.device == outer.device
            and inner.data_ptr() == outer.data_ptr()
            for inner, outer in zip(result[:2], public_result, strict=True)
        )
    )


def _install_saved_fwd_replay(interface):
    original = interface._flash_attn_fwd
    if getattr(original, "_halo_saved_fwd_replay", False):
        return

    @functools.wraps(original)
    def forward(*args, **kwargs):
        if (pair := getattr(_replay_local, "pair", None)) is not None:
            _replay_local.pair = None
            return (*pair, None, None, None)
        result = original(*args, **kwargs)
        if (returns := getattr(_replay_local, "returns", None)) is not None:
            returns.append(result)
        return result

    forward._halo_saved_fwd_replay = True
    interface._flash_attn_fwd = forward


@functools.cache
@torch.no_grad()
def supports_fa4_saved_fwd(
    device: torch.device, dtype: torch.dtype, *, heads: int, kv_heads: int, head_dim: int
) -> bool:
    """Verify the b37 forward return ABI through both FA4 entry points."""
    try:
        import flash_attn.cute as cute  # noqa: PLC0415 — optional, Blackwell-only dependency

        with _saved_fwd_lock:
            _install_saved_fwd_replay(cute.interface)
        seq = 128
        q = torch.zeros((1, seq, heads, head_dim), device=device, dtype=dtype)
        k = torch.zeros((1, seq, kv_heads, head_dim), device=device, dtype=dtype)
        v = torch.zeros_like(k)
        cu = torch.tensor([0, seq], device=device, dtype=torch.int32)
        with _capture_fa4_returns() as returns:
            result = cute.flash_attn_func(q, k, v, causal=True, return_lse=True)
        if not _is_b37_fwd_result(returns, result):
            warn_once(
                logger,
                _warned_abi_mismatch,
                ("flash_attn_func", device, dtype, heads, kv_heads, head_dim),
                "FA4 saved-forward replay disabled (reason=fa4_b37_abi_mismatch, entry=flash_attn_func, "
                "device=%s, dtype=%s, heads=%d, kv_heads=%d, head_dim=%d): requires the b37 forward return ABI.",
                device,
                dtype,
                heads,
                kv_heads,
                head_dim,
            )
            return False
        with _capture_fa4_returns() as returns:
            result = cute.flash_attn_varlen_func(
                q[0],
                k[0],
                v[0],
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=seq,
                max_seqlen_k=seq,
                causal=True,
                return_lse=True,
            )
        if not _is_b37_fwd_result(returns, result):
            warn_once(
                logger,
                _warned_abi_mismatch,
                ("flash_attn_varlen_func", device, dtype, heads, kv_heads, head_dim),
                "FA4 saved-forward replay disabled (reason=fa4_b37_abi_mismatch, entry=flash_attn_varlen_func, "
                "device=%s, dtype=%s, heads=%d, kv_heads=%d, head_dim=%d): requires the b37 forward return ABI.",
                device,
                dtype,
                heads,
                kv_heads,
                head_dim,
            )
            return False
        return True
    except Exception:
        logger.warning(
            "FA4 saved-forward probe failed for %s %s (heads=%d, kv_heads=%d, head_dim=%d); disabling FA4 saved-forward replay.",
            device,
            dtype,
            heads,
            kv_heads,
            head_dim,
            exc_info=True,
        )
        return False


@torch.library.custom_op("halo::fa4_varlen_fwd", mutates_args=())
def fa4_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
    *,
    layer_id: int,
    window_left: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Return the attention output, LSE, and ABI verdict for one checkpoint layer (full or sliding window)."""
    import flash_attn.cute as cute  # noqa: PLC0415 — optional, Blackwell-only dependency

    kwargs = {"softmax_scale": softmax_scale, "causal": causal, "deterministic": deterministic, "return_lse": True}
    if window_left >= 0:
        kwargs["window_size"] = (window_left, window_left)
    with torch.no_grad(), _capture_fa4_returns() as returns:
        if cu_seqlens_q is not None:
            result = cute.flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                **kwargs,
            )
        else:
            result = cute.flash_attn_func(q, k, v, **kwargs)
    if _is_b37_fwd_result(returns, result):
        return *result, True
    out = result[0] if isinstance(result, tuple) else result
    return out, out.new_empty(0, dtype=torch.float32), False


@fa4_varlen_fwd.register_fake
def _fa4_varlen_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
    *,
    layer_id: int,
    window_left: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    out = torch.empty_like(q)
    if cu_seqlens_q is not None:
        lse = q.new_empty((q.size(1), q.size(0)), dtype=torch.float32)
    else:
        lse = q.new_empty((q.size(0), q.size(2), q.size(1)), dtype=torch.float32)
    return out, lse, False


@contextmanager
def replay_fa4_fwd(cached_out: torch.Tensor, cached_lse: torch.Tensor):
    """Supply a verified b37 forward result to one FA4 autograd call."""
    previous = getattr(_replay_local, "pair", None)
    _replay_local.pair = (cached_out, cached_lse)
    try:
        yield
    finally:
        _replay_local.pair = previous


def install_fa4_entry_point_wrapper(marker: str, wrap: Callable[[Callable, bool], Callable], description: str) -> bool:
    """Replace both entry points and transformers' cached references, once per ``marker``. A wrapper must keep its
    entry point's signature (``functools.wraps``), as transformers decides off it which optional kwargs it forwards.
    The copied ``__dict__`` carries an inner wrapper's marker outward, so installs stack in either order."""
    ensure_fa4_kernel_cache_env()
    try:
        import flash_attn.cute as cute  # noqa: PLC0415 — optional, Blackwell-only dependency
    except ImportError:
        return False
    if getattr(cute.flash_attn_varlen_func, marker, False):
        return True
    for name, cached, varlen in _ENTRY_POINTS:
        original = getattr(cute, name)
        wrapped = wrap(original, varlen)
        setattr(wrapped, marker, True)
        setattr(cute, name, wrapped)
        if getattr(flash_utils, cached) is original:
            setattr(flash_utils, cached, wrapped)
    if is_global_main_process():
        logger.info(f"Installed {description} on FA4's entry points")
    return True
