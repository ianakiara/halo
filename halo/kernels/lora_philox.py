"""Fused zero-memory Philox dropout + multi-adapter LoRA-A Triton kernels: no saved dropout activations or masks
(``3 B/elem`` per adapter, ``~41%`` of bypassed-layer VRAM on Muse Glimmer). Single-pass reads of ``x`` / ``dx`` fuse
``dropout(x) @ W_a^T`` (forward), ``dW_a = dH^T @ dropout(x)`` and the in-place
``dx += sum_g (dH_g @ W_a_g) * mask_g * scale`` (backward) across up to 3 adapters sharing an input
(e.g. ``q/k/v`` or ``gate/up``).
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

_PHILOX_ROUNDS = 7
_SUPPORTED_RANKS = frozenset({16, 32, 64, 128})
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_SEED_BUF_DTYPES = (torch.int32, torch.uint32, torch.int64)
_graph_seed_local = threading.local()

PhiloxSeed = int | tuple[torch.Tensor, int]


def mix_philox_seed(base: int, salt: int) -> int:
    """Mix a 32-bit step seed and per-call salt into a 31-bit Philox seed matching the Triton device-seed mixer."""
    h = ((base & 0xFFFFFFFF) * 0x27D4EB2D + (salt & 0xFFFFFFFF) * 0x165667B1 + 0x45D9F3B) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0x7FFFFFFF


@contextmanager
def philox_graph_seed_context(step_seed_buf: torch.Tensor, *, start_salt: int = 0) -> Iterator[None]:
    """Route :func:`next_philox_seed` to a 1-element device seed buffer plus monotonic per-call salt.

    Updating ``step_seed_buf`` once per step before ``graph.replay()`` produces fresh independent Philox masks across
    every captured LoRA site with zero host RNG offset access during CUDA Graph capture and identical forward/backward
    masks within each step.
    """
    if not isinstance(step_seed_buf, torch.Tensor) or step_seed_buf.numel() != 1:
        raise ValueError("step_seed_buf must be a 1-element torch.Tensor")
    if step_seed_buf.dtype not in _SEED_BUF_DTYPES:
        raise ValueError(f"step_seed_buf dtype must be one of {_SEED_BUF_DTYPES}, got {step_seed_buf.dtype}")
    previous = getattr(_graph_seed_local, "state", None)
    _graph_seed_local.state = [step_seed_buf, int(start_salt)]
    try:
        yield
    finally:
        _graph_seed_local.state = previous


def next_philox_seed(device: torch.device) -> PhiloxSeed:
    """Draw a Philox seed: ``(step_seed_buf, salt)`` inside :func:`philox_graph_seed_context`, else a host ``int``."""
    state = getattr(_graph_seed_local, "state", None)
    if state is not None:
        step_seed_buf, salt = state[0], state[1]
        if step_seed_buf.device == device:
            state[1] = salt + 1
            return (step_seed_buf, salt)
    if device.type == "cuda":
        # Draw from the device's CUDA Philox generator state in host memory: ~0.5 us, zero GPU sync,
        # respects torch.manual_seed / torch.cuda.manual_seed, and is saved/restored by checkpoint(preserve_rng_state=True).
        idx = device.index if device.index is not None else torch.cuda.current_device()
        gen = torch.cuda.default_generators[idx]
        base = gen.initial_seed()
        off = gen.get_offset()
        gen.set_offset(off + 4)
        x = (base ^ ((off + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return int((x ^ (x >> 31)) & 0x7FFFFFFF)
    return int(torch.randint(0, 1 << 31, (), generator=torch.default_generator).item())


def _unpack_philox_seed(seed: PhiloxSeed, target: torch.Tensor) -> tuple[torch.Tensor, int, bool]:
    if isinstance(seed, tuple):
        seed_buf, salt = seed
        if seed_buf.device != target.device:
            raise ValueError(f"Philox seed buffer device {seed_buf.device} != tensor device {target.device}")
        return seed_buf, int(salt), True
    return target, int(seed), False


@functools.lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _philox_thresh16(p: float) -> int:
    return max(1, min(65535, int(round(p * 65536.0))))


def _select_split_k(m: int, k: int, bm: int, bk: int, num_sms: int) -> int:
    m_blocks = (m + bm - 1) // bm
    k_blocks = (k + bk - 1) // bk
    sk = 1
    while sk < 8 and m_blocks * sk < num_sms and (k_blocks // (sk * 2)) >= 8:
        sk *= 2
    return sk


def _select_split_m(m: int, k: int, bm: int, bk: int, num_sms: int) -> int:
    k_blocks = (k + bk - 1) // bk
    m_blocks = (m + bm - 1) // bm
    sm = 1
    while sm < 8 and k_blocks * sm < num_sms and (m_blocks // (sm * 2)) >= 4:
        sm *= 2
    return sm


if HAS_TRITON:

    @triton.jit
    def _resolve_philox_seed(SEED_PTR, seed, USE_SEED_PTR: tl.constexpr):
        if USE_SEED_PTR:
            base = tl.load(SEED_PTR).to(tl.uint32)
            salt = seed.to(tl.uint32)
            c0 = tl.full((), 0x27D4EB2D, tl.uint32)
            c1 = tl.full((), 0x165667B1, tl.uint32)
            c2 = tl.full((), 0x45D9F3B, tl.uint32)
            u16 = tl.full((), 16, tl.uint32)
            mask31 = tl.full((), 0x7FFFFFFF, tl.uint32)
            h = base * c0 + salt * c1 + c2
            h = (h ^ (h >> u16)) * c2
            h = (h ^ (h >> u16)) * c2
            return ((h ^ (h >> u16)) & mask31).to(tl.uint32)
        return seed.to(tl.uint32)

    @triton.jit(do_not_specialize=["M", "seed", "thresh16", "scale"])
    def _philox_lora_a_fwd_kernel(
        X,
        WA0,
        WA1,
        WA2,
        H0,
        H1,
        H2,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_wr,
        stride_wk,
        stride_hm,
        stride_hr,
        SEED_PTR,
        seed,
        thresh16,
        scale,
        G: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
        N_ROUNDS: tl.constexpr,
        USE_SEED_PTR: tl.constexpr,
    ):
        """Compute ``h_g = (dropout(x, seed, g, p)) @ W_a_g^T`` for ``g in 0..G-1`` in one read of ``x``."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_r = tl.arange(0, R)
        m_mask = offs_m < M

        k_blocks = tl.cdiv(K, BK)
        b_per_split = tl.cdiv(k_blocks, SPLIT_K)
        b_start = pid_k * b_per_split
        b_end = tl.minimum(b_start + b_per_split, k_blocks)

        acc0 = tl.zeros((BM, R), dtype=tl.float32)
        acc1 = tl.zeros((BM, R), dtype=tl.float32)
        acc2 = tl.zeros((BM, R), dtype=tl.float32)

        s_u32 = _resolve_philox_seed(SEED_PTR, seed, USE_SEED_PTR)
        t16 = thresh16.to(tl.uint32)
        BK8: tl.constexpr = BK // 8
        BK4: tl.constexpr = BK // 4
        BK2: tl.constexpr = BK // 2
        for kb in range(b_start, b_end):
            k0 = kb * BK
            offs_k = k0 + tl.arange(0, BK)
            k_mask = offs_k < K
            x = tl.load(
                X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            x_s = (x.to(tl.float32) * scale).to(x.dtype)

            if G == 1:
                c8 = (offs_m[:, None] * (K // 8) + (k0 // 8) + tl.arange(0, BK8)[None, :]).to(tl.uint32)
                r0, r1, r2, r3 = tl.randint4x(s_u32, c8, n_rounds=N_ROUNDS)
                u = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BM, BK2)).to(tl.uint32, bitcast=True)
                m0 = tl.reshape(tl.join(u & 0xFFFF, u >> 16), (BM, BK)) >= t16
                w0 = tl.load(
                    WA0 + offs_r[None, :] * stride_wr + offs_k[:, None] * stride_wk,
                    mask=k_mask[:, None],
                    other=0.0,
                )
                acc0 = tl.dot(tl.where(m0, x_s, 0.0), w0, acc0)
            elif G == 2:
                c4 = (offs_m[:, None] * (K // 4) + (k0 // 4) + tl.arange(0, BK4)[None, :]).to(tl.uint32)
                r0, r1, r2, r3 = tl.randint4x(s_u32, c4, n_rounds=N_ROUNDS)
                u = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BM, BK)).to(tl.uint32, bitcast=True)
                m0 = (u & 0xFFFF) >= t16
                m1 = (u >> 16) >= t16
                w0 = tl.load(
                    WA0 + offs_r[None, :] * stride_wr + offs_k[:, None] * stride_wk,
                    mask=k_mask[:, None],
                    other=0.0,
                )
                w1 = tl.load(
                    WA1 + offs_r[None, :] * stride_wr + offs_k[:, None] * stride_wk,
                    mask=k_mask[:, None],
                    other=0.0,
                )
                acc0 = tl.dot(tl.where(m0, x_s, 0.0), w0, acc0)
                acc1 = tl.dot(tl.where(m1, x_s, 0.0), w1, acc1)
            else:
                c2 = (offs_m[:, None] * (K // 2) + (k0 // 2) + tl.arange(0, BK2)[None, :]).to(tl.uint32)
                r0, r1, r2, r3 = tl.randint4x(s_u32, c2, n_rounds=N_ROUNDS)
                u0 = r0.to(tl.uint32, bitcast=True)
                u1 = r1.to(tl.uint32, bitcast=True)
                u2 = r2.to(tl.uint32, bitcast=True)
                u3 = r3.to(tl.uint32, bitcast=True)
                m0 = tl.reshape(tl.join(u0 & 0xFFFF, u2 & 0xFFFF), (BM, BK)) >= t16
                m1 = tl.reshape(tl.join(u0 >> 16, u2 >> 16), (BM, BK)) >= t16
                m2 = tl.reshape(tl.join(u1 & 0xFFFF, u3 & 0xFFFF), (BM, BK)) >= t16
                w0 = tl.load(
                    WA0 + offs_r[None, :] * stride_wr + offs_k[:, None] * stride_wk,
                    mask=k_mask[:, None],
                    other=0.0,
                )
                w1 = tl.load(
                    WA1 + offs_r[None, :] * stride_wr + offs_k[:, None] * stride_wk,
                    mask=k_mask[:, None],
                    other=0.0,
                )
                w2 = tl.load(
                    WA2 + offs_r[None, :] * stride_wr + offs_k[:, None] * stride_wk,
                    mask=k_mask[:, None],
                    other=0.0,
                )
                acc0 = tl.dot(tl.where(m0, x_s, 0.0), w0, acc0)
                acc1 = tl.dot(tl.where(m1, x_s, 0.0), w1, acc1)
                acc2 = tl.dot(tl.where(m2, x_s, 0.0), w2, acc2)

        if SPLIT_K == 1:
            tl.store(
                H0 + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr,
                acc0.to(X.dtype.element_ty),
                mask=m_mask[:, None],
            )
            if G >= 2:
                tl.store(
                    H1 + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr,
                    acc1.to(X.dtype.element_ty),
                    mask=m_mask[:, None],
                )
            if G >= 3:
                tl.store(
                    H2 + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr,
                    acc2.to(X.dtype.element_ty),
                    mask=m_mask[:, None],
                )
        else:
            base_off = pid_k * (M * R) + offs_m[:, None] * R + offs_r[None, :]
            tl.store(H0 + base_off, acc0, mask=m_mask[:, None])
            if G >= 2:
                tl.store(H1 + base_off, acc1, mask=m_mask[:, None])
            if G >= 3:
                tl.store(H2 + base_off, acc2, mask=m_mask[:, None])

    @triton.jit(do_not_specialize=["M", "seed", "thresh16", "scale"])
    def _philox_lora_dx_add_kernel(
        DX,
        GH0,
        GH1,
        GH2,
        WA0,
        WA1,
        WA2,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_hm,
        stride_hr,
        stride_wr,
        stride_wk,
        SEED_PTR,
        seed,
        thresh16,
        scale,
        G: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        N_ROUNDS: tl.constexpr,
        USE_SEED_PTR: tl.constexpr,
    ):
        """In-place ``dx += sum_g (gh_g @ W_a_g) * mask_g(seed) * scale`` reading & writing ``dx`` once."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        k0 = pid_k * BK
        offs_k = k0 + tl.arange(0, BK)
        offs_r = tl.arange(0, R)
        m_mask = offs_m < M
        k_mask = offs_k < K
        mk_mask = m_mask[:, None] & k_mask[None, :]

        s_u32 = _resolve_philox_seed(SEED_PTR, seed, USE_SEED_PTR)
        t16 = thresh16.to(tl.uint32)
        BK8: tl.constexpr = BK // 8
        BK4: tl.constexpr = BK // 4
        BK2: tl.constexpr = BK // 2

        if G == 1:
            c8 = (offs_m[:, None] * (K // 8) + (k0 // 8) + tl.arange(0, BK8)[None, :]).to(tl.uint32)
            r0, r1, r2, r3 = tl.randint4x(s_u32, c8, n_rounds=N_ROUNDS)
            u = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BM, BK2)).to(tl.uint32, bitcast=True)
            m0 = tl.reshape(tl.join(u & 0xFFFF, u >> 16), (BM, BK)) >= t16
            gh0 = tl.load(
                GH0 + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr, mask=m_mask[:, None], other=0.0
            )
            w0 = tl.load(
                WA0 + offs_r[:, None] * stride_wr + offs_k[None, :] * stride_wk, mask=k_mask[None, :], other=0.0
            )
            acc = tl.where(m0, tl.dot(gh0, w0), 0.0)
        elif G == 2:
            c4 = (offs_m[:, None] * (K // 4) + (k0 // 4) + tl.arange(0, BK4)[None, :]).to(tl.uint32)
            r0, r1, r2, r3 = tl.randint4x(s_u32, c4, n_rounds=N_ROUNDS)
            u = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BM, BK)).to(tl.uint32, bitcast=True)
            m0 = (u & 0xFFFF) >= t16
            m1 = (u >> 16) >= t16
            gh0 = tl.load(
                GH0 + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr, mask=m_mask[:, None], other=0.0
            )
            w0 = tl.load(
                WA0 + offs_r[:, None] * stride_wr + offs_k[None, :] * stride_wk, mask=k_mask[None, :], other=0.0
            )
            acc = tl.where(m0, tl.dot(gh0, w0), 0.0)
            gh1 = tl.load(
                GH1 + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr, mask=m_mask[:, None], other=0.0
            )
            w1 = tl.load(
                WA1 + offs_r[:, None] * stride_wr + offs_k[None, :] * stride_wk, mask=k_mask[None, :], other=0.0
            )
            acc = acc + tl.where(m1, tl.dot(gh1, w1), 0.0)
        else:
            c2 = (offs_m[:, None] * (K // 2) + (k0 // 2) + tl.arange(0, BK2)[None, :]).to(tl.uint32)
            r0, r1, r2, r3 = tl.randint4x(s_u32, c2, n_rounds=N_ROUNDS)
            u0 = r0.to(tl.uint32, bitcast=True)
            u1 = r1.to(tl.uint32, bitcast=True)
            u2 = r2.to(tl.uint32, bitcast=True)
            u3 = r3.to(tl.uint32, bitcast=True)
            m0 = tl.reshape(tl.join(u0 & 0xFFFF, u2 & 0xFFFF), (BM, BK)) >= t16
            m1 = tl.reshape(tl.join(u0 >> 16, u2 >> 16), (BM, BK)) >= t16
            m2 = tl.reshape(tl.join(u1 & 0xFFFF, u3 & 0xFFFF), (BM, BK)) >= t16
            gh0 = tl.load(
                GH0 + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr, mask=m_mask[:, None], other=0.0
            )
            w0 = tl.load(
                WA0 + offs_r[:, None] * stride_wr + offs_k[None, :] * stride_wk, mask=k_mask[None, :], other=0.0
            )
            acc = tl.where(m0, tl.dot(gh0, w0), 0.0)
            gh1 = tl.load(
                GH1 + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr, mask=m_mask[:, None], other=0.0
            )
            w1 = tl.load(
                WA1 + offs_r[:, None] * stride_wr + offs_k[None, :] * stride_wk, mask=k_mask[None, :], other=0.0
            )
            acc = acc + tl.where(m1, tl.dot(gh1, w1), 0.0)
            gh2 = tl.load(
                GH2 + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr, mask=m_mask[:, None], other=0.0
            )
            w2 = tl.load(
                WA2 + offs_r[:, None] * stride_wr + offs_k[None, :] * stride_wk, mask=k_mask[None, :], other=0.0
            )
            acc = acc + tl.where(m2, tl.dot(gh2, w2), 0.0)

        dx = tl.load(DX + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk, mask=mk_mask, other=0.0).to(
            tl.float32
        )
        dx = dx + acc * scale
        tl.store(
            DX + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            dx.to(DX.dtype.element_ty),
            mask=mk_mask,
        )

    @triton.jit(do_not_specialize=["M", "seed", "thresh16", "scale"])
    def _philox_lora_dwa_kernel(
        X,
        GH0,
        GH1,
        GH2,
        DW0,
        DW1,
        DW2,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_hm,
        stride_hr,
        SEED_PTR,
        seed,
        thresh16,
        scale,
        G: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_M: tl.constexpr,
        N_ROUNDS: tl.constexpr,
        USE_SEED_PTR: tl.constexpr,
    ):
        """Compute ``dW_a_g = gh_g^T @ (x * mask_g(seed) * scale)`` for ``g in 0..G-1`` in one read of ``x``."""
        pid_k = tl.program_id(0)
        pid_s = tl.program_id(1)
        k0 = pid_k * BK
        offs_k = k0 + tl.arange(0, BK)
        offs_r = tl.arange(0, R)
        k_mask = offs_k < K

        m_blocks = tl.cdiv(M, BM)
        b_per_split = tl.cdiv(m_blocks, SPLIT_M)
        b_start = pid_s * b_per_split
        b_end = tl.minimum(b_start + b_per_split, m_blocks)

        acc0 = tl.zeros((R, BK), dtype=tl.float32)
        acc1 = tl.zeros((R, BK), dtype=tl.float32)
        acc2 = tl.zeros((R, BK), dtype=tl.float32)

        s_u32 = _resolve_philox_seed(SEED_PTR, seed, USE_SEED_PTR)
        t16 = thresh16.to(tl.uint32)
        BK8: tl.constexpr = BK // 8
        BK4: tl.constexpr = BK // 4
        BK2: tl.constexpr = BK // 2
        for mb in range(b_start, b_end):
            m0 = mb * BM
            offs_m = m0 + tl.arange(0, BM)
            m_mask = offs_m < M
            x = tl.load(
                X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            x_s = (x.to(tl.float32) * scale).to(x.dtype)
            gh0 = tl.load(
                GH0 + offs_m[None, :] * stride_hm + offs_r[:, None] * stride_hr, mask=m_mask[None, :], other=0.0
            )

            if G == 1:
                c8 = (offs_m[:, None] * (K // 8) + (k0 // 8) + tl.arange(0, BK8)[None, :]).to(tl.uint32)
                r0, r1, r2, r3 = tl.randint4x(s_u32, c8, n_rounds=N_ROUNDS)
                u = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BM, BK2)).to(tl.uint32, bitcast=True)
                m0_ = tl.reshape(tl.join(u & 0xFFFF, u >> 16), (BM, BK)) >= t16
                acc0 = tl.dot(gh0, tl.where(m0_, x_s, 0.0), acc0)
            elif G == 2:
                c4 = (offs_m[:, None] * (K // 4) + (k0 // 4) + tl.arange(0, BK4)[None, :]).to(tl.uint32)
                r0, r1, r2, r3 = tl.randint4x(s_u32, c4, n_rounds=N_ROUNDS)
                u = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BM, BK)).to(tl.uint32, bitcast=True)
                m0_ = (u & 0xFFFF) >= t16
                m1_ = (u >> 16) >= t16
                gh1 = tl.load(
                    GH1 + offs_m[None, :] * stride_hm + offs_r[:, None] * stride_hr, mask=m_mask[None, :], other=0.0
                )
                acc0 = tl.dot(gh0, tl.where(m0_, x_s, 0.0), acc0)
                acc1 = tl.dot(gh1, tl.where(m1_, x_s, 0.0), acc1)
            else:
                c2 = (offs_m[:, None] * (K // 2) + (k0 // 2) + tl.arange(0, BK2)[None, :]).to(tl.uint32)
                r0, r1, r2, r3 = tl.randint4x(s_u32, c2, n_rounds=N_ROUNDS)
                u0 = r0.to(tl.uint32, bitcast=True)
                u1 = r1.to(tl.uint32, bitcast=True)
                u2 = r2.to(tl.uint32, bitcast=True)
                u3 = r3.to(tl.uint32, bitcast=True)
                m0_ = tl.reshape(tl.join(u0 & 0xFFFF, u2 & 0xFFFF), (BM, BK)) >= t16
                m1_ = tl.reshape(tl.join(u0 >> 16, u2 >> 16), (BM, BK)) >= t16
                m2_ = tl.reshape(tl.join(u1 & 0xFFFF, u3 & 0xFFFF), (BM, BK)) >= t16
                gh1 = tl.load(
                    GH1 + offs_m[None, :] * stride_hm + offs_r[:, None] * stride_hr, mask=m_mask[None, :], other=0.0
                )
                gh2 = tl.load(
                    GH2 + offs_m[None, :] * stride_hm + offs_r[:, None] * stride_hr, mask=m_mask[None, :], other=0.0
                )
                acc0 = tl.dot(gh0, tl.where(m0_, x_s, 0.0), acc0)
                acc1 = tl.dot(gh1, tl.where(m1_, x_s, 0.0), acc1)
                acc2 = tl.dot(gh2, tl.where(m2_, x_s, 0.0), acc2)

        if SPLIT_M == 1:
            tl.store(DW0 + offs_r[:, None] * K + offs_k[None, :], acc0.to(X.dtype.element_ty), mask=k_mask[None, :])
            if G >= 2:
                tl.store(
                    DW1 + offs_r[:, None] * K + offs_k[None, :], acc1.to(X.dtype.element_ty), mask=k_mask[None, :]
                )
            if G >= 3:
                tl.store(
                    DW2 + offs_r[:, None] * K + offs_k[None, :], acc2.to(X.dtype.element_ty), mask=k_mask[None, :]
                )
        else:
            base_off = pid_s * (R * K) + offs_r[:, None] * K + offs_k[None, :]
            tl.store(DW0 + base_off, acc0, mask=k_mask[None, :])
            if G >= 2:
                tl.store(DW1 + base_off, acc1, mask=k_mask[None, :])
            if G >= 3:
                tl.store(DW2 + base_off, acc2, mask=k_mask[None, :])


def supports_philox_lora(
    rows: int, cols: int, ranks: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> bool:
    """Return whether our fused Philox kernels support this shape/rank group."""
    return (
        HAS_TRITON
        and device.type == "cuda"
        and dtype in _SUPPORTED_DTYPES
        and 1 <= len(ranks) <= 3
        and len(set(ranks)) == 1
        and ranks[0] in _SUPPORTED_RANKS
        and rows >= 256
        and cols >= 1024
        and cols % 8 == 0
        # Keep uint32 Philox element counters strictly in-bounds (even for G=3 at K//2).
        and rows * (cols // 2) < (1 << 31)
    )


def philox_lora_a_fwd(
    x_2d: torch.Tensor, w_a_list: tuple[torch.Tensor, ...], seed: PhiloxSeed, p: float
) -> tuple[torch.Tensor, ...]:
    """Compute ``h_g = dropout(x_2d, seed, g, p) @ w_a_g^T`` for ``1 <= G <= 3`` adapters in one read of ``x_2d``."""
    g = len(w_a_list)
    m, k = x_2d.shape
    r = w_a_list[0].size(0)
    scale = 1.0 / (1.0 - p)
    thresh16 = _philox_thresh16(p)
    seed_ptr, seed_val, use_seed_ptr = _unpack_philox_seed(seed, x_2d)
    w_c = tuple(w if w.is_contiguous() else w.contiguous() for w in w_a_list)
    wa0 = w_c[0]
    wa1 = w_c[1] if g >= 2 else wa0
    wa2 = w_c[2] if g >= 3 else wa0
    bm = 32 if m <= 2048 else 64
    bk = 64
    dev_idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
    sk = _select_split_k(m, k, bm, bk, _device_sm_count(dev_idx))
    ctx = torch.cuda.device(x_2d.device) if dev_idx != torch.cuda.current_device() else nullcontext()
    with ctx:
        if sk == 1:
            h_buf = torch.empty((g, m, r), device=x_2d.device, dtype=x_2d.dtype)
            h0 = h_buf[0]
            h1 = h_buf[1] if g >= 2 else h0
            h2 = h_buf[2] if g >= 3 else h0
            _philox_lora_a_fwd_kernel[(triton.cdiv(m, bm), 1)](
                x_2d,
                wa0,
                wa1,
                wa2,
                h0,
                h1,
                h2,
                m,
                k,
                x_2d.stride(0),
                x_2d.stride(1),
                wa0.stride(0),
                wa0.stride(1),
                r,
                1,
                seed_ptr,
                seed_val,
                thresh16,
                scale,
                G=g,
                R=r,
                BM=bm,
                BK=bk,
                SPLIT_K=1,
                N_ROUNDS=_PHILOX_ROUNDS,
                USE_SEED_PTR=use_seed_ptr,
                num_warps=4,
                num_stages=3,
            )
            return h_buf.unbind(0)
        h_buf = torch.empty((g, sk, m, r), device=x_2d.device, dtype=torch.float32)
        h0 = h_buf[0]
        h1 = h_buf[1] if g >= 2 else h0
        h2 = h_buf[2] if g >= 3 else h0
        _philox_lora_a_fwd_kernel[(triton.cdiv(m, bm), sk)](
            x_2d,
            wa0,
            wa1,
            wa2,
            h0,
            h1,
            h2,
            m,
            k,
            x_2d.stride(0),
            x_2d.stride(1),
            wa0.stride(0),
            wa0.stride(1),
            r,
            1,
            seed_ptr,
            seed_val,
            thresh16,
            scale,
            G=g,
            R=r,
            BM=bm,
            BK=bk,
            SPLIT_K=sk,
            N_ROUNDS=_PHILOX_ROUNDS,
            USE_SEED_PTR=use_seed_ptr,
            num_warps=4,
            num_stages=3,
        )
        return h_buf.sum(dim=1, dtype=x_2d.dtype).unbind(0)


def philox_lora_dx_add_(
    dx_2d: torch.Tensor,
    gh_list: tuple[torch.Tensor, ...],
    w_a_list: tuple[torch.Tensor, ...],
    seed: PhiloxSeed,
    p: float,
) -> torch.Tensor:
    """In-place ``dx_2d += sum_g (gh_g @ w_a_g) * mask_g(seed) * scale`` reading and writing ``dx_2d`` once."""
    g = len(w_a_list)
    m, k = dx_2d.shape
    r = w_a_list[0].size(0)
    scale = 1.0 / (1.0 - p)
    thresh16 = _philox_thresh16(p)
    seed_ptr, seed_val, use_seed_ptr = _unpack_philox_seed(seed, dx_2d)
    gh_c = tuple(t if t.is_contiguous() else t.contiguous() for t in gh_list)
    w_c = tuple(w if w.is_contiguous() else w.contiguous() for w in w_a_list)
    gh0 = gh_c[0]
    gh1 = gh_c[1] if g >= 2 else gh0
    gh2 = gh_c[2] if g >= 3 else gh0
    wa0 = w_c[0]
    wa1 = w_c[1] if g >= 2 else wa0
    wa2 = w_c[2] if g >= 3 else wa0
    bm, bk = 64, 128
    dev_idx = dx_2d.device.index if dx_2d.device.index is not None else torch.cuda.current_device()
    ctx = torch.cuda.device(dx_2d.device) if dev_idx != torch.cuda.current_device() else nullcontext()
    with ctx:
        _philox_lora_dx_add_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
            dx_2d,
            gh0,
            gh1,
            gh2,
            wa0,
            wa1,
            wa2,
            m,
            k,
            dx_2d.stride(0),
            dx_2d.stride(1),
            gh0.stride(0),
            gh0.stride(1),
            wa0.stride(0),
            wa0.stride(1),
            seed_ptr,
            seed_val,
            thresh16,
            scale,
            G=g,
            R=r,
            BM=bm,
            BK=bk,
            N_ROUNDS=_PHILOX_ROUNDS,
            USE_SEED_PTR=use_seed_ptr,
            num_warps=4,
            num_stages=2,
        )
    return dx_2d


def philox_lora_dwa(
    x_2d: torch.Tensor, gh_list: tuple[torch.Tensor, ...], seed: PhiloxSeed, p: float
) -> tuple[torch.Tensor, ...]:
    """Compute ``dW_a_g = gh_g^T @ dropout(x_2d, seed, g, p)`` for ``1 <= G <= 3`` adapters in one read of ``x_2d``."""
    g = len(gh_list)
    m, k = x_2d.shape
    r = gh_list[0].size(1)
    scale = 1.0 / (1.0 - p)
    thresh16 = _philox_thresh16(p)
    seed_ptr, seed_val, use_seed_ptr = _unpack_philox_seed(seed, x_2d)
    gh_c = tuple(t if t.is_contiguous() else t.contiguous() for t in gh_list)
    gh0 = gh_c[0]
    gh1 = gh_c[1] if g >= 2 else gh0
    gh2 = gh_c[2] if g >= 3 else gh0
    bm, bk = 64, 64
    dev_idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
    sm = _select_split_m(m, k, bm, bk, _device_sm_count(dev_idx))
    ctx = torch.cuda.device(x_2d.device) if dev_idx != torch.cuda.current_device() else nullcontext()
    with ctx:
        if sm == 1:
            dw_buf = torch.empty((g, r, k), device=x_2d.device, dtype=x_2d.dtype)
            d0 = dw_buf[0]
            d1 = dw_buf[1] if g >= 2 else d0
            d2 = dw_buf[2] if g >= 3 else d0
            _philox_lora_dwa_kernel[(triton.cdiv(k, bk), 1)](
                x_2d,
                gh0,
                gh1,
                gh2,
                d0,
                d1,
                d2,
                m,
                k,
                x_2d.stride(0),
                x_2d.stride(1),
                gh0.stride(0),
                gh0.stride(1),
                seed_ptr,
                seed_val,
                thresh16,
                scale,
                G=g,
                R=r,
                BM=bm,
                BK=bk,
                SPLIT_M=1,
                N_ROUNDS=_PHILOX_ROUNDS,
                USE_SEED_PTR=use_seed_ptr,
                num_warps=4,
                num_stages=3,
            )
            return dw_buf.unbind(0)
        dw_buf = torch.empty((g, sm, r, k), device=x_2d.device, dtype=torch.float32)
        d0 = dw_buf[0]
        d1 = dw_buf[1] if g >= 2 else d0
        d2 = dw_buf[2] if g >= 3 else d0
        _philox_lora_dwa_kernel[(triton.cdiv(k, bk), sm)](
            x_2d,
            gh0,
            gh1,
            gh2,
            d0,
            d1,
            d2,
            m,
            k,
            x_2d.stride(0),
            x_2d.stride(1),
            gh0.stride(0),
            gh0.stride(1),
            seed_ptr,
            seed_val,
            thresh16,
            scale,
            G=g,
            R=r,
            BM=bm,
            BK=bk,
            SPLIT_M=sm,
            N_ROUNDS=_PHILOX_ROUNDS,
            USE_SEED_PTR=use_seed_ptr,
            num_warps=4,
            num_stages=3,
        )
        return dw_buf.sum(dim=1, dtype=x_2d.dtype).unbind(0)
