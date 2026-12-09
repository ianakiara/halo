"""Half-split rotary embedding for grouped-query attention."""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from halo.kernels.centered_rmsnorm import fused_weightless_rmsnorm

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DYNAMIC = ("tokens", "seq", "q_heads")
_NORM_ROPE_BWD_DYNAMIC = ("tokens", "seq", "q_heads_out", "inv_q_offset")
_NORM_ROPE_FWD_PTRS = ("Q", "K", "C", "S", "OQ", "OK", "INV")
_NORM_ROPE_BWD_PTRS = ("Q", "K", "C", "S", "DQ_ROT", "DK_ROT", "INV", "DQ_OUT", "DK_OUT")

if triton is not None:

    @triton.jit(do_not_specialize=_DYNAMIC)
    def _rotate(
        Q,
        K,
        C,
        S,
        OQ,
        OK,
        tokens,
        seq,
        q_heads,
        qb,
        qs,
        qh,
        qd,
        kb,
        ks,
        kh,
        kd,
        oqb,
        oqs,
        oqh,
        oqd,
        okb,
        oks,
        okh,
        okd,
        cb,
        cs,
        cd,
        sb,
        ss,
        sd,
        D: tl.constexpr,
        HALF: tl.constexpr,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
        TAIL: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        batch = (row // seq).to(tl.int64)
        pos = (row % seq).to(tl.int64)
        head = tl.program_id(1)
        is_q = head < q_heads
        head = tl.where(is_q, head, head - q_heads).to(tl.int64)
        x_ptr = tl.where(is_q, Q, K)
        out_ptr = tl.where(is_q, OQ, OK)
        x_base = batch * tl.where(is_q, qb, kb) + pos * tl.where(is_q, qs, ks) + head * tl.where(is_q, qh, kh)
        out_base = batch * tl.where(is_q, oqb, okb) + pos * tl.where(is_q, oqs, oks) + head * tl.where(is_q, oqh, okh)
        x_step = tl.where(is_q, qd, kd)
        out_step = tl.where(is_q, oqd, okd)
        col = tl.arange(0, COLS)
        valid = (row[:, None] < tokens) & (col[None, :] < HALF)
        x1 = tl.load(x_ptr + x_base[:, None] + col[None, :] * x_step, valid, 0).to(tl.float32)
        x2 = tl.load(x_ptr + x_base[:, None] + (col[None, :] + HALF) * x_step, valid, 0).to(tl.float32)
        c_base = batch * cb + pos * cs
        s_base = batch * sb + pos * ss
        c1 = tl.load(C + c_base[:, None] + col[None, :] * cd, valid, 0).to(tl.float32)
        c2 = tl.load(C + c_base[:, None] + (col[None, :] + HALF) * cd, valid, 0).to(tl.float32)
        s1 = tl.load(S + s_base[:, None] + col[None, :] * sd, valid, 0).to(tl.float32)
        s2 = tl.load(S + s_base[:, None] + (col[None, :] + HALF) * sd, valid, 0).to(tl.float32)
        dtype: tl.constexpr = out_ptr.dtype.element_ty
        # Eager rounds each product before the sum, including the two input-gradient branches.
        a1 = (x1 * c1).to(dtype).to(tl.float32)
        a2 = (x2 * c2).to(dtype).to(tl.float32)
        if BACKWARD:
            b1 = (x2 * s2).to(dtype).to(tl.float32)
            b2 = -(x1 * s1).to(dtype).to(tl.float32)
        else:
            b1 = (-x2 * s1).to(dtype).to(tl.float32)
            b2 = (x1 * s2).to(dtype).to(tl.float32)
        tl.store(out_ptr + out_base[:, None] + col[None, :] * out_step, a1 + b1, valid)
        tl.store(out_ptr + out_base[:, None] + (col[None, :] + HALF) * out_step, a2 + b2, valid)
        if TAIL > 0:
            tail = 2 * HALF + tl.arange(0, TAIL)
            valid_tail = (row[:, None] < tokens) & (tail[None, :] < D)
            value = tl.load(x_ptr + x_base[:, None] + tail[None, :] * x_step, valid_tail, 0)
            tl.store(out_ptr + out_base[:, None] + tail[None, :] * out_step, value, valid_tail)

    @triton.jit(do_not_specialize=_DYNAMIC, do_not_specialize_on_alignment=_NORM_ROPE_FWD_PTRS)
    def _norm_rope_fwd(
        Q,
        K,
        C,
        S,
        OQ,
        OK,
        INV,
        tokens,
        seq,
        q_heads,
        eps,
        q_scale,
        k_scale,
        qb,
        qs,
        qh,
        qd,
        kb,
        ks,
        kh,
        kd,
        oqb,
        oqs,
        oqh,
        oqd,
        okb,
        oks,
        okh,
        okd,
        cb,
        cs,
        cd,
        sb,
        ss,
        sd,
        D: tl.constexpr,
        HALF: tl.constexpr,
        COLS: tl.constexpr,
        TAIL: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        HAS_Q_SCALE: tl.constexpr,
        HAS_K_SCALE: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        batch = row // seq
        pos = row % seq
        head_idx = tl.program_id(1).to(tl.int64)
        is_q = head_idx < q_heads
        head = tl.where(is_q, head_idx, head_idx - q_heads)
        x_ptr = tl.where(is_q, Q, K)
        out_ptr = tl.where(is_q, OQ, OK)
        x_base = batch * tl.where(is_q, qb, kb) + pos * tl.where(is_q, qs, ks) + head * tl.where(is_q, qh, kh)
        out_base = batch * tl.where(is_q, oqb, okb) + pos * tl.where(is_q, oqs, oks) + head * tl.where(is_q, oqh, okh)
        x_step = tl.where(is_q, qd, kd)
        out_step = tl.where(is_q, oqd, okd)
        in_dtype: tl.constexpr = Q.dtype.element_ty
        out_dtype: tl.constexpr = OQ.dtype.element_ty

        valid_r = row < tokens
        col = tl.arange(0, COLS).to(tl.int64)
        if HAS_ROPE:
            valid1 = valid_r[:, None] & (col[None, :] < HALF)
            x1 = tl.load(x_ptr + x_base[:, None] + col[None, :] * x_step, valid1, 0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base[:, None] + (col[None, :] + HALF) * x_step, valid1, 0.0).to(tl.float32)
            sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=1)
            if TAIL > 0:
                tail = 2 * HALF + tl.arange(0, TAIL).to(tl.int64)
                valid_t = valid_r[:, None] & (tail[None, :] < D)
                xt = tl.load(x_ptr + x_base[:, None] + tail[None, :] * x_step, valid_t, 0.0).to(tl.float32)
                sum_sq = sum_sq + tl.sum(xt * xt, axis=1)
            inv_rms = tl.rsqrt(sum_sq * (1.0 / D) + eps)
            tl.store(INV + head_idx * tokens + row, inv_rms, valid_r)
            n1 = (x1 * inv_rms[:, None]).to(in_dtype)
            n2 = (x2 * inv_rms[:, None]).to(in_dtype)
            if HAS_Q_SCALE or HAS_K_SCALE:
                scale = tl.where(is_q, q_scale, k_scale)
                n1 = (n1.to(tl.float32) * scale).to(in_dtype)
                n2 = (n2.to(tl.float32) * scale).to(in_dtype)
            n1_f = n1.to(tl.float32)
            n2_f = n2.to(tl.float32)
            c_base = batch * cb + pos * cs
            s_base = batch * sb + pos * ss
            c1 = tl.load(C + c_base[:, None] + col[None, :] * cd, valid1, 0.0).to(tl.float32)
            c2 = tl.load(C + c_base[:, None] + (col[None, :] + HALF) * cd, valid1, 0.0).to(tl.float32)
            s1 = tl.load(S + s_base[:, None] + col[None, :] * sd, valid1, 0.0).to(tl.float32)
            s2 = tl.load(S + s_base[:, None] + (col[None, :] + HALF) * sd, valid1, 0.0).to(tl.float32)
            a1 = (n1_f * c1).to(out_dtype).to(tl.float32)
            a2 = (n2_f * c2).to(out_dtype).to(tl.float32)
            b1 = (-n2_f * s1).to(out_dtype).to(tl.float32)
            b2 = (n1_f * s2).to(out_dtype).to(tl.float32)
            tl.store(out_ptr + out_base[:, None] + col[None, :] * out_step, (a1 + b1).to(out_dtype), valid1)
            tl.store(out_ptr + out_base[:, None] + (col[None, :] + HALF) * out_step, (a2 + b2).to(out_dtype), valid1)
            if TAIL > 0:
                nt = (xt * inv_rms[:, None]).to(in_dtype)
                if HAS_Q_SCALE or HAS_K_SCALE:
                    nt = (nt.to(tl.float32) * scale).to(in_dtype)
                tl.store(out_ptr + out_base[:, None] + tail[None, :] * out_step, nt.to(out_dtype), valid_t)
        else:
            valid = valid_r[:, None] & (col[None, :] < D)
            x = tl.load(x_ptr + x_base[:, None] + col[None, :] * x_step, valid, 0.0).to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / D) + eps)
            tl.store(INV + head_idx * tokens + row, inv_rms, valid_r)
            n = (x * inv_rms[:, None]).to(in_dtype)
            if HAS_Q_SCALE or HAS_K_SCALE:
                scale = tl.where(is_q, q_scale, k_scale)
                n = (n.to(tl.float32) * scale).to(in_dtype)
            tl.store(out_ptr + out_base[:, None] + col[None, :] * out_step, n.to(out_dtype), valid)

    @triton.jit(do_not_specialize=_NORM_ROPE_BWD_DYNAMIC, do_not_specialize_on_alignment=_NORM_ROPE_BWD_PTRS)
    def _norm_rope_bwd(
        Q,
        K,
        C,
        S,
        DQ_ROT,
        DK_ROT,
        INV,
        DQ_OUT,
        DK_OUT,
        tokens,
        seq,
        q_heads_out,
        inv_q_offset,
        q_scale,
        k_scale,
        qb,
        qs,
        qh,
        qd,
        kb,
        ks,
        kh,
        kd,
        dqrb,
        dqrs,
        dqrh,
        dqrd,
        dkrb,
        dkrs,
        dkrh,
        dkrd,
        dqob,
        dqos,
        dqoh,
        dqod,
        dkob,
        dkos,
        dkoh,
        dkod,
        cb,
        cs,
        cd,
        sb,
        ss,
        sd,
        D: tl.constexpr,
        HALF: tl.constexpr,
        COLS: tl.constexpr,
        TAIL: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        HAS_Q_SCALE: tl.constexpr,
        HAS_K_SCALE: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        batch = row // seq
        pos = row % seq
        head_idx = tl.program_id(1).to(tl.int64)
        is_q = head_idx < q_heads_out
        head = tl.where(is_q, head_idx, head_idx - q_heads_out)
        inv_head = head_idx + tl.where(is_q, 0, inv_q_offset)
        x_ptr = tl.where(is_q, Q, K)
        dy_ptr = tl.where(is_q, DQ_ROT, DK_ROT)
        dx_ptr = tl.where(is_q, DQ_OUT, DK_OUT)
        x_base = batch * tl.where(is_q, qb, kb) + pos * tl.where(is_q, qs, ks) + head * tl.where(is_q, qh, kh)
        dy_base = (
            batch * tl.where(is_q, dqrb, dkrb) + pos * tl.where(is_q, dqrs, dkrs) + head * tl.where(is_q, dqrh, dkrh)
        )
        dx_base = (
            batch * tl.where(is_q, dqob, dkob) + pos * tl.where(is_q, dqos, dkos) + head * tl.where(is_q, dqoh, dkoh)
        )
        x_step = tl.where(is_q, qd, kd)
        dy_step = tl.where(is_q, dqrd, dkrd)
        dx_step = tl.where(is_q, dqod, dkod)
        in_dtype: tl.constexpr = Q.dtype.element_ty

        valid_r = row < tokens
        inv_rms = tl.load(INV + inv_head * tokens + row, valid_r, 0.0)
        col = tl.arange(0, COLS).to(tl.int64)
        if HAS_ROPE:
            valid1 = valid_r[:, None] & (col[None, :] < HALF)
            dy1 = tl.load(dy_ptr + dy_base[:, None] + col[None, :] * dy_step, valid1, 0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + dy_base[:, None] + (col[None, :] + HALF) * dy_step, valid1, 0.0).to(tl.float32)
            c_base = batch * cb + pos * cs
            s_base = batch * sb + pos * ss
            c1 = tl.load(C + c_base[:, None] + col[None, :] * cd, valid1, 0.0).to(tl.float32)
            c2 = tl.load(C + c_base[:, None] + (col[None, :] + HALF) * cd, valid1, 0.0).to(tl.float32)
            s1 = tl.load(S + s_base[:, None] + col[None, :] * sd, valid1, 0.0).to(tl.float32)
            s2 = tl.load(S + s_base[:, None] + (col[None, :] + HALF) * sd, valid1, 0.0).to(tl.float32)
            a1 = (dy1 * c1).to(in_dtype).to(tl.float32)
            b1 = (dy2 * s2).to(in_dtype).to(tl.float32)
            dn1 = (a1 + b1).to(in_dtype).to(tl.float32)
            a2 = (dy2 * c2).to(in_dtype).to(tl.float32)
            b2 = -(dy1 * s1).to(in_dtype).to(tl.float32)
            dn2 = (a2 + b2).to(in_dtype).to(tl.float32)
            if HAS_Q_SCALE or HAS_K_SCALE:
                scale = tl.where(is_q, q_scale, k_scale)
                dn1 = (dn1 * scale).to(in_dtype).to(tl.float32)
                dn2 = (dn2 * scale).to(in_dtype).to(tl.float32)
            x1 = tl.load(x_ptr + x_base[:, None] + col[None, :] * x_step, valid1, 0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base[:, None] + (col[None, :] + HALF) * x_step, valid1, 0.0).to(tl.float32)
            dot = tl.sum(dn1 * x1 + dn2 * x2, axis=1)
            if TAIL > 0:
                tail = 2 * HALF + tl.arange(0, TAIL).to(tl.int64)
                valid_t = valid_r[:, None] & (tail[None, :] < D)
                dnt = (
                    tl.load(dy_ptr + dy_base[:, None] + tail[None, :] * dy_step, valid_t, 0.0)
                    .to(in_dtype)
                    .to(tl.float32)
                )
                if HAS_Q_SCALE or HAS_K_SCALE:
                    dnt = (dnt * scale).to(in_dtype).to(tl.float32)
                xt = tl.load(x_ptr + x_base[:, None] + tail[None, :] * x_step, valid_t, 0.0).to(tl.float32)
                dot = dot + tl.sum(dnt * xt, axis=1)
            coeff = dot * (inv_rms * inv_rms * inv_rms) * (1.0 / D)
            dx1 = dn1 * inv_rms[:, None] - x1 * coeff[:, None]
            dx2 = dn2 * inv_rms[:, None] - x2 * coeff[:, None]
            tl.store(dx_ptr + dx_base[:, None] + col[None, :] * dx_step, dx1.to(in_dtype), valid1)
            tl.store(dx_ptr + dx_base[:, None] + (col[None, :] + HALF) * dx_step, dx2.to(in_dtype), valid1)
            if TAIL > 0:
                dxt = dnt * inv_rms[:, None] - xt * coeff[:, None]
                tl.store(dx_ptr + dx_base[:, None] + tail[None, :] * dx_step, dxt.to(in_dtype), valid_t)
        else:
            valid = valid_r[:, None] & (col[None, :] < D)
            dn = tl.load(dy_ptr + dy_base[:, None] + col[None, :] * dy_step, valid, 0.0).to(in_dtype).to(tl.float32)
            if HAS_Q_SCALE or HAS_K_SCALE:
                scale = tl.where(is_q, q_scale, k_scale)
                dn = (dn * scale).to(in_dtype).to(tl.float32)
            x = tl.load(x_ptr + x_base[:, None] + col[None, :] * x_step, valid, 0.0).to(tl.float32)
            dot = tl.sum(dn * x, axis=1)
            coeff = dot * (inv_rms * inv_rms * inv_rms) * (1.0 / D)
            dx = dn * inv_rms[:, None] - x * coeff[:, None]
            tl.store(dx_ptr + dx_base[:, None] + col[None, :] * dx_step, dx.to(in_dtype), valid)


def _strides(x, head_axis, seq_axis):
    strides = x.stride()
    return strides[0], strides[seq_axis], strides[head_axis], strides[3]


def _table_strides(x):
    batch, seq, dim = x.stride()
    return batch if x.size(0) > 1 else 0, seq if x.size(1) > 1 else 0, dim


def _launch(q, k, cos, sin, head_axis, dtype, *, backward):
    seq_axis = 3 - head_axis
    like = q if q is not None else k
    q_out = torch.empty_like(q, dtype=dtype) if q is not None else None
    k_out = torch.empty_like(k, dtype=dtype) if k is not None else None
    q_heads = q.size(head_axis) if q is not None else 0
    k_heads = k.size(head_axis) if k is not None else 0
    q = q if q is not None else k
    k = k if k is not None else q
    oq = q_out if q_out is not None else k_out
    ok = k_out if k_out is not None else q_out
    seq = like.size(seq_axis)
    tokens = like.size(0) * seq
    width = like.size(-1)
    half = cos.size(-1) // 2
    tail = width - 2 * half
    rows = 4
    device = like.device
    with torch.cuda.device(device) if device.index != torch.cuda.current_device() else nullcontext():
        _rotate[((tokens + rows - 1) // rows, q_heads + k_heads)](
            q,
            k,
            cos,
            sin,
            oq,
            ok,
            tokens,
            seq,
            q_heads,
            *_strides(q, head_axis, seq_axis),
            *_strides(k, head_axis, seq_axis),
            *_strides(oq, head_axis, seq_axis),
            *_strides(ok, head_axis, seq_axis),
            *_table_strides(cos),
            *_table_strides(sin),
            width,
            half,
            rows,
            1 << (half - 1).bit_length(),
            1 << (tail - 1).bit_length() if tail else 0,
            backward,
            enable_fp_fusion=False,
        )
    return q_out, k_out


class _RotaryEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, unsqueeze_dim):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cos, sin)
        ctx.head_axis = unsqueeze_dim
        ctx.dtype = q.dtype
        return _launch(q, k, cos, sin, unsqueeze_dim, torch.promote_types(q.dtype, cos.dtype), backward=False)

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk):
        dq = dq if ctx.needs_input_grad[0] else None
        dk = dk if ctx.needs_input_grad[1] else None
        if dq is None and dk is None:
            return None, None, None, None, None
        cos, sin = ctx.saved_tensors
        dq, dk = _launch(dq, dk, cos, sin, ctx.head_axis, ctx.dtype, backward=True)
        return dq, dk, None, None, None


def _can_fuse(q, k, cos, sin, unsqueeze_dim):
    tensors = (q, k, cos, sin)
    if not (
        triton is not None
        and not torch.compiler.is_compiling()
        and type(q) is type(k) is type(cos) is type(sin) is torch.Tensor
        and q.is_cuda
        and q.device == k.device == cos.device == sin.device
        and q.dtype == k.dtype
        and cos.dtype == sin.dtype
        and q.dtype in _DTYPES
        and cos.dtype in _DTYPES
        and q.ndim == k.ndim == 4
        and cos.ndim == sin.ndim == 3
        and type(unsqueeze_dim) is int
        and unsqueeze_dim in (1, 2)
        and not (cos.requires_grad or sin.requires_grad)
        and not torch.overrides.has_torch_function(tensors)
        and not is_in_torch_dispatch_mode()
        and all(t.layout == torch.strided and not t.is_neg() for t in tensors)
    ):
        return False
    seq_axis = 3 - unsqueeze_dim
    rotary_dim = cos.size(-1)
    return (
        q.numel() > 0
        and k.numel() > 0
        and q.size(0) == k.size(0)
        and q.size(seq_axis) == k.size(seq_axis)
        and q.size(-1) == k.size(-1)
        and 0 < rotary_dim <= q.size(-1) <= 8192
        and rotary_dim % 2 == 0
        and sin.size(-1) == rotary_dim
        and cos.size(0) in (1, q.size(0))
        and sin.size(0) in (1, q.size(0))
        and cos.size(1) in (1, q.size(seq_axis))
        and sin.size(1) in (1, q.size(seq_axis))
    )


def _eager_rotary(q, k, cos, sin, unsqueeze_dim):
    width = cos.size(-1)
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)

    def rotate(x):
        x_rot = x[..., :width]
        half = x_rot.size(-1) // 2
        rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
        embed = x_rot * cos + rotated * sin
        return embed if x.size(-1) == width else torch.cat((embed, x[..., width:]), dim=-1)

    return rotate(q), rotate(k)


def fused_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1, *, fallback=_eager_rotary):
    """Rotate both head groups over the table width and pass through any remaining features."""
    if _can_fuse(q, k, cos, sin, unsqueeze_dim):
        return _RotaryEmbedding.apply(q, k, cos, sin, unsqueeze_dim)
    return fallback(q, k, cos, sin, unsqueeze_dim)


def _norm_rope_geometry(width: int, cos: torch.Tensor | None) -> tuple[int, int, int, bool]:
    if cos is None:
        return 0, 1 << (width - 1).bit_length(), 0, False
    half = cos.size(-1) // 2
    tail = width - 2 * half
    return half, 1 << (half - 1).bit_length(), 1 << (tail - 1).bit_length() if tail else 0, True


class _WeightlessNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, eps: float, q_scale: float, k_scale: float, head_axis: int):
        ctx.set_materialize_grads(False)
        seq_axis = 3 - head_axis
        out_dtype = torch.promote_types(q.dtype, cos.dtype) if cos is not None else q.dtype
        q_out = torch.empty(q.shape, device=q.device, dtype=out_dtype)
        k_out = torch.empty(k.shape, device=k.device, dtype=out_dtype)
        q_heads, k_heads = q.size(head_axis), k.size(head_axis)
        seq = q.size(seq_axis)
        tokens = q.size(0) * seq
        width = q.size(-1)
        inv_rms = torch.empty((q_heads + k_heads, tokens), device=q.device, dtype=torch.float32)
        half, cols, tail, has_rope = _norm_rope_geometry(width, cos)
        rows = 16 if tokens >= 512 else 4
        c_ptr = cos if cos is not None else q
        s_ptr = sin if sin is not None else q
        c_strides = _table_strides(cos) if cos is not None else (0, 0, 0)
        s_strides = _table_strides(sin) if sin is not None else (0, 0, 0)
        device = q.device
        with torch.cuda.device(device) if device.index != torch.cuda.current_device() else nullcontext():
            _norm_rope_fwd[((tokens + rows - 1) // rows, q_heads + k_heads)](
                q,
                k,
                c_ptr,
                s_ptr,
                q_out,
                k_out,
                inv_rms,
                tokens,
                seq,
                q_heads,
                eps,
                q_scale,
                k_scale,
                *_strides(q, head_axis, seq_axis),
                *_strides(k, head_axis, seq_axis),
                *_strides(q_out, head_axis, seq_axis),
                *_strides(k_out, head_axis, seq_axis),
                *c_strides,
                *s_strides,
                width,
                half,
                cols,
                tail,
                has_rope,
                q_scale != 1.0,
                k_scale != 1.0,
                rows,
                num_warps=4,
                enable_fp_fusion=False,
            )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(q, k, cos, sin, inv_rms)
            ctx.meta = (head_axis, q_scale, k_scale)
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_rot, dk_rot):
        dq_needed = ctx.needs_input_grad[0] and dq_rot is not None
        dk_needed = ctx.needs_input_grad[1] and dk_rot is not None
        if not (dq_needed or dk_needed):
            return (None,) * 8
        q, k, cos, sin, inv_rms = ctx.saved_tensors
        head_axis, q_scale, k_scale = ctx.meta
        seq_axis = 3 - head_axis
        q_heads, k_heads = q.size(head_axis), k.size(head_axis)
        if dq_needed and dq_rot.is_neg():
            dq_rot = dq_rot.resolve_neg().contiguous()
        if dk_needed and dk_rot.is_neg():
            dk_rot = dk_rot.resolve_neg().contiguous()
        dq_out = torch.empty(q.shape, device=q.device, dtype=q.dtype) if dq_needed else None
        dk_out = torch.empty(k.shape, device=k.device, dtype=k.dtype) if dk_needed else None
        dq_r = dq_rot if dq_needed else dk_rot
        dk_r = dk_rot if dk_needed else dq_rot
        dq_o = dq_out if dq_out is not None else dk_out
        dk_o = dk_out if dk_out is not None else dq_out
        seq = q.size(seq_axis)
        tokens = q.size(0) * seq
        width = q.size(-1)
        half, cols, tail, has_rope = _norm_rope_geometry(width, cos)
        rows = 16 if tokens >= 512 else 4
        q_heads_out = q_heads if dq_needed else 0
        k_heads_out = k_heads if dk_needed else 0
        inv_q_offset = 0 if dq_needed else q_heads
        c_ptr = cos if cos is not None else q
        s_ptr = sin if sin is not None else q
        c_strides = _table_strides(cos) if cos is not None else (0, 0, 0)
        s_strides = _table_strides(sin) if sin is not None else (0, 0, 0)
        device = q.device
        with torch.cuda.device(device) if device.index != torch.cuda.current_device() else nullcontext():
            _norm_rope_bwd[((tokens + rows - 1) // rows, q_heads_out + k_heads_out)](
                q,
                k,
                c_ptr,
                s_ptr,
                dq_r,
                dk_r,
                inv_rms,
                dq_o,
                dk_o,
                tokens,
                seq,
                q_heads_out,
                inv_q_offset,
                q_scale,
                k_scale,
                *_strides(q, head_axis, seq_axis),
                *_strides(k, head_axis, seq_axis),
                *_strides(dq_r, head_axis, seq_axis),
                *_strides(dk_r, head_axis, seq_axis),
                *_strides(dq_o, head_axis, seq_axis),
                *_strides(dk_o, head_axis, seq_axis),
                *c_strides,
                *s_strides,
                width,
                half,
                cols,
                tail,
                has_rope,
                q_scale != 1.0,
                k_scale != 1.0,
                rows,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return dq_out, dk_out, None, None, None, None, None, None


def _can_fuse_norm_rope(q, k, cos, sin, unsqueeze_dim) -> bool:
    if (cos is None) != (sin is None):
        return False
    if cos is not None:
        return _can_fuse(q, k, cos, sin, unsqueeze_dim) and q.size(-1) <= 1024
    return (
        triton is not None
        and not torch.compiler.is_compiling()
        and type(q) is type(k) is torch.Tensor
        and q.is_cuda
        and q.device == k.device
        and q.dtype == k.dtype
        and q.dtype in _DTYPES
        and q.ndim == k.ndim == 4
        and type(unsqueeze_dim) is int
        and unsqueeze_dim in (1, 2)
        and not torch.overrides.has_torch_function((q, k))
        and not is_in_torch_dispatch_mode()
        and q.layout == k.layout == torch.strided
        and not (q.is_neg() or k.is_neg())
        and q.numel() > 0
        and k.numel() > 0
        and q.size(0) == k.size(0)
        and q.size(3 - unsqueeze_dim) == k.size(3 - unsqueeze_dim)
        and q.size(-1) == k.size(-1)
        and 0 < q.size(-1) <= 1024
    )


def fused_weightless_rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    q_scale: float = 1.0,
    k_scale: float = 1.0,
    unsqueeze_dim: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse weightless Q/K RMSNorm, scaling, and optional rotary embedding in one launch."""
    if _can_fuse_norm_rope(q, k, cos, sin, unsqueeze_dim):
        return _WeightlessNormRope.apply(q, k, cos, sin, float(eps), float(q_scale), float(k_scale), unsqueeze_dim)
    qn = fused_weightless_rmsnorm(q, eps, q_scale)
    kn = fused_weightless_rmsnorm(k, eps, k_scale)
    if cos is None or sin is None:
        return qn, kn
    return fused_rotary_pos_emb(qn, kn, cos, sin, unsqueeze_dim)
