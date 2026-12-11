"""Vocabulary-tiled linear cross-entropy with an optional logit softcap."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from halo.kernels.fp32_matmul import mm_fp32, to_autocast_dtype

try:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra.libdevice import tanh as _libdevice_tanh
    except ImportError:
        _libdevice_tanh = None

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _libdevice_tanh = None
    _HAS_TRITON = False

VOCAB_TILE = 16_384
_BLOCK = 1024
_SINGLE_PASS_BLOCK = 4096
# Cap the reusable single-pass [chunk, vocab] logits buffer to 512 MiB (1024 MiB on small/medium batches <=4096 kept).
_SINGLE_PASS_BUFFER_BYTES = 512 * 1024 * 1024
_SINGLE_PASS_MEDIUM_BUFFER_BYTES = 1024 * 1024 * 1024
_REDUCTIONS = ("mean", "sum", "none")

if _HAS_TRITON:
    _HAS_LIBDEVICE_TANH = tl.constexpr(_libdevice_tanh is not None)

    @triton.jit
    def _tanh(x):
        if _HAS_LIBDEVICE_TANH:
            return _libdevice_tanh(x)
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit
    def _capped(x, cap, inv_cap, DTYPE: tl.constexpr, HAS_CAP: tl.constexpr, FP32_SOFTCAP: tl.constexpr):
        if HAS_CAP:
            if FP32_SOFTCAP:
                t = _tanh(x * inv_cap)
                return t * cap, t
            else:
                t = _tanh((x / cap).to(DTYPE).to(tl.float32)).to(DTYPE).to(tl.float32)
                return (t * cap).to(DTYPE).to(tl.float32), t
        else:
            return x, x

    @triton.jit(do_not_specialize=["cols", "vocab_start"])
    def _forward_tile_kernel(
        raw_ptr,
        target_ptr,
        max_ptr,
        sum_ptr,
        target_logit_ptr,
        argmax_ptr,
        moment_ptr,
        cols,
        vocab_start,
        cap,
        inv_cap,
        logit_scale,
        HAS_CAP: tl.constexpr,
        TRACK_ARGMAX: tl.constexpr,
        BLOCK: tl.constexpr,
        FP32_SOFTCAP: tl.constexpr = False,
        SCALE_LOGITS: tl.constexpr = False,
        TRACK_ENTROPY: tl.constexpr = False,
    ):
        row = tl.program_id(0)
        base = raw_ptr + row.to(tl.int64) * cols
        target = tl.load(target_ptr + row)
        dtype: tl.constexpr = raw_ptr.dtype.element_ty
        if target >= 0:
            running_max = tl.load(max_ptr + row)
            running_sum = tl.load(sum_ptr + row)
            target_logit = tl.load(target_logit_ptr + row)
            running_argmax = tl.load(argmax_ptr + row) if TRACK_ARGMAX else tl.zeros((), dtype=tl.int64)
            moment = tl.load(moment_ptr + row) if TRACK_ENTROPY else tl.full((), 0.0, tl.float32)
            for start in range(0, cols, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                keep = offs < cols
                raw = tl.load(base + offs, mask=keep, other=0.0).to(tl.float32)
                if SCALE_LOGITS:
                    raw = (raw * logit_scale).to(dtype).to(tl.float32)
                z, _tanh_value = _capped(raw, cap, inv_cap, dtype, HAS_CAP, FP32_SOFTCAP)
                z = tl.where(keep, z, float("-inf"))
                target_logit += tl.sum(tl.where((vocab_start + offs == target) & keep, z, 0.0), axis=0)
                if TRACK_ARGMAX:
                    tile_max, tile_idx = tl.max(z, axis=0, return_indices=True)
                    better = tile_max > running_max
                    running_argmax = tl.where(better, (vocab_start + start + tile_idx).to(tl.int64), running_argmax)
                else:
                    tile_max = tl.max(z, axis=0)
                new_max = tl.maximum(running_max, tile_max)
                scale_prev = tl.where(running_max == new_max, 1.0, tl.exp(running_max - new_max))
                exp_z = tl.where(z == float("-inf"), 0.0, tl.exp(z - new_max))
                if TRACK_ENTROPY:
                    # Keep the exponential moment centered at the running maximum.
                    shift = tl.where((scale_prev > 0.0) & (running_max != new_max), running_max - new_max, 0.0)
                    centered = tl.where(exp_z > 0.0, z - new_max, 0.0)
                    moment = (moment + running_sum * shift) * scale_prev + tl.sum(exp_z * centered, axis=0)
                running_sum = running_sum * scale_prev + tl.sum(exp_z, axis=0)
                running_max = new_max
            tl.store(max_ptr + row, running_max)
            tl.store(sum_ptr + row, running_sum)
            tl.store(target_logit_ptr + row, target_logit)
            if TRACK_ARGMAX:
                tl.store(argmax_ptr + row, running_argmax)
            if TRACK_ENTROPY:
                tl.store(moment_ptr + row, moment)

    @triton.jit(do_not_specialize=["cols", "vocab_start"])
    def _backward_tile_kernel(
        raw_ptr,
        target_ptr,
        max_ptr,
        log_sum_ptr,
        grad_ptr,
        cols,
        vocab_start,
        cap,
        inv_cap,
        logit_scale,
        HAS_CAP: tl.constexpr,
        BLOCK: tl.constexpr,
        FP32_SOFTCAP: tl.constexpr = False,
        SCALE_LOGITS: tl.constexpr = False,
        FROZEN_BF16: tl.constexpr = False,
    ):
        row = tl.program_id(0)
        base = raw_ptr + row.to(tl.int64) * cols
        target = tl.load(target_ptr + row)
        row_max = tl.load(max_ptr + row)
        log_s = tl.load(log_sum_ptr + row)
        grad = tl.load(grad_ptr + row)
        dtype: tl.constexpr = raw_ptr.dtype.element_ty
        for start in range(0, cols, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            keep = offs < cols
            d = tl.full((BLOCK,), 0.0, tl.float32)
            if target >= 0:
                raw = tl.load(base + offs, mask=keep, other=0.0).to(tl.float32)
                if SCALE_LOGITS:
                    raw = (raw * logit_scale).to(dtype).to(tl.float32)
                z, t = _capped(raw, cap, inv_cap, dtype, HAS_CAP, FP32_SOFTCAP)
                p = tl.exp((z - row_max) - log_s)
                if FROZEN_BF16:
                    d = tl.fma(p, grad, tl.where(vocab_start + offs == target, -grad, 0.0))
                else:
                    d = tl.where(vocab_start + offs == target, p - 1.0, p) * grad
                if HAS_CAP:
                    if (not FP32_SOFTCAP) and (dtype == tl.bfloat16):
                        d = (d.to(dtype).to(tl.float32) * cap).to(dtype).to(tl.float32)
                        d = (d * (1.0 - t * t)).to(dtype).to(tl.float32) / cap
                    else:
                        d *= 1.0 - t * t
                if SCALE_LOGITS:
                    d = d.to(dtype).to(tl.float32) * logit_scale
            tl.store(base + offs, d.to(dtype), mask=keep)

    @triton.jit(do_not_specialize=["logical_vocab", "physical_vocab"])
    def _softcap_ce_fwd_bwd_kernel(
        raw_ptr,
        target_ptr,
        nll_ptr,
        argmax_ptr,
        entropy_ptr,
        scale_ptr,
        logical_vocab,
        physical_vocab,
        cap,
        inv_cap,
        logit_scale,
        HAS_CAP: tl.constexpr,
        TRACK_ARGMAX: tl.constexpr,
        BLOCK: tl.constexpr,
        FP32_SOFTCAP: tl.constexpr = False,
        SCALE_LOGITS: tl.constexpr = False,
        TRACK_ENTROPY: tl.constexpr = False,
        FROZEN_BF16: tl.constexpr = False,
    ):
        """One-launch softcap CE forward + in-place dlogits over a full-vocabulary row chunk."""
        row = tl.program_id(0)
        base = raw_ptr + row.to(tl.int64) * physical_vocab
        target = tl.load(target_ptr + row)
        dtype: tl.constexpr = raw_ptr.dtype.element_ty
        if target < 0:
            tl.store(nll_ptr + row, 0.0)
            if TRACK_ARGMAX:
                tl.store(argmax_ptr + row, tl.full((), -1, tl.int64))
            if TRACK_ENTROPY:
                tl.store(entropy_ptr + row, 0.0)
            zeros = tl.full((BLOCK,), 0.0, dtype)
            for start in range(0, physical_vocab, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                tl.store(base + offs, zeros, mask=offs < physical_vocab)
        else:
            running_max = tl.full((), float("-inf"), tl.float32)
            running_sum = tl.full((), 0.0, tl.float32)
            target_logit = tl.full((), 0.0, tl.float32)
            running_argmax = tl.zeros((), dtype=tl.int64)
            moment = tl.full((), 0.0, tl.float32)
            for start in range(0, logical_vocab, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                keep = offs < logical_vocab
                raw = tl.load(base + offs, mask=keep, other=0.0).to(tl.float32)
                if SCALE_LOGITS:
                    raw = (raw * logit_scale).to(dtype).to(tl.float32)
                z, _ = _capped(raw, cap, inv_cap, dtype, HAS_CAP, FP32_SOFTCAP)
                z = tl.where(keep, z, float("-inf"))
                target_logit += tl.sum(tl.where((offs == target) & keep, z, 0.0), axis=0)
                if TRACK_ARGMAX:
                    tile_max, tile_idx = tl.max(z, axis=0, return_indices=True)
                    running_argmax = tl.where(tile_max > running_max, (start + tile_idx).to(tl.int64), running_argmax)
                else:
                    tile_max = tl.max(z, axis=0)
                new_max = tl.maximum(running_max, tile_max)
                scale_prev = tl.where(running_max == new_max, 1.0, tl.exp(running_max - new_max))
                exp_z = tl.where(z == float("-inf"), 0.0, tl.exp(z - new_max))
                if TRACK_ENTROPY:
                    shift = tl.where((scale_prev > 0.0) & (running_max != new_max), running_max - new_max, 0.0)
                    centered = tl.where(exp_z > 0.0, z - new_max, 0.0)
                    moment = (moment + running_sum * shift) * scale_prev + tl.sum(exp_z * centered, axis=0)
                running_sum = running_sum * scale_prev + tl.sum(exp_z, axis=0)
                running_max = new_max
            log_s = tl.log(running_sum)
            tl.store(nll_ptr + row, log_s - (target_logit - running_max))
            if TRACK_ARGMAX:
                tl.store(argmax_ptr + row, running_argmax)
            if TRACK_ENTROPY:
                tl.store(entropy_ptr + row, log_s - moment / running_sum)
            scale = tl.load(scale_ptr)
            for start in range(0, physical_vocab, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                keep = offs < logical_vocab
                raw = tl.load(base + offs, mask=keep, other=0.0).to(tl.float32)
                if SCALE_LOGITS:
                    raw = (raw * logit_scale).to(dtype).to(tl.float32)
                z, t = _capped(raw, cap, inv_cap, dtype, HAS_CAP, FP32_SOFTCAP)
                p = tl.exp((z - running_max) - log_s)
                if FROZEN_BF16:
                    d = tl.fma(p, scale, tl.where(offs == target, -scale, 0.0))
                else:
                    d = tl.where(offs == target, p - 1.0, p) * scale
                if HAS_CAP:
                    if (not FP32_SOFTCAP) and (dtype == tl.bfloat16):
                        d = (d.to(dtype).to(tl.float32) * cap).to(dtype).to(tl.float32)
                        d = (d * (1.0 - t * t)).to(dtype).to(tl.float32) / cap
                    else:
                        d = d * (1.0 - t * t)
                if SCALE_LOGITS:
                    d = d.to(dtype).to(tl.float32) * logit_scale
                tl.store(base + offs, tl.where(keep, d, 0.0).to(dtype), mask=offs < physical_vocab)


def _forward_tile(
    raw,
    target,
    running_max,
    running_sum,
    target_logit,
    argmax,
    vocab_start,
    cap,
    fp32_softcap,
    logit_scale,
    moment,
    frozen_bf16=False,
) -> None:
    rows, cols = raw.shape
    if _HAS_TRITON and raw.is_cuda:
        with torch.cuda.device(raw.device):
            _forward_tile_kernel[(rows,)](
                raw,
                target,
                running_max,
                running_sum,
                target_logit,
                target if argmax is None else argmax,
                target if moment is None else moment,
                cols,
                vocab_start,
                cap or 1.0,
                1.0 / (cap or 1.0),
                1.0 if logit_scale is None else logit_scale,
                HAS_CAP=bool(cap),
                TRACK_ARGMAX=argmax is not None,
                BLOCK=_BLOCK,
                FP32_SOFTCAP=fp32_softcap,
                SCALE_LOGITS=logit_scale is not None,
                TRACK_ENTROPY=moment is not None,
                num_warps=4,
                # A frozen BF16 head rounds each step as the single-pass launch does, which turns FP fusion off.
                enable_fp_fusion=not frozen_bf16,
            )
        return

    if logit_scale is not None:
        raw = raw * logit_scale
    if cap:
        logits = torch.tanh(raw.float() / cap) * cap if fp32_softcap else (torch.tanh(raw / cap) * cap).float()
    else:
        logits = raw.float()
    if argmax is None:
        tile_max = logits.amax(dim=-1)
    else:
        tile_max, tile_index = logits.max(dim=-1)
        argmax.copy_(torch.where(tile_max > running_max, vocab_start + tile_index, argmax))
    new_max = torch.maximum(running_max, tile_max)
    scale_prev = torch.where(running_max == new_max, 1.0, torch.exp(running_max - new_max))
    exp_z = torch.where(logits == float("-inf"), 0.0, torch.exp(logits - new_max.unsqueeze(-1)))
    if moment is not None:
        shift = torch.where((scale_prev > 0) & (running_max != new_max), running_max - new_max, 0.0)
        centered = torch.where(exp_z > 0, logits - new_max.unsqueeze(-1), 0.0)
        moment.add_(running_sum * shift).mul_(scale_prev).add_((exp_z * centered).sum(dim=-1))
    running_sum.mul_(scale_prev).add_(exp_z.sum(dim=-1))
    running_max.copy_(new_max)
    column = target - vocab_start
    inside = (column >= 0) & (column < cols)
    picked = logits.gather(1, column.clamp(0, cols - 1).unsqueeze(-1)).squeeze(-1)
    target_logit.add_(torch.where(inside, picked, 0.0))


def _backward_tile(
    raw, target, row_max, log_s, grad, vocab_start, cap, fp32_softcap, logit_scale, frozen_bf16
) -> None:
    rows, cols = raw.shape
    if _HAS_TRITON and raw.is_cuda:
        with torch.cuda.device(raw.device):
            _backward_tile_kernel[(rows,)](
                raw,
                target,
                row_max,
                log_s,
                grad,
                cols,
                vocab_start,
                cap or 1.0,
                1.0 / (cap or 1.0),
                1.0 if logit_scale is None else logit_scale,
                HAS_CAP=bool(cap),
                BLOCK=_BLOCK,
                FP32_SOFTCAP=fp32_softcap,
                SCALE_LOGITS=logit_scale is not None,
                FROZEN_BF16=frozen_bf16,
                num_warps=4,
                enable_fp_fusion=not frozen_bf16,
            )
        return

    scaled = raw if logit_scale is None else raw * logit_scale
    if cap:
        tanh = torch.tanh(scaled.float() / cap) if fp32_softcap else torch.tanh(scaled / cap)
        logits = tanh * cap if fp32_softcap else (tanh * cap).float()
    else:
        tanh = None
        logits = scaled.float()
    # An all-minus-infinity row has undefined probabilities, as in log_softmax.
    probs = torch.exp((logits - row_max.unsqueeze(-1)) - log_s.unsqueeze(-1))
    column = target - vocab_start
    inside = (column >= 0) & (column < cols)
    index = column.clamp(0, cols - 1).unsqueeze(-1)
    correction = -inside.unsqueeze(-1).float()
    if frozen_bf16:
        grad_logits = (probs * grad.unsqueeze(-1)).scatter_add_(1, index, correction * grad.unsqueeze(-1))
    else:
        grad_logits = probs.scatter_add_(1, index, correction) * grad.unsqueeze(-1)
    if cap:
        if not fp32_softcap and raw.dtype == torch.bfloat16:
            grad_logits = torch.ops.aten.tanh_backward.default(grad_logits.to(raw.dtype) * cap, tanh) / cap
        else:
            grad_logits *= 1.0 - tanh.float().square()
    if logit_scale is not None:
        grad_logits = grad_logits.to(raw.dtype) * logit_scale
    raw.copy_(torch.where(target.unsqueeze(-1) >= 0, grad_logits, 0.0))


def _project(out: torch.Tensor, hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
    if bias is None:
        torch.mm(hidden, weight.t(), out=out)
    else:
        torch.addmm(bias, hidden, weight.t(), out=out)


def _zero_rows(hidden: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Zero ignored inputs so the weight-gradient GEMM stays finite even if an ignored row has NaNs."""
    return torch.where(valid.unsqueeze(-1), hidden, 0.0)


def _accumulate(acc: torch.Tensor, a: torch.Tensor, b: torch.Tensor, widen_operands: bool) -> None:
    if acc.dtype == a.dtype:
        acc.addmm_(a, b)
    else:
        if widen_operands:
            a, b = a.float(), b.float()
        mm_fp32(a, b, out=acc)


class FusedChunkedSoftcapCE(torch.autograd.Function):
    """Save shifted log-normalizers and reproject one vocabulary tile at a time for backward."""

    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        targets,
        bias,
        cap,
        ignore_index,
        vocab,
        chunk_size,
        vocab_tile,
        reduction,
        return_predicted_tokens,
        fp32_softcap,
        num_items_in_batch,
        logit_scale,
        return_entropy,
    ):
        n_rows = hidden.shape[0]
        device = hidden.device
        valid = targets != ignore_index
        safe_targets = torch.where(valid, targets, -1)
        row_max = torch.empty(n_rows, device=device, dtype=torch.float32)
        log_sum = torch.empty_like(row_max)
        nll = torch.empty_like(row_max)
        predicted = torch.empty_like(safe_targets) if return_predicted_tokens else None
        entropy = torch.empty_like(row_max) if return_entropy else None
        frozen_bf16 = logit_scale is not None or return_entropy
        transform = cap, fp32_softcap, logit_scale
        buffer = hidden.new_empty(min(chunk_size, n_rows) * vocab_tile)
        with torch.autocast(device.type, enabled=False):
            for r0 in range(0, n_rows, chunk_size):
                rows = slice(r0, min(r0 + chunk_size, n_rows))
                chunk = hidden[rows] if frozen_bf16 else _zero_rows(hidden[rows], valid[rows])
                target = safe_targets[rows]
                running_max = torch.full(target.shape, float("-inf"), device=device, dtype=torch.float32)
                running_sum = torch.zeros_like(running_max)
                target_logit = torch.zeros_like(running_max)
                argmax = torch.zeros_like(target) if predicted is not None else None
                moment = torch.zeros_like(running_max) if return_entropy else None
                for v0 in range(0, vocab, vocab_tile):
                    columns = slice(v0, min(v0 + vocab_tile, vocab))
                    cols = columns.stop - v0
                    raw = buffer[: chunk.shape[0] * cols].view(chunk.shape[0], cols)
                    _project(raw, chunk, weight[columns], None if bias is None else bias[columns])
                    _forward_tile(
                        raw,
                        target,
                        running_max,
                        running_sum,
                        target_logit,
                        argmax,
                        v0,
                        *transform,
                        moment,
                        frozen_bf16,
                    )
                log_s = running_sum.log()
                row_max[rows] = running_max
                log_sum[rows] = log_s
                # Keeping max and log(sum(exp(logits - max))) separate preserves accuracy at large shifts.
                nll[rows] = torch.where(valid[rows], log_s - (target_logit - running_max), 0.0)
                if predicted is not None:
                    predicted[rows] = torch.where(valid[rows], argmax, -1)
                if return_entropy:
                    entropy[rows] = log_s - moment / running_sum

        divisor = valid.sum(dtype=torch.float32).clamp_min(1.0) if reduction == "mean" else num_items_in_batch
        ctx.save_for_backward(hidden, weight, safe_targets, bias, row_max, log_sum, divisor)
        ctx.config = cap, vocab, chunk_size, vocab_tile, fp32_softcap, logit_scale, frozen_bf16
        loss = nll if reduction == "none" else nll.sum()
        if divisor is not None:
            loss = loss / divisor
        if return_entropy:
            entropy_sum = entropy.sum()
            ctx.mark_non_differentiable(predicted, entropy_sum)
            return loss, predicted, entropy_sum
        if predicted is not None:
            ctx.mark_non_differentiable(predicted)
            return loss, predicted
        return loss

    @staticmethod
    def backward(ctx, grad_out, _grad_predicted=None, _grad_entropy=None):
        hidden, weight, targets, bias, row_max, log_sum, divisor = ctx.saved_tensors
        cap, vocab, chunk_size, vocab_tile, fp32_softcap, logit_scale, frozen_bf16 = ctx.config
        transform = cap, fp32_softcap, logit_scale
        need_hidden, need_weight, _, need_bias = ctx.needs_input_grad[:4]
        n_rows, hidden_size = hidden.shape
        device = hidden.device
        valid = targets >= 0
        row_grad = grad_out.float()
        if divisor is not None:
            row_grad = row_grad / divisor
        row_grad = torch.where(valid, row_grad.expand(n_rows), 0.0)
        widen_operands = hidden.is_cuda and torch.cuda.get_device_capability(device)[0] < 8

        grad_dtype = hidden.dtype if frozen_bf16 else torch.float32
        grad_hidden = torch.zeros(hidden.shape, device=device, dtype=grad_dtype) if need_hidden else None
        grad_weight = torch.zeros_like(weight) if need_weight else None
        grad_bias = torch.zeros_like(bias) if need_bias else None
        weight_scratch = (
            torch.empty((vocab_tile, hidden_size), device=device, dtype=torch.float32) if need_weight else None
        )
        bias_scratch = torch.empty(vocab_tile, device=device, dtype=torch.float32) if need_bias else None
        buffer = hidden.new_empty(min(chunk_size, n_rows) * vocab_tile)
        with torch.autocast(device.type, enabled=False):
            for v0 in range(0, vocab, vocab_tile):
                columns = slice(v0, min(v0 + vocab_tile, vocab))
                cols = columns.stop - v0
                weight_tile = weight[columns]
                bias_tile = None if bias is None else bias[columns]
                weight_acc = weight_scratch[:cols].zero_() if need_weight else None
                bias_acc = bias_scratch[:cols].zero_() if need_bias else None
                for r0 in range(0, n_rows, chunk_size):
                    rows = slice(r0, min(r0 + chunk_size, n_rows))
                    chunk = hidden[rows] if frozen_bf16 else _zero_rows(hidden[rows], valid[rows])
                    raw = buffer[: chunk.shape[0] * cols].view(chunk.shape[0], cols)
                    _project(raw, chunk, weight_tile, bias_tile)
                    stats = targets[rows], row_max[rows], log_sum[rows], row_grad[rows]
                    _backward_tile(raw, *stats, v0, *transform, frozen_bf16)
                    if need_hidden:
                        if frozen_bf16:
                            if v0 == 0:
                                torch.mm(raw, weight_tile, out=grad_hidden[rows])
                            else:
                                grad_hidden[rows].addmm_(raw, weight_tile)
                        else:
                            _accumulate(grad_hidden[rows], raw, weight_tile, widen_operands)
                    if need_weight:
                        _accumulate(weight_acc, raw.t(), chunk, widen_operands)
                    if need_bias:
                        bias_acc += raw.sum(dim=0, dtype=torch.float32)
                if need_weight:
                    grad_weight[columns].copy_(weight_acc)
                if need_bias:
                    grad_bias[columns].copy_(bias_acc)
        if grad_hidden is not None and not frozen_bf16:
            grad_hidden.masked_fill_(~valid.unsqueeze(-1), 0)
            grad_hidden = grad_hidden.to(hidden.dtype)
        return grad_hidden, grad_weight, None, grad_bias, *(None,) * 11


class _FusedSinglePassSoftcapCE(torch.autograd.Function):
    """Single-pass chunked forward+backward over full vocabulary: eliminates the backward reprojection GEMM
    (3 GEMMs total instead of 4) and replaces per-vocab-tile launches with one fused Triton kernel per chunk."""

    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        targets,
        bias,
        cap,
        ignore_index,
        vocab,
        chunk_size,
        reduction,
        return_predicted_tokens,
        fp32_softcap,
        num_items_in_batch,
        align_frozen_vocab,
        logit_scale,
        return_entropy,
        frozen_bf16,
        all_valid,
    ):
        n_rows, hidden_size = hidden.shape
        device = hidden.device
        need_hidden = hidden.requires_grad
        need_weight = weight.requires_grad
        need_bias = bias is not None and bias.requires_grad
        keep_fp32_weight = need_weight and weight.dtype == torch.float16 and reduction == "sum"
        ctx.frozen_bf16 = frozen_bf16

        if n_rows == 0:
            nll = torch.empty(0, device=device, dtype=torch.float32)
            predicted = torch.empty(0, device=device, dtype=torch.int64) if return_predicted_tokens else None
            entropy = torch.empty(0, device=device, dtype=torch.float32) if return_entropy else None
            grad_hidden = torch.empty_like(hidden) if need_hidden else None
            grad_weight = torch.zeros_like(weight) if need_weight else None
            grad_bias = torch.zeros_like(bias) if need_bias else None
            divisor = torch.ones((), device=device, dtype=torch.float32) if reduction == "mean" else num_items_in_batch
            ctx.save_for_backward(grad_hidden, grad_weight, grad_bias)
            ctx.weight_meta = (weight.dtype, weight.shape[0], vocab, keep_fp32_weight)
            loss = nll.sum()
            if divisor is not None:
                loss = loss / divisor
            if return_entropy:
                entropy_sum = entropy.sum()
                ctx.mark_non_differentiable(predicted, entropy_sum)
                return loss, predicted, entropy_sum
            if predicted is not None:
                ctx.mark_non_differentiable(predicted)
                return loss, predicted
            return loss

        if all_valid:
            valid = None
            safe_targets = targets.contiguous()
            divisor = (
                torch.full((), float(n_rows), device=device, dtype=torch.float32)
                if reduction == "mean"
                else num_items_in_batch
            )
        else:
            valid = targets != ignore_index
            safe_targets = torch.where(valid, targets, -1)
            divisor = valid.sum(dtype=torch.float32).clamp_min(1.0) if reduction == "mean" else num_items_in_batch
        # The head dtype rounds dlogits before either of the gradient projections.
        row_scale = torch.ones((), device=device, dtype=torch.float32) if divisor is None else divisor.reciprocal()
        widen_operands = torch.cuda.get_device_capability(device)[0] < 8

        nll = torch.empty(n_rows, device=device, dtype=torch.float32)
        predicted = torch.empty_like(safe_targets) if return_predicted_tokens else None
        entropy = torch.empty(n_rows, device=device, dtype=torch.float32) if return_entropy else None
        grad_hidden = torch.empty_like(hidden) if need_hidden else None
        weight_v = weight[:vocab]
        bias_v = None if bias is None else bias[:vocab]
        if (
            align_frozen_vocab
            and not need_weight
            and bias is None
            and weight.dtype in (torch.bfloat16, torch.float16)
            and weight.is_contiguous()
        ):
            pad = (-vocab) % 64
            if pad and weight.size(0) >= vocab + pad:
                weight_v = weight[: vocab + pad]
                torch._assert_async(weight_v[vocab:].isfinite().all(), "Frozen vocabulary padding must be finite")
            elif (
                pad
                and weight._base is None
                and weight.untyped_storage().nbytes() == weight.numel() * weight.element_size()
            ):
                weight_v = F.pad(weight_v, (0, 0, 0, pad))
        physical_vocab = weight_v.size(0)
        buf_cap = _SINGLE_PASS_MEDIUM_BUFFER_BYTES if n_rows <= 4096 else _SINGLE_PASS_BUFFER_BYTES
        max_rows = max(64, buf_cap // max(physical_vocab * hidden.element_size(), 1))
        eff_chunk = min(n_rows, chunk_size, max_rows)
        single_chunk = n_rows <= eff_chunk
        weight_acc = (
            torch.empty((vocab, hidden_size), device=device, dtype=torch.float32)
            if need_weight and (not single_chunk or keep_fp32_weight)
            else None
        )
        grad_weight = None
        bias_acc = torch.empty(vocab, device=device, dtype=torch.float32) if need_bias else None
        buffer = hidden.new_empty(eff_chunk * physical_vocab)

        with torch.autocast(device.type, enabled=False):
            for r0 in range(0, n_rows, eff_chunk):
                rows = slice(r0, min(r0 + eff_chunk, n_rows))
                chunk = hidden[rows] if (all_valid or frozen_bf16) else _zero_rows(hidden[rows], valid[rows])
                m = chunk.shape[0]
                raw = buffer[: m * physical_vocab].view(m, physical_vocab)
                _project(raw, chunk, weight_v, bias_v)
                target = safe_targets[rows]
                with torch.cuda.device(device):
                    _softcap_ce_fwd_bwd_kernel[(m,)](
                        raw,
                        target,
                        nll[rows],
                        target if predicted is None else predicted[rows],
                        nll[rows] if entropy is None else entropy[rows],
                        row_scale,
                        vocab,
                        physical_vocab,
                        cap or 1.0,
                        1.0 / (cap or 1.0),
                        1.0 if logit_scale is None else logit_scale,
                        HAS_CAP=bool(cap),
                        TRACK_ARGMAX=predicted is not None,
                        BLOCK=_SINGLE_PASS_BLOCK,
                        FP32_SOFTCAP=fp32_softcap,
                        SCALE_LOGITS=logit_scale is not None,
                        TRACK_ENTROPY=return_entropy,
                        FROZEN_BF16=frozen_bf16,
                        num_warps=8,
                        enable_fp_fusion=not frozen_bf16,
                    )
                if need_hidden:
                    torch.mm(raw, weight_v, out=grad_hidden[rows])
                if need_weight:
                    if weight_acc is not None:
                        if r0 == 0:
                            # First chunk writes directly with beta=0 (avoids zeroing & reading 2.4 GiB).
                            a_w, b_w = (raw.t().float(), chunk.float()) if widen_operands else (raw.t(), chunk)
                            if weight_acc.dtype == a_w.dtype:
                                torch.mm(a_w, b_w, out=weight_acc)
                            else:
                                torch.mm(a_w, b_w, out_dtype=torch.float32, out=weight_acc)
                            del a_w, b_w
                        else:
                            _accumulate(weight_acc, raw.t(), chunk, widen_operands)
                    elif vocab == weight.shape[0]:
                        grad_weight = torch.mm(raw.t(), chunk)
                    else:
                        grad_weight = torch.empty_like(weight)
                        torch.mm(raw.t(), chunk, out=grad_weight[:vocab])
                        grad_weight[vocab:].zero_()
                if need_bias:
                    if r0 == 0:
                        torch.sum(raw, dim=0, dtype=torch.float32, out=bias_acc)
                    else:
                        bias_acc += raw.sum(dim=0, dtype=torch.float32)
            del raw, buffer

            if need_weight and weight_acc is not None:
                if keep_fp32_weight or (weight.dtype == torch.float32 and vocab == weight.shape[0]):
                    grad_weight = weight_acc
                else:
                    grad_weight = torch.empty_like(weight)
                    grad_weight[:vocab].copy_(weight_acc)
                    if vocab < weight.shape[0]:
                        grad_weight[vocab:].zero_()
                    del weight_acc
            grad_bias = None
            if need_bias:
                if bias.dtype == torch.float32 and vocab == bias.shape[0]:
                    grad_bias = bias_acc
                else:
                    grad_bias = torch.empty_like(bias)
                    grad_bias[:vocab].copy_(bias_acc)
                    if vocab < bias.shape[0]:
                        grad_bias[vocab:].zero_()

        ctx.save_for_backward(grad_hidden, grad_weight, grad_bias)
        ctx.weight_meta = (weight.dtype, weight.shape[0], vocab, keep_fp32_weight)
        loss = nll.sum()
        if divisor is not None:
            loss = loss / divisor
        if return_entropy:
            entropy_sum = entropy.sum()
            ctx.mark_non_differentiable(predicted, entropy_sum)
            return loss, predicted, entropy_sum
        if predicted is not None:
            ctx.mark_non_differentiable(predicted)
            return loss, predicted
        return loss

    @staticmethod
    def backward(ctx, grad_out, _grad_predicted=None, _grad_entropy=None):
        grad_hidden, grad_weight, grad_bias = ctx.saved_tensors
        if ctx.frozen_bf16:
            torch._assert_async(grad_out == 1.0, "unit_grad_out=True requires a unit loss gradient")
            return grad_hidden, *(None,) * 16
        weight_dtype, weight_rows, vocab, keep_fp32_weight = ctx.weight_meta

        def _scale(grad: torch.Tensor) -> torch.Tensor:
            if grad.dtype == torch.float16:
                return (grad.float() * grad_out.float()).to(torch.float16)
            return grad * grad_out.to(grad.dtype)

        if grad_hidden is not None:
            grad_hidden = _scale(grad_hidden)
        if grad_weight is not None:
            if keep_fp32_weight:
                scaled = (grad_weight * grad_out.float()).to(weight_dtype)
                if vocab == weight_rows:
                    grad_weight = scaled
                else:
                    grad_weight = torch.zeros((weight_rows, scaled.shape[1]), device=scaled.device, dtype=weight_dtype)
                    grad_weight[:vocab].copy_(scaled)
            else:
                grad_weight = _scale(grad_weight)
        if grad_bias is not None:
            grad_bias = _scale(grad_bias)
        return grad_hidden, grad_weight, None, grad_bias, *(None,) * 13


def _empty_loss(
    hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, targets: torch.Tensor, reduction: str
):
    """Keep gradient edges to each head input when the batch is empty without reading nonfinite parameter entries."""
    zero = hidden[:0].sum().float() + weight[:0, :0].sum().float()
    if bias is not None:
        zero = zero + bias[:0].sum().float()
    return zero.expand(targets.shape).clone() if reduction == "none" else zero


def supports_frozen_bf16_softcap_ce(weight: torch.Tensor) -> bool:
    return weight.is_cuda and weight.dtype == torch.bfloat16 and _libdevice_tanh is not None


def fused_chunked_softcap_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    softcap: float | None = 30.0,
    ignore_index: int = -100,
    vocab_size: int | None = None,
    chunk_size: int = 1024,
    reduction: str = "mean",
    vocab_tile: int | None = None,
    return_predicted_tokens: bool = False,
    fp32_softcap: bool = False,
    num_items_in_batch: int | torch.Tensor | None = None,
    align_frozen_vocab: bool = False,
    *,
    logit_scale: float | None = None,
    return_entropy: bool = False,
    unit_grad_out: bool = False,
    kept_indices_cpu: torch.Tensor | None = None,
    kept_targets_cpu: torch.Tensor | None = None,
    targets_validated: bool = False,
    return_correct_count: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Softcapped linear cross-entropy over already shifted targets, with a zero all-ignored mean.
    A logit scale or entropy selects full-vocabulary row chunks and scaled backward for a frozen BF16 head.
    ``unit_grad_out`` allows that frozen head to precompute its gradient when backward's loss gradient is 1.
    ``return_entropy`` returns loss, first-index predictions and the FP32 entropy sum over valid targets.
    """
    if reduction not in _REDUCTIONS:
        raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {reduction!r}")
    if hidden.shape[-1] != weight.shape[-1] or hidden.shape[:-1] != targets.shape:
        raise ValueError(
            f"hidden {tuple(hidden.shape)}, weight {tuple(weight.shape)} and targets {tuple(targets.shape)} disagree"
        )
    vocab = weight.shape[0] if vocab_size is None else vocab_size
    if not 0 < vocab <= weight.shape[0]:
        raise ValueError(f"vocab_size {vocab} must lie in (0, {weight.shape[0]}]")
    hidden, weight = to_autocast_dtype(hidden, weight)
    if hidden.dtype != weight.dtype:
        raise ValueError(f"hidden ({hidden.dtype}) and weight ({weight.dtype}) must share a dtype")
    if bias is not None:
        (bias,) = to_autocast_dtype(bias)
        if bias.ndim != 1 or bias.shape[0] < vocab:
            raise ValueError(f"bias {tuple(bias.shape)} must be 1-D with at least {vocab} entries")
        if bias.dtype != weight.dtype:
            raise ValueError(f"bias ({bias.dtype}) and weight ({weight.dtype}) must share a dtype")
        bias = bias.contiguous()
    if chunk_size <= 0 or (vocab_tile is not None and vocab_tile <= 0):
        raise ValueError("chunk_size and vocab_tile must be positive")
    if softcap is not None and (not math.isfinite(softcap) or softcap < 0):
        raise ValueError(f"softcap must be a finite non-negative number or None, got {softcap}")
    if num_items_in_batch is not None:
        if reduction != "sum":
            raise ValueError("num_items_in_batch requires reduction='sum'")
        num_items_in_batch = torch.as_tensor(num_items_in_batch, dtype=torch.float32, device=hidden.device).reshape(())

    frozen_bf16 = logit_scale is not None or return_entropy
    if frozen_bf16 and (
        hidden.dtype != torch.bfloat16
        or weight.requires_grad
        or bias is not None
        or fp32_softcap
        or vocab_tile is not None
        or align_frozen_vocab
        or reduction == "none"
    ):
        raise ValueError("Logit scaling and entropy require a frozen, bias-free BF16 head and sum or mean reduction")
    if frozen_bf16 and hidden.is_cuda and not supports_frozen_bf16_softcap_ce(weight):
        raise RuntimeError("Frozen BF16 softcap cross-entropy requires Triton's libdevice tanh on CUDA")
    if logit_scale is not None and not math.isfinite(logit_scale):
        raise ValueError(f"logit_scale must be finite, got {logit_scale}")
    return_predicted_tokens = return_predicted_tokens or return_entropy
    flat_hidden = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    flat_targets = targets.reshape(-1).to(device=hidden.device, dtype=torch.int64)
    if flat_targets.numel() == 0 and not frozen_bf16:
        loss = _empty_loss(flat_hidden, weight, bias, targets, reduction)
        if num_items_in_batch is not None:
            loss = loss / num_items_in_batch
        if return_predicted_tokens:
            return loss, torch.empty(targets.shape, device=hidden.device, dtype=torch.int64)
        return loss

    if not targets_validated:
        invalid = (flat_targets != ignore_index) & ((flat_targets < 0) | (flat_targets >= vocab))
        if flat_targets.is_cuda:
            torch._assert_async(~invalid.any(), "cross_entropy target is out of bounds")
        elif invalid.any():
            raise IndexError(f"Target {int(flat_targets[invalid][0])} is out of bounds.")

    needs_grad = torch.is_grad_enabled() and (
        flat_hidden.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    )
    use_single_pass = (
        flat_hidden.is_cuda
        and _HAS_TRITON
        and vocab_tile is None
        and reduction in ("mean", "sum")
        and needs_grad
        # A frozen BF16 head must apply the upstream scale before rounding the logit gradient.
        and (not frozen_bf16 or unit_grad_out)
        # FP16 sum backward applies external loss scaling after narrowing dHidden/dBias; route to tiled backward.
        and not (reduction == "sum" and flat_hidden.dtype == torch.float16)
    )
    kept_hidden, kept_targets = flat_hidden, flat_targets
    n_kept = flat_targets.numel()
    kept = None
    if use_single_pass or frozen_bf16:
        if kept_indices_cpu is not None:
            n_kept = kept_indices_cpu.numel()
            if n_kept == 0:
                if frozen_bf16:
                    kept_hidden, kept_targets = flat_hidden[:0], flat_targets[:0]
                else:
                    kept_hidden, kept_targets = flat_hidden[:1], flat_targets[:1]
            elif n_kept < flat_targets.shape[0]:
                kept = kept_indices_cpu.to(device=hidden.device, dtype=torch.int64, non_blocking=True)
                kept_hidden = flat_hidden.index_select(0, kept)
                kept_targets = (
                    kept_targets_cpu.to(device=hidden.device, dtype=torch.int64, non_blocking=True)
                    if kept_targets_cpu is not None
                    else flat_targets.index_select(0, kept)
                )
        else:
            kept = (flat_targets != ignore_index).nonzero().squeeze(1)
            n_kept = kept.numel()
            if n_kept == 0:
                if frozen_bf16:
                    kept_hidden, kept_targets = flat_hidden[:0], flat_targets[:0]
                else:
                    # Keep 1 ignored row so autograd/FSDP2 backward hooks on weight/bias fire uniformly across ranks.
                    kept_hidden, kept_targets = flat_hidden[:1], flat_targets[:1]
            elif n_kept < flat_targets.shape[0]:
                kept_hidden, kept_targets = flat_hidden.index_select(0, kept), flat_targets.index_select(0, kept)
    effective_tile = vocab_tile or VOCAB_TILE
    if frozen_bf16:
        effective_tile = vocab
        buf_cap = _SINGLE_PASS_MEDIUM_BUFFER_BYTES if n_kept <= 4096 else _SINGLE_PASS_BUFFER_BYTES
        max_rows = max(4, (buf_cap // (vocab * flat_hidden.element_size())) // 4 * 4)
        chunk_size = min(chunk_size, max_rows)

    projection = kept_hidden, weight, kept_targets, bias, float(softcap or 0), ignore_index, vocab, chunk_size
    objective = reduction, return_predicted_tokens, fp32_softcap, num_items_in_batch
    if use_single_pass:
        result = _FusedSinglePassSoftcapCE.apply(
            *projection,
            *objective,
            align_frozen_vocab and n_kept > 0,
            logit_scale,
            return_entropy,
            frozen_bf16,
            n_kept > 0,
        )
    else:
        result = FusedChunkedSoftcapCE.apply(
            *projection, min(effective_tile, vocab), *objective, logit_scale, return_entropy
        )
    if return_predicted_tokens:
        loss, predicted, *stats = result
        if return_correct_count:
            if not n_kept:
                correct = flat_targets.new_zeros(())
            elif use_single_pass or frozen_bf16:
                correct = (predicted == kept_targets).sum()
            else:
                correct = ((predicted == kept_targets) & (kept_targets != ignore_index)).sum()
            if reduction == "none":
                loss = loss.reshape(targets.shape)
            return loss, correct, *stats
        if n_kept < flat_targets.numel():
            restored = flat_targets.new_full(flat_targets.shape, -1)
            if n_kept:
                restored.index_put_((kept,), predicted)
            predicted = restored
        if reduction == "none":
            loss = loss.reshape(targets.shape)
        return loss, predicted.reshape(targets.shape), *stats
    return result.reshape(targets.shape) if reduction == "none" else result


def eager_softcap_cross_entropy(
    hidden,
    weight,
    targets,
    bias=None,
    softcap=30.0,
    ignore_index=-100,
    vocab_size=None,
    reduction="mean",
    fp32_softcap: bool = False,
) -> torch.Tensor:
    """Dense reference in the head dtype (or fp32 softcap when ``fp32_softcap=True``) with FP32 cross-entropy."""
    vocab = weight.shape[0] if vocab_size is None else vocab_size
    logits = F.linear(hidden, weight[:vocab], None if bias is None else bias[:vocab])
    if softcap:
        logits = (
            torch.tanh(logits.float() / softcap) * softcap if fp32_softcap else torch.tanh(logits / softcap) * softcap
        )
    return F.cross_entropy(
        logits.float().reshape(-1, vocab), targets.reshape(-1), ignore_index=ignore_index, reduction=reduction
    )
