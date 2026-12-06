"""Softcapped linear cross-entropy for a frozen, bias-free BF16 head (Muse Glimmer's chunked head loss)."""

from __future__ import annotations

import math

import torch

from halo.kernels.fp32_matmul import to_autocast_dtype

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

_BLOCK = 1024
_SINGLE_PASS_BLOCK = 4096
# Cap the reusable single-pass [chunk, vocab] logits buffer to 512 MiB (e.g. 1024 x 262k in bf16 -> 2 chunks at 2K).
_SINGLE_PASS_BUFFER_BYTES = 512 * 1024 * 1024
_REDUCTIONS = ("mean", "sum")

if _HAS_TRITON:
    _HAS_LIBDEVICE_TANH = tl.constexpr(_libdevice_tanh is not None)

    @triton.jit
    def _tanh(x):
        if _HAS_LIBDEVICE_TANH:
            return _libdevice_tanh(x)
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit
    def _scaled_capped(raw, cap, logit_scale, DTYPE: tl.constexpr):
        """The head transform, rounded to the head dtype at each operation as the stock BF16 forward does."""
        x = (raw * logit_scale).to(DTYPE).to(tl.float32)
        t = _tanh((x / cap).to(DTYPE).to(tl.float32)).to(DTYPE).to(tl.float32)
        return (t * cap).to(DTYPE).to(tl.float32), t

    @triton.jit
    def _logit_grad(p, scale, is_target, t, cap, logit_scale, DTYPE: tl.constexpr):
        """dlogits with the upstream scale applied before the BF16 roundings of the stock tanh backward."""
        d = tl.fma(p, scale, tl.where(is_target, -scale, 0.0))
        d = (d.to(DTYPE).to(tl.float32) * cap).to(DTYPE).to(tl.float32)
        d = (d * (1.0 - t * t)).to(DTYPE).to(tl.float32) / cap
        return d.to(DTYPE).to(tl.float32) * logit_scale

    @triton.jit(do_not_specialize=["cols"])
    def _forward_tile_kernel(
        raw_ptr,
        target_ptr,
        max_ptr,
        sum_ptr,
        target_logit_ptr,
        argmax_ptr,
        moment_ptr,
        cols,
        cap,
        logit_scale,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        base = raw_ptr + row.to(tl.int64) * cols
        target = tl.load(target_ptr + row)
        dtype: tl.constexpr = raw_ptr.dtype.element_ty
        if target >= 0:
            running_max = tl.load(max_ptr + row)
            running_sum = tl.load(sum_ptr + row)
            target_logit = tl.load(target_logit_ptr + row)
            running_argmax = tl.load(argmax_ptr + row)
            moment = tl.load(moment_ptr + row)
            for start in range(0, cols, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                keep = offs < cols
                raw = tl.load(base + offs, mask=keep, other=0.0).to(tl.float32)
                z, _tanh_value = _scaled_capped(raw, cap, logit_scale, dtype)
                z = tl.where(keep, z, float("-inf"))
                target_logit += tl.sum(tl.where((offs == target) & keep, z, 0.0), axis=0)
                tile_max, tile_idx = tl.max(z, axis=0, return_indices=True)
                better = tile_max > running_max
                running_argmax = tl.where(better, (start + tile_idx).to(tl.int64), running_argmax)
                new_max = tl.maximum(running_max, tile_max)
                scale_prev = tl.where(running_max == new_max, 1.0, tl.exp(running_max - new_max))
                exp_z = tl.where(z == float("-inf"), 0.0, tl.exp(z - new_max))
                # Keep the exponential moment centered at the running maximum.
                shift = tl.where((scale_prev > 0.0) & (running_max != new_max), running_max - new_max, 0.0)
                centered = tl.where(exp_z > 0.0, z - new_max, 0.0)
                moment = (moment + running_sum * shift) * scale_prev + tl.sum(exp_z * centered, axis=0)
                running_sum = running_sum * scale_prev + tl.sum(exp_z, axis=0)
                running_max = new_max
            tl.store(max_ptr + row, running_max)
            tl.store(sum_ptr + row, running_sum)
            tl.store(target_logit_ptr + row, target_logit)
            tl.store(argmax_ptr + row, running_argmax)
            tl.store(moment_ptr + row, moment)

    @triton.jit(do_not_specialize=["cols"])
    def _backward_tile_kernel(
        raw_ptr,
        target_ptr,
        max_ptr,
        log_sum_ptr,
        grad_ptr,
        cols,
        cap,
        logit_scale,
        BLOCK: tl.constexpr,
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
                z, t = _scaled_capped(raw, cap, logit_scale, dtype)
                p = tl.exp((z - row_max) - log_s)
                d = _logit_grad(p, grad, offs == target, t, cap, logit_scale, dtype)
            tl.store(base + offs, d.to(dtype), mask=keep)

    @triton.jit(do_not_specialize=["vocab"])
    def _softcap_ce_fwd_bwd_kernel(
        raw_ptr,
        target_ptr,
        nll_ptr,
        argmax_ptr,
        entropy_ptr,
        scale_ptr,
        vocab,
        cap,
        logit_scale,
        BLOCK: tl.constexpr,
    ):
        """One-launch softcap CE forward + in-place dlogits over a full-vocabulary row chunk."""
        row = tl.program_id(0)
        base = raw_ptr + row.to(tl.int64) * vocab
        target = tl.load(target_ptr + row)
        dtype: tl.constexpr = raw_ptr.dtype.element_ty
        if target < 0:
            tl.store(nll_ptr + row, 0.0)
            tl.store(argmax_ptr + row, tl.full((), -1, tl.int64))
            tl.store(entropy_ptr + row, 0.0)
            zeros = tl.full((BLOCK,), 0.0, dtype)
            for start in range(0, vocab, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                tl.store(base + offs, zeros, mask=offs < vocab)
        else:
            running_max = tl.full((), float("-inf"), tl.float32)
            running_sum = tl.full((), 0.0, tl.float32)
            target_logit = tl.full((), 0.0, tl.float32)
            running_argmax = tl.zeros((), dtype=tl.int64)
            moment = tl.full((), 0.0, tl.float32)
            for start in range(0, vocab, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                keep = offs < vocab
                raw = tl.load(base + offs, mask=keep, other=0.0).to(tl.float32)
                z, _ = _scaled_capped(raw, cap, logit_scale, dtype)
                z = tl.where(keep, z, float("-inf"))
                target_logit += tl.sum(tl.where((offs == target) & keep, z, 0.0), axis=0)
                tile_max, tile_idx = tl.max(z, axis=0, return_indices=True)
                running_argmax = tl.where(tile_max > running_max, (start + tile_idx).to(tl.int64), running_argmax)
                new_max = tl.maximum(running_max, tile_max)
                scale_prev = tl.where(running_max == new_max, 1.0, tl.exp(running_max - new_max))
                exp_z = tl.where(z == float("-inf"), 0.0, tl.exp(z - new_max))
                shift = tl.where((scale_prev > 0.0) & (running_max != new_max), running_max - new_max, 0.0)
                centered = tl.where(exp_z > 0.0, z - new_max, 0.0)
                moment = (moment + running_sum * shift) * scale_prev + tl.sum(exp_z * centered, axis=0)
                running_sum = running_sum * scale_prev + tl.sum(exp_z, axis=0)
                running_max = new_max
            log_s = tl.log(running_sum)
            tl.store(nll_ptr + row, log_s - (target_logit - running_max))
            tl.store(argmax_ptr + row, running_argmax)
            tl.store(entropy_ptr + row, log_s - moment / running_sum)
            scale = tl.load(scale_ptr)
            for start in range(0, vocab, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                keep = offs < vocab
                raw = tl.load(base + offs, mask=keep, other=0.0).to(tl.float32)
                z, t = _scaled_capped(raw, cap, logit_scale, dtype)
                p = tl.exp((z - running_max) - log_s)
                d = _logit_grad(p, scale, offs == target, t, cap, logit_scale, dtype)
                tl.store(base + offs, tl.where(keep, d, 0.0).to(dtype), mask=keep)


def _forward_tile(raw, target, running_max, running_sum, target_logit, argmax, cap, logit_scale, moment) -> None:
    rows, cols = raw.shape
    if _HAS_TRITON and raw.is_cuda:
        with torch.cuda.device(raw.device):
            _forward_tile_kernel[(rows,)](
                raw,
                target,
                running_max,
                running_sum,
                target_logit,
                argmax,
                moment,
                cols,
                cap,
                logit_scale,
                BLOCK=_BLOCK,
                num_warps=4,
                # The head rounds each step as the single-pass launch does, which turns FP fusion off.
                enable_fp_fusion=False,
            )
        return

    logits = (torch.tanh(raw * logit_scale / cap) * cap).float()
    tile_max, tile_index = logits.max(dim=-1)
    argmax.copy_(torch.where(tile_max > running_max, tile_index, argmax))
    new_max = torch.maximum(running_max, tile_max)
    scale_prev = torch.where(running_max == new_max, 1.0, torch.exp(running_max - new_max))
    exp_z = torch.where(logits == float("-inf"), 0.0, torch.exp(logits - new_max.unsqueeze(-1)))
    shift = torch.where((scale_prev > 0) & (running_max != new_max), running_max - new_max, 0.0)
    centered = torch.where(exp_z > 0, logits - new_max.unsqueeze(-1), 0.0)
    moment.add_(running_sum * shift).mul_(scale_prev).add_((exp_z * centered).sum(dim=-1))
    running_sum.mul_(scale_prev).add_(exp_z.sum(dim=-1))
    running_max.copy_(new_max)
    inside = (target >= 0) & (target < cols)
    picked = logits.gather(1, target.clamp(0, cols - 1).unsqueeze(-1)).squeeze(-1)
    target_logit.add_(torch.where(inside, picked, 0.0))


def _backward_tile(raw, target, row_max, log_s, grad, cap, logit_scale) -> None:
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
                cap,
                logit_scale,
                BLOCK=_BLOCK,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return

    tanh = torch.tanh(raw * logit_scale / cap)
    logits = (tanh * cap).float()
    # An all-minus-infinity row has undefined probabilities, as in log_softmax.
    probs = torch.exp((logits - row_max.unsqueeze(-1)) - log_s.unsqueeze(-1))
    inside = (target >= 0) & (target < cols)
    index = target.clamp(0, cols - 1).unsqueeze(-1)
    correction = -inside.unsqueeze(-1).float()
    grad_logits = (probs * grad.unsqueeze(-1)).scatter_add_(1, index, correction * grad.unsqueeze(-1))
    grad_logits = torch.ops.aten.tanh_backward.default(grad_logits.to(raw.dtype) * cap, tanh) / cap
    grad_logits = grad_logits.to(raw.dtype) * logit_scale
    raw.copy_(torch.where(target.unsqueeze(-1) >= 0, grad_logits, 0.0))


class FusedChunkedSoftcapCE(torch.autograd.Function):
    """Save shifted log-normalizers and reproject the full vocabulary per row chunk for backward."""

    @staticmethod
    def forward(
        ctx, hidden, weight, targets, cap, ignore_index, vocab, chunk_size, reduction, num_items_in_batch, logit_scale
    ):
        n_rows = hidden.shape[0]
        device = hidden.device
        valid = targets != ignore_index
        safe_targets = torch.where(valid, targets, -1)
        row_max = torch.empty(n_rows, device=device, dtype=torch.float32)
        log_sum = torch.empty_like(row_max)
        nll = torch.empty_like(row_max)
        predicted = torch.empty_like(safe_targets)
        entropy = torch.empty_like(row_max)
        weight_v = weight[:vocab]
        buffer = hidden.new_empty(min(chunk_size, n_rows) * vocab)
        with torch.autocast(device.type, enabled=False):
            for r0 in range(0, n_rows, chunk_size):
                rows = slice(r0, min(r0 + chunk_size, n_rows))
                chunk = hidden[rows]
                target = safe_targets[rows]
                running_max = torch.full(target.shape, float("-inf"), device=device, dtype=torch.float32)
                running_sum = torch.zeros_like(running_max)
                target_logit = torch.zeros_like(running_max)
                argmax = torch.zeros_like(target)
                moment = torch.zeros_like(running_max)
                raw = buffer[: chunk.shape[0] * vocab].view(chunk.shape[0], vocab)
                torch.mm(chunk, weight_v.t(), out=raw)
                _forward_tile(raw, target, running_max, running_sum, target_logit, argmax, cap, logit_scale, moment)
                log_s = running_sum.log()
                row_max[rows] = running_max
                log_sum[rows] = log_s
                # Keeping max and log(sum(exp(logits - max))) separate preserves accuracy at large shifts.
                nll[rows] = torch.where(valid[rows], log_s - (target_logit - running_max), 0.0)
                predicted[rows] = torch.where(valid[rows], argmax, -1)
                entropy[rows] = log_s - moment / running_sum

        divisor = valid.sum(dtype=torch.float32).clamp_min(1.0) if reduction == "mean" else num_items_in_batch
        ctx.save_for_backward(hidden, weight, safe_targets, row_max, log_sum, divisor)
        ctx.config = cap, vocab, chunk_size, logit_scale
        loss = nll.sum()
        if divisor is not None:
            loss = loss / divisor
        entropy_sum = entropy.sum()
        ctx.mark_non_differentiable(predicted, entropy_sum)
        return loss, predicted, entropy_sum

    @staticmethod
    def backward(ctx, grad_out, _grad_predicted=None, _grad_entropy=None):
        hidden, weight, targets, row_max, log_sum, divisor = ctx.saved_tensors
        cap, vocab, chunk_size, logit_scale = ctx.config
        if not ctx.needs_input_grad[0]:
            return (None,) * 10
        n_rows = hidden.shape[0]
        device = hidden.device
        valid = targets >= 0
        row_grad = grad_out.float()
        if divisor is not None:
            row_grad = row_grad / divisor
        row_grad = torch.where(valid, row_grad.expand(n_rows), 0.0)
        grad_hidden = torch.zeros(hidden.shape, device=device, dtype=hidden.dtype)
        weight_v = weight[:vocab]
        buffer = hidden.new_empty(min(chunk_size, n_rows) * vocab)
        with torch.autocast(device.type, enabled=False):
            for r0 in range(0, n_rows, chunk_size):
                rows = slice(r0, min(r0 + chunk_size, n_rows))
                chunk = hidden[rows]
                raw = buffer[: chunk.shape[0] * vocab].view(chunk.shape[0], vocab)
                torch.mm(chunk, weight_v.t(), out=raw)
                _backward_tile(raw, targets[rows], row_max[rows], log_sum[rows], row_grad[rows], cap, logit_scale)
                torch.mm(raw, weight_v, out=grad_hidden[rows])
        return grad_hidden, *(None,) * 9


class _FusedSinglePassSoftcapCE(torch.autograd.Function):
    """Single-pass chunked forward+backward over the full vocabulary for a unit loss gradient: no backward
    reprojection GEMM, and one fused Triton kernel per chunk."""

    @staticmethod
    def forward(
        ctx, hidden, weight, targets, cap, ignore_index, vocab, chunk_size, reduction, num_items_in_batch, logit_scale
    ):
        n_rows = hidden.shape[0]
        device = hidden.device
        need_hidden = hidden.requires_grad
        if reduction == "mean":
            divisor = torch.full((), float(max(n_rows, 1)), device=device, dtype=torch.float32)
        else:
            divisor = num_items_in_batch
        nll = torch.empty(n_rows, device=device, dtype=torch.float32)
        predicted = torch.empty(n_rows, device=device, dtype=torch.int64)
        entropy = torch.empty(n_rows, device=device, dtype=torch.float32)
        grad_hidden = torch.empty_like(hidden) if need_hidden else None
        if n_rows:
            # The caller passes only rows with a valid target.
            safe_targets = targets.contiguous()
            # The head dtype rounds dlogits before the gradient projection.
            row_scale = torch.ones((), device=device, dtype=torch.float32) if divisor is None else divisor.reciprocal()
            weight_v = weight[:vocab]
            max_rows = max(64, _SINGLE_PASS_BUFFER_BYTES // max(vocab * hidden.element_size(), 1))
            eff_chunk = min(n_rows, chunk_size, max_rows)
            buffer = hidden.new_empty(eff_chunk * vocab)
            with torch.autocast(device.type, enabled=False):
                for r0 in range(0, n_rows, eff_chunk):
                    rows = slice(r0, min(r0 + eff_chunk, n_rows))
                    chunk = hidden[rows]
                    m = chunk.shape[0]
                    raw = buffer[: m * vocab].view(m, vocab)
                    torch.mm(chunk, weight_v.t(), out=raw)
                    with torch.cuda.device(device):
                        _softcap_ce_fwd_bwd_kernel[(m,)](
                            raw,
                            safe_targets[rows],
                            nll[rows],
                            predicted[rows],
                            entropy[rows],
                            row_scale,
                            vocab,
                            cap,
                            logit_scale,
                            BLOCK=_SINGLE_PASS_BLOCK,
                            num_warps=8,
                            enable_fp_fusion=False,
                        )
                    if need_hidden:
                        torch.mm(raw, weight_v, out=grad_hidden[rows])
                del raw, buffer

        ctx.save_for_backward(grad_hidden)
        loss = nll.sum()
        if divisor is not None:
            loss = loss / divisor
        entropy_sum = entropy.sum()
        ctx.mark_non_differentiable(predicted, entropy_sum)
        return loss, predicted, entropy_sum

    @staticmethod
    def backward(ctx, grad_out, _grad_predicted=None, _grad_entropy=None):
        (grad_hidden,) = ctx.saved_tensors
        torch._assert_async(grad_out == 1.0, "unit_grad_out=True requires a unit loss gradient")
        return grad_hidden, *(None,) * 9


def supports_frozen_bf16_softcap_ce(weight: torch.Tensor) -> bool:
    return weight.is_cuda and weight.dtype == torch.bfloat16 and _libdevice_tanh is not None


def fused_chunked_softcap_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float,
    logit_scale: float,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    reduction: str = "mean",
    num_items_in_batch: int | torch.Tensor | None = None,
    unit_grad_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Softcapped, scaled linear cross-entropy of a frozen, bias-free BF16 head over already shifted targets.

    Returns the loss (a zero all-ignored mean), first-index predictions (-1 on ignored targets) and the FP32 entropy
    sum over valid targets. ``unit_grad_out`` lets the head precompute its input gradient when backward's loss
    gradient is 1.
    """
    if reduction not in _REDUCTIONS:
        raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {reduction!r}")
    if hidden.shape[-1] != weight.shape[-1] or hidden.shape[:-1] != targets.shape:
        raise ValueError(
            f"hidden {tuple(hidden.shape)}, weight {tuple(weight.shape)} and targets {tuple(targets.shape)} disagree"
        )
    hidden, weight = to_autocast_dtype(hidden, weight)
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.requires_grad:
        raise ValueError("The softcapped head loss requires a frozen BF16 head and BF16 hidden states")
    if not math.isfinite(softcap) or softcap <= 0:
        raise ValueError(f"softcap must be a finite positive number, got {softcap}")
    if not math.isfinite(logit_scale):
        raise ValueError(f"logit_scale must be finite, got {logit_scale}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if num_items_in_batch is not None:
        if reduction != "sum":
            raise ValueError("num_items_in_batch requires reduction='sum'")
        num_items_in_batch = torch.as_tensor(num_items_in_batch, dtype=torch.float32, device=hidden.device).reshape(())
    if hidden.is_cuda and not supports_frozen_bf16_softcap_ce(weight):
        raise RuntimeError("Frozen BF16 softcap cross-entropy requires Triton's libdevice tanh on CUDA")
    vocab = weight.shape[0]
    if vocab == 0:
        raise ValueError("weight must have at least one vocabulary row")
    flat_hidden = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    flat_targets = targets.reshape(-1).to(device=hidden.device, dtype=torch.int64)

    invalid = (flat_targets != ignore_index) & ((flat_targets < 0) | (flat_targets >= vocab))
    if flat_targets.is_cuda:
        torch._assert_async(~invalid.any(), "cross_entropy target is out of bounds")
    elif invalid.any():
        raise IndexError(f"Target {int(flat_targets[invalid][0])} is out of bounds.")

    needs_grad = torch.is_grad_enabled() and flat_hidden.requires_grad
    use_single_pass = flat_hidden.is_cuda and _HAS_TRITON and needs_grad and unit_grad_out
    kept = (flat_targets != ignore_index).nonzero().squeeze(1)
    n_kept = kept.numel()
    kept_hidden, kept_targets = flat_hidden, flat_targets
    if n_kept == 0:
        kept_hidden, kept_targets = flat_hidden[:0], flat_targets[:0]
    elif n_kept < flat_targets.shape[0]:
        kept_hidden, kept_targets = flat_hidden.index_select(0, kept), flat_targets.index_select(0, kept)
    max_rows = max(4, (_SINGLE_PASS_BUFFER_BYTES // (vocab * flat_hidden.element_size())) // 4 * 4)
    chunk_size = min(chunk_size, max_rows)

    args = kept_hidden, weight, kept_targets, float(softcap), ignore_index, vocab, chunk_size
    args += reduction, num_items_in_batch, float(logit_scale)
    function = _FusedSinglePassSoftcapCE if use_single_pass else FusedChunkedSoftcapCE
    loss, predicted, entropy_sum = function.apply(*args)
    if n_kept < flat_targets.numel():
        restored = flat_targets.new_full(flat_targets.shape, -1)
        if n_kept:
            restored.index_put_((kept,), predicted)
        predicted = restored
    return loss, predicted.reshape(targets.shape), entropy_sum
