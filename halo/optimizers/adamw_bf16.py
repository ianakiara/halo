"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.models.kernel_warmups import register_kernel_warmup
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
_FUSED_HPARAM_COLS = _ROW_ONE_MINUS_BETA2.value + 1
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# Single-launch multi-tensor L2 norm processes up to 1024 contiguous gradients in one kernel.
_NORM_MAX_TENSORS_PER_LAUNCH = 1024
_NORM_ROW_FIRST_PROGRAM = tl.constexpr(0)
_NORM_ROW_NUMEL = tl.constexpr(1)
_NORM_ROW_GRAD = tl.constexpr(2)
_NORM_INDEX_ROWS = 3
_NORM_BLOCK_SIZE = 2048
_NORM_BLOCKS_PER_PROGRAM = 16
# B200 and B300, where the multi-tensor launch is measured, and RTX PRO 6000 (SM120), where one launch per LoRA tensor
# costs hundreds of launches a step. Elsewhere each launch steps one tensor at TABLE_SIZE 1, which compiles to a lone
# tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3), (12, 0)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _grad_l2_norm_sq_kernel(
    grad_base,
    index_table,
    out_ptr,
    num_tensors,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-launch multi-tensor squared L2 norm over contiguous gradients, accumulated in fp32."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _NORM_ROW_NUMEL * num_tensors + tensor)
    grad_off = tl.load(index_table + _NORM_ROW_GRAD * num_tensors + tensor)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    end = tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for block in range(first, end):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        g = tl.load(grad_base + grad_off + offsets, mask=mask, other=0.0).to(tl.float32)
        acc += g * g
    tl.atomic_add(out_ptr, tl.sum(acc, axis=0))


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float, float, float]:
    beta1, beta2 = group["betas"]
    return (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)


def _fused_update(
    p: Tensor,
    name: str,
    state: dict,
    group: dict,
    *,
    hparams: tuple[float, float, float, float, float, float, float, float] | None = None,
    param_index: int | None = None,
) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    if param_index is None:
        param_index = sr_param_index(name)
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, param_index)[0]
    if hparams is None:
        hparams = _fused_step_hparams(group, step)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _build_launch_rows(
    updates: Sequence[_FusedUpdate], *, build_hparams: bool = True
) -> tuple[list[list[int]], list[tuple[float, ...]], int]:
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    hp_rows = list(zip(*(update.hparams for update in updates), strict=True)) if build_hparams else []
    return rows, hp_rows, num_programs


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    rows, hp_rows, num_programs = _build_launch_rows(updates)
    return torch.tensor(rows, dtype=torch.int64), torch.tensor(hp_rows, dtype=torch.float32), num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


class _CudaStagingRing:
    """Event-gated pinned host ring combining index and hparams into one non-blocking H2D DMA per chunk."""

    _MAX_POOLED_SLOTS = 16

    def __init__(self) -> None:
        self._slots: dict[int, list[tuple[Tensor, torch.cuda.Event]]] = {}

    def copy_tables(
        self,
        device: torch.device,
        rows: list[list[int]],
        hp_rows: list[tuple[float, ...]],
        n: int,
        *,
        uniform_hparams: tuple[float, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        index_bytes_per_tensor = _INDEX_ROWS * torch.int64.itemsize
        hparam_bytes_per_tensor = _FUSED_HPARAM_COLS * torch.float32.itemsize
        idx_bytes = n * index_bytes_per_tensor
        # The FP32 table pointer must keep the same Triton alignment specialization at every chunk size.
        hparam_offset = (idx_bytes + _DIVISIBILITY - 1) & -_DIVISIBILITY
        total_bytes = hparam_offset + n * hparam_bytes_per_tensor
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        slots = self._slots.setdefault(device_index, [])
        slot = next(((buf, ev) for buf, ev in slots if ev.query() and buf.numel() >= total_bytes), None)
        if slot is None:
            cap = max(total_bytes, (index_bytes_per_tensor + hparam_bytes_per_tensor) * _MAX_TENSORS_PER_LAUNCH)
            slot = (torch.empty(cap, dtype=torch.uint8, pin_memory=True), torch.cuda.Event())
            if len(slots) < self._MAX_POOLED_SLOTS:
                slots.append(slot)
        host, event = slot
        host[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, n).copy_(torch.tensor(rows, dtype=torch.int64))
        host_hparams = host[hparam_offset:total_bytes].view(torch.float32).view(_FUSED_HPARAM_COLS, n)
        if uniform_hparams is not None:
            for r, val in enumerate(uniform_hparams):
                host_hparams[r].fill_(val)
        else:
            host_hparams.copy_(torch.tensor(hp_rows, dtype=torch.float32))
        dev = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        dev.copy_(host[:total_bytes], non_blocking=True)
        event.record(torch.cuda.current_stream(device))
        index = dev[:idx_bytes].view(torch.int64).view(_INDEX_ROWS, n)
        hparams = dev[hparam_offset:].view(torch.float32).view(_FUSED_HPARAM_COLS, n)
        return index, hparams

    def copy_int64_table(self, device: torch.device, rows: list[list[int]], n: int) -> Tensor:
        n_rows = len(rows)
        total_bytes = n_rows * n * torch.int64.itemsize
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        slots = self._slots.setdefault(device_index, [])
        slot = next(((buf, ev) for buf, ev in slots if ev.query() and buf.numel() >= total_bytes), None)
        if slot is None:
            cap = max(total_bytes, _NORM_INDEX_ROWS * _NORM_MAX_TENSORS_PER_LAUNCH * torch.int64.itemsize)
            slot = (torch.empty(cap, dtype=torch.uint8, pin_memory=True), torch.cuda.Event())
            if len(slots) < self._MAX_POOLED_SLOTS:
                slots.append(slot)
        host, event = slot
        host[:total_bytes].view(torch.int64).view(n_rows, n).copy_(torch.tensor(rows, dtype=torch.int64))
        dev = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        dev.copy_(host[:total_bytes], non_blocking=True)
        event.record(torch.cuda.current_stream(device))
        return dev.view(torch.int64).view(n_rows, n)


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    staging_ring: _CudaStagingRing | None = None,
) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    device = updates[0].tensors[0].device
    if device.type == "cuda" and staging_ring is not None:
        first_hp = updates[0].hparams
        uniform_hp = first_hp if all(u.hparams == first_hp for u in updates) else None
        rows, hp_rows, num_programs = _build_launch_rows(updates, build_hparams=uniform_hp is None)
        index, hparams = staging_ring.copy_tables(device, rows, hp_rows, len(updates), uniform_hparams=uniform_hp)
    else:
        index, hparams, num_programs = _launch_tables(updates)
        # A pageable copy would synchronize the stream at the step's head.
        index = index.pin_memory().to(device, non_blocking=True)
        hparams = hparams.pin_memory().to(device, non_blocking=True)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


def fused_grad_l2_norm(grads: Sequence[Tensor], staging_ring: _CudaStagingRing | None = None) -> Tensor | None:
    """Single-launch multi-tensor L2 norm over contiguous same-device CUDA gradients, or ``None`` to fall back."""
    if not grads:
        return None
    first = grads[0]
    if not first.is_cuda or first.dtype not in (torch.bfloat16, torch.float32):
        return None
    device, dtype, elem_size = first.device, first.dtype, first.element_size()
    if torch.cuda.get_device_capability(device) not in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return None
    per_program = _NORM_BLOCK_SIZE * _NORM_BLOCKS_PER_PROGRAM
    out = torch.zeros((), device=device, dtype=torch.float32)
    ring = staging_ring if staging_ring is not None else _CudaStagingRing()
    # Validate all gradients first so a partial mismatch falls back cleanly without mutating anything.
    contiguous: list[Tensor] = []
    for g in grads:
        if g.device != device or g.dtype != dtype or not g.is_contiguous():
            return None
        if g.numel():
            contiguous.append(g)
    if not contiguous:
        return out
    for start in range(0, len(contiguous), _NORM_MAX_TENSORS_PER_LAUNCH):
        chunk = contiguous[start : start + _NORM_MAX_TENSORS_PER_LAUNCH]
        base_tensor = chunk[0]
        base_ptr = base_tensor.data_ptr()
        first_programs: list[int] = []
        numels: list[int] = []
        offsets: list[int] = []
        num_programs = 0
        for g in chunk:
            byte_off = g.data_ptr() - base_ptr
            if byte_off % elem_size:
                return None
            n = g.numel()
            first_programs.append(num_programs)
            numels.append(n)
            offsets.append(byte_off // elem_size)
            num_programs += (n + per_program - 1) // per_program
        n_chunk = len(chunk)
        table_size = 1 << (n_chunk - 1).bit_length() if n_chunk > 1 else 1
        index = ring.copy_int64_table(device, [first_programs, numels, offsets], n_chunk)
        with torch.cuda.device(device):
            _grad_l2_norm_sq_kernel[(num_programs,)](
                base_tensor,
                index,
                out,
                n_chunk,
                TABLE_SIZE=table_size,
                BLOCKS_PER_PROGRAM=_NORM_BLOCKS_PER_PROGRAM,
                BLOCK_SIZE=_NORM_BLOCK_SIZE,
                num_warps=8,
            )
    return out.sqrt()


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_100/103 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._sr_indices: dict[str, int] = {}
        self._fast_meta: dict[int, tuple] = {}
        self._staging_ring = _CudaStagingRing()

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def compute_grad_l2_norm(self, grads: Sequence[Tensor]) -> Tensor | None:
        """Compute the L2 norm of ``grads`` in one fused Triton launch reusing this optimizer's pinned staging ring."""
        return fused_grad_l2_norm(grads, self._staging_ring) if self._use_triton else None

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        skip = self._take_step_skip(self.param_groups)
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        fast_pending: dict[tuple, list[tuple]] = defaultdict(list)
        fused_params = []
        sr_indices = self._sr_indices
        fast_meta = self._fast_meta
        staging_ring = self._staging_ring
        hparams_cache: dict[tuple[int, int], tuple[float, ...]] = {}
        per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
        param_cls = torch.nn.Parameter
        tensor_cls = torch.Tensor
        bf16 = torch.bfloat16

        def _flush_fast(batch: list[tuple], device: torch.device, div: tuple[bool, bool, bool, bool, bool]) -> None:
            p0, g0, ea0, easq0, bp, bg, bea, beasq = batch[0][:8]
            first_progs: list[int] = []
            numels: list[int] = []
            seeds: list[int] = []
            p_offs: list[int] = []
            g_offs: list[int] = []
            ea_offs: list[int] = []
            easq_offs: list[int] = []
            num_progs = 0
            first_hp = batch[0][11]
            uniform = True
            for item in batch:
                first_progs.append(num_progs)
                numels.append(item[8])
                seeds.append(item[10])
                p_offs.append((item[4] - bp) >> 1)
                g_offs.append((item[5] - bg) >> 1)
                ea_offs.append((item[6] - bea) >> 1)
                easq_offs.append((item[7] - beasq) >> 1)
                num_progs += item[9]
                if uniform and item[11] != first_hp:
                    uniform = False
            rows = [first_progs, numels, seeds, p_offs, g_offs, ea_offs, easq_offs]
            hp_rows = [] if uniform else list(zip(*(item[11] for item in batch), strict=True))
            index, hparams = staging_ring.copy_tables(
                device, rows, hp_rows, len(batch), uniform_hparams=first_hp if uniform else None
            )
            _adam_bf16_sr_kernel[(num_progs,)](
                p0,
                g0,
                ea0,
                easq0,
                index,
                hparams,
                len(batch),
                grad_scale if grad_scale is not None else g0,
                skip if skip is not None else g0,
                HAS_GRAD_SCALE=grad_scale is not None,
                HAS_SKIP=skip is not None,
                TABLE_SIZE=_tensors_per_launch(device),
                BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                BLOCK_SIZE=SR_BLOCK_SIZE,
                num_warps=_ADAM_NUM_WARPS,
                maxnreg=_ADAM_MAX_REGISTERS,
                NUMEL_DIVISIBLE=div[0],
                P_ALIGNED=div[1],
                GRAD_ALIGNED=div[2],
                EA_ALIGNED=div[3],
                EASQ_ALIGNED=div[4],
            )

        for group in self.param_groups:
            group_id = id(group)
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                step = state["step"] + 1
                state["step"] = step
                grad = p.grad
                if grad is None:
                    continue

                param_idx = sr_indices.get(name)
                if param_idx is None:
                    param_idx = sr_indices[name] = sr_param_index(name)
                hkey = (group_id, step)
                fused_hp = hparams_cache.get(hkey)
                if fused_hp is None:
                    fused_hp = hparams_cache[hkey] = _fused_step_hparams(group, step)

                if p.dtype == bf16 and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    ea = state["exp_avg"]
                    easq = state["exp_avg_sq"]
                    if (
                        type(p) is param_cls
                        and type(grad) is tensor_cls
                        and type(ea) is tensor_cls
                        and type(easq) is tensor_cls
                        and grad.dtype == bf16
                        and ea.dtype == bf16
                        and easq.dtype == bf16
                    ):
                        pid = id(p)
                        meta = fast_meta.get(pid)
                        p_ptr = p.data_ptr()
                        ea_ptr = ea.data_ptr()
                        easq_ptr = easq.data_ptr()
                        if meta is None or meta[0] != p_ptr or meta[1] != ea_ptr or meta[2] != easq_ptr:
                            n = p.numel()
                            if (
                                n > 0
                                and ea.numel() == n
                                and easq.numel() == n
                                and ((p_ptr | ea_ptr | easq_ptr) & 1) == 0
                                and p.is_contiguous()
                                and ea.is_contiguous()
                                and easq.is_contiguous()
                            ):
                                dev = p.device
                                meta = (
                                    p_ptr,
                                    ea_ptr,
                                    easq_ptr,
                                    n,
                                    (n + per_program - 1) // per_program,
                                    (n & 15) == 0,
                                    (p_ptr & 15) == 0,
                                    (ea_ptr & 15) == 0,
                                    (easq_ptr & 15) == 0,
                                    dev,
                                    _tensors_per_launch(dev),
                                )
                                fast_meta[pid] = meta
                            else:
                                meta = None
                        if (
                            meta is not None
                            and grad.numel() == meta[3]
                            and grad.is_contiguous()
                            and grad.device == meta[9]
                        ):
                            g_ptr = grad.data_ptr()
                            if (g_ptr & 1) == 0:
                                div = (meta[5], meta[6], (g_ptr & 15) == 0, meta[7], meta[8])
                                fkey = (meta[9], div)
                                fbatch = fast_pending[fkey]
                                seed = sr_seed_pair(_SR_KEY, step, param_idx)[0]
                                fbatch.append(
                                    (
                                        p,
                                        grad,
                                        ea,
                                        easq,
                                        p_ptr,
                                        g_ptr,
                                        ea_ptr,
                                        easq_ptr,
                                        meta[3],
                                        meta[4],
                                        seed,
                                        fused_hp,
                                    )
                                )
                                if len(fbatch) == meta[10]:
                                    _flush_fast(fbatch, meta[9], div)
                                    fbatch.clear()
                                continue
                    update = _fused_update(p, name, state, group, hparams=fused_hp, param_index=param_idx)
                    if not update.tensors[0].numel():
                        continue
                    launch = pending[update.group_key]
                    launch.append(update)
                    if len(launch) == _tensors_per_launch(update.tensors[0].device):
                        _fused_adam_bf16_step(launch, grad_scale, skip, staging_ring)
                        launch.clear()
                    continue
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = fused_hp[:6]
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, step, param_idx),
                        grad_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), grad_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for (dev, div), fbatch in fast_pending.items():
            if fbatch:
                _flush_fast(fbatch, dev, div)
        for launch in pending.values():
            if launch:
                _fused_adam_bf16_step(launch, grad_scale, skip, staging_ring)
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer


@torch.no_grad()
def warm_adamw_bf16_kernels(model: torch.nn.Module) -> None:
    """Compile the fused ``AdamWBF16`` step and multi-tensor L2 grad-norm Triton kernels at load time."""
    bf16_params = [p for p in model.parameters() if p.requires_grad and p.is_cuda and p.dtype == torch.bfloat16]
    if not bf16_params:
        return
    devices: dict[torch.device, list[Tensor]] = defaultdict(list)
    for p in bf16_params:
        if p.numel() > 0:
            devices[p.device].append(p)
    for device, params in devices.items():
        with torch.cuda.device(device):
            if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
                norm_tables: set[int] = set()
                for start in range(0, len(params), _NORM_MAX_TENSORS_PER_LAUNCH):
                    n_chunk = min(_NORM_MAX_TENSORS_PER_LAUNCH, len(params) - start)
                    norm_tables.add(1 << (n_chunk - 1).bit_length() if n_chunk > 1 else 1)
                g_dummy = torch.zeros(16, device=device, dtype=torch.bfloat16)
                idx_norm = torch.tensor([[0], [16], [0]], device=device, dtype=torch.int64)
                out_norm = torch.zeros((), device=device, dtype=torch.float32)
                for table_size in sorted(norm_tables):
                    _grad_l2_norm_sq_kernel[(1,)](
                        g_dummy,
                        idx_norm,
                        out_norm,
                        1,
                        TABLE_SIZE=table_size,
                        BLOCKS_PER_PROGRAM=_NORM_BLOCKS_PER_PROGRAM,
                        BLOCK_SIZE=_NORM_BLOCK_SIZE,
                        num_warps=8,
                    )

            div_keys: set[tuple[bool, bool, bool, bool, bool]] = {(True, True, True, True, True)}
            for p in params:
                div_keys.add(((p.numel() & 15) == 0, (p.data_ptr() & 15) == 0, True, True, True))
            table_size = _tensors_per_launch(device)
            hp_dummy = torch.tensor(
                [[0.9], [0.999], [1e-4], [1.0], [1e-8], [1.0], [0.1], [0.001]],
                device=device,
                dtype=torch.float32,
            )
            scale_buf = torch.ones((), device=device, dtype=torch.float32)
            skip_buf = torch.zeros((), device=device, dtype=torch.bool)
            for div in sorted(div_keys):
                n_el = 16 if div[0] else 1
                p_d = torch.zeros(n_el, device=device, dtype=torch.bfloat16)
                g_d = torch.zeros(n_el, device=device, dtype=torch.bfloat16)
                ea_d = torch.zeros(n_el, device=device, dtype=torch.bfloat16)
                easq_d = torch.zeros(n_el, device=device, dtype=torch.bfloat16)
                idx_d = torch.tensor([[0], [n_el], [0], [0], [0], [0], [0]], device=device, dtype=torch.int64)
                div_kw = dict(zip(_DIVISIBILITY_FLAGS, div, strict=True))
                for has_scale in (False, True):
                    for has_skip in (False, True):
                        _adam_bf16_sr_kernel[(1,)](
                            p_d,
                            g_d,
                            ea_d,
                            easq_d,
                            idx_d,
                            hp_dummy,
                            1,
                            scale_buf if has_scale else g_d,
                            skip_buf if has_skip else g_d,
                            HAS_GRAD_SCALE=has_scale,
                            HAS_SKIP=has_skip,
                            TABLE_SIZE=table_size,
                            BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                            BLOCK_SIZE=SR_BLOCK_SIZE,
                            num_warps=_ADAM_NUM_WARPS,
                            maxnreg=_ADAM_MAX_REGISTERS,
                            **div_kw,
                        )


register_kernel_warmup(warm_adamw_bf16_kernels)
