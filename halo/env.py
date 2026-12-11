"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import NamedTuple, TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


class MuseGlimmerOffloadSettings(NamedTuple):
    min_tokens: int
    long_tokens: int
    short_keep_layers: int
    long_keep_layers: int
    host_reserve_bytes: int


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def selective_recompute_enabled() -> bool:
    """Enable op-level checkpointing for eligible frozen-base LoRA training."""
    return env_flag("HALO_SELECTIVE_RECOMPUTE", default=True)


def muse_glimmer_offload_settings() -> MuseGlimmerOffloadSettings:
    """Return the token cutoffs, GPU-resident layer counts, and host reserve."""
    return MuseGlimmerOffloadSettings(
        min_tokens=env_non_negative_int("HALO_MUSE_GLIMMER_OFFLOAD_MIN_TOKENS", 20 * 1024),
        long_tokens=env_positive_int("HALO_MUSE_GLIMMER_OFFLOAD_LONG_TOKENS", 32 * 1024),
        short_keep_layers=env_non_negative_int("HALO_MUSE_GLIMMER_OFFLOAD_SHORT_KEEP_LAYERS", 12),
        long_keep_layers=env_non_negative_int("HALO_MUSE_GLIMMER_OFFLOAD_LONG_KEEP_LAYERS", 0),
        host_reserve_bytes=env_non_negative_int("HALO_MUSE_GLIMMER_OFFLOAD_HOST_RESERVE_MIB", 16 * 1024) * 1024**2,
    )


def muse_glimmer_device_reserve_bytes() -> int:
    """Device bytes Muse Glimmer's checkpoint planner never budgets."""
    return env_non_negative_int("HALO_MUSE_GLIMMER_DEVICE_RESERVE_MIB", 4096) * 1024**2


def muse_glimmer_long_device_reserve_bytes() -> int:
    """Device bytes the planner never budgets on a step of at least the long-tier token count, if more than the
    reserve above. There the caching allocator reserves 1-3 GiB past the plan's cap at its first planned step, and
    keeps it. ``0`` plans long steps under the plain reserve."""
    return env_non_negative_int("HALO_MUSE_GLIMMER_LONG_DEVICE_RESERVE_MIB", 14336) * 1024**2


def muse_glimmer_park_embedding() -> bool:
    """Hold the frozen input embedding in pinned host memory and gather each step's rows from it."""
    return env_flag("HALO_MUSE_GLIMMER_PARK_EMBEDDING", True)


def muse_glimmer_park_vision() -> bool:
    """Hold a frozen vision tower, adapter and projector on the host until a media batch needs them."""
    return env_flag("HALO_MUSE_GLIMMER_PARK_VISION", True)


def muse_glimmer_packed_token_limit() -> int:
    """Return the exclusive token limit for packed frozen projections."""
    return env_positive_int("HALO_MUSE_GLIMMER_PACKED_TOKEN_LIMIT", 128 * 1024)


def muse_glimmer_save_lora_output() -> bool:
    """Whether a selective save of the packed gate/up projection keeps its output after the LoRA add."""
    return env_flag("HALO_MUSE_GLIMMER_SAVE_LORA_OUTPUT", True)


def muse_glimmer_selective_token_limits() -> tuple[int, int]:
    """Return the first long-tier token count and the inclusive selective-recompute limit."""
    return (
        env_positive_int("HALO_MUSE_GLIMMER_LONG_TIER_TOKENS", 16 * 1024),
        env_positive_int("HALO_MUSE_GLIMMER_SELECTIVE_TOKEN_LIMIT", 64 * 1024),
    )


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()


def sft_row_split() -> bool:
    """Split single-GPU multi-row Muse Glimmer SFT steps into smaller forward+backward micro-chunks."""
    return env_flag("HALO_SFT_ROW_SPLIT", True)


def sft_row_split_target_tokens() -> int:
    """Target tokens per split micro-chunk on single-GPU multi-row Muse Glimmer SFT batches."""
    return env_positive_int("HALO_SFT_ROW_SPLIT_TARGET_TOKENS", 2048)


def sft_row_split_target_tokens_override() -> int | None:
    """Return an explicit ``HALO_SFT_ROW_SPLIT_TARGET_TOKENS`` override, or ``None`` when unset."""
    raw = env_str("HALO_SFT_ROW_SPLIT_TARGET_TOKENS")
    return None if (raw is None or not raw.strip()) else env_positive_int("HALO_SFT_ROW_SPLIT_TARGET_TOKENS", 2048)


def muse_glimmer_fp8_base() -> bool:
    """Quantize frozen Muse Glimmer decoder base weights once at setup to rowwise FP8 E4M3."""
    return env_flag("HALO_MUSE_GLIMMER_FP8_BASE", True)


def muse_glimmer_cuda_graphs() -> bool:
    """Capture static-shape CUDA graphs for full-bypass zero-offload Muse Glimmer decoder stacks."""
    return env_flag("HALO_MUSE_GLIMMER_CUDA_GRAPHS", True)


def lora_fused_philox_dropout() -> bool:
    """Fuse LoRA dropout with ``lora_A`` forward/backward via Philox PRNG (zero saved dropout VRAM)."""
    return env_flag("HALO_LORA_FUSED_PHILOX_DROPOUT", True)


def muse_glimmer_activation_offload() -> bool:
    """Asynchronously offload large per-layer activations (``gate_up`` / ``swiglu_out``) to pinned host RAM."""
    return env_flag("HALO_MUSE_GLIMMER_ACTIVATION_OFFLOAD", True)


def muse_glimmer_rope_fa4_save() -> bool:
    """Allow selective checkpointing to cache sliding-window RoPE FA4 forward outputs alongside NoPE FA4."""
    return env_flag("HALO_MUSE_GLIMMER_ROPE_FA4_SAVE", True)
