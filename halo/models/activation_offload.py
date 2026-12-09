"""Pinned host storage for non-reentrant checkpoint inputs."""

import logging
import os
import threading
import weakref
from collections import deque
from contextlib import contextmanager, suppress
from functools import lru_cache
from pathlib import Path

import torch

from halo.env import muse_glimmer_offload_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _cgroup_memory_files() -> tuple[tuple[Path, Path], ...]:
    try:
        memberships = Path("/proc/self/cgroup").read_text().splitlines()
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return ()
    groups = {}
    for membership in memberships:
        _, controllers, group = membership.split(":", 2)
        groups.update((name, Path(group)) for name in controllers.split(","))

    files = []
    for mount in mounts:
        fields, _, details = mount.partition(" - ")
        parts = details.split()
        if len(parts) < 3:
            continue
        kind, _, options = parts[:3]
        if kind == "cgroup2" and "" in groups:
            group, limit, usage = groups[""], "memory.max", "memory.current"
        elif kind == "cgroup" and "memory" in options.split(",") and "memory" in groups:
            group, limit, usage = groups["memory"], "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        root, directory = map(Path, fields.split()[3:5])
        relative = group.relative_to(root) if group.is_relative_to(root) else group.relative_to("/")
        leaf = directory / relative
        for path in (leaf, *leaf.parents):
            files.append((path / limit, path / usage))
            if path == directory:
                break
    return tuple(files)


def _cgroup_reclaimable_file_bytes(usage_path: Path) -> int:
    """Reclaimable file page cache inside this cgroup (excluded from ``MemAvailable``-style headroom)."""
    stat_path = usage_path.with_name("memory.stat")
    try:
        lines = stat_path.read_text().splitlines()
    except OSError:
        return 0
    stats: dict[str, int] = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 2:
            try:
                stats[parts[0]] = int(parts[1])
            except ValueError:
                continue
    # cgroup v2: inactive_file + active_file excludes shmem; cgroup v1 uses total_*_file when present.
    if "total_inactive_file" in stats or "total_active_file" in stats:
        return stats.get("total_inactive_file", 0) + stats.get("total_active_file", 0)
    return stats.get("inactive_file", 0) + stats.get("active_file", 0)


def _available_host_memory_bytes() -> int:
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        available = next(int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return 0
    for limit_path, usage_path in _cgroup_memory_files():
        try:
            limit = limit_path.read_text().strip()
        except FileNotFoundError:
            continue
        except OSError:
            return 0
        if limit != "max":
            try:
                usage = int(usage_path.read_text())
                reclaimable = min(usage, _cgroup_reclaimable_file_bytes(usage_path))
                available = min(available, int(limit) - (usage - reclaimable))
            except (OSError, ValueError):
                return 0
    return max(available, 0)


class _PinnedSlot:
    def __init__(self, size: int):
        self.buffer = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self.last_copy: torch.cuda.Event | None = None
        self.reusable = True

    def view(self, shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
        return self.buffer[: shape.numel() * dtype.itemsize].view(dtype).view(shape)


class _OffloadedBoundary:
    def __init__(self, offloader, slot, tensor, previous):
        self.slot = slot
        self.shape, self.dtype = tensor.shape, tensor.dtype
        self.previous = previous
        self.d2h: torch.cuda.Event | None = None
        self.prefetched: tuple[torch.Tensor, torch.cuda.Event] | None = None
        self.release = weakref.finalize(self, offloader.recycle, slot)
        self.release.atexit = False


class BoundaryOffloadBatch:
    """Reserve pinned slots for one model forward and link its checkpoint inputs."""

    def __init__(self, offloader, slots, tokens, hidden_size, dtype):
        self._offloader = offloader
        self._slots = slots
        self.slot_count = len(slots)
        self._tokens, self._hidden_size, self._dtype = tokens, hidden_size, dtype
        self._previous: weakref.ReferenceType[_OffloadedBoundary] | None = None

    @contextmanager
    def hooks(self):
        with torch.autograd.graph.saved_tensors_hooks(self._pack, self._offloader.unpack):
            yield

    def close(self) -> None:
        for slot in self._slots:
            self._offloader.recycle(slot)
        self._slots.clear()

    def _pack(self, tensor):
        if (
            not self._slots
            or type(tensor) is not torch.Tensor
            or tensor.device != self._offloader.device
            or tensor.dtype != self._dtype
            or tensor.ndim != 3
            or tensor.shape[-1] != self._hidden_size
            or tensor.shape[:-1].numel() != self._tokens
            or not tensor.is_contiguous()
        ):
            return tensor.detach()
        handle = self._offloader.offload(self._slots.pop(), tensor, self._previous)
        self._previous = weakref.ref(handle)
        return handle


class BoundaryOffloader:
    """Own the pinned pool and the copy streams shared by one trainer."""

    def __init__(self, device: torch.device):
        self.device = device
        self._settings = muse_glimmer_offload_settings()
        self._lock = threading.RLock()
        self._pool: list[_PinnedSlot] = []
        self._allocated_bytes = 0
        self._closed = False
        self._allocation_warned = False
        self._d2h_stream: torch.cuda.Stream | None = None
        self._h2d_stream: torch.cuda.Stream | None = None

    def prepare(
        self, tokens: int, hidden_size: int, dtype: torch.dtype, num_layers: int
    ) -> BoundaryOffloadBatch | None:
        settings = self._settings
        if self.device.type != "cuda" or not settings.min_tokens or tokens < settings.min_tokens:
            return None
        keep = settings.short_keep_layers if tokens < settings.long_tokens else settings.long_keep_layers
        target = num_layers - keep
        tensor_bytes = tokens * hidden_size * dtype.itemsize
        if target <= 0 or tensor_bytes <= 0:
            return None
        size = 1 << (tensor_bytes - 1).bit_length()
        with self._lock:
            if self._closed:
                return None
            slots, idle = [], []
            for slot in sorted(self._pool, key=lambda slot: slot.buffer.nbytes):
                if (
                    len(slots) < target
                    and slot.buffer.nbytes >= size
                    and (slot.last_copy is None or slot.last_copy.query())
                ):
                    slots.append(slot)
                else:
                    idle.append(slot)
            self._pool = idle
            if len(slots) < target:
                self._allocate(slots, target, size)
        return BoundaryOffloadBatch(self, slots, tokens, hidden_size, dtype) if slots else None

    def offload(self, slot, tensor, previous) -> _OffloadedBoundary:
        handle = _OffloadedBoundary(self, slot, tensor, previous)
        try:
            with self._lock:
                if self._d2h_stream is None:
                    self._d2h_stream = torch.cuda.Stream(self.device)
                stream = self._d2h_stream
                stream.wait_stream(torch.cuda.current_stream(self.device))
                tensor.record_stream(stream)
                with torch.cuda.stream(stream):
                    self._copy(slot.view(handle.shape, handle.dtype), tensor, slot, stream)
                handle.d2h = slot.last_copy
        except BaseException:
            handle.release()
            raise
        return handle

    def unpack(self, handle):
        if not isinstance(handle, _OffloadedBoundary):
            return handle
        with self._lock:
            gpu, ready = handle.prefetched if handle.prefetched is not None else self._reload(handle)
            handle.prefetched = None
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(ready)
            gpu.record_stream(stream)
            previous = handle.previous() if handle.previous is not None else None
            if previous is not None and previous.prefetched is None:
                with suppress(torch.OutOfMemoryError):
                    previous.prefetched = self._reload(previous)
        return gpu

    def recycle(self, slot: _PinnedSlot) -> None:
        with self._lock:
            if not self._closed and slot.reusable:
                self._pool.append(slot)
                return
            self._allocated_bytes -= slot.buffer.nbytes
        if slot.last_copy is not None:
            slot.last_copy.synchronize()

    def close(self) -> None:
        """Release idle slots. Live graphs release their own slots when destroyed."""
        with self._lock:
            self._closed = True
            slots, self._pool = self._pool, []
        for slot in slots:
            self.recycle(slot)

    def _allocate(self, slots, target, size) -> None:
        try:
            local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        except ValueError:
            return
        if local_ranks <= 0:
            return
        headroom = max(0, _available_host_memory_bytes() - self._settings.host_reserve_bytes) // local_ranks
        # MemAvailable and cgroup memory.current already reflect pinned pages allocated so far.
        new_slots = min(target - len(slots), headroom // size)
        for _ in range(new_slots):
            try:
                slot = _PinnedSlot(size)
            except (RuntimeError, MemoryError) as error:
                if not self._allocation_warned:
                    logger.warning("BoundaryOffloader could not allocate pinned memory. %s", error)
                    self._allocation_warned = True
                break
            slots.append(slot)
            self._allocated_bytes += slot.buffer.nbytes

    def _reload(self, handle) -> tuple[torch.Tensor, torch.cuda.Event]:
        if self._h2d_stream is None:
            self._h2d_stream = torch.cuda.Stream(self.device)
        stream = self._h2d_stream
        stream.wait_event(handle.d2h)
        slot = handle.slot
        with torch.cuda.stream(stream):
            gpu = torch.empty(handle.shape, device=self.device, dtype=handle.dtype)
            self._copy(gpu, slot.view(handle.shape, handle.dtype), slot, stream)
        return gpu, slot.last_copy

    @staticmethod
    def _copy(dst, src, slot, stream):
        slot.reusable = False
        try:
            dst.copy_(src, non_blocking=True)
        finally:
            slot.last_copy = stream.record_event()
            slot.reusable = True


_TENSOR_BUCKET_ALIGN = 2 * 1024 * 1024


def _bucket_size(nbytes: int) -> int:
    return ((nbytes + _TENSOR_BUCKET_ALIGN - 1) // _TENSOR_BUCKET_ALIGN) * _TENSOR_BUCKET_ALIGN


class _OffloadedTensor:
    __slots__ = (
        "slot",
        "shape",
        "dtype",
        "nbytes",
        "d2h",
        "prefetched",
        "restored_ref",
        "restored_ready",
        "release",
        "__weakref__",
    )

    def __init__(self, offloader: "TensorOffloader", slot: _PinnedSlot, tensor: torch.Tensor):
        self.slot = slot
        self.shape = tensor.shape
        self.dtype = tensor.dtype
        self.nbytes = tensor.nbytes
        self.d2h: torch.cuda.Event | None = None
        self.prefetched: tuple[torch.Tensor, torch.cuda.Event] | None = None
        self.restored_ref: weakref.ReferenceType[torch.Tensor] | None = None
        self.restored_ready: torch.cuda.Event | None = None
        self.release = weakref.finalize(self, offloader.recycle, slot)
        self.release.atexit = False

    def __del__(self) -> None:
        # If an exception aborts backward before unpack() runs, ensure the H2D copy completes before freeing gpu.
        prefetched = self.prefetched
        if prefetched is not None:
            self.prefetched = None
            with suppress(Exception):
                prefetched[1].synchronize()


class TensorOffloadBatch:
    """Per-forward async activation offloader supporting both SAC storage and bypassed layers with 1-layer prefetch."""

    def __init__(
        self,
        offloader: "TensorOffloader",
        *,
        min_bytes: int,
        max_layers: int,
        max_bytes_per_layer: int,
        excluded_storage_ptrs: frozenset[int] = frozenset(),
    ):
        self._offloader = offloader
        self.min_bytes = min_bytes
        self.max_layers = max_layers
        self.max_bytes_per_layer = max_bytes_per_layer
        self._excluded_storage_ptrs = excluded_storage_ptrs
        self._layer_handles: dict[int, list[weakref.ReferenceType[_OffloadedTensor]]] = {}
        self._layer_bytes: dict[int, int] = {}
        self._prefetched_layers: set[int] = set()
        self.total_offloaded_bytes = 0

    def try_offload(self, layer_idx: int, tensor: torch.Tensor) -> _OffloadedTensor | None:
        if layer_idx < 0 or layer_idx >= self.max_layers:
            return None
        nbytes = tensor.nbytes
        if nbytes < self.min_bytes:
            return None
        used = self._layer_bytes.get(layer_idx, 0)
        if used + nbytes > self.max_bytes_per_layer:
            return None
        handle = self._offloader.offload(tensor)
        if handle is None:
            return None
        # Weak references keep autograd / SAC contexts as sole strong owners so slots recycle immediately on free.
        self._layer_handles.setdefault(layer_idx, []).append(weakref.ref(handle))
        self._layer_bytes[layer_idx] = used + nbytes
        self.total_offloaded_bytes += nbytes
        return handle

    def prefetch_layer(self, layer_idx: int) -> None:
        if layer_idx < 0 or layer_idx in self._prefetched_layers:
            return
        refs = self._layer_handles.get(layer_idx)
        if not refs:
            return
        self._prefetched_layers.add(layer_idx)
        for ref in refs:
            handle = ref()
            if handle is not None:
                self._offloader.prefetch(handle)

    def offload_sac_storage(self, layer_idx: int, storage: dict, records: list) -> None:
        if layer_idx < 0 or layer_idx >= self.max_layers:
            return
        device = self._offloader.device

        def visit(obj) -> None:
            if isinstance(obj, (list, tuple)):
                for item in obj:
                    visit(item)
                return
            val = getattr(obj, "val", None)
            if (
                type(val) is torch.Tensor
                and not isinstance(val, torch.nn.Parameter)
                and val.device == device
                and val.is_contiguous()
                and val.storage_offset() == 0
                and val.untyped_storage().nbytes() == val.nbytes
                and val.untyped_storage().data_ptr() not in self._excluded_storage_ptrs
                and val.nbytes >= self.min_bytes
            ):
                handle = self.try_offload(layer_idx, val)
                if handle is not None:
                    obj.val = None
                    records.append((obj, handle))

        for entries in storage.values():
            visit(entries)

    def restore_sac_storage(self, layer_idx: int, records: list) -> None:
        if not records:
            return
        for wrapper, handle in records:
            gpu = self._offloader.unpack(handle)
            wrapper.val = gpu
            if hasattr(wrapper, "version"):
                wrapper.version = gpu._version
        records.clear()
        self._layer_handles.pop(layer_idx, None)

    @contextmanager
    def bypass_hooks(self, layer_idx: int):
        if layer_idx < 0 or layer_idx >= self.max_layers:
            yield
            return
        device = self._offloader.device

        def pack(tensor):
            if (
                type(tensor) is not torch.Tensor
                or isinstance(tensor, torch.nn.Parameter)
                or tensor.device != device
                or not tensor.is_contiguous()
                or tensor.storage_offset() != 0
                or tensor.untyped_storage().nbytes() != tensor.nbytes
                or tensor.untyped_storage().data_ptr() in self._excluded_storage_ptrs
                or tensor.nbytes < self.min_bytes
            ):
                return tensor
            handle = self.try_offload(layer_idx, tensor)
            return handle if handle is not None else tensor

        def unpack(packed):
            if isinstance(packed, _OffloadedTensor):
                return self._offloader.unpack(packed)
            return packed

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield

    def close(self) -> None:
        self._layer_handles.clear()
        self._layer_bytes.clear()
        self._prefetched_layers.clear()


_TENSOR_OFFLOAD_HOST_RESERVE_MIN_BYTES = 32 << 30
_TENSOR_OFFLOAD_MAX_POOL_BYTES = 72 << 30


class TensorOffloader:
    """Bucketed pinned-host pool and async D2H/H2D streams for selective per-layer activation offloading."""

    def __init__(self, device: torch.device):
        self.device = device
        self._settings = muse_glimmer_offload_settings()
        self._lock = threading.RLock()
        self._pool: dict[int, list[_PinnedSlot]] = {}
        # Hold GPU sources until their D2H event completes instead of calling record_stream(_d2h_stream),
        # which prevents CUDACachingAllocator(expandable_segments=True) from expanding reserved memory past cap.
        self._inflight_d2h: deque[tuple[torch.Tensor, torch.cuda.Event]] = deque()
        self._allocated_bytes = 0
        self._closed = False
        self._allocation_warned = False
        self._d2h_stream: torch.cuda.Stream | None = None
        self._h2d_stream: torch.cuda.Stream | None = None

    def _headroom_bytes(self, local_ranks: int) -> int:
        # Leave >= 32 GiB host headroom for cgroup/DMA/workers/boundary-offload safety and cap the pinned pool at
        # 72 GiB per local rank so huge-sequence preallocation can never trip the container OOM killer.
        reserve = max(self._settings.host_reserve_bytes, _TENSOR_OFFLOAD_HOST_RESERVE_MIN_BYTES)
        os_free = max(0, _available_host_memory_bytes() - reserve) // local_ranks
        pool_cap = max(0, _TENSOR_OFFLOAD_MAX_POOL_BYTES - self._allocated_bytes)
        return min(os_free, pool_cap)

    def preallocate(self, count: int, nbytes: int) -> int:
        """Warm ``count`` pinned host slots of size ``nbytes`` ahead of measured steps."""
        if self.device.type != "cuda" or count <= 0 or nbytes <= 0:
            return 0
        cap = _bucket_size(nbytes)
        try:
            local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        except ValueError:
            return 0
        if local_ranks <= 0:
            return 0
        with self._lock:
            if self._closed:
                return 0
            existing = len(self._pool.get(cap, ()))
            need = max(0, count - existing)
            if need == 0:
                return existing
            to_alloc = min(need, self._headroom_bytes(local_ranks) // cap)
            bucket = self._pool.setdefault(cap, [])
            for _ in range(to_alloc):
                if self._headroom_bytes(local_ranks) < cap:
                    break
                try:
                    slot = _PinnedSlot(cap)
                except (RuntimeError, MemoryError) as error:
                    if not self._allocation_warned:
                        logger.warning("TensorOffloader could not preallocate pinned memory. %s", error)
                        self._allocation_warned = True
                    break
                bucket.append(slot)
                self._allocated_bytes += slot.buffer.nbytes
            return len(bucket)

    def available_host_bytes(self) -> int:
        """Bytes of host memory safely usable for pinned activation offload (pooled reusable + OS headroom)."""
        if self.device.type != "cuda":
            return 0
        try:
            local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        except ValueError:
            return 0
        if local_ranks <= 0:
            return 0
        with self._lock:
            if self._closed:
                return 0
            pooled = sum(
                slot.buffer.nbytes
                for slots in self._pool.values()
                for slot in slots
                if slot.last_copy is None or slot.last_copy.query()
            )
            headroom = self._headroom_bytes(local_ranks)
        return pooled + headroom

    def prepare(
        self,
        *,
        min_bytes: int,
        max_layers: int,
        max_bytes_per_layer: int,
        excluded_storage_ptrs: frozenset[int] = frozenset(),
    ) -> TensorOffloadBatch | None:
        if self.device.type != "cuda" or max_layers <= 0 or min_bytes <= 0 or max_bytes_per_layer < min_bytes:
            return None
        with self._lock:
            if self._closed:
                return None
        return TensorOffloadBatch(
            self,
            min_bytes=min_bytes,
            max_layers=max_layers,
            max_bytes_per_layer=max_bytes_per_layer,
            excluded_storage_ptrs=excluded_storage_ptrs,
        )

    def _acquire_slot(self, nbytes: int) -> _PinnedSlot | None:
        cap = _bucket_size(nbytes)
        with self._lock:
            if self._closed:
                return None
            bucket = self._pool.get(cap)
            if bucket:
                for idx, slot in enumerate(bucket):
                    if slot.last_copy is None or slot.last_copy.query():
                        return bucket.pop(idx)
            try:
                local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
            except ValueError:
                return None
            if local_ranks <= 0:
                return None
            if self._headroom_bytes(local_ranks) < cap:
                return None
            try:
                slot = _PinnedSlot(cap)
            except (RuntimeError, MemoryError) as error:
                if not self._allocation_warned:
                    logger.warning("TensorOffloader could not allocate pinned memory. %s", error)
                    self._allocation_warned = True
                return None
            self._allocated_bytes += slot.buffer.nbytes
            return slot

    def _drain_d2h(self, *, max_keep: int = 0) -> None:
        while self._inflight_d2h and self._inflight_d2h[0][1].query():
            self._inflight_d2h.popleft()
        while len(self._inflight_d2h) > max_keep:
            _tensor, event = self._inflight_d2h.popleft()
            event.synchronize()

    def offload(self, tensor: torch.Tensor) -> _OffloadedTensor | None:
        slot = self._acquire_slot(tensor.nbytes)
        if slot is None:
            return None
        handle = _OffloadedTensor(self, slot, tensor)
        # Keep bounded in-flight D2H buffers (~1-2 layers ahead) without record_stream fragmentation.
        max_inflight = 1 if tensor.nbytes >= (2 << 30) else (2 if tensor.nbytes >= (400 << 20) else 3)
        try:
            with self._lock:
                self._drain_d2h(max_keep=max_inflight)
                if self._d2h_stream is None:
                    self._d2h_stream = torch.cuda.Stream(self.device)
                stream = self._d2h_stream
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    BoundaryOffloader._copy(slot.view(handle.shape, handle.dtype), tensor, slot, stream)
                handle.d2h = slot.last_copy
                if handle.d2h is not None:
                    self._inflight_d2h.append((tensor, handle.d2h))
        except BaseException:
            handle.release()
            raise
        return handle

    def _reload(self, handle: _OffloadedTensor) -> tuple[torch.Tensor, torch.cuda.Event]:
        self._drain_d2h(max_keep=4)
        if self._h2d_stream is None:
            self._h2d_stream = torch.cuda.Stream(self.device)
        stream = self._h2d_stream
        if handle.d2h is not None:
            stream.wait_event(handle.d2h)
        # Allocate on the compute stream without record_stream(_h2d_stream): alloc_ready orders H2D after any
        # prior compute-stream use, and unpack()'s compute_stream.wait_event(ready) orders all subsequent uses
        # and frees strictly after H2D finishes (zero cross-stream allocator fragmentation).
        compute_stream = torch.cuda.current_stream(self.device)
        gpu = torch.empty(handle.shape, device=self.device, dtype=handle.dtype)
        alloc_ready = compute_stream.record_event()
        stream.wait_event(alloc_ready)
        slot = handle.slot
        with torch.cuda.stream(stream):
            BoundaryOffloader._copy(gpu, slot.view(handle.shape, handle.dtype), slot, stream)
        return gpu, slot.last_copy

    def prefetch(self, handle: _OffloadedTensor) -> None:
        with self._lock:
            if handle.prefetched is not None:
                return
            if handle.restored_ref is not None and handle.restored_ref() is not None:
                return
            with suppress(torch.OutOfMemoryError):
                handle.prefetched = self._reload(handle)

    def unpack(self, handle: _OffloadedTensor) -> torch.Tensor:
        with self._lock:
            if handle.restored_ref is not None:
                live = handle.restored_ref()
                if live is not None:
                    stream = torch.cuda.current_stream(self.device)
                    if handle.restored_ready is not None:
                        stream.wait_event(handle.restored_ready)
                    return live
            gpu, ready = handle.prefetched if handle.prefetched is not None else self._reload(handle)
            handle.prefetched = None
            handle.restored_ref = weakref.ref(gpu)
            handle.restored_ready = ready
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(ready)
            return gpu

    def recycle(self, slot: _PinnedSlot) -> None:
        with self._lock:
            if not self._closed and slot.reusable:
                self._pool.setdefault(slot.buffer.nbytes, []).append(slot)
                return
            self._allocated_bytes -= slot.buffer.nbytes
        if slot.last_copy is not None:
            slot.last_copy.synchronize()

    def drain_inflight(self) -> None:
        with self._lock:
            self._drain_d2h(max_keep=0)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._drain_d2h(max_keep=0)
            all_slots = [slot for slots in self._pool.values() for slot in slots]
            self._pool.clear()
        for slot in all_slots:
            self.recycle(slot)
