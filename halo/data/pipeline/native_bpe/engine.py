"""Per-launch C99 + pthreads native BPE tokenizer, Parquet V1 Snappy decoder, and exact BFD packer.

Compiles 15 standalone C99 translation units into a temporary directory per launch (never persisting ``.so`` files).
"""

from __future__ import annotations

import atexit
import base64
import contextlib
import ctypes
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.env import env_int, env_str

from .unicode_lut import _UNICODE16_LUT_ZLIB_B64

logger = logging.getLogger(__name__)

_DEFAULT_NUM_THREADS = 16
_DEFAULT_PACK_BATCH_ROWS = 1000


class _CTokResult(ctypes.Structure):
    _fields_ = [
        ("flat_ids", ctypes.c_void_p),
        ("flat_offsets64", ctypes.c_void_p),
        ("flat_offsets32", ctypes.c_void_p),
        ("fallback_indices", ctypes.POINTER(ctypes.c_int64)),
        ("row_status", ctypes.POINTER(ctypes.c_uint8)),
        ("row_out_lens", ctypes.POINTER(ctypes.c_int64)),
        ("fb_data", ctypes.c_void_p),
        ("fb_offsets", ctypes.c_void_p),
        ("fb_data_bytes", ctypes.c_int64),
        ("num_rows", ctypes.c_int64),
        ("num_out_rows", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
        ("num_fallback", ctypes.c_int64),
        ("num_rejected", ctypes.c_int64),
        ("large_offsets", ctypes.c_int32),
        ("err", ctypes.c_int32),
    ]


class _CStitchResult(ctypes.Structure):
    _fields_ = [
        ("flat_ids", ctypes.c_void_p),
        ("flat_offsets64", ctypes.c_void_p),
        ("flat_offsets32", ctypes.c_void_p),
        ("num_out_rows", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
        ("large_offsets", ctypes.c_int32),
        ("err", ctypes.c_int32),
    ]


class _CPackResult(ctypes.Structure):
    _fields_ = [
        ("flat_ids", ctypes.c_void_p),
        ("flat_ids_offsets", ctypes.c_void_p),
        ("flat_seq_lengths", ctypes.c_void_p),
        ("flat_seq_offsets", ctypes.c_void_p),
        ("num_bins", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
        ("total_pieces", ctypes.c_int64),
        ("ids_large_offsets", ctypes.c_int32),
        ("seq_large_offsets", ctypes.c_int32),
        ("err", ctypes.c_int32),
    ]


class _CPqPending(ctypes.Structure):
    _fields_ = [
        ("fb_data", ctypes.c_void_p),
        ("fb_offsets", ctypes.c_void_p),
        ("fb_data_bytes", ctypes.c_int64),
        ("num_rows", ctypes.c_int64),
        ("num_fallback", ctypes.c_int64),
        ("internal_ctx", ctypes.c_void_p),
    ]


class _OwnedTempDir:
    """Process-owned temporary directory whose cleanup runs only in the creating PID (fork-safe)."""

    def __init__(self, prefix: str) -> None:
        self.name = tempfile.mkdtemp(prefix=prefix)
        self._owner_pid = os.getpid()

    def cleanup(self) -> None:
        if os.getpid() == self._owner_pid:
            shutil.rmtree(self.name, ignore_errors=True)


_LIB_LOCK = threading.Lock()
_FORK_LOCK_OWNER: int | None = None
_LIB_HANDLE: ctypes.CDLL | None = None
_LIB_INIT_DONE = False
_PREWARM_THREAD: threading.Thread | None = None
_TMPDIR_HANDLE: _OwnedTempDir | None = None


def _before_fork_lib_lock() -> None:
    global _FORK_LOCK_OWNER
    if _LIB_LOCK.acquire(blocking=False):
        _FORK_LOCK_OWNER = threading.get_ident()


def _after_fork_parent_lib_lock() -> None:
    global _FORK_LOCK_OWNER
    if threading.get_ident() == _FORK_LOCK_OWNER:
        _FORK_LOCK_OWNER = None
        _LIB_LOCK.release()


def _after_fork_child_lib_lock() -> None:
    global _FORK_LOCK_OWNER, _LIB_HANDLE, _LIB_INIT_DONE, _LIB_LOCK, _PREWARM_THREAD, _TMPDIR_HANDLE
    _FORK_LOCK_OWNER = None
    _LIB_LOCK = threading.Lock()
    _PREWARM_THREAD = None
    if not _LIB_INIT_DONE:
        _LIB_HANDLE = None
        _TMPDIR_HANDLE = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork_lib_lock,
        after_in_parent=_after_fork_parent_lib_lock,
        after_in_child=_after_fork_child_lib_lock,
    )


_warned_fallback_keys: set[str] = set()


def _warn_fallback(message: str) -> None:
    logger.warning(message)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _warn_fallback_once(key: str, message: str) -> None:
    if key in _warned_fallback_keys:
        return
    _warned_fallback_keys.add(key)
    _warn_fallback(message)


def _find_c_compiler() -> str | None:
    cc = os.environ.get("CC")
    if cc:
        found = shutil.which(cc)
        if found:
            return found
    for candidate in ("gcc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _bind_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.hbpe_free.argtypes = [ctypes.c_void_p]
    lib.hbpe_free.restype = None

    lib.hbpe_alloc_ones_i8.argtypes = [ctypes.c_int64]
    lib.hbpe_alloc_ones_i8.restype = ctypes.c_void_p

    lib.hbpe_alloc_ones_i8_mt.argtypes = [ctypes.c_int64, ctypes.c_int32]
    lib.hbpe_alloc_ones_i8_mt.restype = ctypes.c_void_p

    lib.hbpe_init_unicode_lut.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.hbpe_init_unicode_lut.restype = ctypes.c_int

    lib.hbpe_load_tokenizer.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
    lib.hbpe_load_tokenizer.restype = ctypes.c_void_p

    lib.hbpe_free_tokenizer.argtypes = [ctypes.c_void_p]
    lib.hbpe_free_tokenizer.restype = None

    lib.hbpe_vocab_size.argtypes = [ctypes.c_void_p]
    lib.hbpe_vocab_size.restype = ctypes.c_int64

    lib.hbpe_total_vocab_size.argtypes = [ctypes.c_void_p]
    lib.hbpe_total_vocab_size.restype = ctypes.c_int64

    lib.hbpe_token_to_id.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.hbpe_token_to_id.restype = ctypes.c_int32

    lib.hbpe_has_added_meta.argtypes = [ctypes.c_void_p]
    lib.hbpe_has_added_meta.restype = ctypes.c_int32

    lib.hbpe_added_meta_count.argtypes = [ctypes.c_void_p]
    lib.hbpe_added_meta_count.restype = ctypes.c_size_t

    lib.hbpe_added_meta_get.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.hbpe_added_meta_get.restype = ctypes.c_int

    lib.hbpe_tokenize_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.hbpe_tokenize_batch.restype = ctypes.POINTER(_CTokResult)

    lib.hbpe_tokenize_parquet.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.hbpe_tokenize_parquet.restype = ctypes.POINTER(_CTokResult)

    lib.hbpe_tokenize_parquet_bfd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.POINTER(_CPackResult)),
        ctypes.POINTER(ctypes.POINTER(_CPqPending)),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.hbpe_tokenize_parquet_bfd.restype = ctypes.c_int32

    lib.hbpe_finish_parquet_bfd_with_fb.argtypes = [
        ctypes.POINTER(_CPqPending),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.hbpe_finish_parquet_bfd_with_fb.restype = ctypes.POINTER(_CPackResult)

    lib.hbpe_free_pq_pending.argtypes = [ctypes.POINTER(_CPqPending)]
    lib.hbpe_free_pq_pending.restype = None

    lib.hbpe_free_tok_result.argtypes = [ctypes.POINTER(_CTokResult), ctypes.c_int]
    lib.hbpe_free_tok_result.restype = None

    lib.hbpe_stitch_batch.argtypes = [
        ctypes.POINTER(_CTokResult),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.hbpe_stitch_batch.restype = ctypes.POINTER(_CStitchResult)

    lib.hbpe_free_stitch_result.argtypes = [ctypes.POINTER(_CStitchResult), ctypes.c_int]
    lib.hbpe_free_stitch_result.restype = None

    lib.hbpe_pack_bfd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.hbpe_pack_bfd.restype = ctypes.POINTER(_CPackResult)

    lib.hbpe_free_pack_result.argtypes = [ctypes.POINTER(_CPackResult), ctypes.c_int]
    lib.hbpe_free_pack_result.restype = None
    return lib


def _load_unicode16_lut_into(lib: ctypes.CDLL) -> bool:
    raw = zlib.decompress(base64.b64decode(_UNICODE16_LUT_ZLIB_B64))
    if len(raw) != 4352 + 36864:
        return False
    s1 = (ctypes.c_uint8 * 4352).from_buffer_copy(raw[:4352])
    s2 = (ctypes.c_uint8 * 36864).from_buffer_copy(raw[4352:])
    return bool(lib.hbpe_init_unicode_lut(s1, 4352, s2, 36864))


_CSRC_DIR = Path(__file__).resolve().parent / "csrc"

_TU_SPECS = (
    ("hbpe_cl100k.c", "-O2"),
    ("hbpe_bpe_core.c", "-O2"),
    ("hbpe_parquet.c", "-O0"),
    ("hbpe_bpe_gemma.c", "-O2"),
    ("hbpe_pretok.c", "-O2"),
    ("hbpe_json_build.c", "-O1"),
    ("hbpe_bfd.c", "-O1"),
    ("hbpe_bpe_merge.c", "-O2"),
    ("hbpe_direct_verify.c", "-O2"),
    ("hbpe_snappy.c", "-O2"),
    ("hbpe_pretok_utf8.c", "-Og"),
    ("hbpe_json_lex.c", "-O1"),
    ("hbpe_json_parse.c", "-O1"),
    ("hbpe_bpe_batch.c", "-O0"),
    ("hbpe_json_meta.c", "-O0"),
)


def _compile_native_lib(compiler: str, tmp_path: Path, *, werror: bool = False) -> ctypes.CDLL:
    """Compile the split C99 translation units in ``csrc/`` concurrently and link ``libnative_bpe.so``."""
    procs: list[tuple[list[str], Path, subprocess.Popen[str]]] = []
    for src_name, opt_flag in _TU_SPECS:
        c_path = _CSRC_DIR / src_name
        o_path = tmp_path / src_name.replace(".c", ".o")
        cmd = [
            compiler,
            "-std=c99",
            opt_flag,
            "-pipe",
            "-pthread",
            "-fPIC",
            "-fno-asynchronous-unwind-tables",
            "-fno-ident",
            "-Wall",
            "-Wextra",
            *(("-Werror",) if werror else ()),
            "-I",
            str(_CSRC_DIR),
            "-c",
            str(c_path),
            "-o",
            str(o_path),
        ]
        procs.append((cmd, o_path, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

    obj_paths: list[str] = []
    first_err: subprocess.CalledProcessError | None = None
    for cmd, o_path, proc in procs:
        stdout, stderr = proc.communicate()
        if proc.returncode != 0 and first_err is None:
            first_err = subprocess.CalledProcessError(proc.returncode, cmd, output=stdout, stderr=stderr)
        obj_paths.append(str(o_path))
    if first_err is not None:
        raise first_err

    so_path = tmp_path / "libnative_bpe.so"
    link_cmd = [compiler, "-pthread", "-shared", *obj_paths, "-o", str(so_path)]
    subprocess.run(link_cmd, check=True, capture_output=True, text=True)
    try:
        cdll = ctypes.CDLL(str(so_path))
    except OSError as exc:
        raise _NativeLoadError(so_path, exc) from exc
    lib = _bind_lib(cdll)
    if not _load_unicode16_lut_into(lib):
        raise RuntimeError("hbpe_init_unicode_lut failed")
    return lib


def _get_native_lib() -> ctypes.CDLL | None:
    """Compile the C99 engine into a fresh ``TemporaryDirectory`` once per process; warn loudly and return ``None``
    if no compiler is present or compilation fails."""
    global _LIB_HANDLE, _LIB_INIT_DONE, _PREWARM_THREAD, _TMPDIR_HANDLE
    if _LIB_INIT_DONE:
        t = _PREWARM_THREAD
        if t is not None and t is not threading.current_thread() and t.is_alive():
            t.join()
        return _LIB_HANDLE
    with _LIB_LOCK:
        if _LIB_INIT_DONE:
            return _LIB_HANDLE
        compiler = _find_c_compiler()
        if compiler is None:
            _warn_fallback(
                "native_bpe: neither 'gcc' nor 'clang' was found in PATH/CC; "
                "falling back to stock HuggingFace tokenizers and TRL _pack_bfd."
            )
            _LIB_INIT_DONE = True
            return None

        tmpdir = _OwnedTempDir(prefix="halo_native_bpe_")
        atexit.register(tmpdir.cleanup)
        try:
            lib = _compile_native_lib(compiler, Path(tmpdir.name))
        except _NativeLoadError as exc:
            relocated = _relocate_and_load_from_noexec(exc.so_path, Path(tmpdir.name))
            if relocated is not None:
                tmpdir.cleanup()
                tmpdir, lib = relocated
            else:
                _warn_fallback(
                    f"native_bpe: C99 compilation/load failed ({exc.cause}); falling back to stock HF/TRL. "
                )
                tmpdir.cleanup()
                _LIB_INIT_DONE = True
                return None
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            stderr = getattr(exc, "stderr", "") or ""
            _warn_fallback(
                f"native_bpe: C99 compilation/load failed ({exc}); falling back to stock HF/TRL. {stderr[:400]}"
            )
            tmpdir.cleanup()
            _LIB_INIT_DONE = True
            return None

        _TMPDIR_HANDLE = tmpdir
        _LIB_HANDLE = lib
        _LIB_INIT_DONE = True
    t = _PREWARM_THREAD
    if t is not None and t is not threading.current_thread() and t.is_alive():
        t.join()
    return _LIB_HANDLE


def prewarm_async() -> None:
    """Start compiling the C99 shared library on a background thread so it overlaps with model/metadata loading."""
    global _PREWARM_THREAD
    if _LIB_INIT_DONE:
        return
    with _LIB_LOCK:
        if _LIB_INIT_DONE or _PREWARM_THREAD is not None:
            return
        t = threading.Thread(target=_get_native_lib, name="halo-native-bpe-cc", daemon=True)
        _PREWARM_THREAD = t
        t.start()


def is_native_available() -> bool:
    """Return True if the per-launch C99 engine compiled and loaded cleanly."""
    return _get_native_lib() is not None


class _NativeBufferOwner:
    """Lifetime owner passed as ``base`` to ``pyarrow.foreign_buffer`` so C buffers are freed when Arrow drops them."""

    def __init__(self, ptr: int, free_fn: Any) -> None:
        self._ptr = ptr
        self._free_fn = free_fn

    def __del__(self) -> None:
        ptr = self._ptr
        self._ptr = 0
        if ptr:
            with contextlib.suppress(Exception):
                self._free_fn(ptr)


def _wrap_foreign_buffer(pa_mod: Any, ptr: int, nbytes: int, free_fn: Any) -> Any:
    if nbytes <= 0:
        if ptr:
            free_fn(ptr)
        return pa_mod.allocate_buffer(0)
    return pa_mod.foreign_buffer(ptr, nbytes, base=_NativeBufferOwner(ptr, free_fn))


@dataclass(frozen=True, slots=True)
class _NativeAddedToken:
    content: str
    special: bool
    lstrip: bool
    rstrip: bool
    single_word: bool
    normalized: bool


class NativeTokenizer:
    """Handle to a compiled C99 tokenizer loaded directly from ``tokenizer.json``."""

    def __init__(self, lib: ctypes.CDLL, handle: int, tokenizer_json_path: str) -> None:
        self._lib = lib
        self._handle = handle
        self.tokenizer_json_path = tokenizer_json_path

    @property
    def has_metadata(self) -> bool:
        return bool(self._handle and self._lib.hbpe_has_added_meta(self._handle))

    @property
    def vocab_size(self) -> int:
        if not self._handle:
            raise RuntimeError("NativeTokenizer is closed")
        return int(self._lib.hbpe_vocab_size(self._handle))

    @property
    def total_vocab_size(self) -> int:
        if not self._handle:
            raise RuntimeError("NativeTokenizer is closed")
        return int(self._lib.hbpe_total_vocab_size(self._handle))

    def token_to_id(self, token: str) -> int | None:
        if not self._handle:
            raise RuntimeError("NativeTokenizer is closed")
        raw = token.encode("utf-8")
        tid = int(self._lib.hbpe_token_to_id(self._handle, raw, len(raw)))
        return tid if tid >= 0 else None

    def get_added_tokens_decoder(self) -> dict[int, _NativeAddedToken]:
        if not self._handle:
            raise RuntimeError("NativeTokenizer is closed")
        count = int(self._lib.hbpe_added_meta_count(self._handle))
        out: dict[int, _NativeAddedToken] = {}
        c_id = ctypes.c_int32()
        c_ptr = ctypes.c_void_p()
        c_len = ctypes.c_uint32()
        c_flags = ctypes.c_uint8()
        for i in range(count):
            if not self._lib.hbpe_added_meta_get(
                self._handle,
                i,
                ctypes.byref(c_id),
                ctypes.byref(c_ptr),
                ctypes.byref(c_len),
                ctypes.byref(c_flags),
            ):
                break
            content = ctypes.string_at(c_ptr.value, c_len.value).decode("utf-8") if c_ptr.value and c_len.value else ""
            flags = int(c_flags.value)
            out[int(c_id.value)] = _NativeAddedToken(
                content=content,
                special=bool(flags & 1),
                lstrip=bool(flags & 2),
                rstrip=bool(flags & 4),
                single_word=bool(flags & 8),
                normalized=bool(flags & 16),
            )
        return out

    def close(self) -> None:
        handle = self._handle
        self._handle = 0
        if handle:
            with contextlib.suppress(Exception):
                self._lib.hbpe_free_tokenizer(handle)

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> NativeTokenizer:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _resolve_load_threads(num_threads: int | None = None) -> int:
    if num_threads is not None:
        return max(1, min(int(num_threads), 64))
    try:
        avail = len(os.sched_getaffinity(0))
    except AttributeError:
        avail = os.cpu_count() or _DEFAULT_NUM_THREADS
    n = min(_DEFAULT_NUM_THREADS, max(1, avail))
    env_val = env_int("HALO_DATASET_NUM_PROC", None)
    if env_val is not None:
        n = min(n, max(1, env_val))
    return n


def load_tokenizer(
    tokenizer_json_path: str | os.PathLike[str], num_threads: int | None = None
) -> NativeTokenizer | None:
    """Load ``tokenizer.json`` in C99; warn and return ``None`` if compiler is missing or tokenizer is unsupported."""
    lib = _get_native_lib()
    if lib is None:
        return None
    path_str = os.fspath(tokenizer_json_path)
    err_buf = ctypes.create_string_buffer(256)
    handle = lib.hbpe_load_tokenizer(
        path_str.encode("utf-8"), _resolve_load_threads(num_threads), err_buf, len(err_buf)
    )
    if not handle:
        reason = err_buf.value.decode("utf-8", errors="replace") or "unsupported tokenizer.json"
        _warn_fallback(f"native_bpe: cannot load {path_str!r} ({reason}); falling back to stock HF tokenizers.")
        return None
    return NativeTokenizer(lib, handle, path_str)


def _hf_fallback_tokenize_rows(
    texts: list[str | None],
    hf_tokenizer: Any,
    max_length: int | None,
    eos_token_id: int | None,
    append_eos: bool,
    truncate: bool,
    bfd_truncate: bool = False,
) -> tuple[list[list[int]], list[bool]]:
    """Exact replica of ``halo.data.pipeline.text_rows.build_text_row_processor`` (plus ``bfd_truncate``) for fallback rows."""
    add_eos = append_eos and eos_token_id is not None
    cap = (max_length - 1 if add_eos else max_length) if (truncate and max_length is not None) else None

    non_empty_pos = [i for i, t in enumerate(texts) if isinstance(t, str) and len(t) > 0]
    encoded_non_empty: list[list[int]] = []
    if non_empty_pos:
        batch_texts = [texts[i] for i in non_empty_pos]
        encoded_non_empty = hf_tokenizer(batch_texts, add_special_tokens=False, truncation=False, padding=False)[
            "input_ids"
        ]

    out_rows: list[list[int]] = [[] for _ in texts]
    rejected = [True] * len(texts)
    for pos, ids in zip(non_empty_pos, encoded_non_empty, strict=True):
        if bfd_truncate and max_length is not None:
            if len(ids) >= max_length:
                ids = list(ids[:max_length])
            elif add_eos:
                ids = list(ids) + [int(eos_token_id)]
        else:
            if cap is not None and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids = list(ids) + [int(eos_token_id)]
        if len(ids) > 0:
            out_rows[pos] = ids
            rejected[pos] = False
    return out_rows, rejected


def _build_arrow_list_array(
    pa_mod: Any,
    lib: ctypes.CDLL,
    offsets_ptr: int,
    values_ptr: int,
    num_rows: int,
    total_tokens: int,
    large_offsets: bool,
    value_type: Any,
    elem_bytes: int,
) -> Any:
    off_bytes = (num_rows + 1) * (8 if large_offsets else 4)
    val_bytes = total_tokens * elem_bytes
    off_buf = _wrap_foreign_buffer(pa_mod, offsets_ptr, off_bytes, lib.hbpe_free)
    val_buf = _wrap_foreign_buffer(pa_mod, values_ptr, val_bytes, lib.hbpe_free)
    values_arr = pa_mod.Array.from_buffers(value_type, total_tokens, [None, val_buf])
    list_type = pa_mod.large_list(value_type) if large_offsets else pa_mod.list_(value_type)
    return pa_mod.Array.from_buffers(list_type, num_rows, [None, off_buf], children=[values_arr])


def _pack_result_to_arrow(pa_mod: Any, lib: ctypes.CDLL, pres_ptr: Any, val_type: Any, elem_bytes: int) -> Any:
    pres = pres_ptr.contents
    num_bins = int(pres.num_bins)
    tot_toks = int(pres.total_tokens)
    tot_pieces = int(pres.total_pieces)
    ids_large = bool(pres.ids_large_offsets)
    seq_large = bool(pres.seq_large_offsets)
    ids_ptr = int(pres.flat_ids)
    ids_off_ptr = int(pres.flat_ids_offsets)
    seq_ptr = int(pres.flat_seq_lengths)
    seq_off_ptr = int(pres.flat_seq_offsets)
    lib.hbpe_free_pack_result(pres_ptr, 0)

    packed_ids = _build_arrow_list_array(
        pa_mod, lib, ids_off_ptr, ids_ptr, num_bins, tot_toks, ids_large, val_type, elem_bytes
    )
    packed_seq_lens = _build_arrow_list_array(
        pa_mod, lib, seq_off_ptr, seq_ptr, num_bins, tot_pieces, seq_large, pa_mod.int64(), 8
    )
    return pa_mod.table({"input_ids": packed_ids, "seq_lengths": packed_seq_lens})


def _attach_attention_mask(
    pa_mod: Any,
    lib: ctypes.CDLL,
    cols: dict[str, Any],
    input_ids_arr: Any,
    out_rows: int,
    tot_toks: int,
    large: bool,
    num_threads: int = _DEFAULT_NUM_THREADS,
) -> None:
    ones_ptr = lib.hbpe_alloc_ones_i8_mt(tot_toks, int(num_threads))
    if not ones_ptr:
        raise MemoryError("hbpe_alloc_ones_i8_mt failed")
    ones_buf = _wrap_foreign_buffer(pa_mod, int(ones_ptr), tot_toks, lib.hbpe_free)
    ones_val = pa_mod.Array.from_buffers(pa_mod.int8(), tot_toks, [None, ones_buf])
    list_type = pa_mod.large_list(pa_mod.int8()) if large else pa_mod.list_(pa_mod.int8())
    cols["attention_mask"] = pa_mod.Array.from_buffers(
        list_type, out_rows, [None, input_ids_arr.buffers()[1]], children=[ones_val]
    )


def _finalize_tok_result(
    pa_mod: Any,
    lib: ctypes.CDLL,
    res_ptr: Any,
    fb_texts_fn: Any,
    *,
    hf_tokenizer: Any,
    max_length: int | None,
    eos_token_id: int | None,
    append_eos: bool,
    truncate: bool,
    bfd_truncate: bool,
    num_threads: int,
    drop_rejected: bool,
    include_attention_mask: bool,
    stats_out: dict[str, int] | None = None,
) -> pa.Table:
    try:
        res = res_ptr.contents
        num_rows = int(res.num_rows)
        if res.num_fallback == 0 and (drop_rejected or res.num_rejected == 0):
            out_rows = int(res.num_out_rows)
            tot_toks = int(res.total_tokens)
            large = bool(res.large_offsets)
            off_ptr = int(res.flat_offsets64 if large else res.flat_offsets32)
            other_off_raw = res.flat_offsets32 if large else res.flat_offsets64
            other_off_ptr = int(other_off_raw) if other_off_raw else 0
            if other_off_ptr:
                lib.hbpe_free(other_off_ptr)
            ids_ptr = int(res.flat_ids)
            lib.hbpe_free_tok_result(res_ptr, 0)
            res_ptr = None

            input_ids_arr = _build_arrow_list_array(
                pa_mod, lib, off_ptr, ids_ptr, out_rows, tot_toks, large, pa_mod.int32(), 4
            )
            cols: dict[str, Any] = {"input_ids": input_ids_arr}
            if include_attention_mask:
                _attach_attention_mask(pa_mod, lib, cols, input_ids_arr, out_rows, tot_toks, large, num_threads)
            if stats_out is not None:
                stats_out["original_len"] = num_rows
                stats_out["filtered_len"] = out_rows
            return pa_mod.table(cols)

        n_fb = int(res.num_fallback)
        fb_indices = [int(res.fallback_indices[i]) for i in range(n_fb)]
        fb_rows_ids: list[list[int]] = []
        fb_rej_flags: list[bool] = []
        if n_fb > 0:
            if hf_tokenizer is None:
                raise ValueError(
                    f"native_bpe: {n_fb} rows require HF fallback (non-ASCII/NUL/added token), "
                    "but hf_tokenizer was not provided."
                )
            fb_texts = fb_texts_fn(res, fb_indices)
            fb_rows_ids, fb_rej_flags = _hf_fallback_tokenize_rows(
                fb_texts, hf_tokenizer, max_length, eos_token_id, append_eos, truncate, bfd_truncate=bfd_truncate
            )

        if not drop_rejected:
            row_status = [int(res.row_status[r]) for r in range(num_rows)]
            fast_off = [
                int(ctypes.cast(res.flat_offsets64, ctypes.POINTER(ctypes.c_int64))[r]) for r in range(num_rows + 1)
            ]
            fast_ids = ctypes.cast(res.flat_ids, ctypes.POINTER(ctypes.c_int32))
            fb_lookup = {idx: k for k, idx in enumerate(fb_indices)}
            all_ids: list[list[int]] = []
            all_mask: list[list[int]] = []
            for r in range(num_rows):
                st = row_status[r]
                if st == 0:
                    row = [int(fast_ids[j]) for j in range(fast_off[r], fast_off[r + 1])]
                    all_ids.append(row)
                    all_mask.append([1] * len(row))
                elif st == 1:
                    all_ids.append([0])
                    all_mask.append([0])
                else:
                    fi = fb_lookup[r]
                    if fb_rej_flags[fi]:
                        all_ids.append([0])
                        all_mask.append([0])
                    else:
                        row = fb_rows_ids[fi]
                        all_ids.append(row)
                        all_mask.append([1] * len(row))
            cols = {"input_ids": pa_mod.array(all_ids, type=pa_mod.list_(pa_mod.int32()))}
            if include_attention_mask:
                cols["attention_mask"] = pa_mod.array(all_mask, type=pa_mod.list_(pa_mod.int8()))
            if stats_out is not None:
                stats_out["original_len"] = num_rows
                stats_out["filtered_len"] = num_rows
            return pa_mod.table(cols)

        fb_offs_list = [0]
        fb_flat_list: list[int] = []
        for ids, rej in zip(fb_rows_ids, fb_rej_flags, strict=True):
            if not rej:
                fb_flat_list.extend(ids)
            fb_offs_list.append(len(fb_flat_list))

        fb_off_np = np.asarray(fb_offs_list, dtype=np.int64)
        fb_ids_np = np.asarray(fb_flat_list, dtype=np.int32) if fb_flat_list else np.zeros(1, dtype=np.int32)
        fb_rej_np = (
            np.asarray([1 if r else 0 for r in fb_rej_flags], dtype=np.uint8) if n_fb else np.zeros(1, dtype=np.uint8)
        )

        sres_ptr = lib.hbpe_stitch_batch(
            res_ptr,
            int(fb_off_np.ctypes.data),
            int(fb_ids_np.ctypes.data),
            int(fb_rej_np.ctypes.data),
            n_fb,
            1,
            int(num_threads),
        )
        if not sres_ptr:
            raise MemoryError("hbpe_stitch_batch failed to allocate result")
        sres = sres_ptr.contents
        if sres.err:
            lib.hbpe_free_stitch_result(sres_ptr, 1)
            raise RuntimeError(f"hbpe_stitch_batch failed with code {sres.err}")

        out_rows = int(sres.num_out_rows)
        tot_toks = int(sres.total_tokens)
        large = bool(sres.large_offsets)
        off_ptr = int(sres.flat_offsets64 if large else sres.flat_offsets32)
        ids_ptr = int(sres.flat_ids)
        lib.hbpe_free_stitch_result(sres_ptr, 0)

        input_ids_arr = _build_arrow_list_array(
            pa_mod, lib, off_ptr, ids_ptr, out_rows, tot_toks, large, pa_mod.int32(), 4
        )
        cols = {"input_ids": input_ids_arr}
        if include_attention_mask:
            _attach_attention_mask(pa_mod, lib, cols, input_ids_arr, out_rows, tot_toks, large)
        if stats_out is not None:
            stats_out["original_len"] = num_rows
            stats_out["filtered_len"] = out_rows
        return pa_mod.table(cols)
    finally:
        if res_ptr is not None:
            lib.hbpe_free_tok_result(res_ptr, 1)


def tokenize_arrow_batch(
    native_tok: NativeTokenizer | None,
    text_input: pa.Array | pa.ChunkedArray | pa.Table,
    *,
    hf_tokenizer: Any = None,
    text_column: str = "text",
    max_length: int | None = None,
    eos_token_id: int | None = None,
    append_eos: bool = True,
    truncate: bool = False,
    bfd_truncate: bool = False,
    num_threads: int = _DEFAULT_NUM_THREADS,
    drop_rejected: bool = True,
    include_attention_mask: bool = True,
) -> pa.Table:
    """Tokenize a PyArrow ``StringArray``/``LargeStringArray`` (or ``Table``) across ``num_threads`` pthreads.

    UTF-8, pure-ASCII, Gemma 4 byte-fallback, and non-overlapping literal special-token rows run in C99 using the
    embedded 7-bit Unicode 16.0 LUT; remaining rows run via ``hf_tokenizer`` for 100% parity.
    """
    arr = text_input.column(text_column) if isinstance(text_input, pa.Table) else text_input
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    if pa.types.is_string_view(arr.type):
        arr = arr.cast(pa.large_string())
    if not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
        raise TypeError(f"Expected Arrow string/large_string array, got {arr.type}")

    num_rows = len(arr)
    if num_rows == 0:
        cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if include_attention_mask:
            cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(cols)

    eff_eos = int(eos_token_id) if (append_eos and eos_token_id is not None) else -1
    if native_tok is None or native_tok._handle == 0:
        if hf_tokenizer is None:
            raise RuntimeError("Native tokenizer unavailable and no hf_tokenizer fallback provided.")
        rows_ids, rejected = _hf_fallback_tokenize_rows(
            arr.to_pylist(), hf_tokenizer, max_length, eos_token_id, append_eos, truncate, bfd_truncate=bfd_truncate
        )
        if drop_rejected:
            kept_ids = [ids for ids, rej in zip(rows_ids, rejected, strict=True) if not rej]
            cols = {"input_ids": pa.array(kept_ids, type=pa.list_(pa.int32()))}
            if include_attention_mask:
                cols["attention_mask"] = pa.array([[1] * len(ids) for ids in kept_ids], type=pa.list_(pa.int8()))
            return pa.table(cols)
        out_ids = [[0] if rej else ids for ids, rej in zip(rows_ids, rejected, strict=True)]
        cols = {"input_ids": pa.array(out_ids, type=pa.list_(pa.int32()))}
        if include_attention_mask:
            out_mask = [[0] if rej else [1] * len(ids) for ids, rej in zip(rows_ids, rejected, strict=True)]
            cols["attention_mask"] = pa.array(out_mask, type=pa.list_(pa.int8()))
        return pa.table(cols)

    lib = native_tok._lib
    bufs = arr.buffers()
    validity_ptr = bufs[0].address if (bufs[0] is not None and arr.null_count > 0) else None
    offsets_ptr = bufs[1].address
    data_ptr = bufs[2].address if bufs[2] is not None else 0
    is_large_str = 1 if pa.types.is_large_string(arr.type) else 0
    c_max_len = int(max_length) if ((truncate or bfd_truncate) and max_length is not None) else -1

    res_ptr = lib.hbpe_tokenize_batch(
        native_tok._handle,
        validity_ptr,
        offsets_ptr,
        data_ptr,
        arr.offset,
        num_rows,
        is_large_str,
        c_max_len,
        eff_eos,
        1 if bfd_truncate else 0,
        int(num_threads),
        1 if drop_rejected else 0,
    )
    if not res_ptr:
        raise MemoryError("hbpe_tokenize_batch failed to allocate result")
    if res_ptr.contents.err:
        err = res_ptr.contents.err
        lib.hbpe_free_tok_result(res_ptr, 1)
        raise RuntimeError(f"hbpe_tokenize_batch failed with code {err}")

    return _finalize_tok_result(
        pa,
        lib,
        res_ptr,
        lambda _res, fb_indices: arr.take(fb_indices).to_pylist(),
        hf_tokenizer=hf_tokenizer,
        max_length=max_length,
        eos_token_id=eos_token_id,
        append_eos=append_eos,
        truncate=truncate,
        bfd_truncate=bfd_truncate,
        num_threads=num_threads,
        drop_rejected=drop_rejected,
        include_attention_mask=include_attention_mask,
    )


def _extract_fb_texts_from_ptrs(
    pa_mod: Any, fb_offsets_ptr: int, fb_data_ptr: int, n_fb: int, fb_data_bytes: int
) -> list[str]:
    if n_fb == 0:
        return []
    if fb_data_bytes == 0:
        return [""] * n_fb
    off_buf = pa_mod.foreign_buffer(fb_offsets_ptr, (n_fb + 1) * 8)
    data_buf = pa_mod.foreign_buffer(fb_data_ptr, fb_data_bytes)
    return pa_mod.Array.from_buffers(pa_mod.large_string(), n_fb, [None, off_buf, data_buf]).to_pylist()


def _extract_parquet_fb_texts(pa_mod: Any, res: _CTokResult) -> list[str]:
    return _extract_fb_texts_from_ptrs(
        pa_mod, int(res.fb_offsets), int(res.fb_data), int(res.num_fallback), int(res.fb_data_bytes)
    )


def _prepare_parquet_chunks(path_str: str, text_column: str) -> tuple[Any, Any, Any, int, int] | None:
    meta = pq.ParquetFile(path_str).metadata
    if meta.num_row_groups <= 0:
        return None
    schema = meta.schema
    col_idx = next((i for i in range(len(schema)) if schema.column(i).path == text_column), -1)
    if col_idx < 0:
        return None
    col_descr = schema.column(col_idx)
    if (
        col_descr.physical_type != "BYTE_ARRAY"
        or col_descr.max_repetition_level != 0
        or col_descr.max_definition_level > 1
    ):
        _warn_fallback_once(
            f"parquet_meta_schema:{col_descr.physical_type}:{col_descr.max_repetition_level}:{col_descr.max_definition_level}",
            f"native_bpe: unsupported Parquet column schema (type={col_descr.physical_type}, rep={col_descr.max_repetition_level}, def={col_descr.max_definition_level}); falling back to pyarrow.",
        )
        return None

    supported_enc = {"PLAIN", "PLAIN_DICTIONARY", "RLE", "RLE_DICTIONARY"}
    chunk_offs: list[int] = []
    chunk_sizes: list[int] = []
    comp_types: list[int] = []
    for rg in range(meta.num_row_groups):
        cmeta = meta.row_group(rg).column(col_idx)
        if cmeta.compression == "SNAPPY":
            ctype = 1
        elif cmeta.compression == "UNCOMPRESSED":
            ctype = 0
        else:
            _warn_fallback_once(
                f"parquet_meta_comp:{cmeta.compression}",
                f"native_bpe: unsupported Parquet compression {cmeta.compression!r}; falling back to pyarrow.",
            )
            return None
        if not set(cmeta.encodings).issubset(supported_enc):
            _warn_fallback_once(
                f"parquet_meta_enc:{sorted(set(cmeta.encodings))}",
                f"native_bpe: unsupported Parquet encodings {sorted(set(cmeta.encodings))!r}; falling back to pyarrow.",
            )
            return None
        if cmeta.has_dictionary_page:
            doff = cmeta.dictionary_page_offset
            if doff is None or doff >= cmeta.data_page_offset:
                return None
            start_off = int(doff)
        else:
            start_off = int(cmeta.data_page_offset)
        chunk_offs.append(start_off)
        chunk_sizes.append(int(cmeta.total_compressed_size))
        comp_types.append(ctype)

    return (
        np.asarray(chunk_offs, dtype=np.int64),
        np.asarray(chunk_sizes, dtype=np.int64),
        np.asarray(comp_types, dtype=np.uint8),
        int(meta.num_rows),
        int(col_descr.max_definition_level),
    )


def tokenize_parquet_native(
    native_tok: NativeTokenizer | None,
    parquet_path: str | os.PathLike[str],
    *,
    hf_tokenizer: Any = None,
    text_column: str = "text",
    max_length: int | None = None,
    eos_token_id: int | None = None,
    append_eos: bool = True,
    truncate: bool = False,
    bfd_truncate: bool = False,
    num_threads: int = _DEFAULT_NUM_THREADS,
    drop_rejected: bool = True,
    include_attention_mask: bool = True,
    stats_out: dict[str, int] | None = None,
) -> pa.Table | None:
    """Fused 16-thread C99 Snappy Parquet V1 reader + tokenizer; returns ``None`` if unsupported."""
    if native_tok is None or native_tok._handle == 0:
        return None

    path_str = os.fspath(parquet_path)
    prep = _prepare_parquet_chunks(path_str, text_column)
    if prep is None:
        return None
    offs_np, sizes_np, comp_np, expected_rows, max_def_level = prep

    if expected_rows == 0:
        if stats_out is not None:
            stats_out["original_len"] = 0
            stats_out["filtered_len"] = 0
        cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if include_attention_mask:
            cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(cols)

    lib = native_tok._lib
    eff_eos = int(eos_token_id) if (append_eos and eos_token_id is not None) else -1
    c_max_len = int(max_length) if ((truncate or bfd_truncate) and max_length is not None) else -1

    res_ptr = lib.hbpe_tokenize_parquet(
        native_tok._handle,
        path_str.encode("utf-8"),
        int(offs_np.ctypes.data),
        int(sizes_np.ctypes.data),
        int(comp_np.ctypes.data),
        len(offs_np),
        expected_rows,
        max_def_level,
        c_max_len,
        eff_eos,
        1 if bfd_truncate else 0,
        int(num_threads),
        1 if drop_rejected else 0,
    )
    if not res_ptr:
        raise MemoryError("hbpe_tokenize_parquet failed to allocate result")
    err = int(res_ptr.contents.err)
    if err == 10:
        lib.hbpe_free_tok_result(res_ptr, 1)
        _warn_fallback_once(
            "parquet_c99_declined:10",
            "native_bpe: hbpe_tokenize_parquet declined Parquet page layout (code 10); falling back to pyarrow.",
        )
        return None
    if err:
        lib.hbpe_free_tok_result(res_ptr, 1)
        raise RuntimeError(f"hbpe_tokenize_parquet failed with code {err}")

    return _finalize_tok_result(
        pa,
        lib,
        res_ptr,
        lambda res, _idx: _extract_parquet_fb_texts(pa, res),
        hf_tokenizer=hf_tokenizer,
        max_length=max_length,
        eos_token_id=eos_token_id,
        append_eos=append_eos,
        truncate=truncate,
        bfd_truncate=bfd_truncate,
        num_threads=num_threads,
        drop_rejected=drop_rejected,
        include_attention_mask=include_attention_mask,
        stats_out=stats_out,
    )


def tokenize_and_pack_parquet_bfd_native(
    parquet_path: str | os.PathLike[str],
    text_column: str,
    native_tok: NativeTokenizer | None,
    hf_tokenizer: Any,
    seq_length: int,
    eos_token_id: int | None,
    append_eos: bool,
    pack_batch_rows: int = _DEFAULT_PACK_BATCH_ROWS,
    num_threads: int = _DEFAULT_NUM_THREADS,
    stats_out: dict[str, int] | None = None,
) -> pa.Table | None:
    """Fused 16-thread Parquet V1 Snappy decode + UTF-8 BPE + inline seq_length stop + direct C99 BFD packing."""
    if native_tok is None or native_tok._handle == 0:
        return None
    if seq_length < 1:
        raise ValueError(f"seq_length must be >= 1, got {seq_length}")

    path_str = os.fspath(parquet_path)
    prep = _prepare_parquet_chunks(path_str, text_column)
    if prep is None:
        return None
    offs_np, sizes_np, comp_np, expected_rows, max_def_level = prep

    if expected_rows == 0:
        if stats_out is not None:
            stats_out["original_len"] = 0
            stats_out["filtered_len"] = 0
        return pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(pa.int32())),
                "seq_lengths": pa.array([], type=pa.list_(pa.int64())),
            }
        )

    lib = native_tok._lib
    eff_eos = int(eos_token_id) if (append_eos and eos_token_id is not None) else -1
    pack_res_ptr = ctypes.POINTER(_CPackResult)()
    pending_ptr = ctypes.POINTER(_CPqPending)()
    c_orig_len = ctypes.c_int64(0)
    c_filt_len = ctypes.c_int64(0)

    err = int(
        lib.hbpe_tokenize_parquet_bfd(
            native_tok._handle,
            path_str.encode("utf-8"),
            int(offs_np.ctypes.data),
            int(sizes_np.ctypes.data),
            int(comp_np.ctypes.data),
            len(offs_np),
            expected_rows,
            max_def_level,
            int(seq_length),
            eff_eos,
            int(pack_batch_rows),
            int(num_threads),
            ctypes.byref(pack_res_ptr),
            ctypes.byref(pending_ptr),
            ctypes.byref(c_orig_len),
            ctypes.byref(c_filt_len),
        )
    )
    if err == 10:
        _warn_fallback_once(
            "parquet_bfd_c99_declined:10",
            "native_bpe: hbpe_tokenize_parquet_bfd declined Parquet page layout (code 10); falling back to pyarrow.",
        )
        return None
    if err:
        raise RuntimeError(f"hbpe_tokenize_parquet_bfd failed with code {err}")

    if pack_res_ptr:
        if stats_out is not None:
            stats_out["original_len"] = int(c_orig_len.value)
            stats_out["filtered_len"] = int(c_filt_len.value)
        return _pack_result_to_arrow(pa, lib, pack_res_ptr, pa.int32(), 4)

    if pending_ptr:
        try:
            pend = pending_ptr.contents
            n_fb = int(pend.num_fallback)
            if hf_tokenizer is None:
                raise ValueError(
                    f"native_bpe: {n_fb} rows require HF fallback (non-ASCII/NUL/added token), "
                    "but hf_tokenizer was not provided."
                )
            fb_texts = _extract_fb_texts_from_ptrs(
                pa, int(pend.fb_offsets), int(pend.fb_data), n_fb, int(pend.fb_data_bytes)
            )
            fb_rows_ids, fb_rej_flags = _hf_fallback_tokenize_rows(
                fb_texts, hf_tokenizer, seq_length, eos_token_id, append_eos, False, bfd_truncate=True
            )
            fb_offs_list = [0]
            fb_flat_list: list[int] = []
            for ids, rej in zip(fb_rows_ids, fb_rej_flags, strict=True):
                if not rej:
                    fb_flat_list.extend(ids)
                fb_offs_list.append(len(fb_flat_list))

            fb_off_np = np.asarray(fb_offs_list, dtype=np.int64)
            fb_ids_np = np.asarray(fb_flat_list, dtype=np.int32) if fb_flat_list else np.zeros(1, dtype=np.int32)
            fb_rej_np = (
                np.asarray([1 if r else 0 for r in fb_rej_flags], dtype=np.uint8)
                if n_fb
                else np.zeros(1, dtype=np.uint8)
            )

            c_fb_filt_len = ctypes.c_int64(0)
            fb_pack_ptr = lib.hbpe_finish_parquet_bfd_with_fb(
                pending_ptr,
                int(fb_off_np.ctypes.data),
                int(fb_ids_np.ctypes.data),
                int(fb_rej_np.ctypes.data),
                n_fb,
                int(seq_length),
                int(pack_batch_rows),
                int(num_threads),
                ctypes.byref(c_fb_filt_len),
            )
            if not fb_pack_ptr:
                raise MemoryError("hbpe_finish_parquet_bfd_with_fb failed to allocate result")
            if fb_pack_ptr.contents.err:
                fb_err = int(fb_pack_ptr.contents.err)
                lib.hbpe_free_pack_result(fb_pack_ptr, 1)
                raise RuntimeError(f"hbpe_finish_parquet_bfd_with_fb failed with code {fb_err}")
            if stats_out is not None:
                stats_out["original_len"] = int(pend.num_rows)
                stats_out["filtered_len"] = int(c_fb_filt_len.value)
            return _pack_result_to_arrow(pa, lib, fb_pack_ptr, pa.int32(), 4)
        finally:
            lib.hbpe_free_pq_pending(pending_ptr)

    return pa.table(
        {
            "input_ids": pa.array([], type=pa.list_(pa.int32())),
            "seq_lengths": pa.array([], type=pa.list_(pa.int64())),
        }
    )


def _trl_pack_bfd_fallback(table: pa.Table, seq_length: int, on_seq_length_overflow: str, batch_size: int) -> pa.Table:
    from trl.data_utils import _pack_bfd  # noqa: PLC0415

    if batch_size <= 0 or len(table) <= batch_size:
        return _pack_bfd(table, seq_length, on_seq_length_overflow=on_seq_length_overflow)
    parts = [
        _pack_bfd(table.slice(start, batch_size), seq_length, on_seq_length_overflow=on_seq_length_overflow)
        for start in range(0, len(table), batch_size)
    ]
    return pa.concat_tables(parts)


def pack_bfd_arrow(
    table_or_array: pa.Table | pa.Array | pa.ChunkedArray,
    seq_length: int,
    *,
    batch_size: int = _DEFAULT_PACK_BATCH_ROWS,
    on_seq_length_overflow: str = "truncate",
    num_threads: int = _DEFAULT_NUM_THREADS,
) -> pa.Table:
    """Pack ``input_ids`` sequences using exact O(N) C99 64-ary bitset BFD matching TRL ``_pack_bfd`` bit-for-bit."""
    if seq_length < 1:
        raise ValueError(f"seq_length must be >= 1, got {seq_length}")
    if on_seq_length_overflow not in ("truncate", "split"):
        raise ValueError(f"Invalid on_seq_length_overflow {on_seq_length_overflow!r}: use 'truncate' or 'split'.")

    if isinstance(table_or_array, pa.Table):
        table = table_or_array
        extra_cols = [c for c in table.column_names if c != "input_ids"]
    else:
        table = pa.table({"input_ids": table_or_array})
        extra_cols = []

    lib = _get_native_lib()
    if lib is None or on_seq_length_overflow != "truncate" or extra_cols:
        return _trl_pack_bfd_fallback(table, seq_length, on_seq_length_overflow, batch_size)

    arr = table.column("input_ids").combine_chunks()
    if not (pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type)):
        raise TypeError(f"Expected list/large_list for input_ids, got {arr.type}")
    val_type = arr.type.value_type
    if val_type not in (pa.int32(), pa.int64()):
        return _trl_pack_bfd_fallback(table, seq_length, on_seq_length_overflow, batch_size)

    num_rows = len(arr)
    if num_rows == 0:
        return pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(val_type)),
                "seq_lengths": pa.array([], type=pa.list_(pa.int64())),
            }
        )

    values_arr = arr.values
    has_null_values = values_arr.null_count if arr.offset == 0 else arr.flatten().null_count
    if arr.null_count or has_null_values:
        return _trl_pack_bfd_fallback(table, seq_length, on_seq_length_overflow, batch_size)

    in_large = 1 if pa.types.is_large_list(arr.type) else 0
    elem_bytes = 4 if val_type == pa.int32() else 8
    offsets_buf = arr.buffers()[1]
    values_buf = values_arr.buffers()[1]
    offsets_ptr = offsets_buf.address
    values_ptr = (values_buf.address + values_arr.offset * elem_bytes) if values_buf is not None else 0

    pres_ptr = lib.hbpe_pack_bfd(
        offsets_ptr,
        values_ptr,
        arr.offset,
        num_rows,
        int(seq_length),
        int(batch_size),
        in_large,
        elem_bytes,
        int(num_threads),
    )
    if not pres_ptr:
        raise MemoryError("hbpe_pack_bfd failed to allocate result")
    pres = pres_ptr.contents
    if pres.err == 1:
        lib.hbpe_free_pack_result(pres_ptr, 1)
        return _trl_pack_bfd_fallback(table, seq_length, on_seq_length_overflow, batch_size)
    if pres.err:
        lib.hbpe_free_pack_result(pres_ptr, 1)
        raise RuntimeError(f"hbpe_pack_bfd failed with code {pres.err}")

    return _pack_result_to_arrow(pa, lib, pres_ptr, val_type, elem_bytes)


class _NativeLoadError(OSError):
    """Raised only when ``ctypes.CDLL`` fails after compiling and linking ``libnative_bpe.so``."""

    def __init__(self, so_path: Path, cause: OSError) -> None:
        super().__init__(str(cause))
        self.so_path = so_path
        self.cause = cause


def _is_protected_dir(path: Path) -> bool:
    """Return True if ``path`` sits inside Python's interpreter directories or the Halo checkout tree."""
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        return True
    roots: list[Path] = []
    with contextlib.suppress(OSError, RuntimeError):
        roots.append(Path(__file__).resolve().parents[4])
    for raw in (sys.prefix, sys.base_prefix, sys.exec_prefix):
        if raw:
            roots.append(Path(raw))
    for root in roots:
        try:
            rroot = root.resolve()
            if resolved == rroot or resolved.is_relative_to(rroot):
                return True
        except (OSError, RuntimeError):
            continue
    return False


def _is_noexec_dir(path: Path) -> bool:
    """Return True when ``path`` resides on a filesystem mounted ``noexec`` (e.g. Docker ``--tmpfs /tmp``)."""
    noexec_flag = getattr(os, "ST_NOEXEC", 0)
    if not noexec_flag or not hasattr(os, "statvfs"):
        return False
    try:
        return bool(os.statvfs(path).f_flag & noexec_flag)
    except OSError:
        return False


def _iter_exec_fallback_parents(rejected: set[Path]) -> list[Path]:
    """Ordered writable, exec-capable alternate directories excluding ``rejected`` and protected roots."""
    raw_candidates: list[str] = []
    for val in (env_str("HALO_DATA_ROOT"), os.environ.get("HOME")):
        if val and val.strip():
            raw_candidates.append(val.strip())
    with contextlib.suppress(RuntimeError, OSError):
        raw_candidates.append(str(Path.home()))
    with contextlib.suppress(OSError):
        raw_candidates.append(tempfile.gettempdir())

    exec_dirs: list[Path] = []
    seen = set(rejected)
    for raw in raw_candidates:
        cand = Path(raw)
        try:
            resolved = cand.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if not cand.is_dir() or not os.access(cand, os.W_OK | os.X_OK):
                continue
            if _is_protected_dir(cand) or _is_noexec_dir(cand):
                continue
        except (OSError, RuntimeError):
            continue
        exec_dirs.append(cand)
    return exec_dirs


def _relocate_and_load_from_noexec(so_path: Path, failed_dir: Path) -> tuple[_OwnedTempDir, ctypes.CDLL] | None:
    """After a ``dlopen`` failure on a ``noexec`` mount, relocate ``so_path`` at most once to an exec-capable dir."""
    try:
        if not _is_noexec_dir(failed_dir) or not so_path.is_file():
            return None
    except (OSError, RuntimeError):
        return None

    rejected: set[Path] = set()
    for p in (failed_dir, failed_dir.parent):
        with contextlib.suppress(OSError, RuntimeError):
            rejected.add(p.resolve())

    for alt_parent in _iter_exec_fallback_parents(rejected):
        try:
            alt_dir = tempfile.mkdtemp(prefix="halo_native_bpe_", dir=alt_parent)
        except OSError:
            with contextlib.suppress(OSError, RuntimeError):
                rejected.add(alt_parent.resolve())
            continue

        alt_tmpdir = _OwnedTempDir.__new__(_OwnedTempDir)
        alt_tmpdir.name = alt_dir
        alt_tmpdir._owner_pid = os.getpid()
        dst_so = Path(alt_dir) / so_path.name
        try:
            shutil.copy2(so_path, dst_so)
            lib = _bind_lib(ctypes.CDLL(str(dst_so)))
            if not _load_unicode16_lut_into(lib):
                raise RuntimeError("hbpe_init_unicode_lut failed")
        except (OSError, RuntimeError):
            alt_tmpdir.cleanup()
            return None

        atexit.register(alt_tmpdir.cleanup)
        return alt_tmpdir, lib

    return None
