"""In-process text dataset prep: Rust/native tokenization, Arrow BFD packing, and fast IPC I/O."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict
from datasets.fingerprint import generate_random_fingerprint
from datasets.table import InMemoryTable
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS, _TRL_PACKERS, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.sources.paths import data_file_builder, parse_dataset_source
from halo.hardware import available_host_ram_bytes
from halo.log import warn_once
from halo.runtime.ranks import get_global_rank, is_multi_rank_run

try:
    from halo.data.pipeline.native_bpe import engine as native_bpe
except ImportError:
    native_bpe = None

if TYPE_CHECKING:
    from halo.data.preprocessed.metadata import PreprocessingConfig

logger = logging.getLogger(__name__)

_ENCODE_BATCH_ROWS = 4000
_PARQUET_COLUMNS_HINT: contextvars.ContextVar[tuple[str, ...] | None] = contextvars.ContextVar(
    "_parquet_columns_hint", default=None
)
_warned_fallbacks: set[str] = set()
_SPECIAL_TOKEN_FIELDS = ("eos_token", "pad_token", "bos_token", "unk_token")


def _warn_fallback(key: str, reason: str) -> None:
    warn_once(
        logger,
        _warned_fallbacks,
        key,
        "Fast text preparation falling back (%s); standard path will run with identical output.",
        reason,
    )


class FastTextTokenizer:
    """Minimal native/Rust-backed tokenizer wrapper for ``mode='text'``, avoiding 17 MB Python JSON/vocab-dict overhead."""

    def __init__(
        self,
        backend: Tokenizer | None,
        *,
        name_or_path: str,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        pad_token_id: int | None,
        bos_token: str | None,
        bos_token_id: int | None,
        native_tok: Any = None,
        tokenizer_json_path: str | None = None,
    ) -> None:
        self._backend = backend
        self._hf_backend: Tokenizer | None = None
        self._tokenizer_json_path = tokenizer_json_path
        if native_tok is not None:
            self._native_bpe_tok = native_tok
        self.name_or_path = name_or_path
        self.eos_token = eos_token
        self.eos_token_id = eos_token_id
        self.pad_token = pad_token
        self.pad_token_id = pad_token_id
        self.bos_token = bos_token
        self.bos_token_id = bos_token_id
        self.chat_template = None

    def _ensure_backend(self) -> Tokenizer:
        if self._backend is None:
            if not self._tokenizer_json_path:
                raise RuntimeError("FastTextTokenizer has neither backend_tokenizer nor tokenizer_json_path.")
            self._backend = Tokenizer.from_file(self._tokenizer_json_path)
        return self._backend

    @property
    def backend_tokenizer(self) -> Tokenizer:
        if self._hf_backend is not None:
            return self._hf_backend
        if self.name_or_path and os.path.isdir(self.name_or_path):
            try:
                hf_tok = AutoTokenizer.from_pretrained(self.name_or_path, local_files_only=True)
                backend = getattr(hf_tok, "backend_tokenizer", None)
                if backend is not None:
                    self._hf_backend = backend
                    return backend
            except Exception:
                pass
        return self._ensure_backend()

    @property
    def vocab_size(self) -> int:
        if self._backend is not None:
            return self._backend.get_vocab_size(with_added_tokens=False)
        native_tok = getattr(self, "_native_bpe_tok", None)
        if native_tok is not None and getattr(native_tok, "has_metadata", False):
            return native_tok.vocab_size
        return self._ensure_backend().get_vocab_size(with_added_tokens=False)

    def __len__(self) -> int:
        if self._backend is not None:
            return self._backend.get_vocab_size(with_added_tokens=True)
        native_tok = getattr(self, "_native_bpe_tok", None)
        if native_tok is not None and getattr(native_tok, "has_metadata", False):
            return native_tok.total_vocab_size
        return self._ensure_backend().get_vocab_size(with_added_tokens=True)

    def encode_batch(self, texts: list[str], *, add_special_tokens: bool = False) -> list[Any]:
        backend = self._ensure_backend()
        encode_fn = getattr(backend, "encode_batch_fast", backend.encode_batch)
        return encode_fn(texts, add_special_tokens=add_special_tokens)

    def __call__(
        self,
        text: str | list[str],
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if isinstance(text, list):
            encodings = self.encode_batch(text, add_special_tokens=add_special_tokens)
            ids_list = [
                enc.ids[:max_length] if truncation and max_length is not None else enc.ids for enc in encodings
            ]
            return {"input_ids": ids_list, "attention_mask": [[1] * len(ids) for ids in ids_list]}
        ids = self._ensure_backend().encode(text, add_special_tokens=add_special_tokens).ids
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _extract_token_str(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        content = value.get("content")
        return content if isinstance(content, str) else None
    return None


def _added_tokens_match(backend: Tokenizer, tok_cfg: dict[str, Any], special_map: dict[str, Any]) -> bool:
    """True only when config files add no tokens or flags beyond ``tokenizer.json``."""
    decoder = backend.get_added_tokens_decoder()
    for id_str, spec in (tok_cfg.get("added_tokens_decoder") or {}).items():
        if not isinstance(spec, dict):
            return False
        tok = decoder.get(int(id_str))
        if tok is None or tok.content != spec.get("content"):
            return False
        for attr in ("special", "lstrip", "rstrip", "single_word", "normalized"):
            if attr in spec and getattr(tok, attr) != bool(spec[attr]):
                return False
    special_by_content = {tok.content: tok for tok in decoder.values() if tok.special}
    for container in (tok_cfg, special_map):
        for field_name in _SPECIAL_TOKEN_FIELDS:
            tok_str = _extract_token_str(container.get(field_name))
            if tok_str is not None and tok_str not in special_by_content:
                return False
        extra = container.get("additional_special_tokens") or container.get("extra_special_tokens") or []
        if isinstance(extra, dict):
            extra = list(extra.values())
        for item in extra:
            tok_str = _extract_token_str(item)
            if tok_str is not None and tok_str not in special_by_content:
                return False
    return True


def _read_optional_json(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def prewarm_fast_text_engine() -> None:
    """Start background C99 compilation early so it overlaps with config and metadata reads."""
    if native_bpe is not None and callable(prewarm := getattr(native_bpe, "prewarm_async", None)):
        prewarm()


def try_load_fast_text_tokenizer(config: PreprocessingConfig) -> FastTextTokenizer | None:
    """Load ``tokenizer.json`` in Rust for ``mode='text'``, or return None for ``AutoTokenizer`` fallback."""
    if (
        config.mode != "text"
        or config.is_vlm
        or config.tokenizer_backend != "hf"
        or config.trust_remote_code
        or config.pad_token
        or config.eos_token
        or config.bos_token
        or config.chat_template
    ):
        return None
    model_dir = config.model_name_or_path
    tokenizer_json = os.path.join(model_dir, "tokenizer.json")
    if not (os.path.isdir(model_dir) and os.path.isfile(tokenizer_json)):
        return None
    tok_cfg = _read_optional_json(os.path.join(model_dir, "tokenizer_config.json"))
    if "auto_map" in tok_cfg or tok_cfg.get("tokenizer_class") == "MistralCommonBackend":
        return None
    prewarm_fast_text_engine()
    special_map = _read_optional_json(os.path.join(model_dir, "special_tokens_map.json"))

    native_tok = None
    if native_bpe is not None and callable(load_fn := getattr(native_bpe, "load_tokenizer", None)):
        try:
            native_tok = load_fn(tokenizer_json)
        except Exception:
            native_tok = None

    backend: Tokenizer | None = None
    if native_tok is not None and getattr(native_tok, "has_metadata", False):
        token_source: Any = native_tok
    else:
        try:
            backend = Tokenizer.from_file(tokenizer_json)
        except Exception as exc:
            if native_tok is not None:
                native_tok.close()
            _warn_fallback(f"tok_load:{model_dir}", f"Tokenizer.from_file failed ({type(exc).__name__}: {exc})")
            return None
        token_source = backend

    if not _added_tokens_match(token_source, tok_cfg, special_map):
        if native_tok is not None and backend is None:
            native_tok.close()
        return None

    def resolve_role(field_name: str) -> tuple[str | None, int | None]:
        tok_str = _extract_token_str(tok_cfg.get(field_name)) or _extract_token_str(special_map.get(field_name))
        if tok_str is None:
            return None, None
        return tok_str, token_source.token_to_id(tok_str)

    eos_token, eos_id = resolve_role("eos_token")
    if eos_token is not None and eos_id is None:
        if native_tok is not None and backend is None:
            native_tok.close()
        return None
    pad_token, pad_id = resolve_role("pad_token")
    if pad_token is None:
        pad_token, pad_id = eos_token, eos_id
    elif pad_id is None:
        if native_tok is not None and backend is None:
            native_tok.close()
        return None
    bos_token, bos_id = resolve_role("bos_token")
    if bos_token is not None and bos_id is None:
        if native_tok is not None and backend is None:
            native_tok.close()
        return None
    return FastTextTokenizer(
        backend,
        name_or_path=model_dir,
        eos_token=eos_token,
        eos_token_id=eos_id,
        pad_token=pad_token,
        pad_token_id=pad_id,
        bos_token=bos_token,
        bos_token_id=bos_id,
        native_tok=native_tok if native_tok is not None else (_NATIVE_UNSUPPORTED if native_bpe is not None else None),
        tokenizer_json_path=tokenizer_json,
    )


@contextlib.contextmanager
def parquet_columns_hint(columns: Sequence[str] | None) -> Iterator[None]:
    """Scope optional column projection for :func:`read_local_parquet_as_dataset_dict`."""
    token = _PARQUET_COLUMNS_HINT.set(tuple(columns) if columns else None)
    try:
        yield
    finally:
        _PARQUET_COLUMNS_HINT.reset(token)


class _LazyLocalParquetDataset(Dataset):
    """Defer ``pq.read_table`` for local ``.parquet`` inputs so C99 Snappy decoding can read the file directly."""

    def __init__(self, path: str, *, columns: list[str] | None, num_rows: int, schema: pa.Schema) -> None:
        object.__setattr__(self, "_lazy_parquet_path", path)
        object.__setattr__(self, "_lazy_parquet_columns", columns)
        object.__setattr__(self, "_lazy_parquet_num_rows", int(num_rows))
        object.__setattr__(self, "_lazy_parquet_schema", schema)
        object.__setattr__(self, "_lazy_materialized", False)

    def _materialize(self) -> Dataset:
        if not object.__getattribute__(self, "_lazy_materialized"):
            path = object.__getattribute__(self, "_lazy_parquet_path")
            columns = object.__getattribute__(self, "_lazy_parquet_columns")
            table = pq.read_table(path, columns=columns, use_threads=True)
            real = Dataset(InMemoryTable(table))
            self.__dict__.update(real.__dict__)
            object.__setattr__(self, "_lazy_materialized", True)
        return self

    @property
    def num_rows(self) -> int:
        if object.__getattribute__(self, "_lazy_materialized"):
            return super().num_rows
        return object.__getattribute__(self, "_lazy_parquet_num_rows")

    def __len__(self) -> int:
        return self.num_rows

    @property
    def column_names(self) -> list[str]:
        if object.__getattribute__(self, "_lazy_materialized"):
            return super().column_names
        return list(object.__getattribute__(self, "_lazy_parquet_schema").names)

    @property
    def data(self) -> Any:
        return self._materialize()._data

    def __del__(self) -> None:
        try:
            if not object.__getattribute__(self, "_lazy_materialized"):
                return
        except AttributeError:
            return
        super_del = getattr(super(), "__del__", None)
        if callable(super_del):
            super_del()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_lazy_") or name == "__del__":
            raise AttributeError(name)
        self._materialize()
        return object.__getattribute__(self, name)


def _is_unmaterialized_lazy_parquet(dataset: Any) -> bool:
    return isinstance(dataset, _LazyLocalParquetDataset) and not object.__getattribute__(dataset, "_lazy_materialized")


def read_local_parquet_as_dataset_dict(path: str) -> DatasetDict | None:
    """Open a local ``.parquet`` file lazily via metadata only, deferring ``pq.read_table`` unless needed."""
    source_type, _bucket, key = parse_dataset_source(path)
    if source_type != "local" or data_file_builder(key) != "parquet" or not os.path.isfile(key):
        return None
    ram_bytes = available_host_ram_bytes()
    if ram_bytes is not None and os.path.getsize(key) > ram_bytes // 4:
        _warn_fallback("large_parquet", f"parquet file {key} exceeds 25% of available host RAM")
        return None
    pf = pq.ParquetFile(key)
    schema = pf.schema_arrow
    hint = _PARQUET_COLUMNS_HINT.get()
    columns: list[str] | None = None
    if hint and set(schema.names).issuperset(hint):
        columns = list(hint)
        schema = pa.schema([schema.field(c) for c in columns])
    logger.info(f"Loading dataset from local file: {key}")
    return DatasetDict(
        {"train": _LazyLocalParquetDataset(key, columns=columns, num_rows=pf.metadata.num_rows, schema=schema)}
    )


def can_use_fast_text_path(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> bool:
    """True when a dataset split qualifies for in-process Arrow text tokenization without multiprocessing IPC."""
    if config.mode != "text" or config.is_vlm:
        return False
    if config.tokenizer_backend != "hf":
        _warn_fallback(f"backend:{config.tokenizer_backend}", f"tokenizer_backend={config.tokenizer_backend!r}")
        return False
    if config.reasoning_effort_field:
        _warn_fallback("reasoning_effort", "reasoning_effort_field is set")
        return False
    if is_multi_rank_run():
        _warn_fallback("multi_rank", "multi-rank distributed run")
        return False
    has_fast_backend = (
        isinstance(tokenizer, FastTextTokenizer) or getattr(tokenizer, "backend_tokenizer", None) is not None
    )
    if not has_fast_backend:
        _warn_fallback(f"slow_tok:{type(tokenizer).__name__}", "tokenizer lacks backend_tokenizer")
        return False
    if config.text_field not in dataset.column_names:
        return False
    if _is_unmaterialized_lazy_parquet(dataset):
        col_type = object.__getattribute__(dataset, "_lazy_parquet_schema").field(config.text_field).type
    else:
        data_obj = getattr(dataset, "data", None)
        if data_obj is None or not hasattr(data_obj, "column"):
            _warn_fallback("non_arrow_dataset", f"unsupported dataset storage {type(data_obj).__name__}")
            return False
        col_type = data_obj.column(config.text_field).type
    if not (pa.types.is_string(col_type) or pa.types.is_large_string(col_type) or pa.types.is_null(col_type)):
        _warn_fallback(f"col_type:{col_type}", f"text column {config.text_field!r} has Arrow type {col_type}")
        return False
    return True


@contextlib.contextmanager
def _rayon_tokenizer_env(num_threads: int) -> Iterator[None]:
    """Enable Rust Rayon parallelism for in-process ``encode_batch_fast`` without leaking across later forks."""
    prev_par = os.environ.get("TOKENIZERS_PARALLELISM")
    prev_rayon = os.environ.get("RAYON_NUM_THREADS")
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if num_threads > 1 else "false"
    if num_threads > 1 and prev_rayon is None:
        os.environ["RAYON_NUM_THREADS"] = str(num_threads)
    try:
        yield
    finally:
        if prev_par is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = prev_par
        if prev_rayon is None:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = prev_rayon


def _run_logged_operation(operation_name: str, work: Callable[[], Any]) -> Any:
    """Emit ``OperationClock``-compatible start/end INFO markers around ``work``."""
    label = f"[{operation_name}] Main (rank {get_global_rank()})"
    logger.info(f"{label}...")
    result = work()
    logger.info(f"{label} completed")
    return result


def _extract_text_column(dataset: Dataset, text_field: str) -> pa.ChunkedArray:
    indices = getattr(dataset, "_indices", None)
    if indices is not None:
        table = getattr(dataset.data, "table", dataset.data)
        return table.take(indices.column(0).combine_chunks()).column(text_field)
    return dataset.data.column(text_field)


def _raise_all_dropped(split_name: str, original_len: int, max_length: int) -> None:
    raise ValueError(
        f"Every example in the '{split_name}' split was dropped during tokenization "
        f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
        f"or an assistant_message_template that does not match the rendered assistant turn, "
        f"not max_length={max_length}. Inspect one raw example against the config."
    )


def _build_attention_mask_column(id_chunks: list[pa.Array]) -> pa.ChunkedArray:
    mask_chunks = []
    for chunk in id_chunks:
        lengths = pc.list_value_length(chunk).to_numpy(zero_copy_only=False)
        offsets = np.empty(len(lengths) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        ones = np.ones(int(offsets[-1]), dtype=np.int8)
        mask_chunks.append(pa.ListArray.from_arrays(pa.array(offsets), pa.array(ones)))
    return pa.chunked_array(mask_chunks, type=pa.list_(pa.int8()))


def _encode_arrow_texts_rust(
    valid_col: pa.ChunkedArray,
    tokenizer: Any,
    *,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    bfd_truncate: bool = False,
    num_threads: int,
) -> list[pa.Array]:
    backend = tokenizer._ensure_backend() if isinstance(tokenizer, FastTextTokenizer) else tokenizer.backend_tokenizer
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = max(0, max_length - 1 if add_eos else max_length) if (truncate and not bfd_truncate) else None
    encode_fn = getattr(backend, "encode_batch_fast", backend.encode_batch)
    id_type = pa.list_(pa.int32())
    id_chunks: list[pa.Array] = []
    with _rayon_tokenizer_env(num_threads):
        for start in range(0, len(valid_col), _ENCODE_BATCH_ROWS):
            texts = valid_col.slice(start, _ENCODE_BATCH_ROWS).to_pylist()
            encodings = encode_fn(texts, add_special_tokens=False)
            rows: list[list[int]] = []
            for enc in encodings:
                ids = enc.ids
                if bfd_truncate:
                    if len(ids) >= max_length:
                        ids = ids[:max_length]
                    elif add_eos:
                        ids.append(eos_id)
                else:
                    if cap is not None and len(ids) > cap:
                        del ids[cap:]
                    if add_eos:
                        ids.append(eos_id)
                if not ids:
                    continue
                rows.append(ids)
            if rows:
                id_chunks.append(pa.array(rows, type=id_type))
    return id_chunks


_NATIVE_UNSUPPORTED = object()


def _get_native_tokenizer(tokenizer: Any, config: PreprocessingConfig) -> Any | None:
    if native_bpe is None:
        _warn_fallback("native_bpe_absent", "halo.data.pipeline.native_bpe is unavailable")
        return None
    load_fn = getattr(native_bpe, "load_tokenizer", None)
    if not callable(load_fn):
        _warn_fallback("native_bpe_api", "native_bpe.load_tokenizer missing")
        return None
    model_dir = getattr(tokenizer, "name_or_path", None) or config.model_name_or_path
    tok_json = os.path.join(model_dir, "tokenizer.json") if model_dir else ""
    if not os.path.isfile(tok_json):
        _warn_fallback("native_bpe_no_json", f"tokenizer.json not found at {tok_json!r}")
        return None
    native_tok = getattr(tokenizer, "_native_bpe_tok", None)
    if native_tok is _NATIVE_UNSUPPORTED:
        return None
    if native_tok is None:
        native_tok = load_fn(tok_json)
        with contextlib.suppress(Exception):
            tokenizer._native_bpe_tok = native_tok if native_tok is not None else _NATIVE_UNSUPPORTED
    return native_tok


def _try_native_bpe_tokenize(
    valid_col: pa.ChunkedArray,
    tokenizer: Any,
    config: PreprocessingConfig,
    num_threads: int,
    *,
    bfd_truncate: bool = False,
) -> list[pa.Array] | None:
    tok_fn = getattr(native_bpe, "tokenize_arrow_batch", None) if native_bpe is not None else None
    if not callable(tok_fn):
        _warn_fallback("native_bpe_api", "native_bpe.tokenize_arrow_batch missing")
        return None
    try:
        native_tok = _get_native_tokenizer(tokenizer, config)
        if native_tok is None:
            return None
        with _rayon_tokenizer_env(num_threads):
            table = tok_fn(
                native_tok,
                valid_col,
                hf_tokenizer=tokenizer,
                max_length=config.max_length,
                eos_token_id=tokenizer.eos_token_id,
                append_eos=config.append_eos,
                truncate=(not config.pack_sequences) and (not bfd_truncate),
                bfd_truncate=bfd_truncate,
                num_threads=num_threads,
                drop_rejected=True,
                include_attention_mask=False,
            )
    except Exception as exc:
        _warn_fallback("native_bpe_err", f"native_bpe raised {type(exc).__name__}: {exc}")
        return None
    if table is None:
        _warn_fallback("native_bpe_declined", "native_bpe declined this tokenizer or workload")
        return None
    col = table.column("input_ids") if isinstance(table, pa.Table) else table
    return list(col.chunks) if isinstance(col, pa.ChunkedArray) else [col]


def _try_native_bpe_parquet(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    *,
    pack_bfd: bool,
    include_attention_mask: bool,
) -> pa.Table | None:
    if not _is_unmaterialized_lazy_parquet(dataset):
        return None
    fn_name = "tokenize_and_pack_parquet_bfd_native" if pack_bfd else "tokenize_parquet_native"
    fn = getattr(native_bpe, fn_name, None) if native_bpe is not None else None
    if not callable(fn):
        return None
    parquet_path = object.__getattribute__(dataset, "_lazy_parquet_path")
    num_threads = resolve_map_num_proc(config.num_proc)
    stats: dict[str, int] = {}
    try:
        native_tok = _get_native_tokenizer(tokenizer, config)
        if native_tok is None:
            return None
        with _rayon_tokenizer_env(num_threads):
            if pack_bfd:
                table = fn(
                    parquet_path,
                    config.text_field,
                    native_tok,
                    tokenizer,
                    config.max_length,
                    tokenizer.eos_token_id,
                    config.append_eos,
                    pack_batch_rows=_PACK_BATCH_ROWS,
                    num_threads=num_threads,
                    stats_out=stats,
                )
            else:
                table = fn(
                    native_tok,
                    parquet_path,
                    hf_tokenizer=tokenizer,
                    text_column=config.text_field,
                    max_length=config.max_length,
                    eos_token_id=tokenizer.eos_token_id,
                    append_eos=config.append_eos,
                    truncate=not config.pack_sequences,
                    bfd_truncate=False,
                    num_threads=num_threads,
                    drop_rejected=True,
                    include_attention_mask=include_attention_mask,
                    stats_out=stats,
                )
    except Exception as exc:
        _warn_fallback("native_bpe_parquet_err", f"native_bpe.{fn_name} raised {type(exc).__name__}: {exc}")
        return None
    if table is None:
        return None
    original_len = stats.get("original_len", len(dataset))
    filtered_len = stats.get("filtered_len", table.num_rows)
    if pack_bfd and original_len == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")
    if original_len > 0 and filtered_len == 0:
        _raise_all_dropped(split_name, original_len, config.max_length)
    if original_len > 0:
        report_rejected_rows(
            original_len,
            filtered_len,
            f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
    return table


def tokenize_text_arrow_table(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    *,
    include_attention_mask: bool = True,
    bfd_truncate: bool = False,
) -> pa.Table:
    """Tokenize ``dataset[text_field]`` into an Arrow table of ``input_ids`` (and optional ``attention_mask``)."""
    col = _extract_text_column(dataset, config.text_field)
    original_len = len(col)
    if original_len == 0:
        fields = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if include_attention_mask:
            fields["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(fields)
    if pa.types.is_null(col.type):
        _raise_all_dropped(split_name, original_len, config.max_length)

    is_valid = pc.greater(pc.utf8_length(col), 0)
    if col.null_count:
        is_valid = pc.and_kleene(pc.is_valid(col), is_valid)
    valid_col = col.filter(is_valid)
    if len(valid_col) == 0:
        _raise_all_dropped(split_name, original_len, config.max_length)

    num_threads = resolve_map_num_proc(config.num_proc)
    id_chunks = _try_native_bpe_tokenize(valid_col, tokenizer, config, num_threads, bfd_truncate=bfd_truncate)
    if id_chunks is None:
        id_chunks = _encode_arrow_texts_rust(
            valid_col,
            tokenizer,
            max_length=config.max_length,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
            bfd_truncate=bfd_truncate,
            num_threads=num_threads,
        )

    filtered_len = sum(len(chunk) for chunk in id_chunks)
    if original_len > 0 and filtered_len == 0:
        _raise_all_dropped(split_name, original_len, config.max_length)
    report_rejected_rows(
        original_len,
        filtered_len,
        f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    id_col = pa.chunked_array(id_chunks)
    columns: dict[str, pa.ChunkedArray] = {"input_ids": id_col}
    if include_attention_mask:
        columns["attention_mask"] = _build_attention_mask_column(id_chunks)
    return pa.table(columns)


def pack_text_table_in_process(table: pa.Table, *, seq_length: int, strategy: str, split: str) -> pa.Table:
    """Pack an Arrow ``input_ids`` table in memory in ``_PACK_BATCH_ROWS`` slices matching ``coordinated_pack``."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    if table.num_rows == 0:
        raise ValueError(f"Cannot pack the {split} split: it has no rows.")
    if (
        strategy == "bfd"
        and native_bpe is not None
        and callable(pack_fn := getattr(native_bpe, "pack_bfd_arrow", None))
    ):
        try:
            packed = pack_fn(table, seq_length, batch_size=_PACK_BATCH_ROWS)
            if packed is not None:
                return packed
        except Exception as exc:
            _warn_fallback("native_bpe_pack_err", f"native_bpe.pack_bfd_arrow raised {type(exc).__name__}: {exc}")
    packer = _TRL_PACKERS[strategy]
    return pa.concat_tables(
        [
            packer(table.slice(start, _PACK_BATCH_ROWS), seq_length)
            for start in range(0, table.num_rows, _PACK_BATCH_ROWS)
        ]
    )


def tokenize_text_dataset_fast(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str,
    *,
    include_attention_mask: bool = True,
) -> Dataset:
    """In-process Arrow/Parquet text tokenization wrapped in a HF ``Dataset``."""
    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")

    def _run() -> pa.Table:
        table = _try_native_bpe_parquet(
            dataset, tokenizer, config, split_name, pack_bfd=False, include_attention_mask=include_attention_mask
        )
        if table is not None:
            return table
        return tokenize_text_arrow_table(
            dataset, tokenizer, config, split_name, include_attention_mask=include_attention_mask
        )

    table = _run_logged_operation(f"map operation (tokenizing {split_name})", _run)
    return Dataset(InMemoryTable(table), fingerprint=generate_random_fingerprint())


def prepare_text_splits_fast(
    splits: dict[str, Dataset], tokenizer: Any, config: PreprocessingConfig
) -> dict[str, Dataset]:
    """Fused in-process tokenize (+ optional BFD/wrapped pack) over text splits without multiprocessing IPC."""
    prepared: dict[str, Dataset] = {}
    is_bfd = config.pack_sequences and config.packing_strategy == "bfd"
    for split, split_data in splits.items():
        if not config.pack_sequences:
            prepared[split] = tokenize_text_dataset_fast(
                split_data, tokenizer, config, split, include_attention_mask=True
            )
            continue
        logger.info(f"Tokenizing {split} split ({len(split_data)} examples)...")
        if is_bfd and _is_unmaterialized_lazy_parquet(split_data):
            packed_table = _run_logged_operation(
                f"map operation (tokenizing {split})",
                lambda s=split, d=split_data: _try_native_bpe_parquet(
                    d, tokenizer, config, s, pack_bfd=True, include_attention_mask=False
                ),
            )
            if packed_table is not None:
                prepared[split] = Dataset(InMemoryTable(packed_table), fingerprint=generate_random_fingerprint())
                continue
        tokenized_table = _run_logged_operation(
            f"map operation (tokenizing {split})",
            lambda s=split, d=split_data: tokenize_text_arrow_table(
                d, tokenizer, config, s, include_attention_mask=False, bfd_truncate=is_bfd
            ),
        )
        packed_table = _run_logged_operation(
            f"packing the {split} split",
            lambda t=tokenized_table, s=split: pack_text_table_in_process(
                t, seq_length=config.max_length, strategy=config.packing_strategy, split=s
            ),
        )
        prepared[split] = Dataset(InMemoryTable(packed_table), fingerprint=generate_random_fingerprint())
    return prepared


def write_arrow_dataset_dict_fast(splits: dict[str, Dataset], output_dir: str) -> None:
    """Write an unsharded ``DatasetDict`` via PyArrow IPC stream when all splits are unindexed in-memory Arrow."""
    if not splits or any(
        getattr(ds, "_indices", None) is not None or not isinstance(getattr(ds, "data", None), InMemoryTable)
        for ds in splits.values()
    ):
        DatasetDict(splits).save_to_disk(output_dir)
        return

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as handle:
        json.dump({"splits": list(splits)}, handle)

    for split_name, split_ds in splits.items():
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        table = split_ds.data.table
        arrow_path = os.path.join(split_dir, "data-00000-of-00001.arrow")
        with pa.OSFile(arrow_path, "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        split_ds.info.write_to_directory(split_dir)
        state = {
            "_data_files": [{"filename": "data-00000-of-00001.arrow"}],
            "_fingerprint": split_ds._fingerprint,
            "_format_columns": None,
            "_format_kwargs": {},
            "_format_type": None,
            "_output_all_columns": False,
            "_split": None,
        }
        with open(os.path.join(split_dir, "state.json"), "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2)
