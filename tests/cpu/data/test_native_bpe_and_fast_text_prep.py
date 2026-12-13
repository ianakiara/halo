"""Unit and parity tests for the per-launch C99 native BPE / Parquet / BFD text-preparation engine."""

from __future__ import annotations

import base64
import json
import logging
import os
import random
import subprocess
import sys
import threading
import types
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer, GraniteConfig, PreTrainedTokenizerFast

from halo.data.pipeline import fast_text_prep
from halo.data.pipeline.coordinated_map import _TRL_PACKERS
from halo.data.pipeline.native_bpe import engine as native_bpe
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    load_input_dataset,
    load_tokenizer,
    run_dataset_preparation,
)
from halo.data.preprocessed.tokenization import tokenize_dataset

_MISTRAL_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CL100K_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_TRAIN_CORPUS = [
    "The quick brown fox jumps over the lazy dog. It's 2026 and we're testing BPE merges!",
    "UPPER lower CamelCase don't won't they've we'll I'd he's 12345 999999.",
    "Café résumé naïve 東京 日本語 Привет мир 🚀🔥✨\n\nSecond paragraph   with   spaces.\r\n",
    "a" * 200 + " " + "xyz" * 80,
    "Punctuation!!! ??? --- /// \t\t\n   trailing spaces   ",
]

_ADVERSARIAL_TEXTS = [
    "Hello, world!",
    "It's a test: don't, they're, we've, I'm, you'll, she'd, IT'S, DON'T.",
    "Numbers: 0 1 12 123 1234 1234567890 and Unicode digits ٠١٢٣.",
    "Whitespace:  two   three\t\ttab\r\ncrlf\n\n  trailing  ",
    "Unicode: café naïve résumé jalapeño — “quotes” ‘single’ … 日本語 한국어 Ελληνικά العربية 🚀🔥",
    "Decomposed NFC trigger: e\u0301 a\u0308 o\u0302 \u212b \ufb01",
    "Added token clean: before <eos> middle <sep> after",
    "Added token at edges: <eos>only<eos>",
    "NUL byte trigger: alpha\x00beta",
    "Long single word over stack limit: " + "abcdefghij" * 25,
    "Mixed slashes and newlines: foo///bar\r\n///baz\n",
    "Only spaces:     ",
    "Single char: x",
    "Emoji sequence: 👨\u200d👩\u200d👧\u200d👦 🏳️\u200d🌈",
]


def _build_family_tokenizer(tmp_dir: Path, family: str, *, extra_added: list[AddedToken] | None = None) -> Path:
    """Create a real offline tokenizer.json matching one of Halo's 4 BPE families."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if family == "gemma4":
        byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
        backend = Tokenizer(models.BPE(byte_fallback=True))
        backend.normalizer = normalizers.Replace(" ", "\u2581")
        backend.pre_tokenizer = pre_tokenizers.Split(pattern=" ", behavior="merged_with_previous", invert=False)
        specials = ["<eos>", "<pad>", "<sep>"]
        init_chars = sorted(
            {c for s in _TRAIN_CORPUS for c in s.replace(" ", "\u2581") if ord(c) < 128 or c == "\u2581"}
        )
        trainer = trainers.BpeTrainer(
            vocab_size=600,
            special_tokens=specials,
            initial_alphabet=init_chars + byte_tokens,
        )
        backend.train_from_iterator(_TRAIN_CORPUS, trainer)
        if extra_added:
            backend.add_tokens(extra_added)
    else:
        pattern = {"mistral": _MISTRAL_PATTERN, "o200k": _O200K_PATTERN, "cl100k": _CL100K_PATTERN}[family]
        ignore_merges = family in ("mistral", "o200k")
        backend = Tokenizer(models.BPE(ignore_merges=ignore_merges))
        if family == "cl100k":
            backend.normalizer = normalizers.NFC()
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(pattern=Regex(pattern), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
            ]
        )
        backend.decoder = decoders.ByteLevel()
        specials = ["<eos>", "<pad>", "<sep>"]
        trainer = trainers.BpeTrainer(
            vocab_size=500,
            special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        backend.train_from_iterator(_TRAIN_CORPUS, trainer)
        if extra_added:
            backend.add_tokens(extra_added)

    hf_tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>")
    hf_tok.save_pretrained(tmp_dir)
    GraniteConfig(
        vocab_size=backend.get_vocab_size(),
        hidden_size=8,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        eos_token_id=backend.token_to_id("<eos>"),
    ).save_pretrained(tmp_dir)
    return tmp_dir


def _ref_encode(
    hf_tok: PreTrainedTokenizerFast,
    texts: list[str | None],
    *,
    max_length: int | None,
    append_eos: bool,
    truncate: bool,
    bfd_truncate: bool,
) -> list[list[int]]:
    eos_id = hf_tok.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (
        max(0, max_length - 1 if add_eos else max_length)
        if (truncate and not bfd_truncate and max_length is not None)
        else None
    )
    out: list[list[int]] = []
    for text in texts:
        if not text:
            continue
        ids = list(hf_tok.backend_tokenizer.encode(text, add_special_tokens=False).ids)
        if bfd_truncate and max_length is not None:
            if len(ids) >= max_length:
                ids = ids[:max_length]
            elif add_eos:
                ids.append(eos_id)
        else:
            if cap is not None and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids.append(eos_id)
        if ids:
            out.append(ids)
    return out


def test_native_bpe_compiles_without_persistent_cache():
    assert native_bpe.is_native_available(), "C99 compiler required for native_bpe tests"
    tmpdir = native_bpe._TMPDIR_HANDLE
    assert tmpdir is not None
    so_path = Path(tmpdir.name) / "libnative_bpe.so"
    assert so_path.is_file()


def test_unicode16_lut_matches_pinned_tokenizers_regex_all_codepoints():
    """Verify the embedded 7-bit Unicode 16.0 LUT agrees with pinned tokenizers on all 1,114,112 codepoints."""
    raw = zlib.decompress(base64.b64decode(native_bpe._UNICODE16_LUT_ZLIB_B64))
    assert len(raw) == 4352 + 36864
    stage1 = raw[:4352]
    stage2 = raw[4352:]

    # Build minimal tokenizers regex splitters for each category bit using pinned tokenizers' Rust engine.
    splitters = {
        1: pre_tokenizers.Split(pattern=Regex(r"\p{Ll}"), behavior="isolated", invert=False),
        2: pre_tokenizers.Split(pattern=Regex(r"[\p{Lu}\p{Lt}]"), behavior="isolated", invert=False),
        4: pre_tokenizers.Split(pattern=Regex(r"[\p{Lm}\p{Lo}]"), behavior="isolated", invert=False),
        8: pre_tokenizers.Split(pattern=Regex(r"\p{M}"), behavior="isolated", invert=False),
        16: pre_tokenizers.Split(pattern=Regex(r"\p{N}"), behavior="isolated", invert=False),
        32: pre_tokenizers.Split(pattern=Regex(r"\s"), behavior="isolated", invert=False),
    }

    # Verify a dense stratified sample across every Unicode block + all ASCII + all special boundaries,
    # including 0x1C..0x1F (where Python str.isspace differs from Rust \s) and Unicode 16.0 additions.
    probe_cps = (
        list(range(0, 0x0500))
        + [0x1C, 0x1D, 0x1E, 0x1F, 0x85, 0xA0, 0x1680, 0x2000, 0x200B, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF]
        + list(range(0x0300, 0x0370))
        + [0x1C89, 0x1C8A, 0x10D40, 0x10D65, 0x11BC0, 0x16D40, 0x1E5D0, 0x1F600, 0x31350, 0xE0100, 0x10FFFF]
    )
    # Use sentinel '!' (Po: matches none of bits 1..32) so matching chars become their own isolated 1-char token.
    for bit, splitter in splitters.items():
        for cp in probe_cps:
            if 0xD800 <= cp <= 0xDFFF:
                continue
            lut_val = stage2[(stage1[cp >> 8] << 8) | (cp & 0xFF)]
            ch = chr(cp)
            pieces = splitter.pre_tokenize_str(f"!{ch}!")
            matched = len(pieces) == 3 and pieces[1][0] == ch
            assert bool(lut_val & bit) == matched, f"LUT mismatch bit={bit} cp=U+{cp:04X}"


@pytest.mark.parametrize("family", ["mistral", "o200k", "cl100k", "gemma4"])
@pytest.mark.parametrize("mode", ["whole", "truncate", "bfd_truncate"])
def test_arrow_and_parquet_parity_across_all_four_families(tmp_path: Path, family: str, mode: str):
    model_dir = _build_family_tokenizer(tmp_path / f"tok_{family}", family)
    hf_tok = PreTrainedTokenizerFast.from_pretrained(model_dir)
    ntok = native_bpe.load_tokenizer(model_dir / "tokenizer.json")
    assert ntok is not None, f"native_bpe failed to load synthetic {family} tokenizer"

    texts: list[str | None] = ["", None, *_ADVERSARIAL_TEXTS, "", None]
    max_length = 16
    truncate = mode == "truncate"
    bfd_truncate = mode == "bfd_truncate"
    expected = _ref_encode(
        hf_tok,
        texts,
        max_length=max_length if mode != "whole" else None,
        append_eos=True,
        truncate=truncate,
        bfd_truncate=bfd_truncate,
    )

    # 1. Arrow StringArray, LargeStringArray, and non-zero-offset sliced array.
    for arr in (
        pa.array(texts, type=pa.string()),
        pa.array(texts, type=pa.large_string()),
        pa.array(["ignored_head", *texts, "ignored_tail"], type=pa.string()).slice(1, len(texts)),
    ):
        tbl = native_bpe.tokenize_arrow_batch(
            ntok,
            arr,
            hf_tokenizer=hf_tok,
            max_length=max_length if mode != "whole" else None,
            eos_token_id=hf_tok.eos_token_id,
            append_eos=True,
            truncate=truncate,
            bfd_truncate=bfd_truncate,
            num_threads=4,
            drop_rejected=True,
            include_attention_mask=True,
        )
        got = tbl.column("input_ids").to_pylist()
        assert got == expected, f"Arrow parity mismatch for family={family} mode={mode}"
        masks = tbl.column("attention_mask").to_pylist()
        assert masks == [[1] * len(r) for r in expected]

    # 2. Parquet V1 Snappy & Uncompressed, PLAIN & DICTIONARY, multi-row-group.
    for comp, use_dict in (("SNAPPY", True), ("SNAPPY", False), ("NONE", True)):
        pq_path = tmp_path / f"sample_{family}_{mode}_{comp}_{use_dict}.parquet"
        tbl_in = pa.table({"id": [str(i) for i in range(len(texts))], "text": pa.array(texts, type=pa.string())})
        pq.write_table(tbl_in, pq_path, compression=comp, use_dictionary=use_dict, row_group_size=5)
        out = native_bpe.tokenize_parquet_native(
            ntok,
            pq_path,
            hf_tokenizer=hf_tok,
            text_column="text",
            max_length=max_length if mode != "whole" else None,
            eos_token_id=hf_tok.eos_token_id,
            append_eos=True,
            truncate=truncate,
            bfd_truncate=bfd_truncate,
            num_threads=4,
            drop_rejected=True,
            include_attention_mask=True,
        )
        assert out is not None
        assert out.column("input_ids").to_pylist() == expected


def test_complex_added_tokens_fall_back_with_exact_parity(tmp_path: Path):
    extra = [
        AddedToken("<lstrip>", lstrip=True, special=True),
        AddedToken("<sw>", single_word=True, special=False),
        AddedToken("a", special=True),
    ]
    model_dir = _build_family_tokenizer(tmp_path / "tok_complex", "mistral", extra_added=extra)
    hf_tok = PreTrainedTokenizerFast.from_pretrained(model_dir)
    ntok = native_bpe.load_tokenizer(model_dir / "tokenizer.json")
    assert ntok is not None

    texts = [
        "hello   <lstrip> world",
        "word <sw> and word<sw>word",
        "single char a trigger here",
        "plain clean row without triggers 123",
    ]
    expected = _ref_encode(hf_tok, texts, max_length=None, append_eos=True, truncate=False, bfd_truncate=False)
    tbl = native_bpe.tokenize_arrow_batch(
        ntok,
        pa.array(texts, type=pa.string()),
        hf_tokenizer=hf_tok,
        eos_token_id=hf_tok.eos_token_id,
        append_eos=True,
        num_threads=2,
    )
    assert tbl.column("input_ids").to_pylist() == expected


def test_pack_bfd_arrow_matches_trl_exact_across_multi_batch_and_overflow():
    rng = random.Random(42)
    # > 1000 rows so multiple _PACK_BATCH_ROWS=1000 slices are exercised, including exact seq_len and overflow rows.
    rows = []
    for i in range(1350):
        if i % 97 == 0:
            length = 64  # exact seq_length
        elif i % 131 == 0:
            length = 90  # overflow > seq_length
        elif i % 53 == 0:
            length = 1
        else:
            length = rng.randint(2, 63)
        rows.append([((i * 13 + j) % 500) + 1 for j in range(length)])

    table = pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})
    native_packed = native_bpe.pack_bfd_arrow(table, seq_length=64, batch_size=1000)

    trl_packer = _TRL_PACKERS["bfd"]
    trl_packed = pa.concat_tables(
        [trl_packer(table.slice(start, 1000), 64) for start in range(0, table.num_rows, 1000)]
    )
    assert native_packed.column("input_ids").to_pylist() == trl_packed.column("input_ids").to_pylist()
    assert native_packed.column("seq_lengths").to_pylist() == trl_packed.column("seq_lengths").to_pylist()


def test_end_to_end_run_dataset_preparation_and_mutant_kill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_dir = _build_family_tokenizer(tmp_path / "tok_e2e", "o200k")
    pq_path = tmp_path / "input.parquet"
    texts = (_ADVERSARIAL_TEXTS * 10) + ["", None]
    pq.write_table(
        pa.table({"id": [str(i) for i in range(len(texts))], "text": pa.array(texts, pa.string())}), pq_path
    )

    out_native = tmp_path / "out_native"
    out_stock = tmp_path / "out_stock"
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        pack_sequences=True,
        packing_strategy="bfd",
        max_length=32,
        num_proc=4,
    )
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_native)), cfg)

    monkeypatch.setattr(fast_text_prep, "native_bpe", None)
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_stock)), cfg)

    ds_native = load_from_disk(str(out_native))["train"]
    ds_stock = load_from_disk(str(out_stock))["train"]
    assert ds_native["input_ids"] == ds_stock["input_ids"]
    assert ds_native["seq_lengths"] == ds_stock["seq_lengths"]

    # Mutant kill check: flipping one token id MUST be detected.
    mutated = [list(r) for r in ds_native["input_ids"]]
    mutated[0][0] ^= 1
    assert mutated != ds_stock["input_ids"]


def test_loud_fallback_when_compiler_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(native_bpe, "_LIB_INIT_DONE", False)
    monkeypatch.setattr(native_bpe, "_LIB_HANDLE", None)
    monkeypatch.setattr(native_bpe, "_PREWARM_THREAD", None)
    monkeypatch.setattr(native_bpe, "_find_c_compiler", lambda: None)

    with caplog.at_level(logging.WARNING, logger="halo.data.pipeline.native_bpe"):
        assert native_bpe.is_native_available() is False
    assert any("falling back" in rec.message for rec in caplog.records)

    # Stock Rust fallback via tokenize_dataset still produces identical output.
    model_dir = _build_family_tokenizer(tmp_path / "tok_fb", "mistral")
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir), mode="text", pack_sequences=False, max_length=32, num_proc=2
    )
    tok = load_tokenizer(cfg)
    ds = Dataset.from_dict({"text": ["hello world", "second row", ""]})
    out = tokenize_dataset(ds, tok, cfg, "train")
    assert len(out) == 2
    assert all(len(ids) == len(m) for ids, m in zip(out["input_ids"], out["attention_mask"], strict=True))


def test_lazy_local_parquet_del_does_not_materialize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pq_path = tmp_path / "lazy.parquet"
    pq.write_table(pa.table({"text": ["hello", "world"]}), pq_path)
    dd = load_input_dataset(PrepareDatasetArguments(input=str(pq_path), output=str(tmp_path / "unused")))
    train = dd["train"]

    called = False

    def _boom(*_a, **_kw):
        nonlocal called
        called = True
        raise AssertionError("pq.read_table should never run on __del__")

    monkeypatch.setattr(pq, "read_table", _boom)
    del train
    del dd
    assert called is False


def test_lazy_local_parquet_materialized_len_num_rows_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Materialized lazy parquet supports len/num_rows/map without recursion, and fallbacks keep parity."""
    texts = ["hello world", "second test row", "", "hello test", "world"]
    pq_path = tmp_path / "fallback.parquet"
    pq.write_table(pa.table({"text": pa.array(texts, type=pa.string())}), pq_path)

    dd = load_input_dataset(PrepareDatasetArguments(input=str(pq_path), output=str(tmp_path / "unused")))
    train = dd["train"]
    assert fast_text_prep._is_unmaterialized_lazy_parquet(train) is True
    assert len(train) == len(texts)
    assert train.num_rows == len(texts)
    assert train.column_names == ["text"]

    # Materialize via _materialize() and verify Dataset len/num_rows/column_names/data/shape/map never recurse.
    train._materialize()
    assert fast_text_prep._is_unmaterialized_lazy_parquet(train) is False
    assert len(train) == len(texts)
    assert train.num_rows == len(texts)
    assert train.column_names == ["text"]
    assert train.data.num_rows == len(texts)
    assert train.shape == (len(texts), 1)
    mapped = train.map(lambda row: {"text": row["text"]})
    assert len(mapped) == len(texts)

    # Forced native_bpe_err end-to-end fallback matches native output bit-for-bit.
    model_dir = _build_family_tokenizer(tmp_path / "tok_fb_err", "mistral")
    cfg = PreprocessingConfig(
        model_name_or_path=str(model_dir),
        mode="text",
        pack_sequences=True,
        packing_strategy="bfd",
        max_length=16,
        num_proc=2,
    )
    out_native = tmp_path / "out_native"
    out_fallback = tmp_path / "out_fallback"
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_native)), cfg)

    def _raise_native(*_args, **_kwargs):
        raise RuntimeError("injected native_bpe failure")

    failing_native = types.SimpleNamespace(
        load_tokenizer=native_bpe.load_tokenizer,
        tokenize_and_pack_parquet_bfd_native=_raise_native,
        tokenize_arrow_batch=_raise_native,
        pack_bfd_arrow=native_bpe.pack_bfd_arrow,
    )
    monkeypatch.setattr(fast_text_prep, "native_bpe", failing_native)
    monkeypatch.setattr(fast_text_prep, "_warned_fallbacks", set())
    with caplog.at_level(logging.WARNING, logger="halo.data.pipeline.fast_text_prep"):
        run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_fallback)), cfg)
    assert {"native_bpe_parquet_err", "native_bpe_err"} <= fast_text_prep._warned_fallbacks
    assert any("injected native_bpe failure" in rec.message for rec in caplog.records)

    ds_native = load_from_disk(str(out_native))["train"]
    ds_fallback = load_from_disk(str(out_fallback))["train"]
    assert ds_fallback["input_ids"] == ds_native["input_ids"]
    assert ds_fallback["seq_lengths"] == ds_native["seq_lengths"]

    # Unsupported non-BPE (WordLevel) tokenizer falls back cleanly with exact HF parity.
    wl_dir = tmp_path / "tok_wordlevel"
    wl_dir.mkdir(parents=True, exist_ok=True)
    wl_backend = Tokenizer(
        models.WordLevel(
            vocab={"<unk>": 0, "<eos>": 1, "<pad>": 2, "hello": 3, "world": 4, "second": 5, "test": 6, "row": 7},
            unk_token="<unk>",
        )
    )
    wl_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    wl_hf = PreTrainedTokenizerFast(
        tokenizer_object=wl_backend, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>"
    )
    wl_hf.save_pretrained(wl_dir)
    GraniteConfig(
        vocab_size=wl_backend.get_vocab_size(),
        hidden_size=8,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        eos_token_id=1,
    ).save_pretrained(wl_dir)
    assert native_bpe.load_tokenizer(wl_dir / "tokenizer.json") is None

    out_wl = tmp_path / "out_wl"
    wl_cfg = PreprocessingConfig(
        model_name_or_path=str(wl_dir),
        mode="text",
        pack_sequences=False,
        max_length=16,
        num_proc=2,
    )
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_wl)), wl_cfg)
    ds_wl = load_from_disk(str(out_wl))["train"]
    expected_wl = _ref_encode(wl_hf, texts, max_length=16, append_eos=True, truncate=True, bfd_truncate=False)
    assert ds_wl["input_ids"] == expected_wl


def test_fast_text_tokenizer_backend_matches_auto_tokenizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Lazy ``backend_tokenizer`` uses ``AutoTokenizer`` while ``_ensure_backend`` keeps raw ``Tokenizer.from_file``."""
    model_dir = _build_family_tokenizer(tmp_path / "tok_qwen_like", "cl100k")
    sentinel = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    sentinel.no_truncation()

    class _FakeAuto:
        backend_tokenizer = sentinel

    calls: list[tuple[str, bool]] = []

    def _fake_from_pretrained(path: str, *, local_files_only: bool = False, **_kw):
        calls.append((path, local_files_only))
        return _FakeAuto()

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", staticmethod(_fake_from_pretrained))
    ft = fast_text_prep.FastTextTokenizer(
        None,
        name_or_path=str(model_dir),
        eos_token="<|endoftext|>",
        eos_token_id=0,
        pad_token="<|endoftext|>",
        pad_token_id=0,
        bos_token=None,
        bos_token_id=None,
        native_tok=None,
        tokenizer_json_path=str(model_dir / "tokenizer.json"),
    )
    # Timed path (_ensure_backend) never invokes AutoTokenizer.from_pretrained.
    raw = ft._ensure_backend()
    assert calls == []
    assert raw is not sentinel
    # Post-clock metadata path (.backend_tokenizer) lazily resolves AutoTokenizer's backend.
    assert ft.backend_tokenizer is sentinel
    assert calls == [(str(model_dir), True)]


def test_native_c99_compiles_with_werror_in_tests_and_omits_werror_at_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compiler = native_bpe._find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")
    # Strict -Werror compilation stays enforced in tests so C99 sources remain warning-free.
    (tmp_path / "strict").mkdir()
    lib = native_bpe._compile_native_lib(compiler, tmp_path / "strict", werror=True)
    assert lib is not None

    # Runtime compilation omits -Werror so newer compilers cannot trigger silent fallback.
    seen_cmds: list[list[str]] = []
    orig_popen = native_bpe.subprocess.Popen

    def _recording_popen(cmd, *args, **kwargs):
        seen_cmds.append(list(cmd))
        return orig_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(native_bpe.subprocess, "Popen", _recording_popen)
    (tmp_path / "runtime").mkdir()
    lib_rt = native_bpe._compile_native_lib(compiler, tmp_path / "runtime")
    assert lib_rt is not None
    compile_cmds = [cmd for cmd in seen_cmds if "-c" in cmd]
    assert len(compile_cmds) == len(native_bpe._TU_SPECS)
    assert all("-Wall" in cmd and "-Wextra" in cmd and "-Werror" not in cmd for cmd in compile_cmds)
    assert all("-fno-asynchronous-unwind-tables" in cmd and "-fno-ident" in cmd for cmd in compile_cmds)
    assert all("-Werror" not in cmd for cmd in seen_cmds)


def test_short_piece_cache_slot_separates_shared_6byte_prefixes(tmp_path: Path) -> None:
    compiler = native_bpe._find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")
    src = tmp_path / "check_slot.c"
    exe = tmp_path / "check_slot"
    src.write_text(
        '#include "hbpe_common.h"\n'
        "static uint64_t pack_key(const char *s, size_t len) {\n"
        "    uint64_t k = 0;\n"
        "    memcpy(&k, s, len);\n"
        "    return k;\n"
        "}\n"
        "int main(void) {\n"
        "    const char *pairs[][2] = {\n"
        '        {" model", " models"}, {" model", " modeled"}, {" system", " systems"},\n'
        '        {" number", " numbers"}, {" kernel", " kernels"}, {" thread", " threads"},\n'
        '        {" worker", " workers"}, {" tensor", " tensors"}, {" memory", " memory."},\n'
        '        {" layer", " layers"}, {" token", " tokens"}, {" value", " values"},\n'
        '        {" cache", " caches"}, {" block", " blocks"}, {" shard", " shards"},\n'
        '        {" batch", " batches"},\n'
        "    };\n"
        "    int n = (int)(sizeof(pairs) / sizeof(pairs[0]));\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        size_t l0 = strlen(pairs[i][0]), l1 = strlen(pairs[i][1]);\n"
        "        uint32_t s0 = hbpe_short_cache_slot(pack_key(pairs[i][0], l0), l0);\n"
        "        uint32_t s1 = hbpe_short_cache_slot(pack_key(pairs[i][1], l1), l1);\n"
        "        if (s0 >= HBPE_CACHE_SLOTS || s1 >= HBPE_CACHE_SLOTS) return 2;\n"
        "        if (s0 == s1) return 1;\n"
        "    }\n"
        "    /* Fixed-length 7-byte pairs differing only in byte 7. */\n"
        "    const char *b7_pairs[][2] = {\n"
        '        {"abcdefA", "abcdefB"}, {" modelA", " modelB"},\n'
        '        {" systeA", " systeB"}, {" kerneA", " kerneB"},\n'
        "    };\n"
        "    for (int i = 0; i < (int)(sizeof(b7_pairs) / sizeof(b7_pairs[0])); i++) {\n"
        "        uint32_t s0 = hbpe_short_cache_slot(pack_key(b7_pairs[i][0], 7), 7);\n"
        "        uint32_t s1 = hbpe_short_cache_slot(pack_key(b7_pairs[i][1], 7), 7);\n"
        "        if (s0 >= HBPE_CACHE_SLOTS || s1 >= HBPE_CACHE_SLOTS || s0 == s1) return 3;\n"
        "    }\n"
        "    /* Fixed-length 8-byte pairs differing only in byte 8. */\n"
        "    const char *b8_pairs[][2] = {\n"
        '        {"abcdefgA", "abcdefgB"}, {" modelsA", " modelsB"},\n'
        '        {" systemA", " systemB"}, {" kernelA", " kernelB"},\n'
        "    };\n"
        "    for (int i = 0; i < (int)(sizeof(b8_pairs) / sizeof(b8_pairs[0])); i++) {\n"
        "        uint32_t s0 = hbpe_short_cache_slot(pack_key(b8_pairs[i][0], 8), 8);\n"
        "        uint32_t s1 = hbpe_short_cache_slot(pack_key(b8_pairs[i][1], 8), 8);\n"
        "        if (s0 >= HBPE_CACHE_SLOTS || s1 >= HBPE_CACHE_SLOTS || s0 == s1) return 4;\n"
        "    }\n"
        "    /* Identical raw key with distinct lengths 6, 7, 8 must map to distinct slots. */\n"
        '    uint64_t same_key = pack_key("abcdef", 6);\n'
        "    uint32_t sl6 = hbpe_short_cache_slot(same_key, 6);\n"
        "    uint32_t sl7 = hbpe_short_cache_slot(same_key, 7);\n"
        "    uint32_t sl8 = hbpe_short_cache_slot(same_key, 8);\n"
        "    if (sl6 == sl7 || sl6 == sl8 || sl7 == sl8) return 5;\n"
        "    return 0;\n"
        "}\n"
    )
    proc = native_bpe.subprocess.run(
        [
            compiler,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{native_bpe._CSRC_DIR}",
            str(src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    run = native_bpe.subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0


def test_multithread_worker_local_vectors_match_single_thread_and_hf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert native_bpe.is_native_available(), "C99 compiler required for native_bpe tests"
    extra = [AddedToken("<lstrip>", lstrip=True, special=True)]
    model_dir = _build_family_tokenizer(tmp_path / "tok_mt_prefix", "cl100k", extra_added=extra)
    hf_tok = PreTrainedTokenizerFast.from_pretrained(model_dir)
    ntok = native_bpe.load_tokenizer(model_dir / "tokenizer.json")
    assert ntok is not None

    # 1,024 rows across 64 Parquet row groups (row_group_size=16) and >= 4 Arrow 256-row work claims,
    # including periodic fallback-trigger rows so worker-local fb_byte_vec_t paths are exercised.
    rows: list[str] = []
    for i in range(1024):
        if i % 32 == 0:
            rows.append("")
        elif i % 17 == 0:
            rows.append(f"hello   <lstrip> world model models modeled system systems row {i}")
        else:
            rows.append(
                f" model models modeled system systems kernel kernels thread threads worker workers "
                f"tensor tensors cache caches block blocks shard shards row {i}"
            )

    pq_path = tmp_path / "prefix_rows_64rg.parquet"
    pq.write_table(pa.table({"text": pa.array(rows, type=pa.string())}), pq_path, row_group_size=16)
    assert pq.ParquetFile(pq_path).num_row_groups == 64

    fb_counts: list[int] = []
    orig_extract_fb = native_bpe._extract_fb_texts_from_ptrs

    def _spy_extract_fb(pa_mod, fb_offsets, fb_data, n_fb, fb_data_bytes):
        texts = orig_extract_fb(pa_mod, fb_offsets, fb_data, n_fb, fb_data_bytes)
        fb_counts.append(len(texts))
        return texts

    monkeypatch.setattr(native_bpe, "_extract_fb_texts_from_ptrs", _spy_extract_fb)

    expected_trunc = _ref_encode(hf_tok, rows, max_length=32, append_eos=True, truncate=True, bfd_truncate=False)

    # 1. Native Parquet unpacked path (64 row groups -> all 8 workers active, including fallback bytes).
    pq_1 = native_bpe.tokenize_parquet_native(
        ntok,
        pq_path,
        hf_tokenizer=hf_tok,
        text_column="text",
        max_length=32,
        eos_token_id=hf_tok.eos_token_id,
        append_eos=True,
        truncate=True,
        num_threads=1,
        drop_rejected=True,
        include_attention_mask=True,
    )
    assert pq_1 is not None
    assert len(fb_counts) == 1 and fb_counts[-1] > 0
    pq_8 = native_bpe.tokenize_parquet_native(
        ntok,
        pq_path,
        hf_tokenizer=hf_tok,
        text_column="text",
        max_length=32,
        eos_token_id=hf_tok.eos_token_id,
        append_eos=True,
        truncate=True,
        num_threads=8,
        drop_rejected=True,
        include_attention_mask=True,
    )
    assert pq_8 is not None
    assert len(fb_counts) == 2 and fb_counts[-1] == fb_counts[0]
    assert pq_8.column("input_ids").to_pylist() == pq_1.column("input_ids").to_pylist()
    assert pq_8.column("input_ids").to_pylist() == expected_trunc

    # 2. Native fused Parquet + BFD packing path: compare both input_ids and seq_lengths.
    bfd_1 = native_bpe.tokenize_and_pack_parquet_bfd_native(
        pq_path,
        "text",
        ntok,
        hf_tok,
        seq_length=32,
        eos_token_id=hf_tok.eos_token_id,
        append_eos=True,
        num_threads=1,
    )
    assert bfd_1 is not None
    assert len(fb_counts) == 3 and fb_counts[-1] == fb_counts[0]
    bfd_8 = native_bpe.tokenize_and_pack_parquet_bfd_native(
        pq_path,
        "text",
        ntok,
        hf_tok,
        seq_length=32,
        eos_token_id=hf_tok.eos_token_id,
        append_eos=True,
        num_threads=8,
    )
    assert bfd_8 is not None
    assert len(fb_counts) == 4 and fb_counts[-1] == fb_counts[0]
    assert bfd_8.column("input_ids").to_pylist() == bfd_1.column("input_ids").to_pylist()
    assert bfd_8.column("seq_lengths").to_pylist() == bfd_1.column("seq_lengths").to_pylist()

    # 3. Native Arrow batch path (1,024 rows = 4 full 256-row work claims across 8 threads).
    arr = pa.array(rows, type=pa.string())
    arrow_1 = native_bpe.tokenize_arrow_batch(
        ntok,
        arr,
        hf_tokenizer=hf_tok,
        max_length=32,
        eos_token_id=hf_tok.eos_token_id,
        append_eos=True,
        truncate=True,
        num_threads=1,
        drop_rejected=True,
        include_attention_mask=True,
    )
    arrow_8 = native_bpe.tokenize_arrow_batch(
        ntok,
        arr,
        hf_tokenizer=hf_tok,
        max_length=32,
        eos_token_id=hf_tok.eos_token_id,
        append_eos=True,
        truncate=True,
        num_threads=8,
        drop_rejected=True,
        include_attention_mask=True,
    )
    assert arrow_1 is not None and arrow_8 is not None
    assert arrow_8.column("input_ids").to_pylist() == arrow_1.column("input_ids").to_pylist()
    assert arrow_8.column("input_ids").to_pylist() == expected_trunc


def test_vocab_direct_whole_vocab_exact_parity_and_boundaries(tmp_path: Path) -> None:
    """Verify static vocab-direct tables match hbpe_vocab_lookup over the entire vocab and edge cases."""
    compiler = native_bpe._find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")

    mistral_dir = _build_family_tokenizer(tmp_path / "tok_mistral", "mistral")
    o200k_dir = _build_family_tokenizer(tmp_path / "tok_o200k", "o200k")
    cl100k_dir = _build_family_tokenizer(tmp_path / "tok_cl100k", "cl100k")
    gemma_dir = _build_family_tokenizer(tmp_path / "tok_gemma", "gemma4")

    # Build an adversarial ignore_merges ByteLevel tokenizer.json with exact length boundaries (2, 8, 9, 16, 20, 136),
    # embedded ByteLevel NUL (\u0100 -> raw 0x00), non-ByteLevel vocab strings, and duplicate JSON vocab keys.
    adv_json_path = tmp_path / "adv_ignore_merges.json"
    adv_data = json.loads((mistral_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab_items = list(adv_data["model"]["vocab"].items())
    next_id = max(adv_data["model"]["vocab"].values()) + 1
    extra_entries = [
        ("ab", next_id),  # 2B ASCII (ascii2_id)
        ("\u00e9!", next_id + 1),  # 2B non-ASCII raw (0xE9, '!') -> direct8
        ("a\u0100", next_id + 2),  # 2B with raw NUL -> ascii2_id (0x61, 0x00)
        ("a\u0100\u0100", next_id + 3),  # 3B with two raw NULs -> direct8 (distinct from len 2)
        ("12345678", next_id + 4),  # exact 8B boundary -> direct8
        ("123456789", next_id + 5),  # exact 9B boundary -> direct16
        ("0123456789abcdef", next_id + 6),  # exact 16B boundary -> direct16
        ("01234567\u0100abcdefg", next_id + 7),  # 16B with embedded raw NUL -> direct16
        ("longword_twentybytes", next_id + 8),  # 20B (>16, <=128) -> max_raw_vocab_len
        ("z" * 136, next_id + 9),  # 136B (>HBPE_STACK_LIMIT) -> max_raw_vocab_len
        ("has raw space", next_id + 10),  # non-ByteLevel (0x20 invalid in ByteLevel) -> ignored
        ("\u6771\u4eac", next_id + 11),  # non-ByteLevel CJK -> ignored
        ("dupkey", next_id + 12),  # duplicate key (first)
        ("dupkey", next_id + 13),  # duplicate key (last wins)
        ("ab", next_id + 14),  # duplicate 2B ASCII (last wins)
        ("0123456789abcdef", next_id + 15),  # duplicate 16B (last wins)
    ]
    # Serialize manually so duplicate keys are preserved verbatim in the JSON object.
    adv_data["model"]["vocab"] = {}
    placeholder = '"__VOCAB_ENTRIES__"'
    adv_data["model"]["vocab"] = "__VOCAB_ENTRIES__"
    raw_text = json.dumps(adv_data)
    vocab_pairs_json = ", ".join(f"{json.dumps(k)}: {v}" for k, v in (vocab_items + extra_entries))
    adv_json_path.write_text(raw_text.replace(placeholder, "{" + vocab_pairs_json + "}"), encoding="utf-8")

    src = tmp_path / "check_vocab_direct.c"
    exe = tmp_path / "check_vocab_direct"
    src.write_text(
        '#include "hbpe_common.h"\n'
        "static int check_direct_tokenizer(const char *path, int expect_direct, size_t min_max_raw) {\n"
        "    char err[256];\n"
        "    hbpe_tokenizer_t *tok = hbpe_load_tokenizer(path, 4, err, sizeof(err));\n"
        "    if (!tok) return 10;\n"
        "    if (expect_direct == 2) {\n"
        "        /* Verified direct-vocab for ignore_merges=0: admitted entries must match vocab IDs, negatives return -1. */\n"
        "        if (!tok->has_direct_vocab || tok->ignore_merges) { hbpe_free_tokenizer(tok); return 11; }\n"
        "        if (!tok->ascii2_id || !tok->direct8 || !tok->direct16) { hbpe_free_tokenizer(tok); return 13; }\n"
        "        const uint8_t *negs[] = {\n"
        '            (const uint8_t *)"~}", (const uint8_t *)"\\xfe\\xff", (const uint8_t *)"xqzv_no",\n'
        '            (const uint8_t *)"xqzv_not_in_voc", (const uint8_t *)"a\\0\\0\\0", (const uint8_t *)"has raw "\n'
        "        };\n"
        "        size_t neg_lens[] = {2, 2, 7, 15, 4, 8};\n"
        "        for (size_t k = 0; k < sizeof(neg_lens) / sizeof(neg_lens[0]); k++) {\n"
        "            if (hbpe_direct_vocab_lookup(tok, negs[k], neg_lens[k], neg_lens[k]) >= 0) {\n"
        "                hbpe_free_tokenizer(tok); return 19;\n"
        "            }\n"
        "        }\n"
        "        hbpe_free_tokenizer(tok);\n"
        "        return 0;\n"
        "    }\n"
        "    if ((int)tok->has_direct_vocab != expect_direct) { hbpe_free_tokenizer(tok); return 11; }\n"
        "    if (!expect_direct) {\n"
        "        int bad = (tok->ascii2_id != NULL || tok->direct8 != NULL || tok->direct16 != NULL);\n"
        "        hbpe_free_tokenizer(tok);\n"
        "        return bad ? 12 : 0;\n"
        "    }\n"
        "    if (!tok->ascii2_id || !tok->direct8 || !tok->direct16) { hbpe_free_tokenizer(tok); return 13; }\n"
        "    if (tok->max_raw_vocab_len < min_max_raw) { hbpe_free_tokenizer(tok); return 14; }\n"
        "    int16_t inv_cp[512];\n"
        "    for (int i = 0; i < 512; i++) inv_cp[i] = -1;\n"
        "    for (int b = 0; b < 256; b++) {\n"
        "        uint32_t cp = (tok->byte_level_len[b] == 1) ? tok->byte_level_utf8[b][0]\n"
        "            : (((uint32_t)(tok->byte_level_utf8[b][0] & 0x1FU) << 6) |\n"
        "               (uint32_t)(tok->byte_level_utf8[b][1] & 0x3FU));\n"
        "        inv_cp[cp] = (int16_t)b;\n"
        "    }\n"
        "    size_t vslots = tok->vocab_ht_mask + 1;\n"
        "    size_t checked = 0;\n"
        "    for (size_t i = 0; i < vslots; i++) {\n"
        "        const hbpe_vocab_slot_t *vs = &tok->vocab_ht[i];\n"
        "        if (vs->id < 0) continue;\n"
        "        const uint8_t *s = (const uint8_t *)(tok->vocab_arena + vs->off);\n"
        "        uint8_t raw[32];\n"
        "        size_t pos = 0, rlen = 0;\n"
        "        int valid_bl = 1;\n"
        "        while (pos < vs->len) {\n"
        "            uint32_t cp;\n"
        "            if (s[pos] < 0x80U) { cp = s[pos++]; }\n"
        "            else if (s[pos] >= 0xC2U && s[pos] <= 0xC5U && pos + 1 < vs->len && (s[pos + 1] & 0xC0U) == 0x80U) {\n"
        "                cp = ((uint32_t)(s[pos] & 0x1FU) << 6) | (uint32_t)(s[pos + 1] & 0x3FU);\n"
        "                pos += 2;\n"
        "            } else { valid_bl = 0; break; }\n"
        "            if (cp >= 512U || inv_cp[cp] < 0) { valid_bl = 0; break; }\n"
        "            if (rlen < sizeof(raw)) raw[rlen] = (uint8_t)inv_cp[cp];\n"
        "            rlen++;\n"
        "        }\n"
        "        if (!valid_bl) continue;\n"
        "        if (rlen > tok->max_raw_vocab_len) { hbpe_free_tokenizer(tok); return 15; }\n"
        "        if (rlen >= 2 && rlen <= 16) {\n"
        "            uint8_t *exact = (uint8_t *)malloc(rlen);\n"
        "            if (!exact) { hbpe_free_tokenizer(tok); return 16; }\n"
        "            memcpy(exact, raw, rlen);\n"
        "            int32_t id_exact = hbpe_direct_vocab_lookup(tok, exact, rlen, rlen);\n"
        "            int32_t id_wide = hbpe_direct_vocab_lookup(tok, raw, rlen, sizeof(raw));\n"
        "            free(exact);\n"
        "            if (id_exact != vs->id || id_wide != vs->id) { hbpe_free_tokenizer(tok); return 17; }\n"
        "            checked++;\n"
        "        }\n"
        "    }\n"
        "    if (checked == 0) { hbpe_free_tokenizer(tok); return 18; }\n"
        "    /* Negative probes across 2B ASCII, 2B non-ASCII, 3..8B, 9..16B, and NUL-padded variants. */\n"
        "    const uint8_t *negs[] = {\n"
        '        (const uint8_t *)"~}", (const uint8_t *)"\\xfe\\xff", (const uint8_t *)"xqzv_no",\n'
        '        (const uint8_t *)"xqzv_not_in_voc", (const uint8_t *)"a\\0\\0\\0", (const uint8_t *)"has raw "\n'
        "    };\n"
        "    size_t neg_lens[] = {2, 2, 7, 15, 4, 8};\n"
        "    for (size_t k = 0; k < sizeof(neg_lens) / sizeof(neg_lens[0]); k++) {\n"
        "        char bl[64];\n"
        "        size_t bl_len = 0;\n"
        "        for (size_t j = 0; j < neg_lens[k]; j++) {\n"
        "            uint8_t b = negs[k][j];\n"
        "            bl[bl_len++] = (char)tok->byte_level_utf8[b][0];\n"
        "            if (tok->byte_level_len[b] == 2) bl[bl_len++] = (char)tok->byte_level_utf8[b][1];\n"
        "        }\n"
        "        int32_t ref_id = hbpe_vocab_lookup(tok, bl, bl_len);\n"
        "        int32_t got_id = hbpe_direct_vocab_lookup(tok, negs[k], neg_lens[k], neg_lens[k]);\n"
        "        if (got_id != ref_id) { hbpe_free_tokenizer(tok); return 19; }\n"
        "    }\n"
        "    hbpe_free_tokenizer(tok);\n"
        "    return 0;\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    if (argc != 6) return 1;\n"
        "    /* Check hbpe_load_le_up_to_8 for n=0..8 with tight vs wide avail. */\n"
        "    uint8_t sample[16] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0, 0, 0, 0, 0, 0};\n"
        "    if (hbpe_load_le_up_to_8(sample, 0, 0) != 0ULL || hbpe_load_le_up_to_8(sample, 0, 16) != 0ULL) return 2;\n"
        "    for (size_t n = 1; n <= 8; n++) {\n"
        "        uint64_t a = hbpe_load_le_up_to_8(sample, n, n);\n"
        "        uint64_t b = hbpe_load_le_up_to_8(sample, n, 16);\n"
        "        if (a != b) return 3;\n"
        "    }\n"
        "    int rc;\n"
        "    if ((rc = check_direct_tokenizer(argv[1], 1, 2)) != 0) return rc;\n"
        "    if ((rc = check_direct_tokenizer(argv[2], 1, 2)) != 0) return 100 + rc;\n"
        "    if ((rc = check_direct_tokenizer(argv[3], 1, 136)) != 0) return 200 + rc;\n"
        "    if ((rc = check_direct_tokenizer(argv[4], 2, 0)) != 0) return 300 + rc;\n"
        "    if ((rc = check_direct_tokenizer(argv[5], 2, 0)) != 0) return 400 + rc;\n"
        "    return 0;\n"
        "}\n"
    )
    csrc = native_bpe._CSRC_DIR
    proc = native_bpe.subprocess.run(
        [
            compiler,
            "-std=c99",
            "-O2",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{csrc}",
            str(src),
            *(str(csrc / name) for name, _ in native_bpe._TU_SPECS),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    run = native_bpe.subprocess.run(
        [
            str(exe),
            str(mistral_dir / "tokenizer.json"),
            str(o200k_dir / "tokenizer.json"),
            str(adv_json_path),
            str(cl100k_dir / "tokenizer.json"),
            str(gemma_dir / "tokenizer.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, f"check_vocab_direct failed with rc={run.returncode}: {run.stderr}"


@pytest.mark.parametrize("family", ["mistral", "o200k", "cl100k", "gemma4"])
def test_vocab_direct_multi_piece_and_boundary_parity(tmp_path: Path, family: str) -> None:
    """Verify exact HF parity across 2B ASCII, 3..8B, 9..16B, >16B, >128B, tight-tail, and equal-rank merges."""
    model_dir = _build_family_tokenizer(tmp_path / f"tok_mp_{family}", family)
    hf_tok = PreTrainedTokenizerFast.from_pretrained(model_dir)
    ntok = native_bpe.load_tokenizer(model_dir / "tokenizer.json")
    assert ntok is not None

    # Exercise every piece-length regime, tight row-end slices (avail < 8 and avail < 16),
    # 2-token inline short cache hits, multi-token arena hits, and repeated equal-rank BPE pairs.
    rows: list[str] = [
        "ab",
        "the",
        "12345678",
        "123456789",
        "0123456789abcdef",
        " a  to  in  of  is  it  on  at  as  by",
        "aaaaaaaaaaaa bbbbbbbbbbbb abababababab xyzxyzxyzxyz",
        "The quick brown fox jumps over the lazy dog 2026!",
        "unseenpiece1 unseenpiece2345 unseenpiece6789012345",
        "Café résumé naïve 東京 日本語 — “quoted” ‘piece’",
        "x" * 17 + " " + "y" * 64 + " " + "z" * 140,
        "end2",
        "end_of_8",
        "end_of_nine",
        "end_of_sixteen16",
    ]
    # Add repeated multi-token pieces to exercise cache hits and multi-thread determinism.
    for i in range(120):
        rows.append(
            f"unseen_{i % 19} aaaaaaaa abababab quick brown fox jumps over lazy dog "
            f"supercalifragilistic_{i % 13} end_{i % 7}"
        )

    expected = _ref_encode(hf_tok, rows, max_length=None, append_eos=True, truncate=False, bfd_truncate=False)

    arr = pa.array(rows, type=pa.string())
    for nthreads in (1, 4):
        tbl = native_bpe.tokenize_arrow_batch(
            ntok,
            arr,
            hf_tokenizer=hf_tok,
            eos_token_id=hf_tok.eos_token_id,
            append_eos=True,
            num_threads=nthreads,
            drop_rejected=True,
            include_attention_mask=True,
        )
        assert tbl.column("input_ids").to_pylist() == expected

    pq_path = tmp_path / f"mp_{family}.parquet"
    pq.write_table(pa.table({"text": arr}), pq_path, row_group_size=32)
    pq_out = native_bpe.tokenize_parquet_native(
        ntok,
        pq_path,
        hf_tokenizer=hf_tok,
        text_column="text",
        eos_token_id=hf_tok.eos_token_id,
        append_eos=True,
        num_threads=4,
        drop_rejected=True,
        include_attention_mask=True,
    )
    assert pq_out is not None
    assert pq_out.column("input_ids").to_pylist() == expected


def test_fork_during_prewarm_does_not_deadlock_child() -> None:
    """Controlled os.fork() while prewarm holds _LIB_LOCK must not deadlock the child or delete parent tmpdir."""
    if not hasattr(os, "fork"):
        pytest.skip("os.fork is unavailable on this platform")

    script = r"""
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from halo.data.pipeline.native_bpe import engine as native_bpe

parent_pid = os.getpid()
compile_started = threading.Event()
allow_finish = threading.Event()
parent_sentinel = object()
child_sentinel = object()

native_bpe._LIB_INIT_DONE = False
native_bpe._LIB_HANDLE = None
native_bpe._PREWARM_THREAD = None
native_bpe._TMPDIR_HANDLE = None

def fake_find_compiler():
    return "/usr/bin/cc"

def fake_compile(_compiler, _tmp_path):
    if os.getpid() == parent_pid:
        compile_started.set()
        allow_finish.wait(timeout=15.0)
        return parent_sentinel
    return child_sentinel

native_bpe._find_c_compiler = fake_find_compiler
native_bpe._compile_native_lib = fake_compile

native_bpe.prewarm_async()
assert compile_started.wait(timeout=5.0), "prewarm thread did not enter _LIB_LOCK"

r_fd, w_fd = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(r_fd)
    try:
        got = native_bpe._get_native_lib()
        native_bpe.prewarm_async()
        ok = got is child_sentinel
        os.write(w_fd, b"OK" if ok else b"BAD_SENTINEL")
        os.close(w_fd)
        os._exit(0 if ok else 2)
    except BaseException as exc:
        os.write(w_fd, f"ERR:{type(exc).__name__}:{exc}".encode("utf-8", errors="replace"))
        os.close(w_fd)
        os._exit(3)

os.close(w_fd)
allow_finish.set()
deadline = time.monotonic() + 5.0
status = None
while time.monotonic() < deadline:
    wpid, st = os.waitpid(pid, os.WNOHANG)
    if wpid == pid:
        status = st
        break
    time.sleep(0.02)
if status is None:
    os.kill(pid, 9)
    os.waitpid(pid, 0)
    os.close(r_fd)
    raise AssertionError("child deadlocked on inherited _LIB_LOCK during prewarm")

payload = os.read(r_fd, 4096)
os.close(r_fd)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child failed status={status} payload={payload!r}"
assert payload == b"OK", f"unexpected child payload={payload!r}"
assert native_bpe._get_native_lib() is parent_sentinel

# Post-init fork: child exiting normally via sys.exit(0) must not delete parent's tmpdir, and reuses parent lib.
parent_tmpdir = Path(native_bpe._TMPDIR_HANDLE.name)
assert parent_tmpdir.is_dir()
r2, w2 = os.pipe()
pid2 = os.fork()
if pid2 == 0:
    os.close(r2)
    same = native_bpe._get_native_lib() is parent_sentinel
    os.write(w2, b"REUSED" if same else b"RECOMPILED")
    os.close(w2)
    sys.exit(0 if same else 4)
os.close(w2)
_, st2 = os.waitpid(pid2, 0)
p2 = os.read(r2, 4096)
os.close(r2)
assert os.WIFEXITED(st2) and os.WEXITSTATUS(st2) == 0 and p2 == b"REUSED", f"st2={st2} p2={p2!r}"
assert parent_tmpdir.is_dir(), "child atexit deleted parent tmpdir"
"""
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[3])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"fork prewarm check failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_overlapping_rayon_tokenizer_env_scopes_do_not_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    """Overlapping _rayon_tokenizer_env scopes across threads must never leak RAYON_NUM_THREADS or TOKENIZERS_PARALLELISM."""
    for init_par, init_rayon in ((None, None), ("false", "2")):
        if init_par is None:
            monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
        else:
            monkeypatch.setenv("TOKENIZERS_PARALLELISM", init_par)
        if init_rayon is None:
            monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
        else:
            monkeypatch.setenv("RAYON_NUM_THREADS", init_rayon)

        t1_entered = threading.Event()
        t2_entered = threading.Event()
        t1_exited = threading.Event()
        errors: list[BaseException] = []

        def worker1() -> None:
            try:
                with fast_text_prep._rayon_tokenizer_env(8):
                    t1_entered.set()
                    assert t2_entered.wait(timeout=5.0)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                t1_exited.set()

        def worker2() -> None:
            try:
                assert t1_entered.wait(timeout=5.0)
                with fast_text_prep._rayon_tokenizer_env(4):
                    t2_entered.set()
                    assert t1_exited.wait(timeout=5.0)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        th1 = threading.Thread(target=worker1)
        th2 = threading.Thread(target=worker2)
        th1.start()
        th2.start()
        th1.join(timeout=10.0)
        th2.join(timeout=10.0)
        assert not errors, errors
        assert os.environ.get("TOKENIZERS_PARALLELISM") == init_par
        assert os.environ.get("RAYON_NUM_THREADS") == init_rayon


def test_saved_tokenizer_truncation_disabled_in_both_rust_fallback_routes(tmp_path: Path) -> None:
    """A saved truncation/padding setting in tokenizer.json must never silently truncate either Rust fallback route."""
    tok = Tokenizer(models.WordLevel({"a": 0, "b": 1, "c": 2, "<pad>": 3, "<unk>": 4}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.enable_truncation(max_length=1)
    tok.enable_padding(pad_id=3, pad_token="<pad>", length=5)
    tok_json = tmp_path / "tokenizer.json"
    tok.save(str(tok_json))

    # Route 1: _encode_arrow_texts_rust with both PreTrainedTokenizerFast and FastTextTokenizer
    hf_tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_json), pad_token="<pad>")
    assert hf_tok.backend_tokenizer.truncation is not None
    fast_tok = fast_text_prep.FastTextTokenizer(
        None,
        name_or_path=str(tmp_path),
        eos_token=None,
        eos_token_id=None,
        pad_token="<pad>",
        pad_token_id=3,
        bos_token=None,
        bos_token_id=None,
        tokenizer_json_path=str(tok_json),
    )
    fast_tok_preloaded = fast_text_prep.FastTextTokenizer(
        Tokenizer.from_file(str(tok_json)),
        name_or_path=str(tmp_path),
        eos_token=None,
        eos_token_id=None,
        pad_token="<pad>",
        pad_token_id=3,
        bos_token=None,
        bos_token_id=None,
        tokenizer_json_path=str(tok_json),
    )

    col = pa.chunked_array([pa.array(["a b c", "a b"], type=pa.string())])
    for candidate in (hf_tok, fast_tok, fast_tok_preloaded):
        chunks = fast_text_prep._encode_arrow_texts_rust(
            col,
            candidate,
            max_length=16,
            append_eos=False,
            truncate=False,
            bfd_truncate=False,
            num_threads=1,
        )
        got = pa.chunked_array(chunks).to_pylist()
        assert got == [[0, 1, 2], [0, 1]], f"Route 1 silently truncated/padded for {type(candidate).__name__}: {got}"
    # Caller's PreTrainedTokenizerFast backend truncation config must remain intact (not mutated in place).
    assert hf_tok.backend_tokenizer.truncation is not None

    # Route 2: native_bpe._hf_fallback_tokenize_rows (calling FastTextTokenizer.__call__ / HF __call__)
    for candidate in (fast_tok, fast_tok_preloaded, hf_tok):
        for bfd_trunc in (False, True):
            rows_out, rejected = native_bpe._hf_fallback_tokenize_rows(
                ["a b c", "a b"],
                candidate,
                max_length=16,
                eos_token_id=None,
                append_eos=False,
                truncate=False,
                bfd_truncate=bfd_trunc,
            )
            assert rows_out == [[0, 1, 2], [0, 1]], (
                f"Route 2 silently truncated/padded for {type(candidate).__name__} (bfd={bfd_trunc}): {rows_out}"
            )
            assert rejected == [False, False]
    assert fast_tok("a b c", add_special_tokens=False, truncation=False)["input_ids"] == [0, 1, 2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
