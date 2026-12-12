"""Unit, parity, and C99 safety tests for Parquet streaming Arrow IPC, in-scatter frees, LPT/tail split, and K-shard I/O."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, load_from_disk
from datasets.fingerprint import generate_random_fingerprint
from datasets.table import InMemoryTable
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from halo.data.pipeline import fast_text_prep
from halo.data.pipeline.native_bpe import engine as native_bpe
from halo.data.preprocessed.metadata import PreprocessingConfig
from scripts.benchmarks.reference.preparation import digest_rows

_MISTRAL_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _make_packed_dataset(num_rows: int = 1031, *, large_list: bool = False, multi_chunk: bool = False) -> Dataset:
    rng = np.random.default_rng(2026)
    lengths = rng.integers(8, 65, size=num_rows, dtype=np.int32)
    offsets = np.zeros(num_rows + 1, dtype=np.int64 if large_list else np.int32)
    np.cumsum(lengths, out=offsets[1:])
    total_vals = int(offsets[-1])
    vals = (np.arange(total_vals, dtype=np.int32) * 37 + 11) % 32768

    list_cls = pa.LargeListArray if large_list else pa.ListArray
    ids_arr = list_cls.from_arrays(pa.array(offsets), pa.array(vals, type=pa.int32()))

    seq_lens_rows = [[int(n // 2), int(n - n // 2)] for n in lengths.tolist()]
    seq_type = pa.large_list(pa.int64()) if large_list else pa.list_(pa.int64())
    seq_arr = pa.array(seq_lens_rows, type=seq_type)

    table = pa.table({"input_ids": ids_arr, "seq_lengths": seq_arr})
    if multi_chunk and num_rows > 10:
        table = pa.concat_tables([table.slice(0, num_rows // 3), table.slice(num_rows // 3)])
    return Dataset(InMemoryTable(table), fingerprint=generate_random_fingerprint())


def test_kshard_arrow_write_matches_single_file_and_digest_rows(tmp_path: Path) -> None:
    ds = _make_packed_dataset(num_rows=1031)
    stock_dir = tmp_path / "stock_save_to_disk"
    DatasetDict({"train": ds}).save_to_disk(str(stock_dir))
    stock_loaded = load_from_disk(str(stock_dir))["train"]
    expected_digest = digest_rows(stock_loaded, ["input_ids", "seq_lengths"])

    single_bytes: int | None = None
    for k in (1, 2, 4, 8):
        out_dir = tmp_path / f"fast_k{k}"
        fast_text_prep.write_arrow_dataset_dict_fast({"train": ds}, str(out_dir), num_shards=k)

        dd_meta = json.loads((out_dir / "dataset_dict.json").read_text(encoding="utf-8"))
        assert dd_meta == {"splits": ["train"]}

        split_dir = out_dir / "train"
        state = json.loads((split_dir / "state.json").read_text(encoding="utf-8"))
        expected_names = [f"data-{i:05d}-of-{k:05d}.arrow" for i in range(k)]
        assert state["_data_files"] == [{"filename": name} for name in expected_names]
        assert state["_fingerprint"] == ds._fingerprint

        shard_sizes = [os.path.getsize(split_dir / name) for name in expected_names]
        assert all(sz > 0 for sz in shard_sizes)
        total_bytes = sum(shard_sizes)
        if single_bytes is None:
            single_bytes = total_bytes
        else:
            # Slicing ListArray must truncate child buffers rather than duplicating the full array per shard.
            assert total_bytes < single_bytes + k * 65536

        loaded = load_from_disk(str(out_dir))["train"]
        got_digest = digest_rows(loaded, ["input_ids", "seq_lengths"])
        assert got_digest == expected_digest
        assert loaded["input_ids"] == stock_loaded["input_ids"]
        assert loaded["seq_lengths"] == stock_loaded["seq_lengths"]

    # Mutant kill check: mutating a single token ID must change content_sha256.
    mutated_ids = [list(row) for row in stock_loaded["input_ids"]]
    mutated_ids[0][0] ^= 1
    mutated_ds = Dataset(
        InMemoryTable(
            pa.table(
                {
                    "input_ids": pa.array(mutated_ids, type=pa.list_(pa.int32())),
                    "seq_lengths": pa.array(stock_loaded["seq_lengths"], type=pa.list_(pa.int64())),
                }
            )
        ),
        fingerprint=generate_random_fingerprint(),
    )
    assert digest_rows(mutated_ds, ["input_ids", "seq_lengths"])["content_sha256"] != expected_digest["content_sha256"]


def test_kshard_arrow_write_edge_cases_and_auto_shard_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Invalid num_shards raises ValueError even for empty/tiny datasets.
    tiny = _make_packed_dataset(num_rows=1)
    with pytest.raises(ValueError, match="num_shards"):
        fast_text_prep.write_arrow_dataset_dict_fast({"train": tiny}, str(tmp_path / "bad0"), num_shards=0)
    with pytest.raises(ValueError, match="num_shards"):
        fast_text_prep.write_arrow_dataset_dict_fast({"train": tiny}, str(tmp_path / "bad_neg"), num_shards=-2)

    # 2. Empty table writes a single empty Arrow shard and loads back cleanly with exact schema.
    empty_table = pa.table(
        {
            "input_ids": pa.array([], type=pa.list_(pa.int32())),
            "seq_lengths": pa.array([], type=pa.list_(pa.int64())),
        }
    )
    empty_ds = Dataset(InMemoryTable(empty_table), fingerprint=generate_random_fingerprint())
    empty_dir = tmp_path / "empty"
    fast_text_prep.write_arrow_dataset_dict_fast({"train": empty_ds}, str(empty_dir), num_shards=8)
    empty_state = json.loads((empty_dir / "train" / "state.json").read_text(encoding="utf-8"))
    assert empty_state["_data_files"] == [{"filename": "data-00000-of-00001.arrow"}]
    loaded_empty = load_from_disk(str(empty_dir))["train"]
    assert len(loaded_empty) == 0
    assert loaded_empty.column_names == ["input_ids", "seq_lengths"]

    # 3. num_shards > num_rows clamps to num_rows so zero empty shards are created.
    three = _make_packed_dataset(num_rows=3)
    three_dir = tmp_path / "three"
    fast_text_prep.write_arrow_dataset_dict_fast({"train": three}, str(three_dir), num_shards=8)
    three_state = json.loads((three_dir / "train" / "state.json").read_text(encoding="utf-8"))
    assert len(three_state["_data_files"]) == 3
    loaded_three = load_from_disk(str(three_dir))["train"]
    assert loaded_three["input_ids"] == three["input_ids"]
    assert loaded_three["seq_lengths"] == three["seq_lengths"]

    # 4. LargeListArray + multi-chunk Table round-trips with byte-identical digest across K=4 shards.
    large_multi = _make_packed_dataset(num_rows=257, large_list=True, multi_chunk=True)
    lm_dir = tmp_path / "large_multi"
    fast_text_prep.write_arrow_dataset_dict_fast({"train": large_multi}, str(lm_dir), num_shards=4)
    loaded_lm = load_from_disk(str(lm_dir))["train"]
    assert digest_rows(loaded_lm, ["input_ids", "seq_lengths"]) == digest_rows(
        large_multi, ["input_ids", "seq_lengths"]
    )

    # 5. Auto shard selection uses 1 shard below threshold and K shards above threshold, per split.
    big_split = _make_packed_dataset(num_rows=400)
    small_split = _make_packed_dataset(num_rows=20)
    small_bytes = small_split.data.table.nbytes
    big_bytes = big_split.data.table.nbytes
    assert big_bytes > small_bytes * 4

    monkeypatch.setattr(fast_text_prep, "_MIN_PARALLEL_WRITE_BYTES", small_bytes + 1)
    monkeypatch.setattr(fast_text_prep, "_TARGET_WRITE_SHARD_BYTES", max(1, big_bytes // 4))
    monkeypatch.setattr(fast_text_prep, "resolve_map_num_proc", lambda _cfg=None: 16)

    auto_dir = tmp_path / "auto_multi_split"
    fast_text_prep.write_arrow_dataset_dict_fast({"train": big_split, "test": small_split}, str(auto_dir))
    train_state = json.loads((auto_dir / "train" / "state.json").read_text(encoding="utf-8"))
    test_state = json.loads((auto_dir / "test" / "state.json").read_text(encoding="utf-8"))
    assert len(train_state["_data_files"]) == 4
    assert len(test_state["_data_files"]) == 1

    loaded_dd = load_from_disk(str(auto_dir))
    assert digest_rows(loaded_dd["train"], ["input_ids", "seq_lengths"]) == digest_rows(
        big_split, ["input_ids", "seq_lengths"]
    )
    assert digest_rows(loaded_dd["test"], ["input_ids", "seq_lengths"]) == digest_rows(
        small_split, ["input_ids", "seq_lengths"]
    )

    # 6. Indexed dataset falls back cleanly to DatasetDict.save_to_disk.
    indexed = big_split.select(range(10))
    idx_dir = tmp_path / "indexed_fallback"
    fast_text_prep.write_arrow_dataset_dict_fast({"train": indexed}, str(idx_dir))
    assert load_from_disk(str(idx_dir))["train"]["input_ids"] == indexed["input_ids"]


def test_parquet_in_scatter_free_tail_split_and_lazy_dict_c99_safety(tmp_path: Path) -> None:
    compiler = native_bpe._find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")

    # 1. Strict -std=c99 -Wall -Wextra -Werror compile & link of all 8 TUs.
    strict_dir = tmp_path / "strict_lib"
    strict_dir.mkdir()
    lib = native_bpe._compile_native_lib(compiler, strict_dir, werror=True)
    assert lib is not None

    # 2. Build synthetic Mistral-like tokenizer with complex <lstrip> fallback token + clean & fallback Parquets
    #    with 500 rows/page (> PQ_TAIL_SLICE_ROWS=128) to exercise tail-split, lazy dict decode, and in-scatter frees.
    corpus = [
        "The quick brown fox jumps over the lazy dog. Testing in-scatter frees and tail slicing!",
        "Numbers 12345 999999 and UPPER lower CamelCase across dictionary and plain pages.",
        "Second paragraph with spaces and punctuation!!! --- /// hello world.",
    ]
    tok = Tokenizer(models.BPE(ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(_MISTRAL_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<eos>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus, trainer)
    tok.add_tokens([AddedToken("<lstrip>", lstrip=True, special=True)])
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    clean_rows = [
        f"The quick brown fox jumps over row {i} with tokens 12345." if (i % 19 != 0) else "" for i in range(2000)
    ]
    pq_clean = tmp_path / "clean.parquet"
    pq.write_table(
        pa.table({"text": pa.array(clean_rows, type=pa.string())}), pq_clean, row_group_size=500, use_dictionary=False
    )

    fb_rows: list[str | None] = []
    for i in range(2000):
        if i % 37 == 0:
            fb_rows.append(None)
        elif i % 29 == 0:
            fb_rows.append("")
        elif i % 23 == 0:
            fb_rows.append(f"before   <lstrip> after row {i}")
        else:
            fb_rows.append(f"The quick brown fox jumps over row {i} with words.")
    pq_fb = tmp_path / "fb.parquet"
    pq.write_table(
        pa.table({"text": pa.array(fb_rows, type=pa.string())}), pq_fb, row_group_size=500, use_dictionary=True
    )

    def _chunk_meta(pq_path: Path) -> tuple[str, str, int, int, int]:
        pf = pq.ParquetFile(pq_path)
        meta = pf.metadata
        offs, sizes = [], []
        for rg in range(meta.num_row_groups):
            col = meta.row_group(rg).column(0)
            off = col.dictionary_page_offset if col.dictionary_page_offset is not None else col.data_page_offset
            offs.append(str(int(off)))
            sizes.append(str(int(col.total_compressed_size)))
        return (
            ",".join(offs),
            ",".join(sizes),
            meta.num_row_groups,
            meta.num_rows,
            pf.schema.column(0).max_definition_level,
        )

    offs_c, sizes_c, nrg_c, rows_c, mdef_c = _chunk_meta(pq_clean)
    offs_f, sizes_f, nrg_f, rows_f, mdef_f = _chunk_meta(pq_fb)

    harness_c = tmp_path / "test_pq_scatter_free.c"
    harness_c.write_text(
        "#define _POSIX_C_SOURCE 200809L\n"
        "#include <assert.h>\n"
        "#include <pthread.h>\n"
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        "static int g_fail_enable = 0;\n"
        "static int g_fail_after = -1;\n"
        "static int g_spawn_calls = 0;\n"
        "static int fake_pthread_create(\n"
        "    pthread_t *thread, const pthread_attr_t *attr, void *(*fn)(void *), void *arg\n"
        ") {\n"
        "    if (g_fail_enable) {\n"
        "        int cur = g_spawn_calls++;\n"
        "        if (cur >= g_fail_after) return 11;\n"
        "    }\n"
        "    return pthread_create(thread, attr, fn, arg);\n"
        "}\n"
        "#define pthread_create fake_pthread_create\n"
        '#include "hbpe_parquet.c"\n'
        "#undef pthread_create\n"
        "static void parse_i64_csv(const char *s, int64_t *out, int n) {\n"
        "    const char *p = s;\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        char *end = NULL;\n"
        "        out[i] = strtoll(p, &end, 10);\n"
        "        p = (*end == ',') ? end + 1 : end;\n"
        "    }\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    assert(argc == 14);\n"
        "    uint8_t s1[4352], s2[36864];\n"
        "    memset(s1, 0, sizeof(s1)); memset(s2, 0, sizeof(s2));\n"
        "    assert(hbpe_init_unicode_lut(s1, sizeof(s1), s2, sizeof(s2)) == 1);\n"
        "    char err[256] = {0};\n"
        "    hbpe_tokenizer_t *tok = hbpe_load_tokenizer(argv[1], 4, err, sizeof(err));\n"
        "    assert(tok != NULL);\n"
        "    int nrg_c = atoi(argv[3]); int64_t rows_c = atoll(argv[4]); int mdef_c = atoi(argv[5]);\n"
        "    int64_t *offs_c = calloc((size_t)nrg_c, sizeof(int64_t));\n"
        "    int64_t *sizes_c = calloc((size_t)nrg_c, sizeof(int64_t));\n"
        "    uint8_t *comps_c = calloc((size_t)nrg_c, sizeof(uint8_t));\n"
        "    parse_i64_csv(argv[6], offs_c, nrg_c); parse_i64_csv(argv[7], sizes_c, nrg_c);\n"
        "    for (int i = 0; i < nrg_c; i++) comps_c[i] = 1;\n"
        "    int nrg_f = atoi(argv[9]); int64_t rows_f = atoll(argv[10]); int mdef_f = atoi(argv[11]);\n"
        "    int64_t *offs_f = calloc((size_t)nrg_f, sizeof(int64_t));\n"
        "    int64_t *sizes_f = calloc((size_t)nrg_f, sizeof(int64_t));\n"
        "    uint8_t *comps_f = calloc((size_t)nrg_f, sizeof(uint8_t));\n"
        "    parse_i64_csv(argv[12], offs_f, nrg_f); parse_i64_csv(argv[13], sizes_f, nrg_f);\n"
        "    for (int i = 0; i < nrg_f; i++) comps_f[i] = 1;\n"
        "    /* Unpacked parity across thread counts 1, 4, 8 */\n"
        "    hbpe_tok_result_t *ref_t = hbpe_tokenize_parquet(\n"
        "        tok, argv[2], offs_c, sizes_c, comps_c, nrg_c, rows_c, mdef_c, 64, 0, 0, 1, 1\n"
        "    );\n"
        "    assert(ref_t && ref_t->err == 0 && ref_t->total_tokens > 0);\n"
        "    int nts[] = {2, 4, 8};\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        hbpe_tok_result_t *r = hbpe_tokenize_parquet(\n"
        "            tok, argv[2], offs_c, sizes_c, comps_c, nrg_c, rows_c, mdef_c, 64, 0, 0, nts[i], 1\n"
        "        );\n"
        "        assert(r && r->err == 0 && r->total_tokens == ref_t->total_tokens);\n"
        "        assert(memcmp(r->flat_ids, ref_t->flat_ids, (size_t)r->total_tokens * sizeof(int32_t)) == 0);\n"
        "        hbpe_free_tok_result(r, 1);\n"
        "    }\n"
        "    hbpe_free_tok_result(ref_t, 1);\n"
        "    /* BFD zero-fallback parity with batch_size mismatches (p_threads < p1->num_threads and >) */\n"
        "    int64_t bss[] = {250, 1000, 2000};\n"
        "    for (int b = 0; b < 3; b++) {\n"
        "        hbpe_pack_result_t *rp = NULL; hbpe_pq_pending_t *pe = NULL; int64_t ol = 0, fl = 0;\n"
        "        assert(hbpe_tokenize_parquet_bfd(\n"
        "            tok, argv[2], offs_c, sizes_c, comps_c, nrg_c, rows_c, mdef_c, 64, 0, bss[b], 1,\n"
        "            &rp, &pe, &ol, &fl) == 0 && rp && !pe);\n"
        "        for (int i = 0; i < 3; i++) {\n"
        "            hbpe_pack_result_t *p = NULL; hbpe_pq_pending_t *p2 = NULL; int64_t ol2 = 0, fl2 = 0;\n"
        "            assert(hbpe_tokenize_parquet_bfd(\n"
        "                tok, argv[2], offs_c, sizes_c, comps_c, nrg_c, rows_c, mdef_c, 64, 0, bss[b], nts[i],\n"
        "                &p, &p2, &ol2, &fl2) == 0 && p && !p2);\n"
        "            assert(p->total_tokens == rp->total_tokens && p->num_bins == rp->num_bins);\n"
        "            assert(memcmp(p->flat_ids, rp->flat_ids, (size_t)p->total_tokens * sizeof(int32_t)) == 0);\n"
        "            assert(memcmp(p->flat_seq_lengths, rp->flat_seq_lengths, (size_t)p->total_pieces * sizeof(int64_t)) == 0);\n"
        "            hbpe_free_pack_result(p, 1);\n"
        "        }\n"
        "        hbpe_free_pack_result(rp, 1);\n"
        "    }\n"
        "    /* BFD with-fallback + direct proof that in-scatter frees NULL every thread_vecs[t].buf */\n"
        "    hbpe_pack_result_t *p_fb = NULL; hbpe_pq_pending_t *pend = NULL; int64_t ol = 0, fl = 0;\n"
        "    assert(hbpe_tokenize_parquet_bfd(\n"
        "        tok, argv[8], offs_f, sizes_f, comps_f, nrg_f, rows_f, mdef_f, 64, 0, 500, 8,\n"
        "        &p_fb, &pend, &ol, &fl) == 0 && !p_fb && pend && pend->num_fallback > 0);\n"
        "    pq_ctx_t *p1 = (pq_ctx_t *)pend->internal_ctx;\n"
        "    for (int t = 0; t < p1->num_threads; t++) assert(p1->thread_vecs[t].buf != NULL);\n"
        "    int64_t n_fb = pend->num_fallback;\n"
        "    int64_t *fb_offs = calloc((size_t)(n_fb + 1), sizeof(int64_t));\n"
        "    int32_t *fb_ids = calloc((size_t)(n_fb * 2), sizeof(int32_t));\n"
        "    uint8_t *fb_rej = calloc((size_t)n_fb, sizeof(uint8_t));\n"
        "    for (int64_t i = 0; i < n_fb; i++) { fb_offs[i] = i * 2; fb_ids[i * 2] = 7; fb_ids[i * 2 + 1] = 0; }\n"
        "    fb_offs[n_fb] = n_fb * 2;\n"
        "    int64_t fl_fb = 0;\n"
        "    hbpe_pack_result_t *res = hbpe_finish_parquet_bfd_with_fb(\n"
        "        pend, fb_offs, fb_ids, fb_rej, n_fb, 64, 500, 8, &fl_fb);\n"
        "    assert(res && res->err == 0 && fl_fb > 0);\n"
        "    assert(p1->vecs_freed == 1);\n"
        "    for (int t = 0; t < p1->num_threads; t++) assert(p1->thread_vecs[t].buf == NULL);\n"
        "    hbpe_pack_result_t *res2 = hbpe_finish_parquet_bfd_with_fb(\n"
        "        pend, fb_offs, fb_ids, fb_rej, n_fb, 64, 500, 8, &fl_fb);\n"
        "    assert(res2 && res2->err == 10);\n"
        "    hbpe_free_pack_result(res2, 1);\n"
        "    hbpe_free_pack_result(res, 1);\n"
        "    hbpe_free_pq_pending(pend);\n"
        "    free(fb_offs); free(fb_ids); free(fb_rej);\n"
        "    /* Partial pthread_create failure injection across cut points 0..20 (zero deadlock / double-free) */\n"
        "    for (int cut = 0; cut <= 20; cut++) {\n"
        "        g_spawn_calls = 0; g_fail_after = cut; g_fail_enable = 1;\n"
        "        hbpe_tok_result_t *r = hbpe_tokenize_parquet(\n"
        "            tok, argv[2], offs_c, sizes_c, comps_c, nrg_c, rows_c, mdef_c, 64, 0, 0, 8, 1);\n"
        "        g_fail_enable = 0;\n"
        "        if (r) hbpe_free_tok_result(r, 1);\n"
        "        g_spawn_calls = 0; g_fail_after = cut; g_fail_enable = 1;\n"
        "        hbpe_pack_result_t *bp = NULL; hbpe_pq_pending_t *bpe = NULL; int64_t bol = 0, bfl = 0;\n"
        "        (void)hbpe_tokenize_parquet_bfd(\n"
        "            tok, argv[2], offs_c, sizes_c, comps_c, nrg_c, rows_c, mdef_c, 64, 0, 500, 8,\n"
        "            &bp, &bpe, &bol, &bfl);\n"
        "        g_fail_enable = 0;\n"
        "        if (bp) hbpe_free_pack_result(bp, 1);\n"
        "        if (bpe) hbpe_free_pq_pending(bpe);\n"
        "    }\n"
        "    hbpe_free_tokenizer(tok);\n"
        "    free(offs_c); free(sizes_c); free(comps_c);\n"
        "    free(offs_f); free(sizes_f); free(comps_f);\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )

    base_tus = [p.name for p in sorted(native_bpe._CSRC_DIR.glob("*.c")) if p.name != "hbpe_parquet.c"]
    exe = tmp_path / "test_pq_scatter_free"
    proc = subprocess.run(
        [
            compiler,
            "-std=c99",
            "-O1",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{native_bpe._CSRC_DIR}",
            str(harness_c),
            *[str(native_bpe._CSRC_DIR / f) for f in base_tus],
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run(
        [
            str(exe),
            str(tok_path),
            str(pq_clean),
            str(nrg_c),
            str(rows_c),
            str(mdef_c),
            offs_c,
            sizes_c,
            str(pq_fb),
            str(nrg_f),
            str(rows_f),
            str(mdef_f),
            offs_f,
            sizes_f,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr


def test_parquet_zero_flat_ids_streaming_arrow_write_parity_and_prewritten_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not native_bpe.is_native_available():
        assert native_bpe._find_c_compiler() is None, "native_bpe failed to load with a C compiler present"
        pytest.skip("C99 compiler required for native_bpe streaming write test")

    corpus = [
        "The quick brown fox jumps over the lazy dog. Testing direct C streaming Arrow IPC!",
        "Numbers 12345 999999 and UPPER lower CamelCase across dictionary and plain pages.",
        "Second paragraph with spaces and punctuation!!! --- /// hello world.",
    ]
    tok = Tokenizer(models.BPE(ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(_MISTRAL_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<eos>", "<pad>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train_from_iterator(corpus, trainer)
    tok.add_tokens([AddedToken("<lstrip>", lstrip=True, special=True)])
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    tok_path = tok_dir / "tokenizer.json"
    tok.save(str(tok_path))

    ntok = native_bpe.load_tokenizer(tok_path)
    assert ntok is not None
    ft_tok = fast_text_prep.FastTextTokenizer(
        tok,
        name_or_path=str(tok_dir),
        eos_token="<eos>",
        eos_token_id=tok.token_to_id("<eos>"),
        pad_token="<pad>",
        pad_token_id=tok.token_to_id("<pad>"),
        bos_token=None,
        bos_token_id=None,
        native_tok=ntok,
        tokenizer_json_path=str(tok_path),
    )

    clean_rows = [
        f"The quick brown fox jumps over row {i} with tokens 12345." if (i % 19 != 0) else "" for i in range(1500)
    ]
    fb_rows: list[str | None] = [
        None
        if (i % 37 == 0)
        else ""
        if (i % 29 == 0)
        else f"before   <lstrip> after row {i}"
        if (i % 23 == 0)
        else f"The quick brown fox jumps over row {i} with words."
        for i in range(1500)
    ]

    for label, rows, use_dict in (("clean", clean_rows, False), ("with_fb", fb_rows, True)):
        pq_path = tmp_path / f"{label}.parquet"
        pq.write_table(
            pa.table({"text": pa.array(rows, type=pa.string())}), pq_path, row_group_size=500, use_dictionary=use_dict
        )
        cfg = PreprocessingConfig(
            model_name_or_path=str(tok_dir),
            mode="text",
            pack_sequences=True,
            packing_strategy="bfd",
            max_length=64,
            num_proc=4,
        )

        # Reference via in-memory native BFD + standard fast Arrow writer.
        ref_in = fast_text_prep.read_local_parquet_as_dataset_dict(str(pq_path))
        assert ref_in is not None
        ref_splits = fast_text_prep.prepare_text_splits_fast({"train": ref_in["train"]}, ft_tok, cfg)
        ref_dir = tmp_path / f"ref_{label}"
        fast_text_prep.write_arrow_dataset_dict_fast(ref_splits, str(ref_dir))
        ref_ds = load_from_disk(str(ref_dir))["train"]
        ref_digest = digest_rows(ref_ds, ["input_ids", "seq_lengths"])

        # Direct zero-flat_ids streaming Arrow IPC write via stream_output_dir_hint.
        stream_in = fast_text_prep.read_local_parquet_as_dataset_dict(str(pq_path))
        assert stream_in is not None
        stream_dir = tmp_path / f"stream_{label}"
        with fast_text_prep.stream_output_dir_hint(str(stream_dir)):
            stream_splits = fast_text_prep.prepare_text_splits_fast({"train": stream_in["train"]}, ft_tok, cfg)

        prewritten = stream_splits["train"]
        assert fast_text_prep._is_unmaterialized_prewritten_arrow(prewritten) is True
        assert len(prewritten) == len(ref_ds)
        assert prewritten.column_names == ["input_ids", "seq_lengths"]
        assert fast_text_prep._is_unmaterialized_prewritten_arrow(prewritten) is True

        # write_arrow_dataset_dict_fast passes through without re-writing shard files.
        orig_write_shard = fast_text_prep._write_arrow_shard
        rewrite_calls = 0

        def _count_rewrite(*args, **kwargs):
            nonlocal rewrite_calls
            rewrite_calls += 1
            return orig_write_shard(*args, **kwargs)

        monkeypatch.setattr(fast_text_prep, "_write_arrow_shard", _count_rewrite)
        fast_text_prep.write_arrow_dataset_dict_fast(stream_splits, str(stream_dir))
        assert rewrite_calls == 0
        assert fast_text_prep._is_unmaterialized_prewritten_arrow(prewritten) is True

        loaded = load_from_disk(str(stream_dir))["train"]
        assert digest_rows(loaded, ["input_ids", "seq_lengths"]) == ref_digest
        assert loaded["input_ids"] == ref_ds["input_ids"]
        assert loaded["seq_lengths"] == ref_ds["seq_lengths"]

        # Writing to a different directory materializes and writes cleanly.
        alt_dir = tmp_path / f"alt_{label}"
        fast_text_prep.write_arrow_dataset_dict_fast(stream_splits, str(alt_dir), num_shards=2)
        assert rewrite_calls == 2
        assert digest_rows(load_from_disk(str(alt_dir))["train"], ["input_ids", "seq_lengths"]) == ref_digest
        monkeypatch.setattr(fast_text_prep, "_write_arrow_shard", orig_write_shard)

    # Regression: mixed (prewritten train at output_dir/train, disk-backed & indexed test) must not crash with
    # PermissionError, and same-dir explicit num_shards re-shard must swap cleanly without stale shards or SIGBUS.
    pq_mixed = tmp_path / "mixed.parquet"
    pq.write_table(pa.table({"text": pa.array(clean_rows, type=pa.string())}), pq_mixed, row_group_size=500)
    cfg_mixed = PreprocessingConfig(
        model_name_or_path=str(tok_dir),
        mode="text",
        pack_sequences=True,
        packing_strategy="bfd",
        max_length=64,
        num_proc=4,
    )
    mixed_dir = tmp_path / "mixed_out"
    mixed_in = fast_text_prep.read_local_parquet_as_dataset_dict(str(pq_mixed))
    assert mixed_in is not None
    with fast_text_prep.stream_output_dir_hint(str(mixed_dir)):
        mixed_train = fast_text_prep.prepare_text_splits_fast({"train": mixed_in["train"]}, ft_tok, cfg_mixed)["train"]
    assert fast_text_prep._is_unmaterialized_prewritten_arrow(mixed_train) is True

    # Create a genuinely disk-backed MemoryMappedTable test split (different dir) + indexed variant.
    test_src_dir = tmp_path / "disk_test_src"
    test_in_mem = _make_packed_dataset(num_rows=41)
    test_in_mem.save_to_disk(str(test_src_dir))
    disk_test = load_from_disk(str(test_src_dir))
    indexed_test = test_in_mem.select(range(17))
    expected_train_digest = digest_rows(load_from_disk(str(mixed_dir / "train")), ["input_ids", "seq_lengths"])
    expected_test_digest = digest_rows(disk_test, ["input_ids", "seq_lengths"])

    fast_text_prep.write_arrow_dataset_dict_fast({"train": mixed_train, "test": disk_test}, str(mixed_dir))
    reloaded_mixed = load_from_disk(str(mixed_dir))
    assert digest_rows(reloaded_mixed["train"], ["input_ids", "seq_lengths"]) == expected_train_digest
    assert digest_rows(reloaded_mixed["test"], ["input_ids", "seq_lengths"]) == expected_test_digest

    # Indexed test alongside prewritten train in the same output_dir also succeeds without PermissionError.
    fast_text_prep.write_arrow_dataset_dict_fast({"train": mixed_train, "test": indexed_test}, str(mixed_dir))
    reloaded_idx = load_from_disk(str(mixed_dir))
    assert digest_rows(reloaded_idx["train"], ["input_ids", "seq_lengths"]) == expected_train_digest
    assert reloaded_idx["test"]["input_ids"] == indexed_test["input_ids"]

    # Same-dir explicit num_shards re-shard replaces stale shards atomically without truncating a live mmap.
    fast_text_prep.write_arrow_dataset_dict_fast({"train": mixed_train}, str(mixed_dir), num_shards=3)
    train_arrows = sorted(p.name for p in (mixed_dir / "train").glob("*.arrow"))
    assert train_arrows == [
        "data-00000-of-00003.arrow",
        "data-00001-of-00003.arrow",
        "data-00002-of-00003.arrow",
    ]
    assert digest_rows(load_from_disk(str(mixed_dir))["train"], ["input_ids", "seq_lengths"]) == expected_train_digest
    # Re-sharding a second time (3 -> 2) after materialization also succeeds with zero stale files.
    fast_text_prep.write_arrow_dataset_dict_fast({"train": mixed_train}, str(mixed_dir), num_shards=2)
    train_arrows_2 = sorted(p.name for p in (mixed_dir / "train").glob("*.arrow"))
    assert train_arrows_2 == [
        "data-00000-of-00002.arrow",
        "data-00001-of-00002.arrow",
    ]
    assert digest_rows(load_from_disk(str(mixed_dir))["train"], ["input_ids", "seq_lengths"]) == expected_train_digest


def test_parquet_streaming_write_c99_fork_safety_and_error_paths(tmp_path: Path) -> None:
    compiler = native_bpe._find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")

    corpus = [
        "The quick brown fox jumps over the lazy dog. Testing fork safety and write errors!",
        "Numbers 12345 999999 and UPPER lower CamelCase across pages.",
    ]
    tok = Tokenizer(models.BPE(ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(_MISTRAL_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=350, special_tokens=["<eos>", "<pad>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train_from_iterator(corpus, trainer)
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    pq_path = tmp_path / "sample.parquet"
    rows = [f"The quick brown fox jumps over row {i} with tokens 12345." for i in range(1200)]
    pq.write_table(pa.table({"text": pa.array(rows, type=pa.string())}), pq_path, row_group_size=400)
    pf = pq.ParquetFile(pq_path)
    offs = ",".join(
        str(
            int(
                pf.metadata.row_group(rg).column(0).dictionary_page_offset
                if pf.metadata.row_group(rg).column(0).dictionary_page_offset is not None
                else pf.metadata.row_group(rg).column(0).data_page_offset
            )
        )
        for rg in range(pf.metadata.num_row_groups)
    )
    sizes = ",".join(
        str(int(pf.metadata.row_group(rg).column(0).total_compressed_size)) for rg in range(pf.metadata.num_row_groups)
    )
    schema_msg, _ = fast_text_prep._packed_arrow_schema_and_info()
    schema_path = tmp_path / "schema.bin"
    schema_path.write_bytes(schema_msg)
    out_dir = tmp_path / "stream_out"
    out_dir.mkdir()

    src = tmp_path / "test_stream_fork.c"
    src.write_text(
        "#define _POSIX_C_SOURCE 200809L\n"
        "#include <assert.h>\n"
        "#include <pthread.h>\n"
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        "#include <sys/wait.h>\n"
        "#include <unistd.h>\n"
        "static int g_fail_enable = 0, g_fail_after = -1, g_spawn_calls = 0;\n"
        "static int fake_pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg) {\n"
        "    if (g_fail_enable && g_spawn_calls++ >= g_fail_after) return 11;\n"
        "    return pthread_create(t, a, fn, arg);\n"
        "}\n"
        "#define pthread_create fake_pthread_create\n"
        '#include "hbpe_parquet.c"\n'
        "#undef pthread_create\n"
        "static void parse_i64_csv(const char *s, int64_t *out, int n) {\n"
        "    const char *p = s;\n"
        "    for (int i = 0; i < n; i++) { char *e = NULL; out[i] = strtoll(p, &e, 10); p = (*e == ',') ? e + 1 : e; }\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    assert(argc == 10);\n"
        "    uint8_t s1[4352], s2[36864]; memset(s1, 0, sizeof(s1)); memset(s2, 0, sizeof(s2));\n"
        "    assert(hbpe_init_unicode_lut(s1, sizeof(s1), s2, sizeof(s2)) == 1);\n"
        '    FILE *sf = fopen(argv[8], "rb"); assert(sf); fseek(sf, 0, SEEK_END);\n'
        "    long slen = ftell(sf); fseek(sf, 0, SEEK_SET);\n"
        "    uint8_t *smsg = malloc((size_t)slen); assert(fread(smsg, 1, (size_t)slen, sf) == (size_t)slen); fclose(sf);\n"
        "    char err[256] = {0}; hbpe_tokenizer_t *tok = hbpe_load_tokenizer(argv[1], 4, err, sizeof(err)); assert(tok);\n"
        "    int nrg = atoi(argv[3]); int64_t rows = atoll(argv[4]); int mdef = atoi(argv[5]);\n"
        "    int64_t *offs = calloc((size_t)nrg, sizeof(int64_t)), *sizes = calloc((size_t)nrg, sizeof(int64_t));\n"
        "    uint8_t *comps = calloc((size_t)nrg, sizeof(uint8_t));\n"
        "    parse_i64_csv(argv[6], offs, nrg); parse_i64_csv(argv[7], sizes, nrg);\n"
        "    for (int i = 0; i < nrg; i++) comps[i] = 1;\n"
        "    hbpe_pq_pending_t *pend = NULL; int64_t ol = 0, fl = 0, nb = 0; int32_t ns = 0;\n"
        "    assert(hbpe_tokenize_pack_write_parquet_bfd(\n"
        "        tok, argv[2], offs, sizes, comps, nrg, rows, mdef, 64, 0, 300, 4,\n"
        "        argv[9], smsg, slen, 2, &pend, &ol, &fl, &nb, &ns) == 0 && !pend && nb > 0 && ns == 2);\n"
        "    assert(hbpe_tokenize_pack_write_parquet_bfd(\n"
        "        tok, argv[2], offs, sizes, comps, nrg, rows, mdef, 64, 0, 300, 4,\n"
        '        "/nonexistent_dir_halo_test/sub", smsg, slen, 2, &pend, &ol, &fl, &nb, &ns) == 12);\n'
        "    for (int cut = 0; cut <= 16; cut++) {\n"
        "        g_spawn_calls = 0; g_fail_after = cut; g_fail_enable = 1; pend = NULL;\n"
        "        (void)hbpe_tokenize_pack_write_parquet_bfd(\n"
        "            tok, argv[2], offs, sizes, comps, nrg, rows, mdef, 64, 0, 300, 4,\n"
        "            argv[9], smsg, slen, 2, &pend, &ol, &fl, &nb, &ns);\n"
        "        g_fail_enable = 0; if (pend) hbpe_free_pq_pending(pend);\n"
        "    }\n"
        "    pid_t pid = fork(); assert(pid >= 0);\n"
        "    if (pid == 0) {\n"
        "        hbpe_pq_pending_t *cp = NULL; int64_t col = 0, cfl = 0, cnb = 0; int32_t cns = 0;\n"
        "        int32_t crc = hbpe_tokenize_pack_write_parquet_bfd(\n"
        "            tok, argv[2], offs, sizes, comps, nrg, rows, mdef, 64, 0, 300, 4,\n"
        "            argv[9], smsg, slen, 2, &cp, &col, &cfl, &cnb, &cns);\n"
        "        _exit((crc == 0 && !cp && cnb > 0 && cns == 2) ? 0 : 99);\n"
        "    }\n"
        "    int status = 0; assert(waitpid(pid, &status, 0) == pid);\n"
        "    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);\n"
        "    hbpe_free_tokenizer(tok); free(smsg); free(offs); free(sizes); free(comps);\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    base_tus = [p.name for p in sorted(native_bpe._CSRC_DIR.glob("*.c")) if p.name != "hbpe_parquet.c"]
    exe = tmp_path / "test_stream_fork"
    comp = subprocess.run(
        [
            compiler,
            "-std=c99",
            "-O1",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{native_bpe._CSRC_DIR}",
            str(src),
            *[str(native_bpe._CSRC_DIR / f) for f in base_tus],
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run(
        [
            str(exe),
            str(tok_path),
            str(pq_path),
            str(pf.metadata.num_row_groups),
            str(pf.metadata.num_rows),
            str(pf.schema.column(0).max_definition_level),
            offs,
            sizes,
            str(schema_path),
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr


def test_stream_write_allocation_failure_cleans_partial_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allocation failure after shard creation must unlink partial shards in C and leave zero leaked shards on fallback."""
    compiler = native_bpe._find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")

    # Part A: C99 fault injection directly in hbpe_parquet.c (fail hbpe_realloc on stage_buf after shard files open).
    model_dir = tmp_path / "tok_alloc"
    model_dir.mkdir()
    corpus = [
        "alloc_fail_row_0: alpha beta gamma delta epsilon zeta eta theta iota",
        "The quick brown fox jumps over the lazy dog 0123456789.",
    ]
    bpe_tok = Tokenizer(models.BPE(ignore_merges=True))
    bpe_tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(_MISTRAL_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    bpe_tok.decoder = decoders.ByteLevel()
    bpe_tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=350, special_tokens=["<eos>", "<pad>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        ),
    )
    tok_path = model_dir / "tokenizer.json"
    bpe_tok.save(str(tok_path))
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<eos>", "pad_token": "<pad>"}), encoding="utf-8"
    )
    rows = [f"alloc_fail_row_{i}: alpha beta gamma delta epsilon zeta eta theta iota" for i in range(600)]
    pq_path = tmp_path / "alloc_fail.parquet"
    pq.write_table(
        pa.table({"text": pa.array(rows, type=pa.string())}),
        pq_path,
        row_group_size=150,
        compression="SNAPPY",
    )
    pf = pq.ParquetFile(pq_path)
    offs = ",".join(
        str(
            int(
                pf.metadata.row_group(rg).column(0).dictionary_page_offset
                if pf.metadata.row_group(rg).column(0).dictionary_page_offset is not None
                else pf.metadata.row_group(rg).column(0).data_page_offset
            )
        )
        for rg in range(pf.metadata.num_row_groups)
    )
    sizes = ",".join(
        str(int(pf.metadata.row_group(rg).column(0).total_compressed_size)) for rg in range(pf.metadata.num_row_groups)
    )
    schema_msg, _ = fast_text_prep._packed_arrow_schema_and_info()
    schema_path = tmp_path / "schema.bin"
    schema_path.write_bytes(schema_msg)
    c_out_dir = tmp_path / "c_alloc_out"
    c_out_dir.mkdir()

    src = tmp_path / "test_alloc_fail_cleanup.c"
    src.write_text(
        "#define _POSIX_C_SOURCE 200809L\n"
        "#include <assert.h>\n"
        "#include <fcntl.h>\n"
        "#include <stdarg.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        '#include "hbpe_common.h"\n'
        "static volatile int g_arrow_opened = 0;\n"
        "static int fake_open(const char *p, int flags, ...) {\n"
        "    int mode = 0;\n"
        "    if (flags & O_CREAT) {\n"
        "        va_list ap;\n"
        "        va_start(ap, flags);\n"
        "        mode = va_arg(ap, int);\n"
        "        va_end(ap);\n"
        "    }\n"
        "    int fd = (flags & O_CREAT) ? open(p, flags, mode) : open(p, flags);\n"
        '    if (fd >= 0 && strstr(p, ".arrow") != NULL) g_arrow_opened = 1;\n'
        "    return fd;\n"
        "}\n"
        "static void *fake_hbpe_realloc(void *ptr, size_t n) {\n"
        "    if (g_arrow_opened) return NULL;\n"
        "    return hbpe_realloc(ptr, n);\n"
        "}\n"
        "#define open fake_open\n"
        "#define hbpe_realloc fake_hbpe_realloc\n"
        '#include "hbpe_parquet.c"\n'
        "#undef hbpe_realloc\n"
        "#undef open\n"
        "static void parse_i64_csv(const char *s, int64_t *out, int n) {\n"
        "    const char *p = s;\n"
        "    for (int i = 0; i < n; i++) { char *e = NULL; out[i] = strtoll(p, &e, 10); p = (*e == ',') ? e + 1 : e; }\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    assert(argc == 10);\n"
        "    uint8_t s1[4352], s2[36864]; memset(s1, 0, sizeof(s1)); memset(s2, 0, sizeof(s2));\n"
        "    assert(hbpe_init_unicode_lut(s1, sizeof(s1), s2, sizeof(s2)) == 1);\n"
        '    FILE *sf = fopen(argv[8], "rb"); assert(sf); fseek(sf, 0, SEEK_END);\n'
        "    long slen = ftell(sf); fseek(sf, 0, SEEK_SET);\n"
        "    uint8_t *smsg = malloc((size_t)slen); assert(fread(smsg, 1, (size_t)slen, sf) == (size_t)slen); fclose(sf);\n"
        "    char err[256] = {0}; hbpe_tokenizer_t *tok = hbpe_load_tokenizer(argv[1], 2, err, sizeof(err)); assert(tok);\n"
        "    int nrg = atoi(argv[3]); int64_t rows = atoll(argv[4]); int mdef = atoi(argv[5]);\n"
        "    int64_t *offs = calloc((size_t)nrg, sizeof(int64_t)), *sizes = calloc((size_t)nrg, sizeof(int64_t));\n"
        "    uint8_t *comps = calloc((size_t)nrg, sizeof(uint8_t));\n"
        "    parse_i64_csv(argv[6], offs, nrg); parse_i64_csv(argv[7], sizes, nrg);\n"
        "    for (int i = 0; i < nrg; i++) comps[i] = 1;\n"
        "    hbpe_pq_pending_t *pend = NULL; int64_t ol = 0, fl = 0, nb = 0; int32_t ns = 0;\n"
        "    int32_t rc = hbpe_tokenize_pack_write_parquet_bfd(\n"
        "        tok, argv[2], offs, sizes, comps, nrg, rows, mdef, 64, 0, 200, 2,\n"
        "        argv[9], smsg, slen, 2, &pend, &ol, &fl, &nb, &ns);\n"
        "    assert(g_arrow_opened == 1);\n"
        "    assert(rc == 2 && !pend);\n"
        "    hbpe_free_tokenizer(tok); free(smsg); free(offs); free(sizes); free(comps);\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    base_tus = [p.name for p in sorted(native_bpe._CSRC_DIR.glob("*.c")) if p.name != "hbpe_parquet.c"]
    exe = tmp_path / "test_alloc_fail_cleanup"
    comp = subprocess.run(
        [
            compiler,
            "-std=c99",
            "-O1",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{native_bpe._CSRC_DIR}",
            str(src),
            *[str(native_bpe._CSRC_DIR / f) for f in base_tus],
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run(
        [
            str(exe),
            str(tok_path),
            str(pq_path),
            str(pf.metadata.num_row_groups),
            str(pf.metadata.num_rows),
            str(pf.schema.column(0).max_definition_level),
            offs,
            sizes,
            str(schema_path),
            str(c_out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    leaked_c = sorted(p.name for p in c_out_dir.glob("*.arrow"))
    assert leaked_c == [], f"C stream write leaked partial shards after allocation failure: {leaked_c}"

    # Part B: Python stream write fallback must never leave partial shards in the published split_dir.
    cfg = PreprocessingConfig(
        mode="text",
        model_name_or_path=str(model_dir),
        text_field="text",
        max_length=64,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    tok = fast_text_prep.try_load_fast_text_tokenizer(cfg)
    assert tok is not None
    splits = fast_text_prep.read_local_parquet_as_dataset_dict(str(pq_path))
    assert splits is not None

    real_bind = fast_text_prep._bind_stream_write_fns

    def fake_bind(lib: object) -> tuple[object, object] | None:
        bound = real_bind(lib)
        if bound is None:
            return None
        _real_stream, real_fb = bound

        def failing_stream(*args: object) -> int:
            out_dir_bytes = args[12]
            assert isinstance(out_dir_bytes, bytes)
            target = Path(out_dir_bytes.decode("utf-8"))
            (target / "data-00000-of-00004.arrow").write_bytes(b"partial-shard-0")
            (target / "data-00001-of-00004.arrow").write_bytes(b"partial-shard-1")
            return 2

        return failing_stream, real_fb

    monkeypatch.setattr(fast_text_prep, "_bind_stream_write_fns", fake_bind)
    out_root = tmp_path / "published_out"
    with fast_text_prep.stream_output_dir_hint(str(out_root)):
        prepared = fast_text_prep.prepare_text_splits_fast(splits, tok, cfg)
    fast_text_prep.write_arrow_dataset_dict_fast(prepared, str(out_root), num_shards=1)

    train_dir = out_root / "train"
    arrow_files = sorted(p.name for p in train_dir.glob("*.arrow"))
    assert arrow_files == ["data-00000-of-00001.arrow"], (
        f"Fallback published leaked partial shards in split_dir: {arrow_files}"
    )
    assert list(out_root.glob(".*.stream.*")) == []
    reloaded = load_from_disk(str(out_root))["train"]
    assert len(reloaded) > 0


def test_stream_write_code_10_11_fallback_warns_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Streaming Parquet code 10/11 fallback branches warn once per (branch, code) and clean up staging dirs."""
    pq_path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["hello world", "second row"]}), pq_path)
    splits = fast_text_prep.read_local_parquet_as_dataset_dict(str(pq_path))
    assert splits is not None
    lazy_ds = splits["train"]

    cfg = PreprocessingConfig(
        mode="text",
        model_name_or_path=str(tmp_path),
        text_field="text",
        max_length=64,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    fake_tok = SimpleNamespace(eos_token_id=0)
    freed: list[object] = []
    fake_lib = SimpleNamespace(hbpe_free_pq_pending=lambda ptr: freed.append(ptr))
    fake_native_tok = SimpleNamespace(_handle=1, _lib=fake_lib)

    monkeypatch.setattr(fast_text_prep, "_warned_fallbacks", set())
    monkeypatch.setattr(fast_text_prep, "_get_native_tokenizer", lambda *_a, **_kw: fake_native_tok)
    monkeypatch.setattr(
        native_bpe,
        "_prepare_parquet_chunks",
        lambda *_a, **_kw: (
            np.zeros(1, dtype=np.int64),
            np.ones(1, dtype=np.int64),
            np.ones(1, dtype=np.uint8),
            2,
            0,
        ),
    )
    monkeypatch.setattr(native_bpe, "_extract_fb_texts_from_ptrs", lambda *_a, **_kw: ["fallback row"])
    monkeypatch.setattr(native_bpe, "_hf_fallback_tokenize_rows", lambda *_a, **_kw: ([[1, 2]], [False]))

    out_root = tmp_path / "out"
    split_dir = out_root / "train"

    def _warn_messages() -> list[str]:
        return [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]

    with caplog.at_level(logging.WARNING, logger="halo.data.pipeline.fast_text_prep"):
        # Branch 1: primary stream_fn returns code 10 or 11.
        for code in (10, 11):
            monkeypatch.setattr(
                fast_text_prep,
                "_bind_stream_write_fns",
                lambda _lib, _code=code: (lambda *_a: _code, lambda *_a: 0),
            )
            before = len(_warn_messages())
            assert (
                fast_text_prep._try_native_bpe_parquet_stream_write(lazy_ds, fake_tok, cfg, "train", str(split_dir))
                is None
            )
            after_first = _warn_messages()
            assert len(after_first) == before + 1
            assert f"code {code}" in after_first[-1]
            assert "Fast text preparation falling back" in after_first[-1]
            assert list(out_root.glob(".*.stream.*")) == []

            # Second call with the same code must not emit a duplicate warning.
            assert (
                fast_text_prep._try_native_bpe_parquet_stream_write(lazy_ds, fake_tok, cfg, "train", str(split_dir))
                is None
            )
            assert len(_warn_messages()) == before + 1
            assert list(out_root.glob(".*.stream.*")) == []

        # Branch 2: fallback writer fb_fn returns code 10 or 11 after stream_fn populates pending_ptr.
        pending_objs: list[object] = []
        for code in (10, 11):

            def _make_pair(_code: int = code) -> tuple[object, object]:
                def _stream_with_pending(*args: object) -> int:
                    pend = native_bpe._CPqPending()
                    pend.num_rows = 2
                    pend.num_fallback = 1
                    pend.fb_offsets = 1
                    pend.fb_data = 1
                    pend.fb_data_bytes = 1
                    pending_objs.append(pend)
                    ptr_box = args[16]._obj  # type: ignore[attr-defined]
                    ptr_box.contents = pend
                    return 0

                return _stream_with_pending, lambda *_a: _code

            monkeypatch.setattr(fast_text_prep, "_bind_stream_write_fns", lambda _lib, _c=code: _make_pair(_c))
            before = len(_warn_messages())
            freed_before = len(freed)
            assert (
                fast_text_prep._try_native_bpe_parquet_stream_write(lazy_ds, fake_tok, cfg, "train", str(split_dir))
                is None
            )
            after_first = _warn_messages()
            assert len(after_first) == before + 1
            assert f"code {code}" in after_first[-1]
            assert "fallback writer declined input" in after_first[-1]
            assert len(freed) == freed_before + 1
            assert list(out_root.glob(".*.stream.*")) == []

            # Second call with the same code must not emit a duplicate warning.
            assert (
                fast_text_prep._try_native_bpe_parquet_stream_write(lazy_ds, fake_tok, cfg, "train", str(split_dir))
                is None
            )
            assert len(_warn_messages()) == before + 1
            assert len(freed) == freed_before + 2
            assert list(out_root.glob(".*.stream.*")) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
