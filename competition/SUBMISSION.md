# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: none (no partner API used; `partner_tracks: []`)
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `submit/opt-nemotron`
- Shared-code disclosure: the engine code on this branch is identical to `submit/opt-gemma`, `submit/opt-gpt-oss`, `submit/opt-hf`, `submit/opt-inkling` and `submit/opt-mistral`. Each branch is measured on its own model's reference row and judged in its own track.

## What changed and why

The change speeds up text tokenization, Parquet reading, best-fit-decreasing packing, and Arrow dataset writing in Halo's 16-CPU dataset preparation. The reference kit's measured runs matched the base's batch digests on all 10 repeats (`batch_digests ok`, below), and the test fixtures give the same packed `input_ids` and `seq_lengths` with the native module present and removed (`tests/cpu/data/test_native_bpe_and_fast_text_prep.py:337-363`). In the Rust fallback path, `_untruncated_backend` (`halo/data/pipeline/fast_text_prep.py:71-86`) clones the backend tokenizer without mutating the caller's instance and clears any saved truncation so Rust fallback matches base (`halo/data/pipeline/text_rows.py:171`). The changed files:

- `halo/data/pipeline/native_bpe/` (`engine.py`, `unicode_lut.py`, 13 modular C99 translation units, and 3 headers under `csrc/`): compiles a self-contained C99 + pthreads shared library in parallel across 13 translation units per launch into a PID-owned temporary directory (`_OwnedTempDir` with `os.register_at_fork` cleanup, `engine.py:97-146`; never persisting `.so` files across launches or into interpreter directories). Includes a streaming C99 `tokenizer.json` parser with parallel merge resolution, direct vocabulary lookup (`hbpe_bpe_core.c`), SWAR/ASCII fast-path pre-tokenization fused into hot-TU encoding (`hbpe_ascii_inl.h`, `hbpe_pretok.c`, `hbpe_bpe_merge.c`), a 41 KB embedded Unicode 16.0 2-level LUT for exact UTF-8 pre-tokenization and NFC fast paths (`hbpe_pretok_utf8.c`), ByteLevel and `<0xNN>` byte fallback (`hbpe_bpe_gemma.c`), high-bit short-piece cache-slot mixing (`hbpe_common.h`, `hbpe_bpe_core.c`), stack-local per-worker output headers (`hbpe_parquet.c`, `hbpe_bpe_batch.c`), fused 16-thread Snappy + scatter-free Parquet V1 Thrift decoding with LPT worker load balancing (`hbpe_snappy.c`, `hbpe_parquet.c`), an exact O(N) 64-ary bitset Best-Fit-Decreasing (BFD) packer matching TRL `_pack_bfd` tie-breaking bit-for-bit (`hbpe_bfd.c`), and zero-flat-ids streaming Arrow IPC shard emission with error-path partial shard unlink (`pq_unlink_shard_range` in `hbpe_parquet.c`). All Parquet metadata and code-10 C99 declines warn once via `_warn_fallback_once`.
- `halo/data/pipeline/fast_text_prep.py`: orchestrates the in-process fast text path (`FastTextTokenizer`, lazy local Parquet read with column projection, fused C99 tokenization + BFD packing, fork-safe ref-counted Rayon thread-pool env scoping that preserves idle-fork env vars and clamps active-scope child forks to single-threaded mode, non-mutating untruncated Rust fallback `_untruncated_backend`, and zero-flat-ids streaming K-shard Arrow IPC writes with atomic directory-swap publishing and `BaseException` cleanup). Not every fallback warns: the backend, reasoning-effort, multi-rank, tokenizer, storage and column-type checks in `can_use_fast_text_path`, native errors or declined batches, and all Parquet files the C99 reader declines (metadata check or C99 status codes `10`/`11` or runtime errors) log once through `_warn_fallback`, while a VLM or non-text run and the eligibility checks in `try_load_fast_text_tokenizer` move to the next path without a warning.
- `halo/data/preprocessed/{preparation.py,prepare_dataset_tool.py,tokenization.py}`: wires the fast text path and early pre-`PartialState` per-launch compiler prewarm (`prepare_dataset_tool.py:299-317`) into the dataset preparation tool's single-process `mode="text"` Hugging Face tokenizer runs. A split that fails the fast-path gate takes stock Halo's tokenization unchanged (`preparation.py:133-152`, `tokenization.py:230-245`), and the tool refuses a multi-process launch before it tokenizes (`prepare_dataset_tool.py:319-325`).

## General-workload guarantee

Only single-rank `mode="text"` runs of the dataset preparation tool (`preprocess_dataset`) using supported Hugging Face BPE tokenizers on local Parquet inputs take the fused C99 path. In that tool, non-text modes, VLM runs, non-HF tokenizer backends and other splits that fail the fast-path gate take stock Halo's tokenization (`tokenization.py:230-245`, `preparation.py:133-152`); training-time chat and VLM preparation does not reach the gate. A Parquet file the C99 reader declines (an encoding, compression or page layout it does not read) logs once via `_warn_fallback` / `_warn_fallback_once`, loads with pyarrow and is still tokenized in process. On a run that passes the gate, a host without a C compiler logs one warning (`native_bpe/engine.py:151`) and stays in process: it encodes with the Hugging Face `tokenizers` Rust library via `_untruncated_backend` (`fast_text_prep.py:71-86`) and, when packing is on, packs with TRL's packer (`native_bpe/engine.py`), not with stock Halo. A `tokenizer.json` the C99 loader rejects at load time logs a warning; the tool then uses the Rust `tokenizers` tokenizer, or `AutoTokenizer` when that one fails to load or is declined for its token metadata (`fast_text_prep.py:241-320`, `prepare_dataset_tool.py:90-98`). Four test suites under `tests/cpu/data/` (`test_native_bpe_and_fast_text_prep.py`, `test_native_bpe_pretok_and_snappy.py`, `test_parquet_scatter_free_and_kshard_io.py`, `test_native_bpe_wave2_compile_and_fusion.py`) verify exact token-id and BFD packing parity across all four tokenizer families, direct-vocab boundaries, Snappy/SWAR/UTF-8 edge cases, strict C99 `-Werror` 13-TU compilation into a per-process temporary directory, zero-flat-ids streaming K-shard Arrow parity, fork safety, Rayon env preservation and restoration, untruncated Rust fallback, atomic split publishing rollback, error-path shard cleanup, and warn-once fallback logging.

## Result

End-to-end and incremental lock comparisons were measured with `scripts/benchmarks/reference/compare.py` on a Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs), runtime `33d4e98388da`. Each run used cold launches, one discarded warm-up, and 10 interleaved repeats per side. Both receipts were recorded on measured commit `4e06b6ec111c76bf292a851a1bb4546ce9761764` (code trees `halo/` `f3ae4860dbc5b2351c5ca1f852d9daa7a87d7d57`, `halo/data/pipeline/native_bpe` `66c12d394f3de578bce178c380b6f8c7d25f9a82`, `native_bpe/csrc` `f579cfb86832198c3675fe24c964a6acc3764ae6`, `tests/` `2535c227680e11d2cd45c34299f6ea9bf08a3ac6`). This landing commit folds non-hot-path Python-only carry-over hardening deltas (warn-once logging on all Parquet metadata/code-10/11 declines, idle-fork Rayon env preservation and child single-thread clamp, atomic split-dir swap with `BaseException` cleanup, lowercase mutable module state names, plus unit tests), giving final trees `halo/` `fca8e3a3d1acae8aba885e690c586542bf262f66`, `native_bpe` `7ecd5293a5856aa54053939ac5d17dd23c26a11c`, `native_bpe/csrc` `f579cfb86832198c3675fe24c964a6acc3764ae6` (byte-identical to measured), and `tests/` `54a71f5100f94c339319a5652ec01d5b56f32cb6`. Narrative throughput/speedup figures are conservatively rounded down and noise/wall margins conservatively rounded up at the stated precision; the structured `result:` YAML block in `competition/submission.yaml` is emitted verbatim by `scripts/benchmarks/reference/compare.py report` (`judging.build_result_block`), and raw medians live verbatim in the committed receipt JSONs:

- End-to-end vs stock base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` on Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs) (runtime `33d4e98388da`): `2937.2 -> 130467.6 rows/s` = **`44.4176x (+4341.76%)`**, noise `+/-5.60%`, `1` of `1` points outside noise.
- Median launch-to-exit wall time vs `db5cca3f` on Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs) (runtime `33d4e98388da`): base `43.0 s` -> head `9.6 s`.
- Checks passed on every repeat (10/10): `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok`, `0/10` native-engine load/shard-path fallbacks logged (per-row Rust fallback remains available for unsupported rows).
- Full raw kit receipt committed byte-for-byte at `results/nemotron-3.5-lightning-data-processing-cpu16/result.json`.
- Same-runtime incremental attribution vs parent lock `ca883d8e3be7360711eaec4daad42c4e2001dc1f` on Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs) (runtime `33d4e98388da`): a paired 10-repeat A/B comparing `native_bpe` tree `e905e09aedf6ef1ebb840f2286bbc8a1b88f04c7` against measured `66c12d394f3de578bce178c380b6f8c7d25f9a82` (final `csrc` `f579cfb86832198c3675fe24c964a6acc3764ae6` byte-identical) measured `81942.2 -> 128640.8 rows/s` = **`1.5698x (+56.98%)`**, noise `+/-11.49%`, `10/10` `batch_digests ok`, `0/10` native-engine load/shard-path fallbacks logged. Its full raw kit receipt is committed byte-for-byte at `results/nemotron-3.5-lightning-data-processing-cpu16/ab_vs_lock_33d4e983.json`.
- Same-runtime non-inferiority check vs prior wave-2 head: raw ratio `0.9985x`, `10/10` `batch_digests ok`.
- Environment and hardware: Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs), `Linux 6.6.159+`, `gcc 13.3.0`, `Python 3.12.3`, `datasets 5.0.1`, `tokenizers 0.23.1`, `transformers 5.24.1`, `pyarrow 24.0.0`, `torch 2.11.0+cpu`, CPU-only, offline HF cache, local temporary disk scratch and output directories. Each comparison was paired within runtime `33d4e98388da` without mixing numbers across hosts.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Full paired comparison against the base:

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-data-processing-cpu16 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 10
```

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`): reads tokenizer and config files at the pinned revision.

## Limits

- CPU text data processing only (`data-processing` category).
- Measured on a Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs) with local temporary disk scratch/output; other core counts, unpinned runs, and network filesystems were not benchmarked on this receipt.
- The C99 path needs a host C compiler (`$CC`, else `gcc` or `clang`; `native_bpe/engine.py:153-163`) for per-launch temporary compilation. Without one, a run that passes the fast-path gate logs a warning, encodes in process with the Hugging Face `tokenizers` Rust library and, when packing is on, packs with TRL's packer, as described above.
- Test-probe disclosure (`52be570f`): `tests/cpu/data/test_preprocess_terminator_resolution.py` (`_make_the_model_config_unreadable`) additionally stubs `preparation.prepare_text_splits_fast` and `tokenization.tokenize_text_dataset_fast` to raise `_Tokenized` alongside `tokenization.coordinated_map` so the unchanged assertion probes both standard and fast text-prep paths without changing `halo/`.

## Acknowledgment

Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
