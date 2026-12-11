# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603` (`rev a11f36bebf709121056b1dbcc943d1c6afbe494d`)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: none (no partner API used; `partner_tracks: []`)
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `submit/opt-mistral`
- Shared-code disclosure: the engine code on this branch is identical to `submit/opt-gemma`, `submit/opt-gpt-oss`, `submit/opt-hf`, `submit/opt-inkling` and `submit/opt-nemotron`. Each branch is measured on its own model's reference row and judged in its own track.

## What changed and why

The change speeds up text tokenization, Parquet reading, best-fit-decreasing packing, and Arrow dataset writing in Halo's 16-CPU dataset preparation. The reference kit's measured runs matched the base's batch digests (`batch_digests ok`, below), and the test fixtures give the same packed `input_ids` and `seq_lengths` with the native module present and removed (`tests/cpu/data/test_native_bpe_and_fast_text_prep.py:350-358`). One fallback can differ from the base: the Rust encoder applies any truncation saved in a model's `tokenizer.json`, which the base turns off (`halo/data/pipeline/fast_text_prep.py:486-496`; `halo/data/pipeline/text_rows.py:171`). The changed files:

- `halo/data/pipeline/native_bpe/` (`engine.py`, `unicode_lut.py`, 8 modular C99 sources, and 1 shared header under `csrc/`): compiles a self-contained C99 + pthreads shared library per launch into a fresh temporary directory (never persisting `.so` files across launches or into interpreter directories). Includes a streaming C99 `tokenizer.json` parser with parallel merge resolution, a 41 KB embedded Unicode 16.0 2-level LUT for exact UTF-8 pre-tokenization and NFC fast paths, ByteLevel and `<0xNN>` byte fallback, a fused 16-thread Snappy + Parquet V1 Thrift page decoder, high-bit short-piece cache-slot mixing via `hbpe_short_cache_slot` in `hbpe_common.h` and `hbpe_bpe_core.c` to avoid shared 6-byte prefix collisions, stack-local per-worker `id_vec_t` and `fb_byte_vec_t` output headers in `hbpe_parquet.c` and `hbpe_bpe_batch.c` to avoid cross-core cache-line false sharing, and an exact O(N) 64-ary bitset Best-Fit-Decreasing (BFD) packer matching TRL `_pack_bfd` tie-breaking bit-for-bit.
- `halo/data/pipeline/fast_text_prep.py`: orchestrates the in-process fast text path (`FastTextTokenizer`, direct local Parquet read with column projection, fused C99 tokenization + BFD packing, and direct Arrow IPC dataset writes). Not every fallback warns: the backend, reasoning-effort, multi-rank, tokenizer, storage and column-type checks in `can_use_fast_text_path` (`fast_text_prep.py:386-413`) and a native error or declined native batch (`:574-579`, `:636-638`, `:726-727`) log once through `warn_once`, while a VLM or non-text run (`:384`), the eligibility checks in `try_load_fast_text_tokenizer` (`:207-224`, `:250-275`) and a Parquet file the C99 reader declines (`:639-640`) move to the next path without a warning.
- `halo/data/preprocessed/{preparation.py,prepare_dataset_tool.py,tokenization.py}`: wires the fast text path and per-launch prewarm into the dataset preparation tool's `mode="text"` Hugging Face tokenizer runs. There, a split that fails the fast-path gate takes stock Halo's tokenization unchanged (`preparation.py:133-149`, `tokenization.py:230-244`), and the tool refuses a multi-process launch before it tokenizes (`prepare_dataset_tool.py:299-307`).

## General-workload guarantee

Only single-rank `mode="text"` runs of the dataset preparation tool (`preprocess_dataset`) using supported Hugging Face BPE tokenizers on local Parquet inputs take the fused C99 path. In that tool, non-text modes, VLM runs, non-HF tokenizer backends and other splits that fail the fast-path gate (`fast_text_prep.py:382-414`) take stock Halo's tokenization (`tokenization.py:230-244`, `preparation.py:133-149`); training-time chat and VLM preparation does not reach the gate (`halo/entrypoints/data_setup.py:643-675`). A Parquet file the C99 reader declines (an encoding, compression or page layout it does not read) is loaded with pyarrow and still tokenized in process (`fast_text_prep.py:639-640`, `:749-756`, `:785-795`). On a run that passes the gate, a host without a C compiler logs one warning (`native_bpe/engine.py:355-361`) and stays in process: it encodes with the Hugging Face `tokenizers` Rust library (`fast_text_prep.py:685-694`) and, when packing is on, packs with TRL's packer (`fast_text_prep.py:728-734`, `native_bpe/engine.py:1216-1218`), not with stock Halo. A `tokenizer.json` the C99 loader rejects at load time logs a warning (`native_bpe/engine.py:541-544`); the tool then uses the Rust `tokenizers` tokenizer, or `AutoTokenizer` when that one fails to load or is declined for its token metadata (`fast_text_prep.py:238-275`, `prepare_dataset_tool.py:90-97`). BFD packing can still run in C99 (`native_bpe/engine.py:1216-1248`). `tests/cpu/data/test_native_bpe_and_fast_text_prep.py:332-358` checks, on its fixtures, that a run with the native module removed gives the same packed `input_ids` and `seq_lengths` as a run with it present. The same test file verifies exact token-id parity, NFC/pre-tokenization edge cases, BFD packing parity, strict `-Werror` compilation, a logged warning when the compiler is missing (`:366-388`), compilation into a per-process temporary directory (`:164-169`), short-piece cache-slot separation across shared 6-byte prefixes (`:575-653`), and 1-thread vs 8-thread parity across worker-local output vectors and fallback paths (`:656-786`).

## Result

End-to-end results were measured against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` with `scripts/benchmarks/reference/compare.py` on a Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs), runtime `34050e8da5ad`. Each run used cold launches, one discarded warm-up, and 5 interleaved repeats per side. The receipt was recorded on parent commit `25ad87fbb51c248c2e8d49a5414d06271545533b`; its `halo/data/pipeline/native_bpe` tree `e905e09aedf6ef1ebb840f2286bbc8a1b88f04c7` and code files are byte-identical to this landing commit:

- `mistral-small-4-data-processing-cpu16` on Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs): `2906.2 -> 83822.3 rows/s` = **`28.8424x (+2784.24%)`**, `1` of `1` points outside noise.
- Median launch-to-exit wall time on Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs): base `51.9 s` -> head `18.7 s`.
- Checks passed on every repeat: `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok`.
- Full raw kit receipt committed byte-for-byte at `results/mistral-small-4-data-processing-cpu16/result.json`.
- Incremental attribution in a separate Colab x86_64 runtime with matching hardware and pinning (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs), runtime `3e646ae8e93a`: a separate 5-repeat paired A/B against parent lock `ecd1d1f30d6dee69050a691ca10ab98b291e507d` measured `61957.9 -> 83333.3 rows/s` = **`1.3450x (+34.50%)`**. That run compared `native_bpe` tree `6dff3444ceef96b02405271a8fe57360829ac615` against `e905e09aedf6ef1ebb840f2286bbc8a1b88f04c7` at commit `101b1e4527b4dbe2783bf08a93397ba911bcdabc`, with noise `+/-10.32%`, `batch_digests ok`, and all checks ok; its full raw kit receipt is committed byte-for-byte at `results/mistral-small-4-data-processing-cpu16/ab_vs_lock_3e646ae8.json`. That incremental gain comes from the short-piece cache-index fix and stack-local worker output headers. The stock `db5cca3f` comparison (`34050e8da5ad`) and the lock A/B comparison (`3e646ae8e93a`) ran in separate Colab x86_64 runtimes with matching hardware and pinning, with each comparison paired within its own runtime and without mixing numbers across runtimes or earlier hosts.
- Environment and hardware: Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs), `Linux 6.6.159+`, `gcc 13.3.0`, `Python 3.12.3`, `datasets 5.0.1`, `tokenizers 0.23.1`, `transformers 5.24.1`, `pyarrow 24.0.0`, `torch 2.11.0+cpu`, CPU-only, offline HF cache, local temporary disk scratch and output directories.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Full paired comparison against the base:

```bash
python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5
```

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `mistralai/Mistral-Small-4-119B-2603` (`https://huggingface.co/mistralai/Mistral-Small-4-119B-2603`): reads tokenizer and config files at the pinned revision.

## Limits

- CPU text data processing only (`data-processing` category).
- Measured on a Colab x86_64 host (AMD EPYC 7B13, 12 physical cores x 2 SMT = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs) with local temporary disk scratch/output; other core counts, unpinned runs, and network filesystems were not benchmarked on this receipt.
- The C99 path needs a host C compiler (`$CC`, else `gcc` or `clang`; `native_bpe/engine.py:109-119`) for per-launch temporary compilation. Without one, a run that passes the fast-path gate logs a warning, encodes in process with the Hugging Face `tokenizers` Rust library and, when packing is on, packs with TRL's packer, as described above.

- Test-probe disclosure (`52be570f`): `tests/cpu/data/test_preprocess_terminator_resolution.py` (`_make_the_model_config_unreadable`) additionally stubs `preparation.prepare_text_splits_fast` and `tokenization.tokenize_text_dataset_fast` to raise `_Tokenized` alongside `tokenization.coordinated_map` so the unchanged assertion probes both standard and fast text-prep paths without changing `halo/`.

## Acknowledgment

Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
