# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: none (no partner API used; `partner_tracks: []`)
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `submit/opt-nemotron`
- Shared-code disclosure: the engine code on this branch (measured on ancestor commit `437924f28a0e2768cd974522886fae2dc14c3cb8`, followed by conventions commit `91852553` and fallback-only `num_rows` fix `59e30f566b7f8598f799839446106085678514b2`, with only `competition/` and `results/nemotron-3.5-lightning-data-processing-cpu16/result.json` added on top) is identical to `submit/opt-gemma`, `submit/opt-gpt-oss`, `submit/opt-hf`, `submit/opt-inkling` and `submit/opt-mistral`. Each branch is measured on its own model's reference row and judged in its own track.

## What changed and why

The change speeds up text tokenization, Parquet reading, best-fit-decreasing packing, and Arrow dataset writing in Halo's 16-CPU dataset preparation while keeping packed outputs bit-identical to the base:

- `halo/data/pipeline/native_bpe/` (`engine.py`, `unicode_lut.py`, 8 modular C99 sources, and 1 shared header under `csrc/`): compiles a self-contained C99 + pthreads shared library per launch into a fresh temporary directory (never persisting `.so` files across launches or into interpreter directories). Includes a streaming C99 `tokenizer.json` parser with parallel merge resolution, a 41 KB embedded Unicode 16.0 2-level LUT for exact UTF-8 pre-tokenization and NFC fast paths, ByteLevel and `<0xNN>` byte fallback, a fused 16-thread Snappy + Parquet V1 Thrift page decoder, and an exact O(N) 64-ary bitset Best-Fit-Decreasing (BFD) packer matching TRL `_pack_bfd` tie-breaking bit-for-bit.
- `halo/data/pipeline/fast_text_prep.py`: orchestrates the in-process fast text path (`FastTextTokenizer`, direct local Parquet read with column projection, fused C99 tokenization + BFD packing, and direct Arrow IPC dataset writes) with explicit `warn_once` fallbacks whenever an input, tokenizer, or host lacks native fast-path support.
- `halo/data/preprocessed/{preparation.py,prepare_dataset_tool.py,tokenization.py}`: wires the fast text path and per-launch prewarm into `mode="text"` Hugging Face tokenizer runs while preserving stock Halo paths unchanged for chat, VLM, multi-rank, and unsupported inputs.

## General-workload guarantee

Only single-rank `mode="text"` runs using supported Hugging Face BPE tokenizers on local Parquet inputs take the fused C99 path. Chat templates, VLM runs, non-HF tokenizers, multi-rank runs, unsupported Parquet encodings, or hosts without a C99 compiler automatically fall back to stock Halo with identical outputs. `tests/cpu/data/test_native_bpe_and_fast_text_prep.py` verifies exact token-id parity, NFC/pre-tokenization edge cases, BFD packing parity, strict `-Werror` compilation, and clean fallback behavior with no cross-launch cache.

## Result

Measured with the reference kit (`scripts/benchmarks/reference/compare.py`) on ancestor commit `437924f28a0e2768cd974522886fae2dc14c3cb8` (follow-up commits `91852553` for repo conventions and `59e30f566b7f8598f799839446106085678514b2` fixing materialized `_LazyLocalParquetDataset.num_rows` recursion on fallback paths leave the measured C99 and lazy fast path unchanged) against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` in the `db5cca3f` `uv.lock` Python environment (`Python 3.12.3`, `datasets 5.0.1`, `tokenizers 0.23.1`, `transformers 5.24.1`, `pyarrow 24.0.0`) on 16 pinned CPUs (`0-15`), cold launches, one discarded warm-up plus 3 interleaved repeats per side:

- `nemotron-3.5-lightning-data-processing-cpu16`: `4291.1 -> 66844.9 rows/s` = **`15.5775x (+1457.75%)`**, `1` of `1` points outside noise.
- Median launch-to-exit wall time: base `33.6 s` -> head `11.9 s`.
- Checks passed on every repeat: `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok`.
- Full raw kit receipt committed byte-for-byte at `results/nemotron-3.5-lightning-data-processing-cpu16/result.json`.
- Environment and hardware: measured on an Ubuntu 24.04 RunPod host (`AMD EPYC 9534 64-Core Processor`, 2 sockets, 56 cores per socket, `224` hardware threads; pinned to CPUs `0-15`, `CUDA_VISIBLE_DEVICES=""`, offline HF cache, local NVMe scratch and output directories) in a replica of the `blackwell-1.3.0` Python environment (not inside Docker; CPU data processing does not use GPU-only packages).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Full paired comparison against the base:

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-data-processing-cpu16 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`): reads tokenizer and config files at the pinned revision.

## Limits

- CPU text data processing only (`data-processing` category); GPU training step time is unchanged.
- Measured on 16 pinned CPUs with local NVMe scratch/output; other core counts, unpinned runs, and network filesystems were not benchmarked on this receipt.
- Requires a host C99 compiler (`cc`, `gcc`, or `clang`) for per-launch temporary compilation; hosts without one fall back to stock Halo.

- Test-probe disclosure (`52be570f`): `tests/cpu/data/test_preprocess_terminator_resolution.py` (`_make_the_model_config_unreadable`) additionally stubs `preparation.prepare_text_splits_fast` and `tokenization.tokenize_text_dataset_fast` to raise `_Tokenized` alongside `tokenization.coordinated_map` so the unchanged assertion probes both standard and fast text-prep paths without changing `halo/`.

## Acknowledgment

Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
