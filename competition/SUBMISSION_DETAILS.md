# Submission Details (`opt-gemma`)

Supporting technical notes, rounding rules, randomness sources, and receipt inventory for
[`SUBMISSION.md`](SUBMISSION.md) (`gemma4-26b-a4b-data-processing-cpu16`).

## What changed and why

This entry upgrades `submit/opt-gemma` from the shared `native_bpe` engine (`daf09725`, `halo/` tree `fca8e3a3`) to
an upgraded 15-TU `native_bpe` V3.1 engine (`c177bbc1`, `halo/` tree `00a55c8c`) tailored to Gemma-4's 262,144-token
SentencePiece/Metaspace BPE vocabulary (`google/gemma-4-26B-A4B-it`):

- **Direct-verify whole-word vocabulary lookup** (`halo/data/pipeline/native_bpe/csrc/hbpe_direct_verify.c`,
  `hbpe_piece_inl.h`, `hbpe_bpe_gemma.c`): verifies at tokenizer load time (in parallel across `num_threads`) which
  multi-character ASCII/Metaspace vocab entries are canonically reachable via BPE merges, admitting only verified
  canonical pieces into `ascii2_id`, `direct8`, and `direct16` for O(1) piece encoding while keeping 100% bit-exact
  parity with HuggingFace `tokenizers` (including adversarial non-canonical/unreachable vocab entries).
- **2 KB Gemma merge-adjacency lookup & ASCII fast path with injective vocab-ID verification** (`hbpe_json_build.c`,
  `hbpe_bpe_gemma.c`): precomputes at load time a 128×128 bitset (`2 KB`, L1-resident) recording which ASCII byte
  boundaries (mapping `U+2581` <-> `' '`) can ever participate in a BPE merge, marks truly merge-isolated ASCII bytes
  as `HBPE_GEMMA_BC_ISOLATED` before applying missing-single-char guards, and verifies 1-to-1 vocab string-to-ID
  injectivity (falling back conservatively to all-ones adjacency if any synthetic vocab aliases an integer ID across
  distinct strings). Safe boundary cuts avoid unnecessary merge-heap passes on long ASCII runs while keeping bit-exact
  BPE output across all vocabularies (`test_gemma_aliased_vocab_ids_and_isolated_parity`).
- **Modular 15-TU C99 build & single-copy hot core** (`engine.py`, `hbpe_bpe_core.c`, `hbpe_cl100k.c`,
  `hbpe_bpe_gemma.c`): compiles 15 TUs in parallel per launch into a PID-owned temporary directory (`_OwnedTempDir`,
  fork-safe prewarm/lock handling), using `HBPE_SINGLE_COPY` (`noinline, noclone`) on hot Mistral/BPE core routines,
  `HBPE_COLD_FN` (`noinline, cold`) on rare heap-BPE fallback, and `-O1` on cold JSON/BFD TUs to bound cold-launch
  compile latency (`prep warm-up / median = 1.018`, `launch warm-up / median = 1.000`).
- **Fused Parquet + Snappy + BFD packing + streaming Arrow IPC** (`hbpe_parquet.c`, `hbpe_bfd.c`,
  `fast_text_prep.py`, `halo/data/preprocessed/{preparation.py,prepare_dataset_tool.py,tokenization.py}`): fused
  multithreaded Snappy + scatter-free Parquet V1 Thrift decoding, exact TRL-parity BFD packing, zero-flat-ids
  streaming K-shard Arrow IPC writes with staged directory swap and `BaseException` cleanup, fork-safe ref-counted
  Rayon env scoping, and warn-once fallback logging.

## General-workload guarantee

Only single-rank `mode="text"` runs passing the fast-path gate (`fast_text_prep.py:528-560`) use the in-process path.
If any check declines (unsupported tokenizer pre-tokenizer, unsupported Parquet compression/schema, multi-rank
execution, or missing C99 compiler), execution falls back transparently to Halo's standard path (HF Rust `tokenizers`
and TRL `_pack_bfd`), with warn-once logging on compiler/tokenizer/Parquet declines (`tests/cpu/data/test_native_bpe*.py`
cover `50/50` parity, aliased vocab IDs, compiler fallback, unsupported Parquet declines, and fork safety).

## Measured results and provenance

The official 10-repeat `compare.py` receipt (`results/gemma4-26b-a4b-data-processing-cpu16/result.json`) was measured
directly on commit `c177bbc139d1efc4f2ab900bfef51de1287045d1` with **zero code edits to `halo/` or `tests/` after
measurement** (`receipts/source_trees.json`: `halo/` `00a55c8cedb6666e6b0acf52f0173b6c180199c2`, `native_bpe`
`70cdb95ca03825632973f7cce2022d9fec92bf32`, `csrc` `1ac2257d1479466447bcc6469b5c61b5fdca41d0`, `tests/`
`8fac7aab2b14b8ca29b7db2a686477ade24e7e0e`):

- **Measured preparation clock vs `db5cca3f` (AMD EPYC 9555, 16 pinned physical cores `0-15`, NUMA node 0):**
  `4296.1 -> 190845.9 rows/s` conservative (`4296.0 -> 190846.0` in `compare.py report`) = **`44.4240x (+4342.40%)`**
  (`23.277 s -> 0.5240 s` over 100,000 rows), noise `±3.16%`, 1/1 points outside noise, prep warm-up `0.533 s` (prep
  warm-up ratio `1.018 <= 4.0`, `1.02` in `compare.py report`), 10/10 repeats passing `inputs`, `batch_digests`,
  `cold_launches`, and `whole_launch`, `0/22` fallback warnings across all warm-up and measured launch logs.
- **Launch-to-exit wall clock vs `db5cca3f` (same 10-repeat run):** base median `33.1 s` -> head median `10.4 s` =
  **`3.18x`**, saving `22.75 s` in preparation clock and `22.70 s` (`22.7 s`) launch-to-exit; warm-up launch `10.4 s`
  (launch warm-up ratio **`1.000`**).
- **Environment:** `Linux 6.8.0-149-generic x86_64`, `gcc 13.3.0`, `Python 3.12.3`, `datasets 5.0.1`,
  `tokenizers 0.23.1`, `transformers 5.24.1`, `pyarrow 24.0.0`, pinned venv `cf403fe0`, `CUDA_VISIBLE_DEVICES=""`
  (`GPU 0 MiB`), local `/tmp` NVMe scratch/output (`receipts/host_info.txt`, `receipts/lscpu_full.txt`,
  `receipts/venv_identity.txt`).
- **Same-host A/B vs prior `opt-gemma` lock (`daf09725`) and historical `31.2630x` attribution:** the prior entry's
  `31.2630x` on AMD EPYC 7B13 was measured on `c0bc3baac9cdb0cf3ae68d03e9a4a733711ef322` (per `daf09725`
  `competition/SUBMISSION.md:43-52` before `daf09725` Python hardening). To separate code gains from hardware
  differences without mixing hosts, a paired 8-vCPU A/B on `Intel(R) Xeon(R) CPU @ 2.20GHz` (`Linux 6.6.159+ x86_64`,
  `gcc 13.3.0`, pinned CPUs `0-7`; `receipts/same_host_ab_v3_vs_daf09725.json`, `receipts/same_host_ab_env.txt`)
  compared pre-fix V3 commit `3c32261c` (`halo 6bade07b`, `native_bpe 84658ac1`, `csrc 1ed037ad`) against `daf09725` on
  the identical pinned 100,000-row sample, measuring **`21824.5 -> 35612.5 rows/s = 1.6317x (+63.17%)`** with the `map`
  tokenization stage **`2.16x`** faster (`3.660 s -> 1.692 s`) and 100% bit-exact batch digests (`content_sha256`
  identical). Final shipped commit `c177bbc1` adds the load-time aliased-vocab-ID guard and isolated-byte ordering fix
  in `hbpe_json_build.c` plus `test_gemma_aliased_vocab_ids_and_isolated_parity` (`50/50` Linux GCC 13 and macOS strict
  `-Werror` pytest pass) and was re-measured directly by the official 10-repeat 16-CPU `compare.py` run above.

## Rounding

All prose numbers are generated directly from committed JSON/text receipts by
`results/gemma4-26b-a4b-data-processing-cpu16/receipts/derive_numbers.py` (`--check` verified) and rounded
conservatively against the entry:

- Head rates, speedups, percentage gains, base seconds, and time saved are rounded **down** (`math.floor`).
- Base rates, noise margins, head seconds, and warm-up ratios are rounded **up** (`math.ceil`).
- The `result:` block in `competition/submission.yaml` is copied verbatim from `compare.py report` (plus `seed: null`).

## Randomness sources

- `result.json` records `seed: null` (no RNG seed or shuffle is used by `gemma4-26b-a4b-data-processing-cpu16`).
- Interleaved launch order (`warm-up-head`, `warm-up-base`, then alternating pairs) and noise-margin calculations follow
  the fixed deterministic rules in `scripts/benchmarks/reference/compare.py:103-113` and `judging.py:67-69`.
- Per-launch PID-owned temp dirs and compilation object paths vary across launches but are outside the Arrow batch
  digests, which matched bit-identically across all 10/10 measured repeats.

## Limits

- CPU text data processing only (`data-processing` category); measured on AMD EPYC 9555 (`16` pinned physical cores
  `0-15`) with local `/tmp` NVMe scratch/output. Other core counts, unpinned runs, and network filesystems were not
  benchmarked on this receipt.
- Requires a host C99 compiler (`$CC`, else `gcc` or `clang`) for per-launch temporary compilation; falls back cleanly
  to HF Rust `tokenizers` + TRL `_pack_bfd` when absent.
- Known limitations disclosed for post-flip cleanup:
  - `native_bpe` checks special added tokens rather than arbitrary non-special `added_tokens` entries;
  - lazy Parquet text-column projection reads only the configured text column on `mode="text"` splits, which can hide
    non-text/image columns if mixed into a text-mode Parquet file;
  - `o200k` U+017F contraction is fixed in this tree (inherited from `opt-hf` `58365573`), and aliased vocab IDs
    conservatively disable Gemma merge-adjacency cutting (`hbpe_json_build.c`).
- Test-probe disclosure: `tests/cpu/data/test_preprocess_terminator_resolution.py:52-64`
  (`_make_the_model_config_unreadable`) also stubs `preparation.prepare_text_splits_fast` and
  `tokenization.tokenize_text_dataset_fast` alongside `tokenization.coordinated_map` and does not change `halo/`.
