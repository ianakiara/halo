# Submission details: opt-hf

Linked from [`SUBMISSION.md`](SUBMISSION.md), which is kept to one page. The sections below hold the long-form text
that `SUBMISSION.md` carried before the one-page trim, with the corrections listed in the change notes made in place,
plus the rounding rule and the source of each random value.

## Rounding

- Prose rounds against the entry (`AGENTS.md:79`): this branch's rates and ratios down, the base's rates up, noise
  margins up, the base's launch seconds down and this branch's up, to hundredths. Exact values and their sources:
  `results/qwen3-4b-data-processing-cpu16/receipts/derived_numbers.json`, written by
  `results/qwen3-4b-data-processing-cpu16/receipts/derive_numbers.py` from the committed receipts.
- The `result:` block of `competition/submission.yaml` is the kit's print (`compare.py report`,
  `judging.build_result_block`) plus the template's `seed: null` line, which the kit leaves out for a data-processing
  row and `README.md:181` says to keep; it rounds to the nearest value at its own precision and is not edited by hand.

## Randomness sources

- Seeds: none. `results/qwen3-4b-data-processing-cpu16/result.json` records `seed: null`, and the row's preparation
  config (`scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml:5-14`) sets no seed or shuffle:
  `mode: text`, `pack_sequences: true`, `packing_strategy: bfd`, `max_length: 4096`; the input is the pinned
  FineWeb-Edu sample the row names.
- Launch order: `launch_plan` (`scripts/benchmarks/reference/compare.py:103-113`) pairs one base and one head launch
  per repeat and alternates which side goes first by the point and repeat index, a fixed rule.
- Noise margin: `NOISE_MARGIN` and `NOISE_DEVIATIONS` (`scripts/benchmarks/reference/judging.py:35-36`) set
  `max(NOISE_MARGIN, NOISE_DEVIATIONS * repeat_deviation(base, head))` (`judging.py:67-69`), a fixed formula over the
  measured repeats; there is no bootstrap or resample.
- Cache fingerprint: `datasets.fingerprint.generate_random_fingerprint()` names each prepared table
  (`halo/data/pipeline/fast_text_prep.py:978,1223,1277,1291`). It is a random cache id kept with the prepared table's
  metadata, outside the batch digests the kit compares (`judging.py:346`); those matched the base on every measured
  repeat of each run here (10 per side in the 10-repeat runs, 3 in the tree check).
- Temporary names: the compiler's build directory (`halo/data/pipeline/native_bpe/engine.py:102`), a streamed split's
  staging directory (`halo/data/pipeline/fast_text_prep.py:1076`) and, when they are needed, a backup directory
  (`fast_text_prep.py:1324`) and a reshard directory (`fast_text_prep.py:1420`) get random names from
  `tempfile.mkdtemp`. The staging directory holds the Arrow token shards and is renamed into place as the split's
  output; the names vary, the token data does not, and none of the names enters the batch digests.

## What changed and why

The change speeds up text tokenization, Parquet reading, best-fit-decreasing packing, and Arrow dataset writing in
Halo's 16-CPU dataset preparation. The reference kit's measured runs matched the base's batch digests on all 10
repeats (`batch_digests ok`, below), and the test fixtures give the same packed `input_ids` and `seq_lengths` with the
native module present and removed (`tests/cpu/data/test_native_bpe_and_fast_text_prep.py:337-363`). The changed files:

- `halo/data/pipeline/native_bpe/` (`engine.py`, `unicode_lut.py`, 15 modular C99 translation units listed in
  `engine.py:341-357`, and headers under `csrc/`): compiles a self-contained C99 + pthreads shared library in parallel
  across 15 translation units per launch into a PID-owned temporary directory (`_OwnedTempDir`, removed on normal
  exit, best effort, by the creating PID only, `engine.py:98-107`, `engine.py:431-432`; fork handlers reset the lock
  and prewarm-thread state and keep a finished library load, `engine.py:118-146`; if `dlopen` fails on a `noexec`
  mount, `_relocate_and_load_from_noexec` relocates the built `.so` at most once to an exec-capable alternate parent
  excluding interpreter directories and the Halo checkout, `engine.py:435-446`, `1444-1481`, and warns and falls back
  only if relocation fails). Includes a C99
  `tokenizer.json` parser that reads the whole file (`hbpe_json_build.c:345`) and can resolve merges in parallel
  (`hbpe_json_build.c:429-470`), verified direct vocabulary lookup (`hbpe_direct_verify.c`, `hbpe_piece_inl.h`),
  SWAR/ASCII fast-path pre-tokenization fused into hot-TU encoding (`hbpe_ascii_inl.h`, `hbpe_pretok.c`,
  `hbpe_bpe_merge.c`), an embedded compressed Unicode 16.0 two-level lookup table
  (`halo/data/pipeline/native_bpe/unicode_lut.py:3`; 4352 + 36864 bytes once expanded,
  `halo/data/pipeline/native_bpe/engine.py:332`) for UTF-8 pre-tokenization (`hbpe_pretok_utf8.c`) and the NFC safety
  check (`hbpe_pretok.c:214`), ByteLevel encoding (`hbpe_piece_inl.h:5`) and `<0xNN>` byte fallback
  (`hbpe_bpe_gemma.c:182`), high-bit short-piece cache-slot mixing (`hbpe_common.h`, `hbpe_piece_inl.h`), stack-local
  per-worker output headers (`hbpe_parquet.c`, `hbpe_bpe_batch.c`), fused multithreaded Snappy + scatter-free Parquet
  V1 Thrift decoding with LPT worker scheduling (`hbpe_snappy.c`, `hbpe_parquet.c:1190-1194`; the C code can use fewer
  workers than the 16 pinned CPUs, `hbpe_parquet.c:1188`), a Best-Fit-Decreasing (BFD) packer over a two-level bitset
  of 64-bit words (`hbpe_bfd.c:20-23`) whose output matches TRL `_pack_bfd` exactly in the tests
  (`test_pack_bfd_arrow_matches_trl_exact_across_multi_batch_and_overflow`), and zero-flat-ids streaming Arrow IPC
  shard emission with error-path partial shard unlink (`pq_unlink_shard_range` in `hbpe_parquet.c`). Parquet metadata
  declines for an unsupported schema, codec or encoding warn once per key via `_warn_fallback_once`, while the
  row-group, missing-column and dictionary-offset checks decline silently (`engine.py:995-1040`); the in-memory
  readers warn once on page-layout status `10` (`engine.py:1114,1205`).
- `halo/data/pipeline/fast_text_prep.py`: orchestrates the in-process fast text path (`FastTextTokenizer`, lazy local
  Parquet read with column projection, fused C99 tokenization + BFD packing, fork-safe ref-counted Rayon thread-pool
  env scoping that preserves idle-fork env vars and clamps active-scope child forks to single-threaded mode,
  untruncated Rust fallback `_untruncated_backend`, and zero-flat-ids streaming K-shard Arrow IPC writes with staged
  directory publishing (two renames when the split exists, with a best-effort restore of the old split if the second
  rename fails, `fast_text_prep.py:1317-1334`) and `BaseException` cleanup). Not every fallback warns: the backend,
  reasoning-effort, multi-rank, tokenizer, storage and column-type checks in `can_use_fast_text_path`, native errors
  or declined batches, and the streaming path's status `10`/`11` declines (`fast_text_prep.py:1109,1175`) log once per
  key through `_warn_fallback`; a `ValueError` or `OSError` while streaming is caught only to remove the staging
  directory and is raised again (`fast_text_prep.py:1192-1199`), while a VLM or non-text run and the eligibility
  checks in `try_load_fast_text_tokenizer` move to the next path without a warning.
- `halo/data/preprocessed/{preparation.py,prepare_dataset_tool.py,tokenization.py}`: wires the fast text path and
  early pre-`PartialState` per-launch compiler prewarm (`prepare_dataset_tool.py:299-317`) into the dataset
  preparation tool's single-process `mode="text"` Hugging Face tokenizer runs. When any split fails the combined gate,
  the splits go one by one through Halo's standard dispatch (`preparation.py:133-152`, `tokenization.py:230-245`), and
  the tool refuses a multi-process launch before it tokenizes (`prepare_dataset_tool.py:319-325`).

## General-workload guarantee

Only single-rank `mode="text"` runs of the dataset preparation tool (`preprocess_dataset`) that pass the fast-path
gate (`fast_text_prep.py:528-560`) take the in-process path; whether the C99 engine supports the tokenizer is decided
separately when it loads (`fast_text_prep.py:265-269`). Lazy local Parquet can go through native Parquet readers first
(`fast_text_prep.py:1258-1292`, `fast_text_prep.py:967-973`); gated text is tokenized by the C99 engine or the Rust
library (`fast_text_prep.py:903-913`). In that tool, when the combined gate fails, the splits go one by one through
Halo's standard dispatch, which gates each text split again (`tokenization.py:230-245`) and sends VLM splits to
`tokenize_vlm_dataset` (`tokenization.py:374`); non-text modes, VLM runs and non-HF tokenizer backends take Halo's
standard path (`tokenization.py:230-245`, `preparation.py:133-152`); chat and VLM preparation are outside this text
fast path. Which declines warn once per key and which are silent is listed above; a streaming `ValueError` or
`OSError` propagates after cleanup (`fast_text_prep.py:1192-1199`). On a run that passes the gate, a host without a C
compiler logs one warning (`native_bpe/engine.py:422-429`) and stays in process: it encodes with the Hugging Face
`tokenizers` Rust library via `_untruncated_backend` (`fast_text_prep.py:71-87`) and, when packing is on, packs with
TRL's packer (`fast_text_prep.py:930-953`; for BFD, `pack_bfd_arrow` hands off to TRL when the C library is missing,
`native_bpe/engine.py:1317-1318`), not with stock Halo. A `tokenizer.json` the C99 loader rejects at load time logs a
warning (`native_bpe/engine.py:609-625`; an exception while loading is dropped without one,
`fast_text_prep.py:265-269`); the tool then uses the Rust `tokenizers` tokenizer, or `AutoTokenizer` when that one
fails to load or is declined for its token metadata (`fast_text_prep.py:241-323`, `prepare_dataset_tool.py:90-98`).
Test suites under `tests/cpu/data/` (`test_native_bpe_and_fast_text_prep.py`, `test_native_bpe_pretok_and_snappy.py`,
`test_parquet_scatter_free_and_kshard_io.py`, `test_native_bpe_wave2_compile_and_fusion.py`,
`test_native_bpe_compile_fallback.py`) verify exact token-ID
parity on synthetic tokenizers of four families (`test_native_bpe_and_fast_text_prep.py:214`) and, on a separate
fixture, BFD packing parity against TRL, direct-vocab boundaries, Snappy/SWAR/UTF-8 edge cases, strict C99 `-Werror`
compilation, zero-flat-ids streaming K-shard Arrow parity, fork safety, Rayon env preservation and restoration,
untruncated Rust fallback, split publishing rollback on a simulated rename failure, error-path shard cleanup, and
warn-once fallback logging.

## Result

Official result, re-timed on 2026-12-13 on this branch's head `99fbc2ec236d45e83765fd13380909ac4a4418c0` against stock base
`db5cca3f2f529557a50dc9c76d116469dfbbdb32` with `compare.py`: one discarded warm-up and 10 interleaved cold launches
per side on 16 pinned CPUs 0-15 of an x86_64 host (AMD EPYC 9555, 2 sockets x 64 cores x 2 threads = 256 CPUs, CPUs 0-15 on NUMA node 0;
`Linux 6.8.0`, `gcc 13.3.0`, the same Python and package versions as below). Kit clock
`4476.7 -> 113895.3 rows/s` = **`25.4418x (+2444.18%)`**, noise `+/-5.77%`, `1` of `1` points outside noise, all
four kit checks passed on every repeat; median launch to exit `30.95 s` -> `9.7 s`. Receipts: `result.json`,
`receipts/epyc9555_report.txt`, `receipts/epyc9555_host_info.txt`, `receipts/epyc9555_lscpu_full.txt`,
`receipts/epyc9555_venv_identity.txt`, logs `logs/epyc9555_vs_db5cca3f/`. It supersedes the first stock-base
measurement on Colab (the first two bullets below; receipt now `receipts/superseded_colab_result.json`, logs
`logs/vs_db5cca3f/`). The other comparisons below remain Colab measurements, not mixed with this host's numbers.

Stock-base and incremental lock comparisons were measured with `scripts/benchmarks/reference/compare.py` on a Colab
x86_64 host (AMD EPYC 7B13, 12 guest-visible cores x 2 threads = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs), runtime
`33d4e98388da` (the host name in `receipts/host_info.txt`; CPU model, core and SMT layout and kernel in
`receipts/lscpu_full.txt`). Each run used cold launches, one discarded warm-up, and 10 interleaved repeats per side.
Both receipts were recorded on measured commit `d455e0e6fa3660bdd09ae3d15189869cccfb6191`, a Colab build outside this
branch's history (code trees per `receipts/source_trees.json`: `halo/` `f3ae4860dbc5b2351c5ca1f852d9daa7a87d7d57`,
`halo/data/pipeline/native_bpe` `66c12d394f3de578bce178c380b6f8c7d25f9a82`, `native_bpe/csrc`
`f579cfb86832198c3675fe24c964a6acc3764ae6`, `tests/` `2535c227680e11d2cd45c34299f6ea9bf08a3ac6`). Relative to that
measured tree, lock `3cfa2fc4` (checkout `5ba61108e90b68f34c534d06cb064d0c1884ed16`) added Python-only hardening
(warn-once logging on more Parquet metadata and page-status declines, idle-fork Rayon env preservation and child
single-thread clamp, staged split-dir swap with a best-effort restore and `BaseException` cleanup, lowercase mutable
module state names, plus unit tests), giving lock trees `halo/` `fca8e3a3d1acae8aba885e690c586542bf262f66`, `native_bpe`
`7ecd5293a5856aa54053939ac5d17dd23c26a11c`, `native_bpe/csrc` `f579cfb86832198c3675fe24c964a6acc3764ae6` (the same git
tree as measured, so byte-identical C sources), and `tests/` `05fd43386d555bf07511ae30115452cd4d4d29da`. This candidate
adds verified direct-vocab C99 support for `ignore_merges=false` (`hbpe_direct_verify.c`, 15 C files in the split build) and Python
load-triggered `noexec` relocation in `native_bpe/engine.py`; the official result above times this candidate, and the following Colab timings are historical (the superseded
33.1502x receipt belongs to `d455e0e6` and the 3-repeat and cold-launch timings belong to lock `3cfa2fc4` / checkout
`5ba61108e90b`). Prose rounds against the entry (this branch's rates
and ratios down, the base's rates up, noise margins up, the base's launch seconds down and this branch's up); the
structured `result:` YAML block in `competition/submission.yaml` is the print of
`scripts/benchmarks/reference/compare.py report` (`judging.build_result_block`) plus the template's `seed: null` line
(`README.md:181`), and raw medians live verbatim in the committed receipt JSONs:

- Superseded first measurement (see above): kit clock (the whole bake; imports and config parse run before it) vs stock base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` on Colab x86_64 host (AMD EPYC 7B13, 12
  guest-visible cores x 2 threads = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs) (runtime `33d4e98388da`):
  `1910.6 -> 63334.8 rows/s` = **`33.1502x (+3215.02%)`**, noise `+/-15.43%`, `1` of `1` points outside noise.
- Superseded: median launch-to-exit wall time vs `db5cca3f` on Colab x86_64 host (AMD EPYC 7B13, 12 guest-visible cores x 2
  threads = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs) (runtime `33d4e98388da`): base `61.15 s` -> measured head
  `10.4 s`.
- Kit checks passed: `inputs ok` and `batch_digests ok` over the 10 repeats per side, `cold_launches ok` (the head's
  warm-up against its measured median, `judging.py:304`) and `whole_launch ok` (median launch saving,
  `judging.py:435`), `0/10` native-engine load/shard-path fallbacks logged (per-row Rust fallback remains available
  for unsupported rows).
- Kit receipts: `results/qwen3-4b-data-processing-cpu16/result.json` (the official run above) and
  `results/qwen3-4b-data-processing-cpu16/receipts/superseded_colab_result.json` (the superseded Colab run).
- Same-runtime whole-commit comparison against parent lock `45adc052b0ca7a0f66f2f27971f8b2222e3990f5` on Colab x86_64
  host (AMD EPYC 7B13, 12 guest-visible cores x 2 threads = 24 vCPUs, 16 pinned vCPUs 0-15, 4 SMT pairs) (runtime
  `33d4e98388da`): a paired 10-repeat A/B comparing `native_bpe` tree `e905e09aedf6ef1ebb840f2286bbc8a1b88f04c7`
  against measured `66c12d394f3de578bce178c380b6f8c7d25f9a82` (prior lock `csrc` tree
  `e7058df354f1596eab315cf1c360ac5da89dc711`, measured `f579cfb86832198c3675fe24c964a6acc3764ae6`, per `receipts/source_trees.json`) measured
  `52659.9 -> 63152.0 rows/s` = **`1.1992x (+19.92%)`**, noise `+/-7.06%`, `10/10` `batch_digests ok`, `0/10`
  native-engine load/shard-path fallbacks logged. Its kit receipt:
  `results/qwen3-4b-data-processing-cpu16/ab_vs_lock_33d4e983.json`.
- Same-runtime check of measured head `d455e0e6` against the prior wave-2 head `51d4c95e`: median-rate ratio `1.0006x`
  (rounded down), within the ±3.55% noise, `10/10` `batch_digests ok`.
- Environment and hardware: Colab x86_64 host (AMD EPYC 7B13, 12 guest-visible cores x 2 threads = 24 vCPUs, 16 pinned
  vCPUs 0-15, 4 SMT pairs), `Linux 6.6.159+`, `gcc 13.3.0`, `Python 3.12.3`, `datasets 5.0.1`, `tokenizers 0.23.1`,
  `transformers 5.24.1`, `pyarrow 24.0.0` (`receipts/superseded_colab_result.json` `versions`; kernel in `receipts/lscpu_full.txt`, compiler in
  `receipts/host_info.txt`), CPU-only, scratch and output under `/tmp` (`logs/vs_db5cca3f/compare.log`). Each
  comparison was paired within runtime `33d4e98388da` without mixing numbers across hosts.
- Lock `3cfa2fc4`'s `halo/` tree (`fca8e3a3d1acae8aba885e690c586542bf262f66`, checkout `5ba61108e90b68f34c534d06cb064d0c1884ed16`,
  `receipts/final_tree_x3_result.json`) against measured `d455e0e6fa3660bdd09ae3d15189869cccfb6191`, 3 interleaved
  repeats per side, same host: median-rate ratio `1.0227x`, within the ±8.28% noise, all kit checks passed.

## Limits

- CPU text data processing only (`data-processing` category).
- The official result was measured on an x86_64 host (AMD EPYC 9555, 16 pinned CPUs 0-15 on NUMA node 0), the other
  comparisons on a Colab x86_64 host (AMD EPYC 7B13, 12 guest-visible cores x 2 threads = 24 vCPUs, 16 pinned vCPUs 0-15,
  4 SMT pairs), both with local temporary disk scratch/output; other core counts, unpinned runs, and network filesystems
  were not benchmarked on these receipts.
- The C99 path needs a host C compiler (`$CC`, else `gcc` or `clang`; `native_bpe/engine.py:164-174`) for per-launch
  temporary compilation. Without one, a run that passes the fast-path gate logs a warning, encodes in process with the
  Hugging Face `tokenizers` Rust library and, when packing is on, packs with TRL's packer, as described above.
- Test-probe disclosure: `tests/cpu/data/test_preprocess_terminator_resolution.py:52-64`
  (`_make_the_model_config_unreadable`) also stubs `preparation.prepare_text_splits_fast` and
  `tokenization.tokenize_text_dataset_fast` to raise `_Tokenized` alongside `tokenization.coordinated_map` and does
  not change `halo/`.
