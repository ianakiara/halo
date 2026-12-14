# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it` (`rev 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `gemma4-26b-a4b-data-processing-cpu16`
- Best-use tracks: `lovable`
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: `submit/opt-gemma`
- Shared-code disclosure: the six CPU16 entries share one `native_bpe` engine (`halo/` `fca8e3a3`, unchanged in `submit/opt-nemotron`, `submit/opt-inkling` and `submit/opt-mistral`); the same engine serves the Nemotron, Qwen, gpt-oss, Gemma, Inkling and Mistral tokenizers, each timed on its own reference row ([source trees](../results/gemma4-26b-a4b-data-processing-cpu16/receipts/source_trees.json)). This branch's V3.1 tree adds `opt-hf`'s direct-verify path, a Gemma-specific 2 KB merge-adjacency lookup with injective vocab-ID verification and GCC `-O1` JSON/BFD tuning. It ships exactly the `halo/` (`00a55c8c`) and `tests/` (`8fac7aab`) trees that [`result.json`](../results/gemma4-26b-a4b-data-processing-cpu16/result.json) timed at `c177bbc1`. This entry reports the `gemma4-26b-a4b-data-processing-cpu16` reference row.

## What changed and why

Speeds up text tokenization, Parquet reading, best-fit-decreasing packing and Arrow dataset writing in Halo's 16-CPU
preparation (`halo/data/pipeline/native_bpe/`, `fast_text_prep.py`, `halo/data/preprocessed/`). The C99 + pthreads
engine compiles 15 modular TUs in parallel per launch into a PID-owned temp dir, combining O(1) whole-word
direct-verify (`hbpe_direct_verify.c`, `hbpe_piece_inl.h`), an exact 2 KB Gemma Metaspace merge-adjacency table with
load-time aliased-ID guard and ASCII fast path (`hbpe_json_build.c`, `hbpe_bpe_gemma.c`), SWAR/ASCII pre-tokenization,
fused Snappy + Parquet V1 Thrift decoding, exact TRL-parity BFD packing, streaming Arrow IPC writes, and GCC `-O1` on
cold JSON/BFD TUs + single-copy BPE core (`engine.py`, `hbpe_bpe_core.c`). `50/50` CPU tests pass on Linux GCC 13 and
macOS strict `-Werror` with bit-exact `input_ids` and `seq_lengths` ([detail](SUBMISSION_DETAILS.md#what-changed-and-why)).

## General-workload guarantee

Only single-rank `mode="text"` runs passing the fast-path gate (`fast_text_prep.py:528-560`) use the in-process path;
all other splits fall back transparently to Halo's standard path (`preparation.py:133-152`, `tokenization.py:230-245`).
Multi-process launches are refused (`prepare_dataset_tool.py:319-325`). Without a host C compiler, gated runs warn
once and use HF Rust `tokenizers` + TRL `_pack_bfd` ([details](SUBMISSION_DETAILS.md#general-workload-guarantee)).

## Result

Measured directly on final code commit `c177bbc1` (`halo/` `00a55c8c`, `tests/` `8fac7aab`; zero code edits after
measurement; `kit_modified: false`):

- **Measured preparation clock (official metric, 100,000 FineWeb-Edu rows, 16 pinned CPUs):** base **4296.1** -> head
  **190845.9 rows/s** conservative (`4296.0 -> 190846.0` in `compare.py report`) = **44.4240x (+4342.40%)** (`23.277 s
  -> 0.5240 s`), noise ±3.16%, 1/1 points outside noise, prep warm-up **0.533 s** (prep warm-up ratio **1.018** <=
  4.0), 10/10 repeats passing all four kit checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`), 0/22
  fallback warnings.
- **Launch-to-exit wall clock:** base median **33.1 s** -> head **10.4 s** = **3.18x**, saving **22.75 s** in prep
  clock and **22.70 s** launch-to-exit; warm-up launch **10.4 s** (launch warm-up ratio **1.000**).
- **Conditions:** `gemma4-26b-a4b-data-processing-cpu16`, 1 warm-up + 10 interleaved cold launches per side vs
  `db5cca3f`, AMD EPYC 9555 (`16` pinned physical cores `0-15`, NUMA node 0, CPU-only GPU `0 MiB`, local `/tmp` NVMe;
  `receipts/host_info.txt`, `lscpu_full.txt`, `venv_identity.txt`).
- **Same-host separation vs prior `daf09725` (whose `31.2630x` EPYC 7B13 receipt measured `c0bc3baa`):** paired A/B on
  8 pinned vCPUs of `Intel(R) Xeon(R) CPU @ 2.20GHz` (`Linux 6.6.159+ x86_64`, `gcc 13.3.0`;
  `receipts/same_host_ab_v3_vs_daf09725.json`, `same_host_ab_env.txt`) compared pre-fix V3 `3c32261c` (`halo 6bade07b`,
  `native_bpe 84658ac1`, `csrc 1ed037ad`) vs `daf09725`: **21824.5 -> 35612.5 rows/s = 1.6317x (+63.17%)**, `map`
  **2.16x** faster, bit-exact digests; final `c177bbc1` adds the aliased-ID guard + isolated-byte fix (+1 test) and was
  re-measured directly on EPYC 9555.
- **`run.minutes` 2:** conservative (`10.4 s` once cached; `2 min` covers uncached download). Randomness: `seed: null`,
  fixed launch order and noise formula ([sources](SUBMISSION_DETAILS.md#randomness-sources),
  [rounding](SUBMISSION_DETAILS.md#rounding)). Receipts: `results/gemma4-26b-a4b-data-processing-cpu16/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 10
```

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `google/gemma-4-26B-A4B-it` (`https://huggingface.co/google/gemma-4-26B-A4B-it`) at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Unicode 16.0 data (Unicode License V3; `halo/data/pipeline/native_bpe/unicode_lut.py:1-7`)

## Limits

- CPU text data processing only; measured on AMD EPYC 9555 (`16` pinned cores `0-15`, local `/tmp` NVMe). Requires a
  host C99 compiler (`$CC`, `gcc`, `clang`), else falls back to HF Rust + TRL `_pack_bfd`.
- Known issues disclosed for post-flip cleanup: `native_bpe` skips non-special `added_tokens` checks; lazy Parquet
  text projection hides non-text/image columns if mixed into a text-mode Parquet file (`o200k` U+017F and Gemma aliased
  vocab IDs are handled in this tree). One test helper stubs fast entry points ([`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md#limits)).

## Platforms used

- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/opt-gemma/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/9acf793ccdfb5442ee33a5809dc5e47556774bb7/public/opt-gemma.
- Hugging Face: hosts this writeup (Space) and the agent trajectories dataset.
- RunPod: the timed runs (16 pinned CPUs, AMD EPYC 9555).
- Google Colab: earlier checks (AMD EPYC 7B13).
- halo-autoresearch: our open-source research agent (https://github.com/ianakiara/halo-autoresearch) called OpenRouter (71 calls, 1.87M tokens, about $9.33 estimated at list rates), Firecrawl (about $0.21) and Tavily (about $0.42, not a partner) to propose and test ideas; no shipped change in this entry came from it.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

Rules read and accepted by: @ianakiara, 2026-12-13; @anispiderman, 2026-12-12
