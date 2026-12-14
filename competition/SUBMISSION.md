# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (`rev cdbee75f17c01a7cc42f958dc650907174af0554`)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: `lovable`
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: `submit/opt-hf`
- Shared-code disclosure: the six CPU16 entries share one `native_bpe` engine (`halo/` `fca8e3a3`, unchanged in `submit/opt-nemotron`, `submit/opt-inkling` and `submit/opt-mistral`); the same engine serves the Nemotron, Qwen, gpt-oss, Gemma, Inkling and Mistral tokenizers, each timed on its own reference row ([source trees](../results/qwen3-4b-data-processing-cpu16/receipts/source_trees.json)). This branch adds verified direct-vocab C99 (`hbpe_direct_verify.c`) and Python `noexec` relocation. It ships exactly the `halo/` (`b14e20ec`) and `tests/` (`8cf37aab`) trees that [`result.json`](../results/qwen3-4b-data-processing-cpu16/result.json) timed at `99fbc2ec`. This entry reports the `qwen3-4b-data-processing-cpu16` reference row.

## What changed and why

Each launch compiles a tokenizer library. One source file used to contain
two scanners. The compiler can now build the CL100K scanner (`hbpe_cl100k.c`) alongside the other ByteLevel
scanners (`hbpe_bpe_core.c`). Both use the same piece encoder (`hbpe_piece_inl.h`). For Qwen3 with `ignore_merges=false`,
the direct lookup still requires the byte-pair merges to produce the expected token ID.

The change speeds up text tokenization, Parquet reading, best-fit-decreasing packing and Arrow dataset writing in
Halo's 16-CPU dataset preparation. `halo/data/pipeline/native_bpe/` compiles a C99 + pthreads engine per launch into a
process-owned temporary directory, which tokenizes, decodes Parquet and packs; `halo/data/pipeline/fast_text_prep.py`
runs it in process and streams the packed rows to Arrow shards;
`halo/data/preprocessed/{preparation.py,prepare_dataset_tool.py,tokenization.py}` wire it into the tool's
single-process `mode="text"` runs. Tests give the same packed `input_ids` and `seq_lengths` with and without the
native module (`tests/cpu/data/test_native_bpe_and_fast_text_prep.py:337-363`;
[detail](SUBMISSION_DETAILS.md#what-changed-and-why)).

## General-workload guarantee

Only single-rank `mode="text"` runs of the dataset preparation tool that pass the fast-path gate
(`fast_text_prep.py:528-560`) take the in-process path: the C99 engine or, if it declines, the Rust `tokenizers`
library tokenizes the text, and lazy local Parquet can go through native Parquet readers first
(`fast_text_prep.py:1258-1292`, `fast_text_prep.py:903-913`). If the combined gate fails, splits are dispatched one by
one through Halo's standard path, which gates each text split again (`preparation.py:133-152`,
`tokenization.py:230-245`). A multi-process launch is refused (`prepare_dataset_tool.py:319-325`). Without a C
compiler, a gated run warns (`native_bpe/engine.py:422-429`), encodes with the Rust library
(`fast_text_prep.py:71-87`) and, when packing, uses TRL's packer (`fast_text_prep.py:930-953`,
`native_bpe/engine.py:1317-1318`). If `dlopen` fails on a `noexec` temporary mount, the loader relocates the built
`.so` at most once to an exec-capable directory outside interpreter/checkout trees (`native_bpe/engine.py:435-446`,
`1444-1481`) and warns and falls back only if relocation fails. Which declines warn and which are silent:
[details](SUBMISSION_DETAILS.md#general-workload-guarantee); CPU tests check parity, fork safety and these fallbacks.

## Result

Headline, measured on this branch's head `99fbc2ec` in the kit's clock (the whole bake; imports and config parse run
before it): rows/s over the whole pinned text sample on 16 pinned CPUs: base **4476.7**, head **113895.3** =
**25.4418x (+2444.18%)**, noise ±5.77%, 1 of 1 points outside noise, all four kit checks passed (batch digests on
every repeat). Conditions: row `qwen3-4b-data-processing-cpu16`, one discarded warm-up and 10 interleaved cold
launches per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, x86_64 host (AMD EPYC 9555, 16 pinned CPUs 0-15;
`receipts/epyc9555_host_info.txt`). Median seconds from launch to exit: base 30.95, head 9.7 (3.19x).

- Superseded first measurement: Colab commit `d455e0e6fa3660bdd09ae3d15189869cccfb6191` (`receipts/source_trees.json`)
  on Colab x86_64 host `33d4e98388da` (AMD EPYC 7B13, 16 pinned vCPUs 0-15): 1910.6 -> 63334.8 rows/s = 33.1502x,
  launch to exit 61.15 -> 10.4 s ([receipt](../results/qwen3-4b-data-processing-cpu16/receipts/superseded_colab_result.json)).
- Colab lock runs: lock `3cfa2fc4` (`halo/` `fca8e3a3`, `5ba61108e90b`) vs `d455e0e6` (3 repeats/side):
  ratio 1.0227x, within noise ±8.28%, kit checks passed
  ([receipt](../results/qwen3-4b-data-processing-cpu16/receipts/final_tree_x3_result.json)). These figures describe the earlier
  measured builds. They give no estimate of the split scanner’s incremental gain.
- Against parent lock `45adc052b0ca7a0f66f2f27971f8b2222e3990f5`, measured head `d455e0e6`, same host: 52659.9 ->
  63152.0 rows/s = 1.1992x (+19.92%), noise ±7.06%, 10/10 batch digests matched.
- `run.minutes` 2: one cold `run.command` launch on CPUs 0-15, including download and data build, took 91.7 s on lock
  checkout `5ba61108e90b` (`halo/` `fca8e3a3`; `receipts/cold_pinned_summary.json`).
- Randomness: no seed or shuffle in the row's config (`result.json` records `seed: null`); launch order and noise
  scoring follow fixed rules (`compare.py:103-113`, `judging.py:67-69`); random cache ids and temporary paths made
  during preparation vary but are outside the batch digests, which matched on every measured repeat
  ([sources](SUBMISSION_DETAILS.md#randomness-sources)).
- All results are measured outputs, receipts at `results/qwen3-4b-data-processing-cpu16/`; gains are arithmetic on the
  measured rates, rounded against the entry ([rounding](SUBMISSION_DETAILS.md#rounding)).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Paired comparison of the current checkout against the stock base:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 10
```

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `Qwen/Qwen3-4B-Instruct-2507` (`https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507`): reads tokenizer and config
  files at the pinned revision.
- Unicode 16.0 character data (Unicode License V3), compressed into
  `halo/data/pipeline/native_bpe/unicode_lut.py:1-7`.
- Teammate work: `halo/data/pipeline/native_bpe/csrc/hbpe_direct_verify.c` is byte-identical to @anispiderman's commit `55404ad4`, and the `noexec` relocation follows @anispiderman's `c0923035` and `55404ad4`.

## Limits

- CPU text data processing only.
- The reported paired benchmarks used CPUs 0-15 on the host above.
- The C99 path needs a host C compiler (`$CC`, else `gcc` or `clang`; `native_bpe/engine.py:164-174`); without one, it
  falls back as above.
- One existing test helper also stubs both fast text entry points
  ([`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md#limits)).
- Known issue, not fixed here: the native tokenize path loads `tokenizer.json` without the added-token check that
  `try_load_fast_text_tokenizer` runs (`fast_text_prep.py:740-760` against `fast_text_prep.py:284`), so rows with
  tokens added only by the tokenizer config can get different IDs.
- Known issue, not fixed here: for local Parquet, the column hint narrows the lazy schema to the text column
  (`fast_text_prep.py:518-521`) before the image-column check runs (`preparation.py:100-110`, called at `:204`), so
  an image column can go unreported and the bake keeps only the text.

## Platforms used

- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/opt-hf/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/c8ce711b232d7bb967175f45d4174169e83d6e5d/public/opt-hf.
- Hugging Face: hosts this writeup (Space) and the agent trajectories dataset.
- RunPod: the timed runs, 16 pinned CPUs of an AMD EPYC 9555 host.
- Google Colab: earlier runs and cross-checks on 16 vCPUs (AMD EPYC 7B13).
- halo-autoresearch: our open-source research agent (https://github.com/ianakiara/halo-autoresearch) called OpenRouter (71 calls, 1.87M tokens, about $9.33 estimated at list rates), Firecrawl (about $0.21) and Tavily (about $0.42, not a partner) to propose and test ideas; no shipped change in this entry came from it.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
