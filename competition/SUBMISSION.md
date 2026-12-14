# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603` (`rev a11f36bebf709121056b1dbcc943d1c6afbe494d`)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: `lovable`
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: `submit/opt-mistral`
- Shared-code disclosure: the six CPU16 entries share one `native_bpe` engine (`halo/` `fca8e3a3`, unchanged in `submit/opt-nemotron`, `submit/opt-inkling` and `submit/opt-mistral`); the same engine serves the Nemotron, Qwen, gpt-oss, Gemma, Inkling and Mistral tokenizers, each timed on its own reference row ([source trees](../results/mistral-small-4-data-processing-cpu16/receipts/source_trees.json)). This branch ships that tree unchanged. Its `halo/` tree (`fca8e3a3`) is the one [`result.json`](../results/mistral-small-4-data-processing-cpu16/result.json) timed at `ca4914f3`; only `tests/` differs (`54a71f51` timed, `05fd4338` shipped). This entry reports the `mistral-small-4-data-processing-cpu16` reference row.

## What changed and why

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
compiler, a gated run warns (`native_bpe/engine.py:415-422`), encodes with the Rust library
(`fast_text_prep.py:71-87`) and, when packing, uses TRL's packer (`fast_text_prep.py:930-953`,
`native_bpe/engine.py:1298-1299`). Which declines warn and which are silent:
[details](SUBMISSION_DETAILS.md#general-workload-guarantee); CPU tests check parity, fork safety and these fallbacks.

## Result

Headline, measured on checkout `ca4914f3` with this branch's `halo/` tree in the kit's clock (the whole bake; imports
and config parse run before it): rows/s over the whole pinned text sample on 16 pinned CPUs: base **2830.3**, this
branch **125314.0** =
**44.2771x (+4327.71%)**, noise ±7.30%, 1 of 1 points outside noise, all four kit checks passed (batch digests on
every repeat). Conditions: row `mistral-small-4-data-processing-cpu16`, one discarded warm-up and 10 interleaved cold
launches per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, Colab x86_64 host `33d4e98388da` (AMD EPYC 7B13,
16 pinned vCPUs 0-15; `receipts/host_info.txt`). Median seconds from launch to exit: base 44.34, this branch 9.7 (4.57x).

- Against the parent lock `fb1c59f377808641c921f40de1a0118c071b8562`, on Colab commit
  `31368128de3d30a5156b16ea44fe44f7eee40fa6` (outside this branch's history; same C source tree, without this branch's
  Python hardening; `receipts/source_trees.json`), same host: 82203.2 -> 124069.6 rows/s = 1.5093x (+50.93%), noise
  ±4.70%, 10/10 batch digests matched.
- 3 x10 runs passed the kit. The headline is the only one of this branch's code; the two earlier-revision runs on
  `31368128` read 21.1562x ±100.66% and 44.9339x ±3.32% noise ([details](SUBMISSION_DETAILS.md#result)).
- `run.minutes` 2: one cold `run.command` launch on CPUs 0-15, including download and data build, took 103.078 s on
  this branch's halo tree (head `0b4c4444fe1e`; `receipts/cold_pinned_summary.json`).
- Randomness: no seed or shuffle in the row's config (`result.json` records `seed: null`); launch order and noise
  scoring follow fixed rules (`compare.py:103-113`, `judging.py:67-69`); random cache ids and temporary paths made
  during preparation vary but are outside the batch digests, which matched on every measured repeat
  ([sources](SUBMISSION_DETAILS.md#randomness-sources)).
- All results are measured outputs, receipts at `results/mistral-small-4-data-processing-cpu16/`; gains are arithmetic
  on the measured rates, rounded against the entry ([rounding](SUBMISSION_DETAILS.md#rounding)).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Paired comparison of the current checkout against the stock base:

```bash
python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 10
```

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `mistralai/Mistral-Small-4-119B-2603` (`https://huggingface.co/mistralai/Mistral-Small-4-119B-2603`): reads
  tokenizer and config files at the pinned revision.
- Unicode 16.0 character data (Unicode License V3), compressed into
  `halo/data/pipeline/native_bpe/unicode_lut.py:1-7`.

## Limits

- CPU text data processing only.
- The reported paired benchmarks used CPUs 0-15 on the host above.
- The C99 path needs a host C compiler (`$CC`, else `gcc` or `clang`; `native_bpe/engine.py:163-173`); without one, it
  falls back as above.
- One existing test helper also stubs both fast text entry points
  ([`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md#limits)).
- Known issue, not fixed here: for tokenizers with the o200k pre-tokenizer pattern, the C pre-tokenizer does not
  treat `'ſ` (U+017F) as a contraction, unlike Hugging Face `tokenizers` (`native_bpe/csrc/hbpe_ascii_inl.h:6-14`);
  `opt-hf` carries the fix.
- Known issue, not fixed here: the native tokenize path loads `tokenizer.json` without the added-token check that
  `try_load_fast_text_tokenizer` runs (`fast_text_prep.py:740-760` against `fast_text_prep.py:284`), so rows with
  tokens added only by the tokenizer config can get different IDs.
- Known issue, not fixed here: for local Parquet, the column hint narrows the lazy schema to the text column
  (`fast_text_prep.py:518-521`) before the image-column check runs (`preparation.py:100-110`, called at `:204`), so
  an image column can go unreported and the bake keeps only the text.

## Platforms used

- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/opt-mistral/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/c8ce711b232d7bb967175f45d4174169e83d6e5d/public/opt-mistral.
- Hugging Face: hosts this writeup (Space) and the agent trajectories dataset.
- Google Colab: the timed runs and checks on 16 vCPUs (AMD EPYC 7B13).
- halo-autoresearch: our open-source research agent (https://github.com/ianakiara/halo-autoresearch) called OpenRouter (71 calls, 1.87M tokens, about $9.33 estimated at list rates), Firecrawl (about $0.21) and Tavily (about $0.42, not a partner) to propose and test ideas; no shipped change in this entry came from it.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
