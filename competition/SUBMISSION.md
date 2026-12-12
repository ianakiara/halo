# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it` (`rev 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `gemma4-26b-a4b-data-processing-cpu16`
- Best-use tracks: none (no partner API used; `partner_tracks: []`)
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `submit/opt-gemma`
- Shared-code disclosure: the engine code on this branch (its `halo/` git tree,
  `results/gemma4-26b-a4b-data-processing-cpu16/receipts/source_trees.json`) is identical to `submit/opt-nemotron`,
  `submit/opt-gpt-oss`, `submit/opt-hf`, `submit/opt-inkling` and `submit/opt-mistral`. This entry reports the
  `gemma4-26b-a4b-data-processing-cpu16` reference row.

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

Headline: rows/s over the whole pinned text sample on 16 pinned CPUs: base **2472.9**, measured head **77310.1** =
**31.2630x (+3026.30%)**, noise ±5.35%, 1 of 1 points outside noise, all four kit checks passed (batch digests on
every repeat). Conditions: row `gemma4-26b-a4b-data-processing-cpu16`, one discarded warm-up and 10 interleaved cold
launches per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, Colab x86_64 host `33d4e98388da` (AMD EPYC 7B13,
16 pinned vCPUs 0-15; `receipts/host_info.txt`). Median seconds from launch to exit: base 50.9, measured head 11.7.

- Headline and lock runs: Colab commit `c0bc3baac9cdb0cf3ae68d03e9a4a733711ef322`, outside this branch's history; this
  branch has the same C source tree plus Python hardening (`receipts/source_trees.json`). Checkout `70903b424781` with
  this branch's `halo/` tree vs that commit, 3 repeats per side: median-rate ratio 1.0354x, outside noise ±2.27%, kit
  checks passed ([receipt](../results/gemma4-26b-a4b-data-processing-cpu16/receipts/final_tree_x3_result.json)).
- Against the parent lock `39c662384ed8fbf79edf4677742a47a99f07dc6c`, measured head, same host: 59435.4 -> 76718.4
  rows/s = 1.2907x (+29.07%), noise ±7.39%, 10/10 batch digests matched.
- `run.minutes` 2: one cold `run.command` launch on CPUs 0-15, including download and data build, took 97.729 s on
  this branch's halo tree (head `70903b424781`; `receipts/cold_pinned_summary.json`).
- Randomness: no seed or shuffle in the row's config (`result.json` records `seed: null`); launch order and noise
  scoring follow fixed rules (`compare.py:103-113`, `judging.py:67-69`); random cache ids and temporary paths made
  during preparation vary but are outside the batch digests, which matched on every measured repeat
  ([sources](SUBMISSION_DETAILS.md#randomness-sources)).
- All results are measured outputs, receipts at `results/gemma4-26b-a4b-data-processing-cpu16/`; gains are arithmetic
  on the measured rates, rounded against the entry ([rounding](SUBMISSION_DETAILS.md#rounding)).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Paired comparison of the current checkout against the stock base:

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 10
```

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `google/gemma-4-26B-A4B-it` (`https://huggingface.co/google/gemma-4-26B-A4B-it`): reads tokenizer and config files
  at the pinned revision.
- Unicode 16.0 character data (Unicode License V3), compressed into
  `halo/data/pipeline/native_bpe/unicode_lut.py:1-7`.

## Limits

- CPU text data processing only.
- The reported paired benchmarks used CPUs 0-15 on the host above.
- The C99 path needs a host C compiler (`$CC`, else `gcc` or `clang`; `native_bpe/engine.py:163-173`); without one, it
  falls back as above.
- One existing test helper also stubs both fast text entry points
  ([`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md#limits)).

## Acknowledgment

Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
