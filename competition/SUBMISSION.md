# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b` (`rev 6cee5e81ee83917806bbde320786a8fb61efebee`)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `gpt-oss-20b-data-processing-cpu16`
- Best-use tracks: none (no partner API used; `partner_tracks: []`)
- Team lead: @ianakiara
- Branch of the public fork that holds the final code: `submit/opt-gpt-oss`
- Shared-code disclosure: lock `77a6cf8a` (`halo/` `fca8e3a3`,
  `results/gpt-oss-20b-data-processing-cpu16/receipts/source_trees.json`) matched `submit/opt-nemotron`,
  `submit/opt-gemma`, `submit/opt-hf`, `submit/opt-inkling` and `submit/opt-mistral`; this candidate adds Python
  `noexec` relocation (`native_bpe/engine.py`), so its `halo/` tree differs (`csrc/` unchanged). This entry reports
  `gpt-oss-20b-data-processing-cpu16`.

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
compiler, a gated run warns (`native_bpe/engine.py:420-427`), encodes with the Rust library
(`fast_text_prep.py:71-87`) and, when packing, uses TRL's packer (`fast_text_prep.py:930-953`,
`native_bpe/engine.py:1315-1316`). If `dlopen` fails on a `noexec` temporary mount, the loader relocates the built
`.so` at most once to an exec-capable directory outside interpreter/checkout trees (`native_bpe/engine.py:433-444`,
`1442-1479`) and warns and falls back only if relocation fails. Which declines warn and which are silent:
[details](SUBMISSION_DETAILS.md#general-workload-guarantee); CPU tests check parity, fork safety and these fallbacks.

## Result

Headline: rows/s over the whole pinned text sample on 16 pinned CPUs: base **2458.0**, measured head **115946.7** =
**47.1726x (+4617.26%)**, noise ±32.85%, 1 of 1 points outside noise, all four kit checks passed (batch digests on
every repeat). Conditions: row `gpt-oss-20b-data-processing-cpu16`, one discarded warm-up and 10 interleaved cold
launches per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, Colab x86_64 host `33d4e98388da` (AMD EPYC 7B13,
16 pinned vCPUs 0-15; `receipts/host_info.txt`). Median seconds from launch to exit: base 50.3, measured head 10.1.

- Headline and lock runs: Colab commit `bbac7971b3e69cd173be851288db22977d4c6d14` (`receipts/source_trees.json`);
  timed checkout `9c68658d8b01` (`halo/` `fca8e3a3`, matching lock `77a6cf8a`; timed `tests/` `54a71f51`, lock
  `tests/` `05fd4338`) vs `bbac7971` (3 repeats/side): ratio 0.9836x, within noise ±9.14%, kit checks passed
  ([receipt](../results/gpt-oss-20b-data-processing-cpu16/receipts/final_tree_x3_result.json)). Candidate keeps `csrc/`
  unchanged; candidate Colab timing not yet measured.
- Against parent lock `4fb965b7d4454da623d8d7a732a922752732f2f4`, measured head `bbac7971`, same host: 79778.8 ->
  121882.3 rows/s = 1.5277x (+52.77%), noise ±4.63%, 10/10 batch digests matched.
- `run.minutes` 2: one cold `run.command` launch on CPUs 0-15, including download and data build, took 93.94 s on
  timed checkout `9c68658d8b01` (`halo/` `fca8e3a3`; `receipts/cold_pinned_summary.json`).
- Randomness: no seed or shuffle in the row's config (`result.json` records `seed: null`); launch order and noise
  scoring follow fixed rules (`compare.py:103-113`, `judging.py:67-69`); random cache ids and temporary paths made
  during preparation vary but are outside the batch digests, which matched on every measured repeat
  ([sources](SUBMISSION_DETAILS.md#randomness-sources)).
- All results are measured outputs, receipts at `results/gpt-oss-20b-data-processing-cpu16/`; gains are arithmetic on
  the measured rates, rounded against the entry ([rounding](SUBMISSION_DETAILS.md#rounding)).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

Paired comparison of the current checkout against the stock base:

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 10
```

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `openai/gpt-oss-20b` (`https://huggingface.co/openai/gpt-oss-20b`): reads tokenizer and config files at the pinned
  revision.
- Unicode 16.0 character data (Unicode License V3), compressed into
  `halo/data/pipeline/native_bpe/unicode_lut.py:1-7`.

## Limits

- CPU text data processing only.
- The reported paired benchmarks used CPUs 0-15 on the host above.
- The C99 path needs a host C compiler (`$CC`, else `gcc` or `clang`; `native_bpe/engine.py:164-174`); without one, it
  falls back as above.
- One existing test helper also stubs both fast text entry points
  ([`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md#limits)).

## Acknowledgment

Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
