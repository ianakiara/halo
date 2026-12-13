# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (`rev cdbee75f17c01a7cc42f958dc650907174af0554`)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: none (no partner API used; `partner_tracks: []`)
- Team lead: @ianakiara
- Branch of the public fork that holds the final code: `submit/opt-hf`
- Shared-code disclosure: lock `3cfa2fc4` (`halo/` `fca8e3a3`,
  `results/qwen3-4b-data-processing-cpu16/receipts/source_trees.json`) matched `submit/opt-nemotron`,
  `submit/opt-gemma`, `submit/opt-gpt-oss`, `submit/opt-inkling` and `submit/opt-mistral`; this candidate adds verified
  direct-vocab C99 (`hbpe_direct_verify.c`, 15 C files in the split build) and Python `noexec` relocation, so its `halo/` and `csrc/` trees
  differ. This entry reports `qwen3-4b-data-processing-cpu16`.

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

Headline: rows/s over the whole pinned text sample on 16 pinned CPUs: base **1910.6**, measured head **63334.8** =
**33.1502x (+3215.02%)**, noise ±15.43%, 1 of 1 points outside noise, all four kit checks passed (batch digests on
every repeat). Conditions: row `qwen3-4b-data-processing-cpu16`, one discarded warm-up and 10 interleaved cold
launches per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, Colab x86_64 host `33d4e98388da` (AMD EPYC 7B13,
16 pinned vCPUs 0-15; `receipts/host_info.txt`). Median seconds from launch to exit: base 61.15, measured head 10.4.

- Headline and lock runs: the 33.1502x receipt belongs to Colab commit `d455e0e6fa3660bdd09ae3d15189869cccfb6191`
  (`receipts/source_trees.json`); lock `3cfa2fc4` (`halo/` `fca8e3a3`, `5ba61108e90b`) vs `d455e0e6` (3 repeats/side):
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

## Limits

- CPU text data processing only.
- The reported paired benchmarks used CPUs 0-15 on the host above.
- The C99 path needs a host C compiler (`$CC`, else `gcc` or `clang`; `native_bpe/engine.py:164-174`); without one, it
  falls back as above.
- One existing test helper also stubs both fast text entry points
  ([`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md#limits)).

## Acknowledgment

Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
