# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: `lovable`
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: `submit/opt-nemotron`
- Shared-code disclosure: the six CPU16 entries share one `native_bpe` engine (`halo/` `fca8e3a3`, unchanged in `submit/opt-nemotron`, `submit/opt-inkling` and `submit/opt-mistral`); the same engine serves the Nemotron, Qwen, gpt-oss, Gemma, Inkling and Mistral tokenizers, each timed on its own reference row ([source trees](../results/nemotron-3.5-lightning-data-processing-cpu16/receipts/source_trees.json)). This branch ships that tree unchanged. It ships exactly the `halo/` (`fca8e3a3`) and `tests/` (`05fd4338`) trees that [`result.json`](../results/nemotron-3.5-lightning-data-processing-cpu16/result.json) timed at `24b269df`. This entry reports the `nemotron-3.5-lightning-data-processing-cpu16` reference row.

## What changed and why

Halo’s [text preparation pipeline](../halo/data/pipeline/fast_text_prep.py) now reads local Parquet, tokenizes text with parallel C99 workers and packs tokens into Arrow batches in one process. This avoids handoffs between stages. Tests compare token IDs and sequence lengths. Our Inkling and Mistral entries use the same `halo/` tree; the Gemma (V3), GPT-OSS and HF entries change the engine further, so their trees differ ([source trees](../results/nemotron-3.5-lightning-data-processing-cpu16/receipts/source_trees.json)).

## Result

Measured on this branch’s head `24b269df` in the kit’s clock (the whole bake; imports and config parse run before it): **5,181.1 → 223,463.9 rows/s (43.1307×)** on the pinned FineWeb-Edu sample. Median time from launch to exit fell from **28.00 to 9.15 seconds** (3.06×), a difference of **18.85 seconds**.

Both versions ran on 16 pinned CPUs (0–15) of an AMD EPYC 9555 host. We discarded one warm-up per side and interleaved ten cold runs per side, without shuffle or a random seed. All four benchmark checks passed, including batch digests on every repeat. The speedup exceeded the 1.89% noise margin. [Benchmark](../results/nemotron-3.5-lightning-data-processing-cpu16/result.json)

This run supersedes the first measurement on Colab (16 pinned AMD EPYC 7B13 vCPUs) of commit `4e06b6ec`, outside this branch’s history: 2,937.3 → 130,467.6 rows/s (44.4176×), launch to exit 42.95 → 9.60 seconds ([superseded receipt](../results/nemotron-3.5-lightning-data-processing-cpu16/receipts/superseded_colab_result.json)). On that host, in three repeats per side, the final version delivered 0.9889× that commit’s rate, within ±8.52% noise. [Comparison](../results/nemotron-3.5-lightning-data-processing-cpu16/receipts/final_tree_x3_result.json)

On the Colab host, against the earlier engine `ca883d8e`, throughput rose from 81,942.3 to 128,640.8 rows/s. All ten batch digests matched. [Timing details](SUBMISSION_DETAILS.md#result)

## How to reproduce

Run the command below on `db5cca3f` and the submission branch, from each checkout root with separate scratch directories. Use CPUs 0–15 and no GPU. Allow two minutes for one cold run including data download and preparation (93.397 seconds measured).

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

## What it builds on

[Halo](https://github.com/whitecircle/halo) · [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) · [Unicode character data](../halo/data/pipeline/native_bpe/unicode_lut.py)

## Limits

Only single-rank CPU text workloads qualify. Other splits use Halo’s standard path. Unsupported pages can use PyArrow. Without a C compiler, Halo warns and uses Rust tokenizers and TRL packing. One test helper stubs both fast text entry points. [Fallbacks](SUBMISSION_DETAILS.md#general-workload-guarantee) · [Test limits](SUBMISSION_DETAILS.md#limits)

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

- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/opt-nemotron/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/9acf793ccdfb5442ee33a5809dc5e47556774bb7/public/opt-nemotron.
- Hugging Face: hosts this writeup (Space) and the agent trajectories dataset.
- RunPod: the timed runs, 16 pinned CPUs of an AMD EPYC 9555 host.
- Google Colab: earlier runs and cross-checks on 16 vCPUs (AMD EPYC 7B13).
- halo-autoresearch: our open-source research agent (https://github.com/ianakiara/halo-autoresearch) called OpenRouter (71 calls, 1.87M tokens, about $9.33 estimated at list rates), Firecrawl (about $0.21) and Tavily (about $0.42, not a partner) to propose and test ideas; no shipped change in this entry came from it.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
