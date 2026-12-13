# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: none
- Team lead: @ianakiara
- Branch of the public fork that holds the final code: `submit/opt-nemotron`

## What changed and why

Halo’s [text preparation pipeline](../halo/data/pipeline/fast_text_prep.py) now reads local Parquet, tokenizes text with parallel C99 workers and packs tokens into Arrow batches in one process. This avoids handoffs between stages. Tests compare token IDs and sequence lengths. Our Gemma, GPT-OSS, HF, Inkling and Mistral entries use the [same engine](../results/nemotron-3.5-lightning-data-processing-cpu16/receipts/source_trees.json).

## Result

**2,937.3 → 130,467.6 rows/s (44.4176×)** on the pinned FineWeb-Edu sample. Median time from launch to exit fell from **42.95 to 9.60 seconds**, a difference of **33.35 seconds**.

Both versions ran on 16 pinned AMD EPYC 7B13 vCPUs in Colab. We discarded one warm-up per side and interleaved ten cold runs per side, without shuffle or a random seed. All four benchmark checks passed, including batch digests on every repeat. The speedup exceeded the 5.60% noise margin. [Benchmark](../results/nemotron-3.5-lightning-data-processing-cpu16/result.json)

The measured commit `4e06b6ec` is outside this branch’s history. The final version shares its C code and adds Python changes. In three repeats per side the final version delivered 0.9889× the measured rate, within ±8.52% noise. [Comparison](../results/nemotron-3.5-lightning-data-processing-cpu16/receipts/final_tree_x3_result.json)

Against the earlier engine `ca883d8e`, throughput rose from 81,942.3 to 128,640.8 rows/s. All ten batch digests matched. [Timing details](SUBMISSION_DETAILS.md#result)

## How to reproduce

Run the command below on `db5cca3f` and the submission branch, from each checkout root with separate scratch directories. Use CPUs 0–15 and no GPU. Allow two minutes for one cold run including data download and preparation (93.397 seconds measured).

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

## What it builds on

[Halo](https://github.com/whitecircle/halo) · [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) · [Unicode character data](../halo/data/pipeline/native_bpe/unicode_lut.py)

## Limits

Only single-rank CPU text workloads qualify. Other splits use Halo’s standard path. Unsupported pages can use PyArrow. Without a C compiler, Halo warns and uses Rust tokenizers and TRL packing. One test helper stubs both fast text entry points. [Fallbacks](SUBMISSION_DETAILS.md#general-workload-guarantee) · [Test limits](SUBMISSION_DETAILS.md#limits)

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
