# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B` (revision: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md))
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none (no partner API used; `partner_tracks: []`)
- Team lead: @ianakiara
- Branch of the public fork that holds the final code: `submit/opt-meta`

## What changed and why

This submission speeds up single-GPU LoRA SFT of `meta-models/Muse-Glimmer-30B` on text rows with zero edits to `halo/trainers/sft.py`. A selective-recompute planner (`halo/models/selective_recompute.py`) buys layer bypasses and selective saves within the memory budget and parks frozen weights in host memory; packed frozen projections with fused Philox LoRA dropout (`halo/kernels/lora_addmm.py`, `halo/kernels/lora_philox.py`) cut GEMMs and saved masks; FlashAttention-4 can run directly on the packed Q/K/V; long steps offload activations to pinned host RAM; fused decoder, head-loss and bf16 AdamW kernels cut launches. Mechanisms and selected switches: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md).

## General-workload guarantee

Halo's family-aware loader installs the Muse Glimmer patches (`apply_muse_glimmer_patches`); each fast path has its own guard, and a fallback can keep other eligible fusions. Weight packing, direct FlashAttention-4, the planner and offload are set up only for single-GPU LoRA SFT that `configure_muse_glimmer_lora` accepts, with further checkpointing and batch guards; head loss and row split have their own checks. Guards and fallbacks: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md).

## Result

Headline: tokens/s/GPU, geometric mean over the 7 points both sides fit, higher is better: base **1378.9**, this branch **4118.3** = **2.9868x (+198.68%)**, 7 of 7 paired points outside noise, all seven kit checks passed at each paired point. Conditions: official reference kit (`scripts/benchmarks/reference/compare.py`), row `muse-glimmer-30b-sft-lora-1gpu`, 1x RTX 6000 PRO, 25 steps, one discarded warm-up + 3 interleaved repeats per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, measured commit `3472e64d7d73fdf23a780071479b7799192efbff` (tree changes since and environment: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md)). Points, base -> this branch, tokens/s/GPU:

- seq 1k, batch 1: 1443.2 -> 3934.5
- seq 1k, largest base batch the kit found (8): 1367.8 -> 4448.4
- seq 2k, batch 1: 1522.9 -> 4231.0
- seq 2k, largest base batch the kit found (5): 1327.8 -> 4297.0
- seq 4k, batch 1: 1354.4 -> 4202.0
- seq 4k, largest base batch the kit found (2): 1338.8 -> 4223.5
- seq 8k, batch 1: 1309.1 -> 3558.1
- seq 8k, largest base batch the kit found (1): 1309.1 -> 3558.1
- seq 16k / 32k, batch 1: the base does not fit; this branch 3025.1 / 2076.9 (head only: no paired checks, largest batch not probed)
- Randomness: the reference row's training seed (the same on both sides) controls the LoRA `A` initialization and dropout (eligible fused calls on this branch use CUDA-seeded Philox); its data seed does not change the row order (rows are read in order; at paired points the kit matched each repeat's trained micro-batches to the base's); bf16 AdamW's stochastic rounding uses a fixed key with the step and parameter name on both sides. Eval sampling, exam generator, bootstrap: none (a timed benchmark; noise is a margin over the repeats). Values and sources by file and line: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md#randomness-sources). All results are measured outputs: the point rates in result come from a receipt at `results/muse-glimmer-30b-sft-lora-1gpu/result.json`, and the kit derives the headline geomeans, gain and per-point speedups from them (labelled in the detail file).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 2048x1
```

Full row sweep against the base (12 row labels; the 7 paired points above):

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

One GPU (`RTX 6000 PRO`); `scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml`, dataset `HuggingFaceH4/ultrachat_200k` (`train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`).

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `meta-models/Muse-Glimmer-30B` (`https://huggingface.co/meta-models/Muse-Glimmer-30B`)

## Limits

- Outside single-GPU LoRA SFT training, eligible forward calls can still use guarded fused kernels (see the guarantee). SM120 FA4 gradients against an fp32 reference, at every published point and both layer types (`scripts/competition/opt_meta/receipts/fa4_parity/VERDICT.txt`): through the direct path (gradients into the packed Q/K/V) 24/24 within the pre-registered bound; the FA4 call's own output and gradients 19/24, with 5 forms at 1.04-1.23x the bound (dense and varlen), so the pre-registered verdict is FAIL. On five fresh seeds each, those 5 forms are 0/5 over the bound at both levels, and the domain map's 1.09-1.26x dq misses recur at the same values with SDPA in place of FA4 (`scripts/competition/opt_meta/receipts/fa4_domain/VERDICT.txt`). In each tested varlen batch of several segments with an unaligned boundary, the worst dk or dv error from FA4's varlen kernel is 55-99x the bound, so on SM120 the direct path runs each segment as its own dense FA4 call; the published points (one segment, or dense) keep their kernels. A padded multi-row batch, or rows packed by position ids alone, does not take the direct path and still reaches FA4's varlen kernel through transformers.
- Measured on an RTX 6000 PRO (SM120); eligible fused bf16 AdamW updates batch tensors on SM100, SM103 and SM120 and use one tensor per fused launch on other CUDA devices.
- The planner can attempt its first plan before the measured window once an eligible baseline exists (it can replan later); spending GPU headroom on bypasses and saves can raise peak allocation, and offload reserves host RAM ([`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md)).

## Acknowledgment

Rules read and accepted by: @anispiderman, 2026-12-12 (team lead @ianakiara to add handle/date)
