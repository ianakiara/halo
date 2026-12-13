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

Muse Glimmer trains small LoRA adapters while most weights stay frozen. We use rowwise FP8 for eligible frozen projections and keep the adapters in BF16. The MLP combines SwiGLU with the down projection and recomputes the activation in backward. A memory planner decides which layers can skip recomputation. Eligible short batches can use decoder CUDA graphs. See [the method and controls](SUBMISSION_DETAILS.md#what-changed-and-why).

## General-workload guarantee

The Muse Glimmer trainer selects paths by model, hardware, layout and memory. A failed FP8 probe keeps BF16 weights. Unsupported adapter calls use PEFT, and batches that need offload or multiple chunks skip graph replay. [Guards and fallbacks](SUBMISSION_DETAILS.md#general-workload-guarantee) apply independently of the reference row.

## Result

Steady tokens/s/GPU over seven paired points, base **1378.9**, this branch **4118.3** = **2.9868x (+198.68%)**. All seven points cleared the noise margin and passed all seven checks. The reference kit compared `db5cca3f2f529557a50dc9c76d116469dfbbdb32` with `3472e64d7d73fdf23a780071479b7799192efbff` on one RTX 6000 PRO for 25 steps with one discarded warm-up and three interleaved repeats per side. The two 8k labels count once.

- seq 1k, batch 1: 1443.2 -> 3934.5
- seq 1k, largest base batch the kit found (8): 1367.8 -> 4448.4
- seq 2k, batch 1: 1522.9 -> 4231.0
- seq 2k, largest base batch the kit found (5): 1327.8 -> 4297.0
- seq 4k, batch 1: 1354.4 -> 4202.0
- seq 4k, largest base batch the kit found (2): 1338.8 -> 4223.5
- seq 8k, batch 1: 1309.1 -> 3558.1
- seq 8k, largest base batch the kit found (1): 1309.1 -> 3558.1
- seq 16k / 32k, batch 1: the base does not fit; this branch 3025.1 / 2076.9 (head only: no paired checks, largest batch not probed)
- Randomness: both sides use training seed 42 for LoRA A initialization and dropout. Eligible fused calls use CUDA-seeded Philox. Data seed 42 leaves sequential row order unchanged. AdamW rounds stochastically using a fixed key, step and parameter name. No eval sampling, exam generator or bootstrap. See [seed sources](SUBMISSION_DETAILS.md#randomness-sources). All results are measured outputs. Point rates come from `results/muse-glimmer-30b-sft-lora-1gpu/result.json`. The kit derives geomeans and gain from them. See [rounding](SUBMISSION_DETAILS.md#rounding).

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

- FP8 is approximate. Mean training loss rose at every paired point within the kit tolerance. Peak GPU allocation rose on some shapes. Host offload needs spare RAM.
- On SM120, a separate FA4 test passed 24/24 packed gradient checks but failed 5/24 kernel checks. [Limits](SUBMISSION_DETAILS.md#limits) covers those failures, routing fixes and hardware scope.
- The speedup covers steps 6–25 at `3472e64d`. The [cold command](SUBMISSION_DETAILS.md#result) took 254 seconds at `73e56f11`. The later fixes through `103d3d1a` have no new sweep.

## Acknowledgment

Rules read and accepted by: @anispiderman, 2026-12-12 (team lead @ianakiara to add handle/date)
