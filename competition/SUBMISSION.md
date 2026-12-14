# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B` (revision: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md))
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `lovable`
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: `submit/opt-meta`

## What changed and why

Muse Glimmer trains small LoRA adapters while most weights stay frozen. We use rowwise FP8 for eligible frozen projections and keep the adapters in BF16. The MLP combines SwiGLU with the down projection and recomputes the activation in backward. A memory planner decides which layers can skip recomputation. Eligible short batches can use decoder CUDA graphs. See [the method and controls](SUBMISSION_DETAILS.md#what-changed-and-why).

## General-workload guarantee

The Muse Glimmer trainer selects paths by model, hardware, layout and memory. A failed FP8 probe keeps BF16 weights. Unsupported adapter calls use PEFT, and batches that need offload or multiple chunks skip graph replay. [Guards and fallbacks](SUBMISSION_DETAILS.md#general-workload-guarantee) apply independently of the reference row.

## Result

Headline: tokens/s/GPU, geometric mean over the 7 points both sides fit, higher is better: base **1378.9**, measured commit `2da71c43` **4118.3** = **2.9868x (+198.68%)**, 7 of 7 paired points outside noise, all seven kit checks passed at each paired point. Conditions: official reference kit (`scripts/benchmarks/reference/compare.py`), row `muse-glimmer-30b-sft-lora-1gpu`, 1x RTX 6000 PRO, 25 steps, one discarded warm-up + 3 interleaved repeats per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, measured commit `3472e64d7d73fdf23a780071479b7799192efbff` (tree changes since and environment: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md)). Points, base -> `3472e64d`, tokens/s/GPU:

- seq 1k, batch 1: 1443.2 -> 3934.5
- seq 1k, largest base batch the kit found (8): 1367.8 -> 4448.4
- seq 2k, batch 1: 1522.9 -> 4231.0
- seq 2k, largest base batch the kit found (5): 1327.8 -> 4297.0
- seq 4k, batch 1: 1354.4 -> 4202.0
- seq 4k, largest base batch the kit found (2): 1338.8 -> 4223.5
- seq 8k, batch 1: 1309.1 -> 3558.1
- seq 8k, largest base batch the kit found (1): 1309.1 -> 3558.1
- seq 16k / 32k, batch 1: the base does not fit; `2da71c43` 3025.1 / 2076.9 (head only: no paired checks, largest batch not probed)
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
- FlashAttention-4 (`flash-attn-4` `4.0.0b37`, BSD-3-Clause, `https://github.com/Dao-AILab/flash-attention`): the attention kernels of the direct SM120 path.
- CUTLASS DSL (`nvidia-cutlass-dsl`, `https://github.com/NVIDIA/cutlass`), which FlashAttention-4 compiles with. The timed run did not record its version; `uv.lock` pins 4.4.2 and `pyproject.toml` names 4.6.2 for the Docker image.
- UltraChat 200k (`https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`), split `train_sft` at `8049631c405ae6576f93f445c6b8166f76f5505a`: the reference row's data.
- Teammate work: the SM120 FlashAttention-4 routing builds on @anispiderman's commits `4a0628f1` (varlen guard, per-row position restarts, row split for gradient accumulation above 1) and `13096d31` (batch-1 regression revert, row-split guards).

## Limits

- FP8 is approximate. Mean training loss rose at every paired point within the kit tolerance. Peak GPU allocation rose on some shapes. Host offload needs spare RAM.
- On SM120, a separate FA4 test passed 24/24 packed gradient checks but failed 5/24 kernel checks. [Limits](SUBMISSION_DETAILS.md#limits) covers those failures, routing fixes and hardware scope.
- The speedup covers steps 6–25 at `2da71c43` (the kit ran `3472e64d`, the same `halo/` tree, which is not in this branch's history). The [cold command](SUBMISSION_DETAILS.md#result) took 254 seconds at `73e56f11`. The later fixes through `103d3d1a` have no new sweep; they make the shipped `halo/` tree (`99e06f3d`) differ from the timed one (`37e29a19`) in 3 files through 4 commits (`90ac9859`, `235548c1`, `355c0fc7`, `564475fc`).
- Known issue, not fixed here: on SM120+, when FA4 grouped-query attention gets unaligned multi-document
  `cu_seq_lens`, the per-document SDPA fallback runs without the `attention_mask` passed with them
  (`halo/models/families/muse_glimmer.py:1144-1166`; the next branch, `:1167-1168`, requires `attention_mask is None`).
- Known issue, not fixed here: under `torch.no_grad()`, `fp8_linear_fallback` sends eligible inputs to the FP8 GEMM
  without checking that they are BF16/FP16 on the weight's device (`halo/kernels/fp8_frozen_lora.py:833-845`; the
  dtype list is at `:51`), so FP32 or off-device evaluation inputs are not guarded.

## Platforms used

- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/opt-meta/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/c8ce711b232d7bb967175f45d4174169e83d6e5d/public/opt-meta.
- Hugging Face: hosts this writeup (Space) and the agent trajectories dataset.
- RunPod: timing on one NVIDIA RTX PRO 6000.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
