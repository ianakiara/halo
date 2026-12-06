# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B` (`rev 1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none (no partner API used; `partner_tracks: []`)
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `submit/opt-meta`

## What changed and why

This submission speeds up single-GPU LoRA SFT of `meta-models/Muse-Glimmer-30B` on text rows while preserving step-1 loss, loss trajectory, batch digests, and parameter updates with zero edits to `halo/trainers/sft.py`:

- **Selective-recompute planner & host parking (`halo/models/selective_recompute.py`, `halo/models/families/muse_glimmer.py`):** Profiles peak GPU memory under full layer checkpointing on the first two steps of each batch shape, budgets against device memory minus reserve (`HALO_MUSE_GLIMMER_DEVICE_RESERVE_MIB`, `HALO_MUSE_GLIMMER_LONG_DEVICE_RESERVE_MIB`), buys layer bypass and selective saves of frozen projection outputs, and corrects later budgets if real peak exceeds the plan. Parks the frozen vision tower/adapter/projector (`HALO_MUSE_GLIMMER_PARK_VISION`) and frozen input embedding (`HALO_MUSE_GLIMMER_PARK_EMBEDDING`) on host memory during text-only steps.
- **Packed frozen projections & direct FA4 (`halo/kernels/lora_addmm.py`, `halo/models/families/muse_glimmer.py`):** Packs frozen Q/K/V and gate/up weights per layer with a LoRA `addmm` epilogue so the base input gradient runs as one GEMM, and dispatches direct FlashAttention-4 on whole unpadded rows (varlen rows take the stock path).
- **Fused decoder & optimizer kernels (`halo/kernels/{centered_rmsnorm,fused_rope,fused_softcap_ce,gated_sigmoid,rounded_swiglu}.py`, `halo/optimizers/adamw_bf16.py`):** Fuses centered RMSNorm with the residual add, weightless RMSNorm with RoPE, the sigmoid output gate, a SwiGLU rounding SiLU like eager, frozen-BF16 softcap cross-entropy head loss over valid-label rows, and a multi-tensor bf16 AdamW launch on SM120.
- **Route D single-GPU SFT subclass (`scripts/training/sft.py`):** Keeps all trainer changes inside `scripts/training/sft.py` (`0` sensitive trainer files modified), adding 1-row forward+backward micro-chunking for multi-row Muse Glimmer steps (`HALO_SFT_ROW_SPLIT`) and pre-step kernel warm-up.

## General-workload guarantee

All Muse Glimmer fast paths activate only for single-GPU LoRA SFT on text rows; multi-rank launches, full fine-tuning, mixed adapter setups, evaluation, and varlen attention rows fall back to the stock Halo paths, and image/video batches move the vision tower back to GPU and re-measure.

## Result

Measured with the official reference kit (`scripts/benchmarks/reference/compare.py`) on `muse-glimmer-30b-sft-lora-1gpu` (1x RTX 6000 PRO, 25 steps, seed 42, 1 discarded warm-up + 3 interleaved repeats per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, measured commit `b00e468983fb2d13aaa62074eb0bd88d108824dd` (pre-squash tree `84d27049c9ed9289b6ec2c82684cfef9ba2b4fa5`; `halo/` tree `a29ee74e459f2652f667f68493a77bc1d7bc9940` and `scripts/` tree `87ea906c1c21e74a826332f68506d3954c0fc096` byte-identical to `b00e468983fb2d13aaa62074eb0bd88d108824dd`) (only `competition/`, `results/`, and the ragged varlen xfail in `tests/gpu/kernels/test_muse_glimmer_fa4_sm120.py` changed after measurement)):

- **Headline (geomean over all base-fitting points):** `1352.8 -> 2293.8 tokens/s/GPU` = **`1.6956x (+69.56%)`**, `7 of 7` points outside noise.
- **Checks passed on every repeat:** `finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok`.
- `seq 1k, batch 1`: `1357.9 -> 1395.7 tokens/s/GPU` (`1.028x`, `61.0 -> 58.8 GiB`)
- `seq 1k, largest batch (8)`: `1355.0 -> 2821.6 tokens/s/GPU` (`2.082x`, `84.7 -> 69.6 GiB`)
- `seq 2k, batch 1`: `1488.8 -> 2455.1 tokens/s/GPU` (`1.649x`, `64.4 -> 65.8 GiB`)
- `seq 2k, largest batch (5)`: `1314.6 -> 2707.0 tokens/s/GPU` (`2.059x`, `91.5 -> 78.2 GiB`)
- `seq 4k, batch 1`: `1339.3 -> 2414.9 tokens/s/GPU` (`1.803x`, `71.2 -> 80.0 GiB`)
- `seq 4k, largest batch (2)`: `1326.1 -> 2555.3 tokens/s/GPU` (`1.927x`, `84.7 -> 83.4 GiB`)
- `seq 8k, batch 1`: `1296.4 -> 2068.7 tokens/s/GPU` (`1.596x`, `84.7 -> 87.5 GiB`)
- `seq 8k, largest batch (1)`: `1296.4 -> 2068.7 tokens/s/GPU` (`1.596x`, `84.7 -> 87.5 GiB`)
- `seq 16k, batch 1` (unlocked; OOM on base): `1730.4 tokens/s/GPU` (`78.1 GiB` allocated)
- `seq 16k, largest batch (1)` (unlocked; OOM on base): `1730.4 tokens/s/GPU` (`78.1 GiB` allocated)
- `seq 32k, batch 1` (unlocked; OOM on base): `1485.5 tokens/s/GPU` (`86.0 GiB` allocated)
- `seq 32k, largest batch (1)` (unlocked; OOM on base): `1485.5 tokens/s/GPU` (`86.0 GiB` allocated)
- **Full raw kit receipt:** `results/muse-glimmer-30b-sft-lora-1gpu/result.json`
- **Environment:** measured on an Ubuntu 24.04 pod, not inside the Docker image, in a replica of the `blackwell-1.3.0` image's Python environment (Python 3.12.3, `replica:ubuntu-24.04+venv_sha256:cf403fe0f786776d6d94d6cb23b0b3309eaed1796832dd20f53ad9eb7107454c`, 210 `uv.lock` pins + editable `halo==1.3.0` = 211 packages; 0 version differences from `uv.lock` at `db5cca3f` and the Dockerfile pins; 21/21 Dockerfile environment variables set; includes `flash-attn-4==4.0.0b37`, `nvidia-cutlass-dsl-libs-cu13==4.6.2`, `causal-conv1d==1.6.2.post1`; missing only two optional CUDA packages (`deep-ep`, `flash-attn`) plus the four optional extras (`gigatoken`, `flash-optimizers`, `modal`, `whitecircle` and their dependencies); `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `torch 2.11.0+cu130`, `transformers 5.24.1`, `CUDA 13.0`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 2048x1
```

Full paired 12-point comparison against the base:

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

One GPU (`RTX 6000 PRO`); `scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml`, dataset `HuggingFaceH4/ultrachat_200k` (`train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`).

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- `meta-models/Muse-Glimmer-30B` (`https://huggingface.co/meta-models/Muse-Glimmer-30B`)

## Limits

- Single-GPU LoRA SFT on text rows; multi-rank, full fine-tuning, mixed adapter setups, evaluation, and varlen rows use the stock paths. Direct FlashAttention-4 runs on whole unpadded rows only; varlen rows (`packing`, `padding_free`, or padded batch > 1) fall back to stock Halo/transformers, where upstream `flash-attn-4` on SM120 exhibits ragged varlen `dk`/`dv` backward errors (`1.06–1.17` vs `0.015` tol), so packed/varlen SM120 runs should pin another attention backend.
- Measured on an RTX 6000 PRO (SM120); the multi-tensor bf16 AdamW launch is SM120-specific.
- Pre-step warm-up and 2-step memory profiling occur before the kit's measured window (steps 6–25), increasing time to step 1 relative to base.
- Peak GPU memory rises toward the reserve cap as the planner buys bypasses/saves, and parked vision/embedding tensors require pinned host RAM.

## Acknowledgment

Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
