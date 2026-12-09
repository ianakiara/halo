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

This submission speeds up single-GPU LoRA SFT of `meta-models/Muse-Glimmer-30B` on text rows with zero edits to `halo/trainers/sft.py`. All seven kit checks passed at each of the seven paired points (finite loss, batch digests, data order, data, step-1 loss, loss band, loss mean), and at every paired point the fewest parameters an optimizer step ran over while holding a gradient is 728 on both sides, with every repeat's optimizer steps matching the first base repeat's:

- **Selective-recompute planner & host parking (`halo/models/selective_recompute.py`, `halo/models/families/muse_glimmer.py`):** Measures a stock step under full layer checkpointing for each batch (or row-split chunk) shape and offload residency during training and plans once that measurement exists and the run's first two optimizer steps are done; it budgets against device memory minus reserve (`HALO_MUSE_GLIMMER_DEVICE_RESERVE_MIB`, `HALO_MUSE_GLIMMER_LONG_DEVICE_RESERVE_MIB`), buys layer bypass and selective saves of frozen projection outputs and of FlashAttention-4 forward outputs (NoPE and sliding-window RoPE layers, `HALO_MUSE_GLIMMER_ROPE_FA4_SAVE`), and corrects later budgets if real peak exceeds the plan. During text-only steps it parks the frozen vision tower/adapter/projector in host memory (`HALO_MUSE_GLIMMER_PARK_VISION`) and the frozen input embedding in pinned host memory (`HALO_MUSE_GLIMMER_PARK_EMBEDDING`); an image or video batch restores the vision weights and clears the measurements, and the next text batch measures again.
- **Packed frozen projections & fused Philox LoRA dropout (`halo/kernels/lora_addmm.py`, `halo/kernels/lora_philox.py`):** Packs frozen Q/K/V and gate/up weights per layer with a LoRA `addmm` epilogue so the base input gradient runs as one GEMM. LoRA dropout regenerates its masks from a counter-based Philox RNG instead of saving them, and fuses dropout with the `lora_A` forward, weight gradient, and input gradient for up to 3 adapters sharing an input (`HALO_LORA_FUSED_PHILOX_DROPOUT`).
- **Direct FlashAttention-4 (`halo/models/attention/fa4_entry_points.py`, `halo/models/families/muse_glimmer.py`):** On the packed Q/K/V projections, dispatches FlashAttention-4 directly with the fused sigmoid gate on rows without an attention mask, whole or with supplied sequence lengths; with an attention mask the packed projections and fused gate stay and attention takes the regular backend.
- **Activation offload (`halo/models/activation_offload.py`, `halo/models/families/muse_glimmer.py`, `HALO_MUSE_GLIMMER_ACTIVATION_OFFLOAD`):** Two policies move activations asynchronously to pinned host RAM. Checkpoint-boundary offload acts on steps of 20,480 tokens or more (`HALO_MUSE_GLIMMER_OFFLOAD_MIN_TOKENS`), keeping by default at least 12 layers on GPU below 32k tokens and offloading up to every layer from 32k, fewer when pinned host slots run short (`HALO_MUSE_GLIMMER_OFFLOAD_*`). Tensor offload moves `gate_up` and `swiglu_out` on bypassed layers from 2,049 to 4,096 tokens when the GPU budget alone would force recompute, and `gate_up` from 8,192 tokens within host capacity and the staging budget, keeping at least 6 layers on GPU below 16k tokens and at least 2 from 16k.
- **Fused decoder & optimizer kernels (`halo/kernels/{centered_rmsnorm,fused_rope,fused_softcap_ce,gated_sigmoid,rounded_swiglu}.py`, `halo/optimizers/adamw_bf16.py`):** Fuses centered RMSNorm with the residual add, weightless RMSNorm with RoPE, the sigmoid output gate, a SwiGLU rounding SiLU like eager, frozen-BF16 softcap cross-entropy head loss over valid-label rows, and a multi-tensor bf16 AdamW launch (SM100, SM103 and SM120) with a single-launch gradient L2 norm.
- **SFT trainer subclass (`halo/entrypoints/muse_glimmer_sft.py`, 3-line hook in `scripts/training/sft.py`):** Keeps all trainer changes outside `halo/trainers/sft.py` (`0` sensitive trainer files modified), splitting multi-row Muse Glimmer steps into forward+backward micro-chunks targeting 2,048 tokens, at least one whole row per chunk (`HALO_SFT_ROW_SPLIT`, `HALO_SFT_ROW_SPLIT_TARGET_TOKENS`) and, when its fused head loss is on, warming the registered kernels on small synthetic inputs at trainer start.

## General-workload guarantee

The Muse Glimmer family patches are installed on every Muse Glimmer load (`apply_muse_glimmer_patches`, from `halo/model_loading/model_preparation.py`), and each patched operation takes its fused path only when its inputs qualify, otherwise the stock operation: the fused RMSNorm, RoPE, and SwiGLU kernels can also run outside single-GPU LoRA SFT, and the patched LoRA forward uses the Philox kernel when eligible, else Halo's LoRA `addmm` path, else the stock PEFT forward. The packed Q/K/V and gate/up projections, and with them direct FlashAttention-4 and the fused attention gate, exist only in training when `configure_muse_glimmer_lora` accepts the model (a single CUDA device, one standard LoRA adapter on a non-quantized model, no `torch_compile`); the memory planner, layer bypass, selective saves, and activation offload come with the same check. The fused head loss has its own check (a single GPU, bf16, the NLL loss, no packing or padding-free rows, no Liger kernel, no metrics hooks), and the row split runs only when both the fused head loss and the recompute callback from `configure_muse_glimmer_lora` are on (that callback can park frozen weights with planning off), in a single-process training loop without DeepSpeed or a GradScaler.

## Result

Measured with the official reference kit (`scripts/benchmarks/reference/compare.py`) on `muse-glimmer-30b-sft-lora-1gpu` (1x RTX 6000 PRO, 25 steps, seed 42, 1 discarded warm-up + 3 interleaved repeats per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, measured commit `6f95505aedf2699ad5673686f6d91d431ca2b019`; relative to it, the submitted tree adds only the import-layering change (`halo/entrypoints/muse_glimmer_sft.py` moved from `halo/models/families/`, the frozen-GEMM probe registered by `halo/models/selective_recompute.py`, the import path in `scripts/training/sft.py`, two CPU tests updated, and one CPU test added that checks the probe registration), `competition/`, and `results/`; on the SFT path the measured code path is unchanged):

- **Headline (geomean over all base-fitting points):** `1371.5 -> 2895.7 tokens/s/GPU` = **`2.1113x (+111.13%)`**, `7 of 7` points outside noise.
- **All seven checks passed at each of the 7 paired points:** `finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok`.
- `seq 1k, batch 1`: `1433.8 -> 2867.7 tokens/s/GPU` (`2.000x`, `61.0 -> 64.0 GiB`)
- `seq 1k, largest batch (8)`: `1361.3 -> 2992.4 tokens/s/GPU` (`2.198x`, `84.7 -> 77.0 GiB`)
- `seq 2k, batch 1`: `1511.7 -> 2933.3 tokens/s/GPU` (`1.940x`, `64.4 -> 76.3 GiB`)
- `seq 2k, largest batch (5)`: `1321.8 -> 2940.6 tokens/s/GPU` (`2.225x`, `91.5 -> 77.0 GiB`)
- `seq 4k, batch 1`: `1347.7 -> 2904.8 tokens/s/GPU` (`2.155x`, `71.2 -> 79.5 GiB`)
- `seq 4k, largest batch (2)`: `1332.9 -> 2911.5 tokens/s/GPU` (`2.184x`, `84.7 -> 79.1 GiB`)
- `seq 8k, batch 1`: `1303.1 -> 2727.2 tokens/s/GPU` (`2.093x`, `84.7 -> 85.8 GiB`)
- `seq 8k, largest batch (1)`: `1303.1 -> 2727.2 tokens/s/GPU` (`2.093x`, `84.7 -> 85.8 GiB`)
- `seq 16k, batch 1` (unlocked; OOM on base): `2277.1 tokens/s/GPU` (`78.2 GiB` allocated)
- `seq 16k, largest batch (1)` (unlocked; OOM on base): `2277.1 tokens/s/GPU` (`78.2 GiB` allocated)
- `seq 32k, batch 1` (unlocked; OOM on base): `1817.0 tokens/s/GPU` (`77.3 GiB` allocated)
- `seq 32k, largest batch (1)` (unlocked; OOM on base): `1817.0 tokens/s/GPU` (`77.3 GiB` allocated)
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

- The packed projections, direct FlashAttention-4, memory planner, offload, fused head loss, and row split act only in single-GPU LoRA SFT training (see the General-workload guarantee); the fused RMSNorm, RoPE, and SwiGLU kernels run on every Muse Glimmer load with per-call fallbacks. Upstream `flash-attn-4` on SM120 has shown ragged varlen `dk`/`dv` backward errors (`1.06–1.17` vs `0.015` tol), so packed/varlen SM120 runs should check their attention backend.
- Measured on an RTX 6000 PRO (SM120); the multi-tensor bf16 AdamW launch runs on SM100, SM103 and SM120, and other GPUs step one tensor per launch.
- Kernel warm-up (small synthetic inputs at trainer start) run at trainer start; during training the planner measures a stock step for each batch (or row-split chunk) shape and plans once that measurement exists and the run's first two optimizer steps are done, which in the kit's one-shape runs falls before the measured window (steps 6–25).
- Peak GPU memory rises toward the reserve cap as the planner buys bypasses/saves. Parked vision weights use ordinary host memory and the parked embedding pinned host memory; checkpoint-boundary offload keeps `HALO_MUSE_GLIMMER_OFFLOAD_HOST_RESERVE_MIB` (16 GiB) of host RAM free, and tensor offload keeps at least 32 GiB free and pins at most 72 GiB per local rank.

## Acknowledgment

Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
