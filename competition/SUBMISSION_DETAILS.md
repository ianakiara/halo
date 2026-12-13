# Submission details: opt-meta

Linked from [`SUBMISSION.md`](SUBMISSION.md), which is kept to one page. The sections below hold the long-form text
that `SUBMISSION.md` carried before the one-page trim, with claims a review found wrong corrected in place, plus the
source of each seed in its Randomness line. Derived figures, computed by
`scripts/competition/opt_meta/derive_headline.py` from the measured per-point throughputs in
`results/muse-glimmer-30b-sft-lora-1gpu/result.json` and rounded as in Rounding below: the two geomean throughputs over
the points both sides fit (`1378.9`, `4118.3`; the geometric mean as `scripts/benchmarks/reference/judging.py`
`geometric_mean` computes it), the kit's `2.9868x (+198.68%)` gain (`verdict.gain`) and the kit's per-point speedups
(`2.718x` ... `3.252x`).

## Rounding

- This text rounds every measured value against the entry (`AGENTS.md:79`): throughputs and speedups, where higher is
  better, the entry's down and the base's up; peak GiB, where lower is better, the entry's up and the base's down.
  `scripts/competition/opt_meta/derive_headline.py` computes them from `results/muse-glimmer-30b-sft-lora-1gpu/result.json`
  into `scripts/competition/opt_meta/receipts/headline_derived.json`, with the exact geomeans and gain.
- The `result:` block in `submission.yaml` is the kit's printout (`judging.build_result_block`), unchanged as
  `README.md:181` requires, so it keeps the kit's nearest rounding: the gain at 4 decimals and its percentage at 2,
  throughputs, GiB and seconds at 1.

## Randomness sources

- Seeds `42` (`seed`) and `42` (`data_seed`): `scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml:35-36`,
  the same for base and head. `seed` is set at run start (`set_seed(training_config.seed)`,
  `halo/entrypoints/run_setup.py:129`, and again by the Transformers trainer); on both sides it controls the LoRA `A`
  initialization (PEFT's default draws `A` and zeros `B`) and the LoRA dropout (TRL `ModelConfig` default
  `lora_dropout` `0.05`; trl `1.14.2` in `uv.lock`; this SFT path leaves the configured LoRA dropout on: its trainer never calls
  `disable_dropout_in_model`, `halo/model_loading/parallel/peft_setup.py:504-513`). The base commit has no fused LoRA kernel, so its dropout is PEFT's.
  On this branch an eligible fused call derives one Philox seed from the CUDA generator's initial seed and offset
  (`_next_philox_seed`, `halo/kernels/lora_addmm.py:42-53`, `:611-617`); adapters packed in one call share it
  (`halo/kernels/lora_philox.py:441-449`). The single-linear wrapper uses the stock PEFT forward when its outer guard
  fails, else tries Philox, then Halo's adapter forward with a guarded `addmm` (`halo/kernels/lora_addmm.py:301-332`,
  `:350-368`); packed groups can use ordinary dropout (`:826-856`).
- Optimizer rounding: on both sides bf16 AdamW derives its stochastic-rounding seeds from its fixed key (`_SR_KEY = 0xB165EED`), the optimizer
  step and a hash of the parameter name (`halo/optimizers/adamw_bf16.py:33`, `:699-718`, `:775-824`;
  `halo/optimizers/stochastic_rounding.py:28-46`; base `db5cca3f`: `halo/optimizers/adamw_bf16.py:33`, `:252`, `:476`). `data_seed` is configured but does not change the row order: with
  `train_sampling_strategy: sequential` (`:28`) rows are read in order without the seeded sampler. The row runs
  `scripts/training/sft.py` (`scripts/benchmarks/reference/rows.yaml:531`), which takes the token-mix path (where
  `data_seed` would permute windows) only when `token_sources` is set (`scripts/training/sft.py:301`); the row config
  sets only `dataset: ${REF_DATA}`, the kit's pre-sharded local folder (`scripts/benchmarks/reference/launching.py:132-138`), built
  from the pinned `HuggingFaceH4/ultrachat_200k` revision (`scripts/benchmarks/reference/rows.yaml:107-111`, `:528-542`;
  `scripts/benchmarks/reference/canonical.py:285-298`), loaded by `load_script_datasets`
  (`scripts/training/sft.py:390`). At the 7 paired points the kit's `batch_digests` check matched every repeat's trained
  micro-batch content and order to the first base repeat's, and its `data` check matched rows and labels to the
  canonical data (`scripts/benchmarks/reference/recording.py:138-173`, `:250-284`; `judging.py:339-365`); padding and
  derived layout tensors are outside the compared digest. The 16k and 32k points are head-only.
- Eval sampling, exam generator, bootstrap: none. The run is a timed training benchmark with no evaluation
  (`eval_strategy: "no"`). A point counts as a change when the relative difference of its base and head medians is
  at least the larger of `NOISE_MARGIN` `0.01` and `NOISE_DEVIATIONS` `4` times the typical deviation of its repeats,
  and as no change when it is smaller (`scripts/benchmarks/reference/judging.py:33-36`, `:67-75`). The 16k and 32k
  points are head-only: the base failed the batch-1 probe at both lengths, so the kit resolves `batch: max` to batch 1
  and skips a head maximum search (`scripts/benchmarks/reference/compare.py:177-196`, `launching.py:342-348`), and runs
  no paired checks.

## What changed and why

This submission speeds up single-GPU LoRA SFT of `meta-models/Muse-Glimmer-30B` on text rows with zero edits to `halo/trainers/sft.py`. All seven kit checks passed at each of the seven paired points, the printed update check passed at each paired point, and both sides recorded a minimum of 728 distinct parameters stepped with gradients per training step:

- **Selective-recompute planner & host parking (`halo/models/selective_recompute.py`, `halo/models/families/muse_glimmer.py`):** Records baselines (a stock step under full layer checkpointing) for eligible text shapes by boundary-offload slot count during training and can plan once such a baseline exists and the run's first two optimizer steps are done; its cap is the smaller of device memory minus reserve (`HALO_MUSE_GLIMMER_DEVICE_RESERVE_MIB`, `HALO_MUSE_GLIMMER_LONG_DEVICE_RESERVE_MIB`) and free plus allocator-reserved memory, and it budgets that cap less its baseline estimate and a safety margin (`halo/models/families/muse_glimmer.py:1132-1141`); buys layer bypass and selective saves of frozen projection outputs and of FlashAttention-4 forward outputs (NoPE and sliding-window RoPE layers, `HALO_MUSE_GLIMMER_ROPE_FA4_SAVE`), and reduces later budgets when a planned step raises the peak above its cap (`:798-816`, `:1047`). During text-only steps it parks the frozen vision tower/adapter/projector in host memory (`HALO_MUSE_GLIMMER_PARK_VISION`) and the frozen input embedding in pinned host memory (`HALO_MUSE_GLIMMER_PARK_EMBEDDING`); a media batch restores any parked vision weights and invalidates their baselines, and a later eligible text batch measures again.
- **Packed frozen projections & fused Philox LoRA dropout (`halo/kernels/lora_addmm.py`, `halo/kernels/lora_philox.py`):** Packs frozen Q/K/V and gate/up weights per layer with a LoRA `addmm` epilogue so the base input gradient runs as one GEMM. Eligible fused LoRA dropout regenerates its masks for backward from a counter-based Philox RNG instead of saving them (the packed fallback uses ordinary dropout), and fuses dropout with the `lora_A` forward, weight gradient, and input gradient for up to 3 adapters sharing an input (`HALO_LORA_FUSED_PHILOX_DROPOUT`).
- **Direct FlashAttention-4 (`halo/models/attention/fa4_entry_points.py`, `halo/models/families/muse_glimmer.py`):** Eligible mask-free packed Q/K/V can take direct FlashAttention-4, whole or with supplied sequence lengths, with an independently guarded sigmoid gate (`halo/kernels/gated_sigmoid.py:163-180`). When packed Q/K/V qualifies and a mask reaches the attention layer, attention uses the configured backend and the gate keeps its own fusion guard; a failed Q/K/V-plus-gate pack can still take the Q/K/V-only path, and a cache or a failure of both packing attempts sends the call to stock attention (`halo/models/families/muse_glimmer.py:413-486`, `:592-633`).
- **Activation offload (`halo/models/activation_offload.py`, `halo/models/families/muse_glimmer.py`):** Two policies move activations asynchronously to pinned host RAM. Checkpoint-boundary offload has its own settings (`halo/models/activation_offload.py:170-198`, `halo/env.py:139-146`) and by default acts on steps of 20,480 tokens or more (`HALO_MUSE_GLIMMER_OFFLOAD_MIN_TOKENS`, `halo/env.py:142`), keeping at least 12 layers on GPU below 32k tokens and offloading up to every layer from 32k, fewer when pinned host slots run short (`HALO_MUSE_GLIMMER_OFFLOAD_*`). Tensor offload (`HALO_MUSE_GLIMMER_ACTIVATION_OFFLOAD`) moves `gate_up` and `swiglu_out` on bypassed layers from 2,049 to 4,096 tokens when the GPU budget alone would force recompute, and `gate_up` of at least 256 MiB (`_MuseGlimmerSelectiveRecompute._prewarm_tensor_offload`, `halo/models/families/muse_glimmer.py:925`) from 8,192 tokens within host capacity and the staging budget, keeping at least 6 layers on GPU below 16k tokens and at least 2 from 16k.
- **Fused decoder & optimizer kernels (`halo/kernels/{centered_rmsnorm,fused_rope,fused_softcap_ce,gated_sigmoid,rounded_swiglu}.py`, `halo/optimizers/adamw_bf16.py`):** Fuses centered RMSNorm with the residual add, weightless RMSNorm with RoPE, the sigmoid output gate, a SwiGLU rounding SiLU like eager, frozen-BF16 softcap cross-entropy head loss over valid-label rows, and a multi-tensor bf16 AdamW launch for eligible fused updates (SM100, SM103 and SM120; one tensor per fused launch on other CUDA devices); eligible gradients on SM100, SM103 and SM120 can use one fused norm reduction per chunk of up to 1,024 tensors (`halo/optimizers/adamw_bf16.py:385-389`, `:478-531`, `:811-850`).
- **SFT trainer subclass (`halo/entrypoints/muse_glimmer_sft.py`, 3-line hook in `scripts/training/sft.py`):** Keeps all trainer changes outside `halo/trainers/sft.py` (`0` sensitive trainer files modified), with the fused-loss flag and the recompute callback on, splitting eligible multi-row Muse Glimmer batches into forward+backward micro-chunks with a default target of 2,048 padded tokens and at least one whole row per chunk (`HALO_SFT_ROW_SPLIT`, `HALO_SFT_ROW_SPLIT_TARGET_TOKENS`), and, when the fused-loss flag is set, invoking the registered kernel warm-ups on small synthetic inputs at trainer construction.

## General-workload guarantee

Halo's family-aware loader installs the Muse Glimmer patches (`apply_muse_glimmer_patches`, called from family preparation in `halo/model_loading/model_preparation.py:176-202` before the whole-model build). Fusion is per call and guarded: eligible forward calls can use the fused RMSNorm, RoPE and SwiGLU kernels, including outside single-GPU LoRA SFT, under CUDA and dtype guards (`halo/kernels/centered_rmsnorm.py:407-437`, `halo/kernels/fused_rope.py:430-444`, `:484`, `halo/models/families/muse_glimmer.py:646-664`). The LoRA wrapper and attention fall back as described under What changed and why (`halo/kernels/lora_addmm.py:301-332`, `:350-368`, `:826-856`; `halo/models/families/muse_glimmer.py:413-431`, `:592-633`). `configure_muse_glimmer_lora` accepts a model only on a single CUDA device with one standard LoRA adapter, non-quantized, without `torch_compile`; it can pack eligible frozen Q/K/V and gate/up weights at trainer construction and can return a parking-only callback (`halo/models/families/muse_glimmer.py:227-252`, `:265-280`, `:1396-1481`); packed forwards (and with them direct FlashAttention-4) require training with gradients, and planning and activation offload need eligible non-reentrant checkpointing and pass further batch guards (`halo/entrypoints/muse_glimmer_sft.py:186-197`). The fused head loss has its own checks (among them a single GPU, bf16, an eligible frozen BF16 CUDA head, the NLL loss without auxiliary or logits-reading losses, no packing or padding-free rows, no Liger kernel, no metrics hooks; `halo/entrypoints/muse_glimmer_sft.py:199-209`, `:286-314`; `halo/models/families/muse_glimmer.py:1484-1504`, `:1542-1562`), and the fused-loss flag with the recompute callback from `configure_muse_glimmer_lora` enables row splitting for eligible batches, in a single-process training loop without DeepSpeed or a GradScaler.

## Result

Measured with the official reference kit (`scripts/benchmarks/reference/compare.py`) on `muse-glimmer-30b-sft-lora-1gpu` (1x RTX 6000 PRO, 25 steps, seed 42, 1 discarded warm-up + 3 interleaved repeats per side, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, measured commit `3472e64d7d73fdf23a780071479b7799192efbff`; relative to it, the submitted tree adds the import-layering change (`halo/entrypoints/muse_glimmer_sft.py` moved from `halo/models/families/`, the frozen-GEMM probe registered by `halo/models/selective_recompute.py`, the import path in `scripts/training/sft.py`, two CPU tests updated, and one CPU test added that checks the probe registration), updates to `competition/`, and the receipt under `results/`; SFT forwards still get the same frozen-GEMM probe, now registered at import time (`halo/models/families/muse_glimmer.py:66-74`, `halo/models/selective_recompute.py:129-136`); the receipt measures `3472e64d`):

- **Headline (geomean over all base-fitting points):** `1378.9 -> 4118.3 tokens/s/GPU` = **`2.9868x (+198.68%)`**, `7 of 7` points outside noise.
- **All seven checks passed at each of the 7 paired points:** `finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok`.
- `seq 1k, batch 1`: `1443.2 -> 3934.5 tokens/s/GPU` (`2.726x`, `61.0 -> 61.7 GiB`)
- `seq 1k, largest base batch the kit found (8)`: `1367.8 -> 4448.4 tokens/s/GPU` (`3.252x`, `84.6 -> 72.5 GiB`)
- `seq 2k, batch 1`: `1522.9 -> 4231.0 tokens/s/GPU` (`2.778x`, `64.3 -> 71.8 GiB`)
- `seq 2k, largest base batch the kit found (5)`: `1327.8 -> 4297.0 tokens/s/GPU` (`3.236x`, `91.4 -> 72.6 GiB`)
- `seq 4k, batch 1`: `1354.4 -> 4202.0 tokens/s/GPU` (`3.102x`, `71.1 -> 82.2 GiB`)
- `seq 4k, largest base batch the kit found (2)`: `1338.8 -> 4223.5 tokens/s/GPU` (`3.154x`, `84.6 -> 81.6 GiB`)
- `seq 8k, batch 1`: `1309.1 -> 3558.1 tokens/s/GPU` (`2.718x`, `84.6 -> 79.7 GiB`)
- `seq 8k, largest base batch the kit found (1)`: `1309.1 -> 3558.1 tokens/s/GPU` (`2.718x`, `84.6 -> 79.7 GiB`)
- `seq 16k, batch 1` (unlocked; OOM on base): `3025.1 tokens/s/GPU` (`77.5 GiB` allocated)
- `seq 16k, largest batch`: the same run as `seq 16k, batch 1` (the base failed the batch-1 probe, so the kit resolves `batch: max` to batch 1 and skips a head maximum search; head only, no paired checks)
- `seq 32k, batch 1` (unlocked; OOM on base): `2076.9 tokens/s/GPU` (`75.7 GiB` allocated)
- `seq 32k, largest batch`: the same run as `seq 32k, batch 1` (the base failed the batch-1 probe, so the kit resolves `batch: max` to batch 1 and skips a head maximum search; head only, no paired checks)
- **Full raw kit receipt:** `results/muse-glimmer-30b-sft-lora-1gpu/result.json`
- **run.minutes (`5`):** a cold run on commit `73e56f116d73773ad95f40b5d0ab7c877c5f07da` (tree `ac6885b53fb1ef8aef6fc3ad16caa24fb4f80b0b`) with a new empty `HF_HOME` (`notes.env`): `254` s, exit code 0, zero dirty checkout files afterward, rounded up to 5 minutes. Receipt: `scripts/competition/opt_meta/receipts/run_minutes/COLD_DONE.json` (`lock`, `tree`; `sides.head`: `wall_s`, `rc`, `minutes_ceil`, `checkout_dirty_files_after`; `sides.base` is not part of run.minutes).
- **Model:** `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7` (recorded in `result.json`).
- **Environment:** measured on an Ubuntu pod, not inside the Docker image, in a replica of the `blackwell-1.3.0` image's Python environment (missing two optional CUDA packages (`deep-ep`, `flash-attn`); `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `torch 2.11.0+cu130`, `transformers 5.24.1`, `CUDA 13.0`).

## Limits

- The packed projections, direct FlashAttention-4, memory planner, offload, fused head loss, and row split are set up only for single-GPU LoRA SFT training (see the General-workload guarantee); eligible forward calls of any Muse Glimmer model loaded through Halo can use the fused RMSNorm, RoPE, and SwiGLU kernels, with per-call fallbacks. SM120 FA4 gradients against an fp32 reference, at every published point and both layer types (`scripts/competition/opt_meta/receipts/fa4_parity/VERDICT.txt`): through the direct path (gradients into the packed Q/K/V) 24/24 within the pre-registered bound; the FA4 call's own output and gradients 19/24, with 5 forms at 1.04-1.23x the bound (dense and varlen), so the pre-registered verdict is FAIL. On five fresh seeds each, those 5 forms are 0/5 over the bound at both levels, and the domain map's 1.09-1.26x dq misses recur at the same values with SDPA in place of FA4 (`scripts/competition/opt_meta/receipts/fa4_domain/VERDICT.txt`). In each tested varlen batch of several segments with an unaligned boundary, the worst dk or dv error from FA4's varlen kernel is 55-99x the bound, so on SM120 the direct path runs each segment as its own dense FA4 call (`halo/models/families/muse_glimmer.py:434-450`, `:520-521`; the planner then plans the batch without the FA4 replay, `:1066-1073`); the published points (one segment, or dense) keep their kernels. A padded multi-row batch, or rows packed by position ids alone, does not take the direct path and still reaches FA4's varlen kernel through transformers (`halo/models/families/muse_glimmer.py:413-431`).
- Measured on an RTX 6000 PRO (SM120); eligible fused bf16 AdamW updates batch tensors on SM100, SM103 and SM120 and use one tensor per fused launch on other CUDA devices.
- Trainer construction invokes the registered kernel warm-ups (small synthetic inputs) when the fused-loss flag is set; during training, with an eligible baseline, the planner can attempt its first plan after the run's first two optimizer steps (`halo/models/families/muse_glimmer.py:1036-1047`, `:1074-1088`); the kit measures steps 6–25 (`scripts/benchmarks/reference/recording.py:38`).
- Spending GPU headroom on bypasses and saves can raise peak allocation; the planner reduces later budgets for the same key when a step's peak exceeds its cap (see the planner above). Parked vision weights use ordinary host memory and the parked embedding pinned host memory; new checkpoint-boundary offload slots use a configurable host reserve, `HALO_MUSE_GLIMMER_OFFLOAD_HOST_RESERVE_MIB` (16 GiB by default), and new tensor-offload slots a reserve of at least 32 GiB, with a 72 GiB pool cap per local rank (`halo/models/activation_offload.py:249-268`, `:461-488`, `:567-584`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 2048x1
```

Full row sweep against the base (12 row labels resolve to 9 unique points, 7 of them paired):

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

One GPU (`RTX 6000 PRO`); `scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml`, dataset `HuggingFaceH4/ultrachat_200k` (`train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`).
