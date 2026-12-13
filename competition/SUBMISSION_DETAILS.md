# Submission details: opt-meta

The [one-page entry](SUBMISSION.md) gives the commands and the measured result.
`scripts/competition/opt_meta/derive_headline.py` reads
`results/muse-glimmer-30b-sft-lora-1gpu/result.json`. Its derived figures include the two geomean throughputs over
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

- The reference row fixes `seed` and `data_seed` at 42, reads sequentially and disables evaluation (`scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml:23-38`). The training seed initializes the generator before adapter creation (`halo/entrypoints/run_setup.py:129`). PEFT initializes LoRA A randomly and B at zero. Both sides use dropout with probability 0.05. The base uses PEFT. Eligible head calls regenerate masks with Philox during backward (`halo/kernels/fp8_frozen_lora.py:454-457`, `halo/kernels/lora_philox.py:636-652`). The same seed does not imply matching masks across implementations.
- A fused call mixes the CUDA generator's initial seed and offset, then advances the offset by four. Under graph capture it uses a device seed and a per-call salt (`halo/kernels/lora_philox.py:64-83`). Replay refreshes the seed buffer before running the graph (`halo/models/families/muse_glimmer_graph.py:106-119`, `halo/models/families/muse_glimmer_graph.py:437-439`). Eligible BF16 LoRA calls can also use Philox (`halo/kernels/lora_addmm.py:351-358`, `halo/kernels/lora_addmm.py:628`).
- BF16 AdamW on both sides keys stochastic rounding by `0xB165EED`, optimizer step and parameter name. See `halo/optimizers/adamw_bf16.py:34`, `halo/optimizers/adamw_bf16.py:305-307` and `halo/optimizers/stochastic_rounding.py:29-46`. This run has no eval sampling, exam generator or bootstrap.
- The reference kit pins UltraChat and the model (`scripts/benchmarks/reference/rows.yaml:107-111`, `scripts/benchmarks/reference/rows.yaml:528-542`). It supplies a local dataset to SFT (`scripts/benchmarks/reference/launching.py:132-138`, `scripts/training/sft.py:390`). The token-source shuffle path is inactive (`scripts/training/sft.py:301`). At every paired point the kit compared trained micro-batch digests and checked canonical rows, order and labels. The digest excludes padding and derived layout tensors (`scripts/benchmarks/reference/recording.py:138-173`, `scripts/benchmarks/reference/recording.py:250-284`, `scripts/benchmarks/reference/judging.py:339-365`).
- The kit compares medians with a noise margin of at least 1%, widened to four times the typical repeat deviation when larger (`scripts/benchmarks/reference/judging.py:33-36`, `scripts/benchmarks/reference/judging.py:67-69`). If batch one fails on the base, the maximum-batch label also resolves to one (`scripts/benchmarks/reference/compare.py:177-195`). The 16k and 32k results each count once as head-only observations.

## What changed and why

Source references below use `103d3d1a238989edc881ec2fb71cbae87961ece1`. The result measures `2da71c43` (the kit ran `3472e64d`, the same `halo/` tree). The [revision history](#result) identifies the differences.

### Separate the trainer from the model

SFT resolves the trainer by model type (`scripts/training/sft.py:527`, `halo/entrypoints/muse_glimmer_sft.py:456-464`). The Muse Glimmer subclass owns batch preparation, loss and row splitting. Family preparation installs the model patches (`halo/model_loading/model_preparation.py:202`, `halo/models/families/muse_glimmer.py:1286-1307`). The common `halo/trainers/sft.py` stays unchanged.

### Reduce frozen projection work

1. Pack Q/K/V, with the attention gate where possible, and pack the MLP gate and up projections. Probe rowwise scaled matrix multiplication before converting eligible groups and the individual output and down projections (`halo/models/families/muse_glimmer.py:2481-2515`, `halo/kernels/fp8_frozen_lora.py:271-297`). The FP8 switch is `HALO_MUSE_GLIMMER_FP8_BASE`.
2. Quantize frozen weights to E4M3 with separate row scales for the forward and transposed input-gradient products. Quantize input rows for the base product while keeping LoRA adapters in BF16 (`halo/kernels/fp8_frozen_lora.py:160-177`, `halo/kernels/fp8_frozen_lora.py:220-233`, `halo/kernels/fp8_frozen_lora.py:333-346`, `halo/kernels/fp8_frozen_lora.py:406-462`). The measured launches logged 104 packed groups and 208 FP8 frozen tensors each. No isolated speedup is assigned to a single kernel.
3. Fold SwiGLU into the down-projection autograd operation when the packed gate and up outputs qualify. Backward reconstructs the activation from those inputs before differentiating it (`halo/models/families/muse_glimmer.py:1245-1276`, `halo/kernels/fp8_frozen_lora.py:566-592`). The attention output projection can likewise include the sigmoid gate (`halo/models/families/muse_glimmer.py:1097-1125`). The packed SwiGLU path can fall back to a separate rounded activation (`halo/kernels/rounded_swiglu.py:165-169`).
4. The fused loss handles eligible frozen BF16 softcapped heads. On a single GPU without a scaler the trainer can defer gradient clipping to the optimizer update. BF16 AdamW batches eligible tensors on SM100, SM103 and SM120 (`halo/models/families/muse_glimmer.py:2585-2605`, `halo/entrypoints/muse_glimmer_sft.py:204-220`, `halo/entrypoints/muse_glimmer_sft.py:240-270`, `halo/optimizers/adamw_bf16.py:69-72`).

### Spend available memory on less recomputation

The trainer warms registered kernels when the loss path or callback is active (`halo/entrypoints/muse_glimmer_sft.py:215-218`). The callback can park frozen vision weights and the embedding in host memory. A media batch restores parked vision weights and clears plans based on the old footprint (`halo/models/families/muse_glimmer.py:1505-1556`, `halo/models/families/muse_glimmer.py:1676-1695`).

The planner waits for two optimizer steps and a checkpointed baseline for the current shape and boundary-offload slot count. It subtracts the estimated peak, safety margin and staging cost from available memory, then chooses between skipping checkpoints, saving selected operations and ordinary recomputation (`halo/models/families/muse_glimmer.py:1408-1410`, `halo/models/families/muse_glimmer.py:1721-1770`, `halo/models/families/muse_glimmer.py:1848-1859`, `halo/models/selective_recompute.py:442-468`). If a step exceeds the cap, later budgets for that key shrink (`halo/models/families/muse_glimmer.py:1429-1454`). Boundary and tensor offload have separate host budgets (`halo/models/activation_offload.py:249-268`, `halo/models/activation_offload.py:465-488`).

For eligible multi-row batches the trainer splits on whole rows and uses the total valid-label count across chunks. It targets 4096 padded tokens when the estimated full bypass fits, otherwise 2048, unless `HALO_SFT_ROW_SPLIT_TARGET_TOKENS` overrides it (`halo/entrypoints/muse_glimmer_sft.py:322-354`, `halo/entrypoints/muse_glimmer_sft.py:435-445`, `halo/models/families/muse_glimmer.py:1494-1503`).

### Replay only stable decoder work

`HALO_MUSE_GLIMMER_CUDA_GRAPHS` allows capture only for a plan that bypasses every checkpoint, uses direct FA4 and needs neither offload nor multiple chunks (`halo/models/families/muse_glimmer.py:1808-1826`, `halo/entrypoints/muse_glimmer_sft.py:440`). The text model checks the cache, mask, positions, hooks and requested outputs (`halo/models/families/muse_glimmer.py:994-1038`). The runner keys the graph on shape, dtype, device and plan. It requires an eager warm-up, free memory and no live parameter gradients. Ineligible or failed captures run eagerly (`halo/models/families/muse_glimmer_graph.py:337-428`). Captured forward and backward work covers the decoder stack and final normalization (`halo/models/families/muse_glimmer_graph.py:146-185`, `halo/models/families/muse_glimmer.py:1022-1038`). We found no successful capture message in the measured launches, so the sweep does not establish a gain from graph replay.

## General-workload guarantee

- The family patches are installed at model load. Eligible normalization, rotary and MLP calls can run outside this SFT setup. Packing and FP8 setup require one standard LoRA adapter, an initially unquantized base on one CUDA device and no compiled model (`halo/models/families/muse_glimmer.py:1316-1332`, `halo/models/families/muse_glimmer.py:2458-2475`, `halo/entrypoints/muse_glimmer_sft.py:191-202`). A failed scaled-matmul probe leaves weights in BF16.
- A rejected single FP8 adapter call delegates to the captured PEFT forward with its arguments (`halo/kernels/lora_addmm.py:28`, `halo/models/families/muse_glimmer.py:352-365`). The underlying FP8 base still uses bounded dequantization when needed (`halo/kernels/fp8_frozen_lora.py:735-764`, `halo/kernels/fp8_frozen_lora.py:829-854`). PEFT fallback does not recover the original BF16 values.
- Direct FA4 requires compatible projections and layout. The attention path tries Q/K/V with the gate, then Q/K/V alone. A cache or failed pack returns to the original attention implementation (`halo/models/families/muse_glimmer.py:1097-1112`). With packed projections, certain layouts use guarded SDPA as described below.
- The head loss checks BF16, single-GPU NLL, the frozen head, no packing or padding-free mode, no Liger, no auxiliary losses and no metrics hooks (`halo/entrypoints/muse_glimmer_sft.py:204-214`, `halo/models/families/muse_glimmer.py:2585-2605`). Row splitting also needs the recompute callback. It rejects unsupported cases including DeepSpeed, a GradScaler, packed sequence lengths and vision inputs (`halo/entrypoints/muse_glimmer_sft.py:45-86`, `halo/entrypoints/muse_glimmer_sft.py:322-335`).
- The controls in `halo/env.py:135-187` and `halo/env.py:251-288` cover the planner, host parking, row splitting, FP8, CUDA graphs, Philox, activation offload and FA4 saves. The GLU switch lives in `halo/kernels/fused_glu.py:20-21`. These are model and resource checks. No path selects an example by content or by benchmark row name.

## Result

The official kit ran `muse-glimmer-30b-sft-lora-1gpu` on one RTX 6000 PRO with seed 42. Each paired point used a discarded warm-up and three interleaved repeats per side. Throughput covers steps 6–25 (`scripts/benchmarks/reference/recording.py:38`). Twelve labels resolve to nine distinct points. At 8k both labels refer to batch one, which counts once in the geometric mean.

| Measurement | Revision and scope |
| --- | --- |
| Reference comparison | Base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` against `3472e64d7d73fdf23a780071479b7799192efbff` (the same `halo/` tree as `2da71c43aed2e954544429fbf66bc27db5956288`, in this branch's history). All throughput figures below come from this comparison. |
| Cold command | `73e56f116d73773ad95f40b5d0ab7c877c5f07da` includes the SM120 per-segment routing change and a CPU warm-up RNG guard (`halo/models/families/muse_glimmer.py:913-922`, `halo/models/families/muse_glimmer.py:2287-2294`). The single 2048×1 run supplies `run.minutes`. |
| Source described here | `103d3d1a238989edc881ec2fb71cbae87961ece1` also returns unsupported single projections to PEFT and restores output shape outside the custom autograd function so mixed adapters can update rows in place (`halo/models/families/muse_glimmer.py:352-365`, `halo/kernels/fp8_frozen_lora.py:846-854`). This revision has no new sweep or cold timing. |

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
- **Cold timing.** The single-point command below used a new empty `HF_HOME` on each side. At `73e56f11` it took 254 seconds, versus 249 seconds on `db5cca3f`. Both exited zero with clean checkouts. The head time rounds up to `run.minutes: 5`. See `scripts/competition/opt_meta/receipts/run_minutes/COLD_DONE.json` for the revision, tree and per-side measurements.
- **Model:** `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7` (recorded in `result.json`).
- **Environment.** The Ubuntu pod used a Python environment based on `blackwell-1.3.0` outside Docker, with NVIDIA RTX PRO 6000 Blackwell Server Edition, PyTorch `2.11.0+cu130`, Transformers `5.24.1`, TRL `1.14.2` and `flash-attn-4` `4.0.0b37`. The optional `deep-ep` and `flash-attn` packages were absent.

## Limits

- **Numerical tradeoff.** FP8 rounds the frozen base. At training end the callback dequantizes weights from FP8, so reconstructed BF16 values are approximate (`halo/models/families/muse_glimmer.py:1457-1463`, `halo/models/families/muse_glimmer.py:440-486`). Use the original pinned model with the saved adapter. To keep the original BF16 projection weights, disable `HALO_MUSE_GLIMMER_FP8_BASE` **before** setup. That changes the measured configuration. Mean training loss over steps 2–25 was higher at all seven paired points, within the kit's tolerance (`scripts/benchmarks/reference/judging.py:42-48`, `scripts/benchmarks/reference/judging.py:162-185`). Downstream accuracy was not measured.
- **Attention precision.** Separate SM120 tests against an FP32 reference passed 24 of 24 published forms at the packed-gradient boundary but only 19 of 24 at the FA4 kernel boundary. The pre-registered kernel verdict is FAIL. The five misses reached 1.039–1.231 times the error bound. Five fresh seeds per failing form gave no further misses. Across the two tests, unaligned multi-segment varlen calls reached 55.50–98.975 times the bound. In the domain sweep, dense and SDPA per-segment routes still missed the query-gradient bound on the same seven forms by factors of 1.09–1.26. See `scripts/competition/opt_meta/receipts/fa4_parity/VERDICT.txt` and `scripts/competition/opt_meta/receipts/fa4_domain/VERDICT.txt`. These tests are separate from the training checks.
- **Attention routing.** With explicit multi-segment lengths on the direct SM120 path, dense FA4 runs separately for each segment, ahead of per-document SDPA (`halo/models/families/muse_glimmer.py:833-849`, `halo/models/families/muse_glimmer.py:913-951`, `halo/models/families/muse_glimmer.py:2723-2726`). The planner excludes these calls from FA4 replay (`halo/models/families/muse_glimmer.py:1751-1758`). On SM120 and above, the packed non-direct path guards certain unaligned grouped-query layouts, including position restarts and padded batches. It can use per-document or masked SDPA, otherwise the configured backend (`halo/models/families/muse_glimmer.py:1133-1228`). Other layouts and devices need their own checks.
- **Memory and startup.** Peak allocation can rise, particularly at 4k batch one. Offload and parking use host RAM. New boundary slots budget a 16 GiB host reserve by default. Tensor slots budget at least 32 GiB and cap the pool at 72 GiB per local rank (`halo/env.py:142-146`, `halo/models/activation_offload.py:461-488`). Initialization, kernel warm-up and planning affect short runs. The headline excludes startup.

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
