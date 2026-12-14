---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-E2B
base_model_relation: adapter
library_name: peft
tags:
  - halo
  - white-circle-halo-competition
  - lora
  - fall-detection
  - video
  - up-fall
---

# Gemma 4 E2B Fall Alerts on UP-Fall (v2)

This LoRA adapter was made for the **White Circle Halo Competition** (`ft-gemma` track).
It is intended for video fall detection benchmarks and does not provide medical advice.

## Model and Training

- **Base model:** `google/gemma-4-E2B` (rev `433813a669639fd7eaa83155828e9000ed357d53`, Apache 2.0)
- **Adapter weight SHA-256:** `a73aa4aeb38c8e6f64cade7bcc014370c8387d1a99bfb12be8b3e6a8abd932df`
- **Adapter config SHA-256:** `881da3f9c5b99eaeb1d77322744123bd2e3719f82bce972fc24db9c2b61326ad`
- **Training recipe:** Stock Halo SFT (`scripts/training/sft.py`, `scripts/fall_stream_v2/configs/e2b_sft_v2.yaml.tmpl`) with LoRA `r=16`, `alpha=32`, dropout `0.05` across language-model attention + MLP projections (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`), `lr=1.5e-4` cosine, effective batch size `16`, `2` epochs (`246` steps) on `1,965` balanced UP-Fall windows (`945` fall / `1,020` non-fall across 11 training subjects).
- **Streaming interface.** Every `0.25 s`, the model scores a `2 s` look (`4` JPEG frames, vision budget `70`) plus sparse RT-DETR and ViTPose-base pose text. It computes the fp32 logit margin between `" true"` and `" false"` answer tokens. Reported DEV selection chose margin thresholds of `+4.375` for the adapter and `+0.875` for bare Gemma. Both use `0.25 s` and `1-of-1`. The lock chronology is not independently verifiable.

## Sealed Evaluation (262 Camera Clips, Subjects 2, 4, 15, 16)

Camera 1 and Camera 2 views of the same trial are paired and dependent. The subject-disjoint evaluation used `9,590` dense looks. The three paired repeats used the same seed-42 adapter. All 95% CIs below use `1,000` clip-level bootstrap draws. Paired views can make these intervals narrower than trial-level intervals.

| Metric | Bare `google/gemma-4-E2B` | Trained LoRA (`arm_g1_s42` ckpt-246) |
| --- | ---: | ---: |
| Clip F1 `[95% CI]` | 0.6064 `[0.5525, 0.6633]` | **0.95** `[0.9182, 0.9764]` |
| Look AUROC `[95% CI]` | 0.2669 `[0.2381, 0.2979]` | **0.9661** `[0.9567, 0.9746]` |
| Fall clips caught (of 114) | 114.0 | **114.0** |
| No-fall clips with FA (of 148) | 148.0 (`100%`) | **12.0** (`8.11%`) |
| False alarms per monitored hour | 187.3481 | **15.1904** |
| Median time to alert (s) | **1.3432** | 1.4089 |
| Uncalibrated native `thr=0.0` Clip F1 (`FA`) | 0.6064 (`148/148`) | **0.8321** (`46/148`) |
| Independent retrain seeds 43 / 44 Clip F1 | 0.6064 | **0.95** / **0.95** |

## Reproduction

```bash
bash scripts/fall_stream_v2/train_v2.sh
export EVAL_DATA=Anivashisht/halo-upfall-stream-v2-eval
export EVAL_DATA_REVISION=d1b63523e5c850815cabe85732f48cca76e566f3
SPLIT=sealed SEED=42 ADAPTER='' bash scripts/fall_stream_v2/eval_v2.sh
SPLIT=sealed SEED=42 ADAPTER=Anivashisht/halo-gemma-4-e2b-upfall-v2-lora \
  ADAPTER_REVISION=7673ab02339ad14691576649ce05daedca9b6dc4 bash scripts/fall_stream_v2/eval_v2.sh
```

## Limitations

- TRAIN, DEV, and SEALED share one staged lab and the same two cameras. The `15.1904 FA/hr` measurement applies to these short clips of healthy volunteers. Unconstrained home performance is unmeasured.
- OmniFall temporal annotations carry a CC BY-NC-SA 4.0 license. UP-Fall frames carry the dataset's research terms.
- Slightly slower median time to alert than always-alert bare (`1.4089 s` vs `1.3432 s`).

The [OmniFall README](https://huggingface.co/datasets/simplexsigil2/omnifall/blob/83572a37b9e3081df8c06a56874b1d1f2a19386c/README.md#license) specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for the annotations and split definitions. We used its UP-Fall timestamps to label two-second windows and grouped clips by participant. UP-Fall video frames remain subject to the original dataset terms.
