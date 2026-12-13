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
- **Streaming interface:** Every `0.25 s`, the model scores a `2 s` look (`4` JPG frames, vision budget `70`) plus sparse RT-DETR + ViTPose-base pose text lines, and computes the fp32 logit margin between `" true"` and `" false"` answer tokens. Frozen dev-tuned alert rule: `0.25 s`, `1-of-1`, `margin >= +4.375` (base model dev rule: `margin >= +0.875`).

## Sealed Evaluation (262 Unseen Clips, Subjects 2, 4, 15, 16)

Strict subject-disjoint evaluation across `9,590` dense looks (`3` deterministic repeats per side, `1,000`-draw clip bootstrap 95% CIs):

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
EVAL_DATA=/path/to/upfall_data SPLIT=sealed SEED=42 ADAPTER=/path/to/checkpoint-246 bash scripts/fall_stream_v2/eval_v2.sh
```

## Limitations

- Trained on UP-Fall lab recordings (healthy volunteers, staged falls, `12.0 s` clipped ADL sequences); false-alarm rate (`15.1904 FA/hr`) does not calibrate unconstrained multi-hour home deployment.
- Upstream UP-Fall / OmniFall labels are governed by CC BY-NC 4.0 (non-commercial research).
- Slightly slower median time to alert than always-alert bare (`1.4089 s` vs `1.3432 s`).
