# UP-Fall v2 results and provenance

Companion to [SUBMISSION.md](SUBMISSION.md). Every receipt lives under `competition/receipts_v2/`.

## Why v2 was built and what changed

Closeby v1 (`scripts/fall_stream/`) scored four frames over 2 s every 0.25 s, with vision budget 70, sparse pose text lines, and the fp32 logit margin of `" true"` minus `" false"`. On GMNCSA24-FO and Essex it used 62 train, 14 DEV, and 83 SEALED clips.

1. V1 used `57` positive fall training windows and `306` negative windows (`5.37:1` imbalance). SEALED clip F1 was `0.0000` at `thr=0.0` and `0.6666` at its selected threshold, with false alarms on `20/45` no-fall clips.
2. V1 applied LoRA only to `mlp.down_proj` (`r=8`, `alpha=16`).

V2 uses the same scorer, prompt (`p0`), vision budget, pose schema, and alert state machine. The v1 and v2 scores come from different cohorts and are not directly comparable. The v2 experiment changes both the data and the LoRA recipe, so the effect of the data alone is unmeasured.

- `build_upfall_dataset.py` pairs raw frames from `hanhutdev/UP_fall_dataset` at `840cc48eed1503982f64f77ffb023853a06d9058` with `labels/up_fall.csv` from `simplexsigil2/omnifall` at `83572a37b9e3081df8c06a56874b1d1f2a19386c`. The upstream `splits/cs/up_fall/` CSVs overlapped on subjects 11, 15, and 16. V2 uses `1,3,5,6,7,8,9,10,12,13,14` for TRAIN, `11,17` for DEV, and `2,4,15,16` for SEALED. The splits share one staged lab and the same two cameras. The manifest records `1,084` clips, `23,907` unique referenced JPEGs, and zero shared subjects, clips, or frame paths. Static 60 s activity trials are capped at `12.0 s`.
- **Balanced SFT windows & LoRA capacity (`e2b_sft_v2.yaml.tmpl`):** `1,965` balanced training windows (`945` fall / `1,020` hard-negative + ADL, `~16.6x` more fall signal) trained with stock Halo `sft.py`, LoRA `r=16, alpha=32` across LM `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`, `lr=1.5e-4` cosine, `bs=4 x ga=4`, `2` epochs (`246` steps).
- **Sparse pose extraction (`pose_sparse.py`):** Extracts RT-DETR (`PekingU/rtdetr_r50vd_coco_o365`) + ViTPose (`usyd-community/vitpose-base-simple`) keypoints only on frames referenced by evaluation/training windows (`6,673` unique train frames, `5,760` dev frames, `11,474` sealed frames).

## DEV results

The reported DEV selection used 132 clips and 4,836 looks from subjects 11 and 17. The lock chronology is not independently verifiable. The selection record and SEALED results first appear together in `64ed75ab`.

| Arm / Checkpoint | Rule (DEV-tuned) | DEV Clip F1 | DEV AUROC | DEV Caught | DEV FA Clips | DEV `native_zero` F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bare `google/gemma-4-E2B` | `0.25s, 1-of-1, >= +0.875` | 0.6250 | 0.2373 | 60/60 | 72/72 | 0.6250 (`72/72` FA) |
| Arm G1 (`seed=42`, epoch 1 `ckpt-123`) | `0.25s, 1-of-1, >= +3.500` | 0.9917 | 0.9585 | 60/60 | 1/72 | 0.8333 (`24/72` FA) |
| **Arm G1 (`seed=42`, epoch 2 `ckpt-246`, selected)** | `0.25s, 1-of-1, >= +4.375` | **1.0000** | **0.9745** | **60/60** | **0/72** | **0.8759** (`17/72` FA) |

## SEALED repeats and retrains

The SEALED set contains 262 camera clips and 9,590 looks from subjects 2, 4, 15, and 16. Camera 1 and Camera 2 views of the same trial are paired and dependent. The three paired repeats reuse the same seed-42 adapter. Their metrics agree across repeats, with a different margins hash on repeat 3. The seed-43 and seed-44 retrains each have one scoring pass. Results are from `competition/receipts_v2/sealed_r3_aggregate.json` and its paired reports.

The reported 95% CIs use a clip-level bootstrap. Paired views can make these intervals narrower than trial-level intervals.

| Run | Adapter Digest (`score_stream`) | Clip F1 | Look AUROC | Caught / 114 | FA Clips / 148 | FA / hr | Median TTA (s) | Native `thr=0.0` F1 (`FA`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sealed_base_r1` | `None` | 0.606383 | 0.266898 | 114.0 | 148.0 | 187.3482 | 1.3432 | 0.606383 (`148`) |
| `sealed_base_r2` | `None` | 0.606383 | 0.266898 | 114.0 | 148.0 | 187.3482 | 1.3432 | 0.606383 (`148`) |
| `sealed_base_r3` | `None` | 0.606383 | 0.266898 | 114.0 | 148.0 | 187.3482 | 1.3432 | 0.606383 (`148`) |
| `sealed_trained_s42_r1` (cold model prep) | `c2dfb91b75d9` | 0.950000 | 0.966136 | 114.0 | 12.0 | 15.1904 | 1.4089 | 0.832117 (`46`) |
| `sealed_trained_s42_r2` | `c2dfb91b75d9` | 0.950000 | 0.966136 | 114.0 | 12.0 | 15.1904 | 1.4089 | 0.832117 (`46`) |
| `sealed_trained_s42_r3` | `c2dfb91b75d9` | 0.950000 | 0.966136 | 114.0 | 12.0 | 15.1904 | 1.4089 | 0.832117 (`46`) |
| `sealed_retrain_s43` | `5c1e405970e9` | 0.950000 | 0.967157 | 114.0 | 12.0 | 15.1904 | 1.3432 | 0.841328 (`43`) |
| `sealed_retrain_s44` | `f3012bbf7332` | 0.950000 | 0.960928 | 114.0 | 12.0 | 15.1904 | 1.4970 | 0.820144 (`50`) |

### `activity_05` Breakdown Note

In OmniFall `labels/up_fall.csv`, SEALED `activity_05` contains 18 clips with fall spans and 6 with empty spans. Both arms catch all 18 fall clips and alert on all 6 empty-span clips. Those alerts account for 6 of the adapter's 12 false-alarm clips. The others are `1/22` in walking (`activity_06`) and `5/24` in laying (`activity_11`). The original per-run reports divide the 18 catches by all 24 activity clips and omit the 6 false alarms within that activity. The aggregate receipt and submission manifest give the span-specific counts.

## Environment & Hardware

Recorded in `competition/receipts_v2/run_env.txt`: `NVIDIA H200` (143,771 MiB, CUDA driver `580.196.07`), `cr.hf.co/whitecircle/halo@sha256:3defddf3fa00265119fd36cb1914f045ac9ea94c78027fb5acd050e0c30eb112`, `Python 3.12.3`, `torch 2.11.0+cu130`, `transformers 5.26.0`, `peft 0.22.0`.

The 25-minute figure is a component-based estimate. End-to-end time from a clean checkout is unmeasured. [Pinned evaluation commands](SUBMISSION.md#how-to-reproduce)
