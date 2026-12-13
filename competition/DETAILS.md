# Details — `ft-gemma` v2 (UP-Fall Upgrade)

Companion to [SUBMISSION.md](SUBMISSION.md). Every receipt lives under `competition/receipts_v2/`.

## Why v2 was built and what changed

Closeby v1 (`scripts/fall_stream/`) established the streaming architecture (4 frames over 2 s every 0.25 s, vision budget 70, sparse pose text lines, fp32 logit margin of `" true"` minus `" false"`, and a frozen streaming state machine), but suffered two data bottlenecks on GMNCSA24-FO + Essex (`62` train / `14` dev / `83` sealed clips):

1. Only `57` positive fall training windows against `306` negative windows (`5.37:1` imbalance), driving strong negative prior bias (`0.0000` clip F1 at `thr=0.0`) and `0.6666` SEALED F1 (`20/45` no-fall clips still firing false alarms).
2. `mlp.down_proj`-only LoRA (`r=8, alpha=16`) lacked capacity to separate ambiguous sitting/laying transitions from true falls.

`scripts/fall_stream_v2/` preserves v1's exact scorer, prompt (`p0`), vision budget (`70`), pose schema, and alert state machine, with zero edits to `halo/`, while upgrading:

- **Dataset & strict subject isolation (`build_upfall_dataset.py`):** Pulls raw UP-Fall frames (`hanhutdev/UP_fall_dataset`, `840cc48eed1503982f64f77ffb023853a06d9058`) and temporal annotations (`simplexsigil2/omnifall` `labels/up_fall.csv`, `83572a37b9e3081df8c06a56874b1d1f2a19386c`). Discards OmniFall's shipped `splits/cs/up_fall/` CSVs (which had subject overlap on Subjects `11, 15, 16`) and enforces a hard `11 / 2 / 4` subject-disjoint split (`TRAIN`: `1,3,5,6,7,8,9,10,12,13,14`; `DEV`: `11,17`; `SEALED`: `2,4,15,16`), capping static 60 s ADL trials at `12.0 s` without altering fall clips (`manifest.json`: `1,084` clips, `23,907` unique referenced JPG frames, `0` subject/clip/frame overlap).
- **Balanced SFT windows & LoRA capacity (`e2b_sft_v2.yaml.tmpl`):** `1,965` balanced training windows (`945` fall / `1,020` hard-negative + ADL, `~16.6x` more fall signal) trained with stock Halo `sft.py`, LoRA `r=16, alpha=32` across LM `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`, `lr=1.5e-4` cosine, `bs=4 x ga=4`, `2` epochs (`246` steps).
- **Sparse pose extraction (`pose_sparse.py`):** Extracts RT-DETR (`PekingU/rtdetr_r50vd_coco_o365`) + ViTPose (`usyd-community/vitpose-base-simple`) keypoints only on frames referenced by evaluation/training windows (`6,673` unique train frames, `5,760` dev frames, `11,474` sealed frames).

## Validation & DEV Progression (Subjects 11, 17 — 132 clips, 4,836 looks)

All model & rule selection occurred strictly on unseen DEV before any SEALED scoring:

| Arm / Checkpoint | Rule (DEV-tuned) | DEV Clip F1 | DEV AUROC | DEV Caught | DEV FA Clips | DEV `native_zero` F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bare `google/gemma-4-E2B` | `0.25s, 1-of-1, >= +0.875` | 0.6250 | 0.2373 | 60/60 | 72/72 | 0.6250 (`72/72` FA) |
| Arm G1 (`seed=42`, epoch 1 `ckpt-123`) | `0.25s, 1-of-1, >= +3.500` | 0.9917 | 0.9585 | 60/60 | 1/72 | 0.8333 (`24/72` FA) |
| **Arm G1 (`seed=42`, epoch 2 `ckpt-246`, LOCKED)** | `0.25s, 1-of-1, >= +4.375` | **1.0000** | **0.9745** | **60/60** | **0/72** | **0.8759** (`17/72` FA) |

## Held-Out SEALED Repeats & 3-Seed Retrains (Subjects 2, 4, 15, 16 — 262 clips, 9,590 looks)

Raw values from `competition/receipts_v2/sealed_r3_aggregate.json` (plus `sealed_base_r{1,2,3}_report.json`, `sealed_trained_s42_r{1,2,3}_report.json`, and `sealed_retrain_s{43,44}_report.json`):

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

In OmniFall `labels/up_fall.csv`, SEALED `activity_05` (`24` clips) contains `18` clips with labeled `fall_spans` and `6` clips with empty `fall_spans`. Both bare and trained catch `18/18` (`100%`) of the labeled fall clips and both raise alerts on all `6/6` empty-span `activity_05` clips (contributing `6` of trained's `12` total `fa_clips`, alongside `1/22` in `activity_06` Walking and `5/24` in `activity_11` Laying). In `eval_v2.py`'s `by_activity` helper, `activity_05` divides `18` caught by `24` clips (`0.75`) and sets `fa_clips=0` because `any(is_fall)` is true; `sealed_r3_aggregate.json` and `submission.yaml` report both the aggregate metrics (`114/114`, `12/148`) and exact per-span `activity_05` breakdown (`18/18` fall + `6/6` zero-span FA).

## Environment & Hardware

Recorded in `competition/receipts_v2/run_env.txt`: `NVIDIA H200` (143,771 MiB, CUDA driver `580.196.07`), `cr.hf.co/whitecircle/halo@sha256:3defddf3fa00265119fd36cb1914f045ac9ea94c78027fb5acd050e0c30eb112`, `Python 3.12.3`, `torch 2.11.0+cu130`, `transformers 5.26.0`, `peft 0.22.0`.
