# Pre-Registration: `ft-gemma` v2 (`google/gemma-4-E2B`) UP-Fall Video Stream Fall Detection

Frozen strictly **after** DEV tuning (`Subjects 11, 17`; `132` clips, `4,836` looks) and **before** any evaluation on `windows_W2_F4_dense_sealed.jsonl` (`Subjects 2, 4, 15, 16`; `262` clips, `9,590` looks).

## 1. Strictly Subject-Disjoint UP-Fall Benchmark

- **Videos / Frames:** `hanhutdev/UP_fall_dataset` (`840cc48eed1503982f64f77ffb023853a06d9058`, ungated)
- **Timestamps:** `simplexsigil2/omnifall` (`83572a37b9e3081df8c06a56874b1d1f2a19386c`, `labels/up_fall.csv`, CC BY-NC 4.0)
- **Pose Extraction:** `PekingU/rtdetr_r50vd_coco_o365` (`457857ce...`) + `usyd-community/vitpose-base-simple` (`a93ac0c6...`)
- **TRAIN (`11` subjects: `1,3,5,6,7,8,9,10,12,13,14`):** `690` clips -> `1,965` balanced windows (`945` fall / `1,020` hard-neg ADL)
- **DEV (`2` unseen subjects: `11, 17`):** `132` clips (`60` fall / `72` ADL), `4,836` dense `0.25s` looks
- **SEALED (`4` unseen subjects: `2, 4, 15, 16`):** `262` clips (`114` fall / `148` ADL), `9,590` dense `0.25s` looks (strictly untouched until lock)
- **Overlap:** `0` subject, `0` clip, `0` frame overlap (`manifest.json` `leakage.passed: true`)

## 2. DEV Results & Frozen Checkpoint Lock (`132` unseen-subject clips, `seed=42`)

| Candidate | DEV Tuned Rule | Tuned Clip F1 | Caught / 60 | FA Clips / 72 | FA/hr | Look AUROC | Native `thr=0.0` F1 |
|---|---|---|---|---|---|---|---|
| Bare `google/gemma-4-E2B` | `0.25s, 1-of-1, thr=+0.875` | `0.6250` | `60` | `72` | `180.66` | `0.2373` | `0.6250` (`72/72` FA) |
| `arm_g1_ckpt123` (epoch 1) | `0.25s, 1-of-1, thr=+3.500` | `0.9917` | `60` | `1` | `2.51` | `0.9585` | `0.8333` (`24/72` FA) |
| **`arm_g1_ckpt246` (LOCKED, epoch 2)** | **`0.25s, 1-of-1, thr=+4.375`** | **`1.0000`** | **`60`** | **`0`** | **`0.00`** | **`0.9745`** | **`0.8759` (`17/72` FA)** |

- **Locked Adapter Digests (`seed=42`, step `246`, `r=16, alpha=32, lr=1.5e-4`):**
  - `adapter_sha256`: `a73aa4aeb38c8e6f64cade7bcc014370c8387d1a99bfb12be8b3e6a8abd932df`
  - `adapter_config_sha256`: `881da3f9c5b99eaeb1d77322744123bd2e3719f82bce972fc24db9c2b61326ad`
  - Frozen rules saved in `scripts/fall_stream_v2/configs/pick_v2.json` and `scripts/fall_stream_v2/configs/pick_v2_rule.json`.
