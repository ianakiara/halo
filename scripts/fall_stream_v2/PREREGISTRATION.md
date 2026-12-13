# UP-Fall v2 DEV selection record

The reported selection used DEV subjects 11 and 17. The lock chronology is not independently verifiable. The selection record and SEALED results first appear together in `64ed75ab`. The artifact hashes identify the inputs and checkpoint used, and carry no selection timestamp.

## 1. Strictly Subject-Disjoint UP-Fall Benchmark

- **Videos / Frames:** `hanhutdev/UP_fall_dataset` (`840cc48eed1503982f64f77ffb023853a06d9058`, ungated)
- **Timestamps:** `simplexsigil2/omnifall` (`83572a37b9e3081df8c06a56874b1d1f2a19386c`, `labels/up_fall.csv`, CC BY-NC 4.0)
- **Pose Extraction:** `PekingU/rtdetr_r50vd_coco_o365` (`457857ce...`) + `usyd-community/vitpose-base-simple` (`a93ac0c6...`)
- TRAIN has `690` clips from 11 subjects (`1,3,5,6,7,8,9,10,12,13,14`). It has `1,965` windows, with `945` fall and `1,020` hard-negative or activity windows.
- DEV has `132` clips from subjects `11, 17`, with `60` fall clips and `72` activity clips. It has `4,836` dense `0.25 s` looks.
- SEALED has `262` clips from subjects `2, 4, 15, 16`, with fall spans in `114` clips and no fall spans in `148` clips. It has `9,590` dense `0.25 s` looks.
- `manifest.json` reports zero shared subjects, clips, or frame paths. All three splits share one staged lab and the same two cameras.

## 2. DEV results and selected checkpoint

| Candidate | DEV Tuned Rule | Tuned Clip F1 | Caught / 60 | FA Clips / 72 | FA/hr | Look AUROC | Native `thr=0.0` F1 |
|---|---|---|---|---|---|---|---|
| Bare `google/gemma-4-E2B` | `0.25s, 1-of-1, thr=+0.875` | `0.6250` | `60` | `72` | `180.66` | `0.2373` | `0.6250` (`72/72` FA) |
| `arm_g1_ckpt123` (epoch 1) | `0.25s, 1-of-1, thr=+3.500` | `0.9917` | `60` | `1` | `2.51` | `0.9585` | `0.8333` (`24/72` FA) |
| **`arm_g1_ckpt246` (selected, epoch 2)** | **`0.25s, 1-of-1, thr=+4.375`** | **`1.0000`** | **`60`** | **`0`** | **`0.00`** | **`0.9745`** | **`0.8759` (`17/72` FA)** |

- Adapter digests for training seed `42`, step `246`, `r=16`, `alpha=32`, and `lr=1.5e-4`
  - `adapter_sha256`: `a73aa4aeb38c8e6f64cade7bcc014370c8387d1a99bfb12be8b3e6a8abd932df`
  - `adapter_config_sha256`: `881da3f9c5b99eaeb1d77322744123bd2e3719f82bce972fc24db9c2b61326ad`

The saved rules are in `configs/pick_v2_rule.json` and `configs/pick_v2_rule_base.json`. `configs/pick_v2.json` records the selection.
