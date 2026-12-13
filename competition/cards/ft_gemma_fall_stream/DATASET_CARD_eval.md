---
license: cc-by-nc-4.0
tags:
  - halo
  - white-circle-halo-competition
  - fall-detection
  - video
  - up-fall
---

# UP-Fall Streaming Fall Detection Evaluation Dataset (v2)

This evaluation dataset was created for the **White Circle Halo Competition** (`ft-gemma` track).
It contains the subject-disjoint DEV (`Subjects 11, 17`) and SEALED (`Subjects 2, 4, 15, 16`) splits used to evaluate Closeby v2 without any overlap with training subjects (`1,3,5,6,7,8,9,10,12,13,14`).

## Contents

- **DEV (`132` clips, `4,836` dense `0.25 s` looks):** Used solely for dev rule threshold tuning (`+4.375` adapter, `+0.875` bare) and checkpoint selection (`ckpt-246`).
- **SEALED (`262` clips, `9,590` dense `0.25 s` looks, `47.4` monitored minutes):** `114` fall-span clips across `activity_01`–`activity_05` (`24, 24, 24, 24, 18`), `142` ADL clips across `activity_06`–`activity_11` (`22, 24, 24, 24, 24, 24`), and `6` zero-span clips labeled under `activity_05` in `simplexsigil2/omnifall` `labels/up_fall.csv`.
- **Integrity hashes (`manifest.json`):** `clips_sealed.jsonl` SHA-256 `ad727618e68e1d51fae393adfd355ebc75f46f02bc1493511c58e16670b51261`, `windows_W2_F4_dense_sealed.jsonl` SHA-256 `9c57ff472e1a1d30e59d6f5d8069e9fa7fd92cbe3765148ca1b89441edbd5af7`, `0` subject/clip/frame overlap.

## Upstream Attribution

- `hanhutdev/UP_fall_dataset` (`840cc48eed1503982f64f77ffb023853a06d9058`) & `simplexsigil2/omnifall` `labels/up_fall.csv` (`83572a37b9e3081df8c06a56874b1d1f2a19386c`, CC BY-NC 4.0).
- UP-Fall Dataset (Martinez-Villasenor et al., Sensors 2019). Non-commercial research terms apply.
