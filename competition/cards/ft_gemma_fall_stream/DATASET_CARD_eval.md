---
license: cc-by-nc-sa-4.0
tags:
  - halo
  - white-circle-halo-competition
  - fall-detection
  - video
  - up-fall
---

# UP-Fall Streaming Fall Detection Evaluation Dataset (v2)

This evaluation dataset was created for the **White Circle Halo Competition** (`ft-gemma` track).
It contains the subject-disjoint DEV and SEALED splits for Closeby v2. DEV uses subjects 11 and 17. SEALED uses subjects 2, 4, 15, and 16. Training uses subjects `1,3,5,6,7,8,9,10,12,13,14`.
All three splits share one staged lab and the same two cameras.

## Contents

- DEV has `132` clips and `4,836` dense `0.25 s` looks. Reported selection chose threshold `+4.375` for the adapter, `+0.875` for bare Gemma, and checkpoint `246`. The lock chronology is not independently verifiable.
- **SEALED (`262` clips, `9,590` dense `0.25 s` looks, `47.4` monitored minutes):** `114` fall-span clips across `activity_01`–`activity_05` (`24, 24, 24, 24, 18`), `142` ADL clips across `activity_06`–`activity_11` (`22, 24, 24, 24, 24, 24`), and `6` zero-span clips labeled under `activity_05` in `simplexsigil2/omnifall` `labels/up_fall.csv`.
- In the reported evaluation, `clips_sealed.jsonl` has SHA-256 `ad727618e68e1d51fae393adfd355ebc75f46f02bc1493511c58e16670b51261` and `windows_W2_F4_dense_sealed.jsonl` has SHA-256 `9c57ff472e1a1d30e59d6f5d8069e9fa7fd92cbe3765148ca1b89441edbd5af7`. `manifest.json` reports zero shared subjects, clips, or frame paths.

## Upstream Attribution

- `hanhutdev/UP_fall_dataset` (`840cc48eed1503982f64f77ffb023853a06d9058`) & `simplexsigil2/omnifall` `labels/up_fall.csv` (`83572a37b9e3081df8c06a56874b1d1f2a19386c`, CC BY-NC-SA 4.0).
- UP-Fall Dataset (Martinez-Villasenor et al., Sensors 2019). Non-commercial research terms apply.

The [OmniFall README](https://huggingface.co/datasets/simplexsigil2/omnifall/blob/83572a37b9e3081df8c06a56874b1d1f2a19386c/README.md#license) specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for the annotations and split definitions. We used its UP-Fall timestamps to label two-second windows and grouped clips by participant. UP-Fall video frames remain subject to the original dataset terms.

The same ShareAlike terms apply to the adapted annotations in this release.
