---
license:
  - mit
  - cc-by-4.0
tags:
  - halo
  - white-circle-halo-competition
  - fall-detection
  - video
---

# Fall stream training dataset

This training dataset was made for the White Circle Halo Competition.
It is intended for training fall alerts from video. It does not provide medical advice.

The dataset repository is `@OWNER_HF_TRAIN_DATASET@`.

## Contents

The training clip list covers 62 clips from the pinned source videos. The entry uses the training split for supervised fine-tuning.
The video manifest records each clip's source path, revision, byte count and checksum.
The training script decodes frames and adds pose text. It builds training rows from selected windows using the same input format as evaluation.

## Labels: pending

The clip-level fall annotations cover the 62 training clips. They mark the time spans of falls, with empty spans for clips without a fall.
The supervised window labels mark a selected look as `fall` or `not_fall`. Selected windows come from a subset of the training clips.
The dataset omits these labels unless the owner decides to publish them.
The videos and clip metadata alone are insufficient to reproduce the supervised training rows.

## Sources and attribution

| Source repo ID | Pinned revision | Licence | Attribution |
| --- | --- | --- | --- |
| `Voxel51/GMNCSA24-FO` | `2c010888a9f01f567c03805c316ed12cf7fc3844` | MIT | Paula Ramos (Voxel51), derived from GMDCSA24 (E. Alam et al., MIT License) |
| `yhqs06/fall-detection-posture-classification` | `c63c62ed0f11905e66cfe3fa44903f9195ce5930` | CC-BY-4.0 | Patrick O. Ogbuitepu, University of Essex MSc Dissertation (2024; CC BY 4.0 public release) |

## Limitations

The task covers fall alerts. Inactivity and medical distress are outside its scope.
The sealed evaluation covers 38 fall clips from the listed sources.
The adapter raised a false alarm on 20 of 45 no-fall clips, which were staged activities.
False alarms on long everyday video were not measured.
The lower-false-alarm settings tested on development and screen clips caught no falls.
The shipped adapter comes from a single training run. Its rules were tuned on 14 development clips, and the sealed clip F1 intervals overlap.
The adapter is a margin classifier over a fixed answer key, not a chat model.
