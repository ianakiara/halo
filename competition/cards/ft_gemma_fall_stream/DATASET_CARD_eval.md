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

# Fall stream evaluation dataset

This evaluation dataset was made for the White Circle Halo Competition.
It is intended for evaluating fall alerts from video. It does not provide medical advice.

The dataset repository is `@OWNER_HF_EVAL_DATASET@`.

## Contents

The sealed evaluation uses 83 clips, with 38 fall clips and 45 no-fall clips.
The evaluation bundle pairs a `clips.jsonl` clip list with the corresponding videos.
The evaluation command reads the clip list and videos, decodes frames, and scores looks with frame and pose inputs.

## Labels: pending

The supplied `fall_spans` in the scored bundle cover 83 clips. They give fall start and end times for the 38 fall clips and are empty for the 45 no-fall clips.
The dataset omits these labels unless the owner decides to publish them.
The videos and clip metadata alone are insufficient to reproduce the reported scores.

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
