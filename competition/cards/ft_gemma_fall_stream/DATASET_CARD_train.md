---
license: cc-by-nc-sa-4.0
tags:
  - halo
  - white-circle-halo-competition
  - fall-detection
  - video
  - up-fall
---

# UP-Fall Streaming Fall Detection Training Dataset (v2)

This training dataset was created for the **White Circle Halo Competition** (`ft-gemma` track).
It provides subject-disjoint window manifests and clip annotations for training fall alert models on video. All three splits share one staged lab and the same two cameras.

## Contents and Split Isolation

- **Train subjects (`11`):** `1, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14` (`690` clips, `1,965` balanced `2 s` / `4`-frame windows: `945` `fall`, `1,020` `not_fall`).
- **Held-out Dev subjects (`2`):** `11, 17` (`132` clips, `4,836` dense `0.25 s` looks).
- **Held-out Sealed subjects (`4`):** `2, 4, 15, 16` (`262` clips, `9,590` dense `0.25 s` looks).
- `manifest.json` reports zero shared subjects, clips, or frame paths across the splits. Static `60 s` activity trials are capped at `12.0 s`.

## Upstream Sources and Attribution

| Source repo / paper | Revision | License | Role |
| --- | --- | --- | --- |
| `hanhutdev/UP_fall_dataset` | `840cc48eed1503982f64f77ffb023853a06d9058` | UP-Fall Research | Raw multi-camera JPG frames (Cameras 1 & 2) |
| `simplexsigil2/omnifall` (`labels/up_fall.csv`) | `83572a37b9e3081df8c06a56874b1d1f2a19386c` | CC BY-NC-SA 4.0 | Temporal fall start/end annotations |

Cite UP-Fall: Lourdes Martinez-Villasenor, Hiram Ponce, Jorge Brieva, Ernesto Moya-Albor, Jose Nunez-Martinez, and Carlos Penafurt-Asturiano, *"UP-Fall Detection Dataset: A Multimodal Approach"*, Sensors 19(9):1988, 2019.

The [OmniFall README](https://huggingface.co/datasets/simplexsigil2/omnifall/blob/83572a37b9e3081df8c06a56874b1d1f2a19386c/README.md#license) specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for the annotations and split definitions. We used its UP-Fall timestamps to label two-second windows and grouped clips by participant. UP-Fall video frames remain subject to the original dataset terms.

The same ShareAlike terms apply to the adapted annotations in this release.
