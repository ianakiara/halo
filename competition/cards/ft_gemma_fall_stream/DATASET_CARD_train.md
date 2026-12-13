---
license: cc-by-nc-4.0
tags:
  - halo
  - white-circle-halo-competition
  - fall-detection
  - video
  - up-fall
---

# UP-Fall Streaming Fall Detection Training Dataset (v2)

This training dataset was created for the **White Circle Halo Competition** (`ft-gemma` track).
It provides subject-disjoint window manifests and clip annotations for training fall alert models on video and does not provide medical advice.

## Contents and Split Isolation

- **Train subjects (`11`):** `1, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14` (`690` clips, `1,965` balanced `2 s` / `4`-frame windows: `945` `fall`, `1,020` `not_fall`).
- **Held-out Dev subjects (`2`):** `11, 17` (`132` clips, `4,836` dense `0.25 s` looks).
- **Held-out Sealed subjects (`4`):** `2, 4, 15, 16` (`262` clips, `9,590` dense `0.25 s` looks).
- **Zero-leakage verification:** `0` subject overlap, `0` clip overlap, and `0` frame overlap across all three splits (`manifest.json`), replacing OmniFall's overlapping `splits/cs/up_fall/` files. Static `60 s` ADL trials are capped at `12.0 s`; fall trials remain full duration.

## Upstream Sources and Attribution

| Source repo / paper | Revision | License | Role |
| --- | --- | --- | --- |
| `hanhutdev/UP_fall_dataset` | `840cc48eed1503982f64f77ffb023853a06d9058` | UP-Fall Research | Raw multi-camera JPG frames (Cameras 1 & 2) |
| `simplexsigil2/omnifall` (`labels/up_fall.csv`) | `83572a37b9e3081df8c06a56874b1d1f2a19386c` | CC BY-NC 4.0 | Temporal fall start/end annotations |

Cite UP-Fall: Lourdes Martinez-Villasenor, Hiram Ponce, Jorge Brieva, Ernesto Moya-Albor, Jose Nunez-Martinez, and Carlos Penafurt-Asturiano, *"UP-Fall Detection Dataset: A Multimodal Approach"*, Sensors 19(9):1988, 2019.
