# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B` (rev `433813a669639fd7eaa83155828e9000ed357d53`, Apache 2.0)
- Category / Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: `@ianakiara`
- Branch holding this code: `member/ani/ft-gemma-fall-v2` (from `whitecircle/halo` base `f46dfdbb0bd1217101ed308fd449485d0602d01e`)

## What changed and why

This upgrade keeps Closeby's v1 streaming scorer, prompt format (`p0`, budget 70, fp32 logit margin), and zero `halo/` edits while fixing the v1 data bottleneck and prior collapse (`scripts/fall_stream_v2/`). It replaces the 57-fall-window training split with a strictly subject-disjoint UP-Fall benchmark (`hanhutdev/UP_fall_dataset` + `simplexsigil2/omnifall` `labels/up_fall.csv`: 1,084 clips across 17 subjects, 0/0/0 subject/clip/frame overlap, `48.1% / 51.9%` balanced 1,965 training windows) and trains LoRA (`r=16`, `alpha=32`, `lr=1.5e-4`, 2 epochs = 246 steps) across all language-model attention and MLP projections with stock Halo `scripts/training/sft.py`. See [DETAILS.md](DETAILS.md) for full provenance and receipts (`competition/receipts_v2/`).

## Result

SEALED UP-Fall evaluation across 4 unseen subjects (`Subjects 2, 4, 15, 16`: 262 clips, 114 fall-span clips and 148 zero-span clips, 9,590 dense 0.25 s looks), read 3 deterministic times per side on `1x NVIDIA H200` (seed 0 scoring/bootstrap). Alert rules frozen on unseen DEV (`Subjects 11, 17`: 132 clips, 4,836 looks): adapter `0.25 s, 1-of-1, thr >= +4.375`; bare `0.25 s, 1-of-1, thr >= +0.875`. Catch = alert inside `[fall_start, fall_end + 2.0s]`; numbers rounded conservatively to 4 decimals against our entry.

| SEALED metric (262 clips, 9,590 looks, 3x repeats) | Bare Gemma 4 E2B | Trained (`arm_g1_s42` ckpt-246) |
| --- | ---: | ---: |
| Clip F1 `[95% CI]` | 0.6064 `[0.5525, 0.6633]` | **0.95** `[0.9182, 0.9764]` |
| Look AUROC `[95% CI]` | 0.2669 `[0.2381, 0.2979]` | **0.9661** `[0.9567, 0.9746]` |
| Fall clips caught, of 114 | 114.0 | **114.0** |
| No-fall clips with false alarm, of 148 | 148.0 (`1.0` rate) | **12.0** (`0.0811` rate) |
| False alarms per monitored hour `[95% CI]` | 187.3481 `[168.4278, 204.1721]` | **15.1904** `[7.5628, 24.1936]` |
| Precision | 0.4352 | **0.9047** |
| Median time to alert, s `[95% CI]` | **1.3432** `[1.186, 1.648]` | 1.4089 `[1.2824, 1.6631]` |
| Native uncalibrated `thr=0.0` Clip F1 (`FA / 148`) | 0.6064 (`148.0`) | **0.8321** (`46.0`, `58.2299 FA/hr`) |
| Retrain seeds 43 / 44 Clip F1 (AUROC) | 0.6064 (0.2669) | **0.95** / **0.95** (0.9671 / 0.9609) |
| Activities 01-04 caught of 24 / Act 05 labeled of 18 (zero-span FA of 6) | 24 / 18 (6 FA) | **24 / 18** (6 FA) |
| ADL FAs: Act 06Walk (`/22`), 07-10 (`/24` ea), 11Lay (`/24`) | 22.0 / 24.0 / 24.0 | **1.0 / 0.0 / 5.0** |

Always-alerting on every clip achieves F1 `0.6064` (matched by bare's `148/148` false alarms). Trained catches `114/114` annotated falls while cutting false alarms by `91.9%` (`148 -> 12` clips; `0` FAs across standing, sitting, picking up an object, and jumping) at a `+0.0657 s` median TTA cost vs always-alert bare.

## How to reproduce

```bash
# Train from pinned UP-Fall sources with stock Halo SFT (run.command)
bash scripts/fall_stream_v2/train_v2.sh

# Cold SEALED evaluation (default picks frozen dev rule per arm)
EVAL_DATA=/data/upfall_eval ADAPTER=/ckpt/checkpoint-246 SEED=42 bash scripts/fall_stream_v2/eval_v2.sh
EVAL_DATA=/data/upfall_eval ADAPTER="" SEED=42 bash scripts/fall_stream_v2/eval_v2.sh
```

## What it builds on

- `google/gemma-4-E2B` rev `433813a669639fd7eaa83155828e9000ed357d53` (Apache 2.0)
- `hanhutdev/UP_fall_dataset` rev `840cc48eed1503982f64f77ffb023853a06d9058` & `simplexsigil2/omnifall` rev `83572a37b9e3081df8c06a56874b1d1f2a19386c` (`labels/up_fall.csv`, CC BY-NC 4.0)
- `PekingU/rtdetr_r50vd_coco_o365` rev `457857ce...` & `usyd-community/vitpose-base-simple` rev `a93ac0c6...` (Apache 2.0)
- `whitecircle/halo` base `f46dfdbb0bd1217101ed308fd449485d0602d01e` & Closeby v1 `scripts/fall_stream/`

## Limits

- Fall detection only; margin classifier over fixed answer tokens, not a chat model. Staged lab clips (`max_adl_duration=12 s`, healthy volunteers) rather than unconstrained long-horizon home video.
- Upstream UP-Fall/OmniFall labels carry a CC BY-NC 4.0 non-commercial license; `activity_05` contains 6 zero-span clips alerted by both arms (`6` of trained's `12` FAs).

## Acknowledgment

- Rules read and accepted by: @anispiderman, 2026-12-12
