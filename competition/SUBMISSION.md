# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B` (rev `433813a669639fd7eaa83155828e9000ed357d53`, Apache 2.0)
- Best-use tracks: `lovable`
- Team lead: `@ianakiara`
- Contributors: `@ianakiara`, `@anispiderman`
- Branch of the public fork that holds the final code: `ft/gemma-fall-stream` (Halo base `f46dfdbb0bd1217101ed308fd449485d0602d01e`).

## What changed and why

Closeby v2 keeps the v1 streaming scorer and prompt format (`p0`, vision budget 70, fp32 logit margin). It uses 1,965 UP-Fall training windows with 945 positive examples and runs stock Halo SFT with LoRA across the language model's attention and MLP projections. The split audit found zero shared subjects, clips, or frame paths. [Dataset and training details](DETAILS.md)

## Result

SEALED UP-Fall includes 262 camera clips and 9,590 looks from subjects 2, 4, 15, and 16. Camera 1 and Camera 2 views of the same trial are paired and dependent. The three paired repeats on one H200 used the same seed-42 adapter and scoring seed 0. Reported DEV selection on subjects 11 and 17 chose margin thresholds of `+4.375` for the adapter and `+0.875` for bare Gemma. Both rules use `0.25 s` and `1-of-1`. The lock chronology is not independently verifiable. A catch is an alert in `[fall_start, fall_end + 2.0 s]`.

All 95% CIs below use a clip-level bootstrap. Paired views can make these intervals narrower than trial-level intervals.

| SEALED metric (262 camera clips, 9,590 looks, 3x repeats) | Bare Gemma 4 E2B | Trained (`arm_g1_s42` ckpt-246) |
| --- | ---: | ---: |
| Clip F1 `[95% CI]` | 0.6064 `[0.5525, 0.6633]` | **0.95** `[0.9182, 0.9764]` |
| Look AUROC `[95% CI]` | 0.2669 `[0.2381, 0.2979]` | **0.9661** `[0.9567, 0.9746]` |
| Fall clips caught, of 114 | 114.0 | **114.0** |
| No-fall clips with false alarm, of 148 | 148.0 (`1.0` rate) | **12.0** (`0.0811` rate) |
| False alarms per monitored hour `[95% CI]` | 187.3481 `[168.4278, 204.1721]` | **15.1904** `[7.5628, 24.1936]` |
| Precision | 0.4352 | **0.9047** |
| Median time to alert, s `[95% CI]` | **1.3432** `[1.186, 1.648]` | 1.4089 `[1.2824, 1.6631]` |
| Native uncalibrated `thr=0.0` Clip F1 (`FA / 148`) | 0.6064 (`148.0`) | **0.8321** (`46.0`, `58.2299 FA/hr`) |
| Retrain seeds 43 / 44 Clip F1 (AUROC), one pass each | 0.6064 (0.2669) | **0.95** / **0.95** (0.9671 / 0.9609) |
| Activities 01-04 caught of 24 / Act 05 labeled of 18 (zero-span FA of 6) | 24 / 18 (6 FA) | **24 / 18** (6 FA) |
| ADL FAs: Act 06Walk (`/22`), 07-10 (`/24` ea), 11Lay (`/24`) | 22.0 / 24.0 / 24.0 | **1.0 / 0.0 / 5.0** |

Bare Gemma alerts on every clip. Its look AUROC of 0.2669 means its margin is inverted rather than random: it ranks a no-fall look above a fall look in about 73% of look pairs (ties count half), and the negated margin would score 1 − 0.2669 = 0.7331. The trained adapter cuts false alarms by `91.9%` and adds `0.0657 s` to median alert time.

## How to reproduce

Run `bash scripts/fall_stream_v2/train_v2.sh` on the submission checkout to train from the pinned UP-Fall sources. The 25-minute estimate comes from component timings. End-to-end runtime is unmeasured.

```bash
export EVAL_DATA=Anivashisht/halo-upfall-stream-v2-eval
export EVAL_DATA_REVISION=0684b32b1299aa0aacedd4185c58174f96c78c6f
SPLIT=sealed SEED=42 ADAPTER='' bash scripts/fall_stream_v2/eval_v2.sh
SPLIT=sealed SEED=42 ADAPTER=Anivashisht/halo-gemma-4-e2b-upfall-v2-lora \
  ADAPTER_REVISION=7673ab02339ad14691576649ce05daedca9b6dc4 bash scripts/fall_stream_v2/eval_v2.sh
```

For privacy, this branch's history was rewritten so that every author and committer uses a GitHub noreply address; all trees are identical and 6 commit IDs changed (old → new: `7a6897ba` → `682e8be1`, `feb4a562` → `2b3c43a2`, `b2ae7857` → `64ed75ab`, `4e74333e` → `6bfd619c`, `ce60f990` → `20334e95`, `247e6ab8` → `5d9f9d7c`).

## What it builds on

- `google/gemma-4-E2B` rev `433813a669639fd7eaa83155828e9000ed357d53` (Apache 2.0)
- `hanhutdev/UP_fall_dataset` rev `840cc48eed1503982f64f77ffb023853a06d9058` & `simplexsigil2/omnifall` rev `83572a37b9e3081df8c06a56874b1d1f2a19386c` (`labels/up_fall.csv`, CC BY-NC-SA 4.0)
- `PekingU/rtdetr_r50vd_coco_o365` rev `457857ce...` & `usyd-community/vitpose-base-simple` rev `a93ac0c6...` (Apache 2.0)
- `whitecircle/halo` base `f46dfdbb0bd1217101ed308fd449485d0602d01e` & Closeby v1 `scripts/fall_stream/`

## Limits

- TRAIN, DEV, and SEALED share one staged lab and the same two cameras. Healthy volunteers perform falls and daily activities for the benchmark. Long activity clips are capped at 12 s.
- V1 and v2 use different cohorts and LoRA recipes. Their scores are not directly comparable.
- The [OmniFall README](https://huggingface.co/datasets/simplexsigil2/omnifall/blob/83572a37b9e3081df8c06a56874b1d1f2a19386c/README.md#license) specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for annotations and split definitions. UP-Fall frames have separate research terms. The 6 zero-span `activity_05` clips account for 6 of the trained arm's 12 false-alarm clips.

## Platforms used

- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/ft-gemma-v2/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/9acf793ccdfb5442ee33a5809dc5e47556774bb7/public/ft-gemma-v2.
- Hugging Face: hosts this writeup (Space), the agent trajectories dataset, the adapter, the training data and the eval data.
- Brev: training and evaluation on one NVIDIA H200.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-13; @anispiderman, 2026-12-12
