# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B` (rev `433813a669639fd7eaa83155828e9000ed357d53`, Apache 2.0)
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `ft/gemma-fall-stream` (from `whitecircle/halo` base
  `f46dfdbb0bd1217101ed308fd449485d0602d01e`)

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

A LoRA adapter on Gemma 4 E2B that detects falls in video: every 0.25 s it reads the last 2 s (4 frames plus the
person's pose as text lines), answers "Does the person fall in this clip?", and a frozen rule turns the margin between
the two answer tokens' logits into alerts. It adds `scripts/fall_stream/`: `train.sh` rebuilds frames and pose from
pinned public videos and trains with stock Halo SFT (`configs/e2b_sft.yaml.tmpl`), and `eval.sh` is the eval command.
Method detail and receipts: [DETAILS.md](DETAILS.md).

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Sealed set, 83 clips (38 fall, 45 no-fall), read 3 times per side (same metrics and CIs each time). Clip F1 of fall
alerts: base model **0.4601**, adapter **0.6666**. 1 GPU, seed 42, repeats 3; a 2 s look of 4 frames every 0.25 s,
vision budget 70, pose lines, fp32 margin of the two answer tokens' logits. Alert rules, tuned on dev, frozen before
the read: adapter 0.25 s, 1 of 1, margin >= -1.125; base model 0.5 s, 3 of 5, >= +0.875. Caught: an alert inside the
supplied fall span (with any configured lead) or up to 2 s after; any alert in a no-fall clip is a false alarm. Labels
as supplied in the eval bundle. 95% CIs: clip bootstrap, 1000 draws.

| sealed point | base model | with the adapter |
|---|---|---|
| clip F1 [95% CI] | 0.4601 [0.335, 0.5751] | 0.6666 [0.5412, 0.7826] |
| look AUROC [95% CI] | 0.4437 [0.3734, 0.5511] | 0.8271 [0.7481, 0.9027] |
| fall clips caught, of 38 | 24.5 | 29 |
| no-fall clips with a false alarm, of 45 | 44 | 20 |
| false alarms per monitored hour [95% CI] | 134.7776 [74.689, 283.3959] | 80.6147 [49.7825, 152.493] |
| median time to alert, s [95% CI] | 2.125 [1.625, 2.65] | 1.044 [0.889, 1.293] |
| clip F1, adapters labeled training seed 43 / 44 | 0.4601 | 0.6823 / 0.6521 |

An alarm on every clip would score F1 0.6281 (arithmetic on the clip counts), inside the adapter's interval: F1 alone
does not separate them; the false-alarm counts do.

Randomness: the training seed sets the trainer's `seed` and `data_seed`; the eval's SEED only names the run and is
recorded: scoring uses no token sampling and fixed seed 0, as does the clip bootstrap. No exam generator. All results
are measured outputs, receipts at `competition/receipts/`; the always-alert F1 is a reference, not a result:
arithmetic on the clip counts. Seed values in [DETAILS.md](DETAILS.md).

## How to reproduce

```bash
# training (run.command)
bash scripts/fall_stream/train.sh
# eval (finetune.eval_command): EVAL_DATA = the sealed bundle; ADAPTER empty = the base model
EVAL_DATA=/data/fall_eval ADAPTER=/ckpt/adapter SEED=42 bash scripts/fall_stream/eval.sh
EVAL_DATA=/data/fall_eval ADAPTER= SEED=42 bash scripts/fall_stream/eval.sh
```

1 GPU, RTX 6000 PRO (`competition/receipts/run_env.txt`). One cold run of run.command took 1873 s, rounded up to 32
minutes (`competition/receipts/run_minutes.json`).

## What it builds on

- [google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B), rev `433813a669639fd7eaa83155828e9000ed357d53`,
  Apache 2.0
- [Voxel51/GMNCSA24-FO](https://huggingface.co/datasets/Voxel51/GMNCSA24-FO), rev
  `2c010888a9f01f567c03805c316ed12cf7fc3844`, MIT (Paula Ramos (Voxel51), derived from GMDCSA24, E. Alam et al.)
- [yhqs06/fall-detection-posture-classification](https://huggingface.co/datasets/yhqs06/fall-detection-posture-classification),
  rev `c63c62ed0f11905e66cfe3fa44903f9195ce5930`, CC BY 4.0 (Patrick O. Ogbuitepu, University of Essex MSc
  dissertation, 2024)
- [PekingU/rtdetr_r50vd_coco_o365](https://huggingface.co/PekingU/rtdetr_r50vd_coco_o365), rev
  `457857cec8ac28ddede40ecee9eed2beca321af8`, Apache 2.0 (pose step: person detector)
- [usyd-community/vitpose-base-simple](https://huggingface.co/usyd-community/vitpose-base-simple), rev
  `a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45`, Apache 2.0 (pose step: keypoints)
- `whitecircle/halo` competition branch `f46dfdbb0bd1217101ed308fd449485d0602d01e`

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- Fall detection only; a margin classifier over a fixed answer key, not a chat model.
- 20 of 45 no-fall clips (44.45%) still raise a false alarm, 80.6147 per monitored hour, on staged clips, not daily
  life. Neither of the two lower false-alarm settings tuned on dev caught a fall on dev or screen.
- One shipped training run (seed 42). The rules were tuned on 14 dev clips; the sealed F1
  intervals overlap slightly (base up to 0.5751, adapter from 0.5412).
- Two video sources, 38 sealed falls.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
