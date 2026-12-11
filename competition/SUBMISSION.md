# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B` (rev `433813a669639fd7eaa83155828e9000ed357d53`, Apache 2.0): the same value as `extra.model` in submission.yaml
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `ft/gemma-fall-stream` (from `whitecircle/halo` base `f46dfdbb0bd1217101ed308fd449485d0602d01e`)

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Sealed clip-level F1 of fall alerts, 83 clips (38 fall, 45 no-fall), read once: base model **0.4601** [0.335, 0.5751],
with the adapter **0.6667** [0.5412, 0.7826] (95% CIs, clip bootstrap, 1000 draws). 1x RTX PRO 6000 Blackwell, seed 42,
repeats 1. A 2 s look of 4 frames every 0.25 s, vision budget 70, pose lines, fp32 answer-logit margin; a fall clip is
caught when an alert fires inside its fall span + 2 s, any alert in a no-fall clip is a false alarm. Labels: dataset
spans plus the owner's answers, frozen by sha256 before the read (clips e3ca66e8, drop filter 81c19f7c).

| sealed point | base model | with the adapter |
|---|---|---|
| clip F1 [95% CI] | 0.4601 [0.335, 0.5751] | 0.6667 [0.5412, 0.7826] |
| look AUROC [95% CI] | 0.4437 [0.3734, 0.5511] | 0.8272 [0.7481, 0.9027] |
| fall clips caught, of 38 | 24.5 | 29 |
| no-fall clips with a false alarm, of 45 | 44 | 20 |
| false alarms per monitored hour [95% CI] | 134.7776 [74.689, 283.3959] | 80.6146 [49.7825, 152.493] |
| median time to alert, s [95% CI] | 2.125 [1.625, 2.65] | 1.044 [0.889, 1.293] |

- Decode platform: the adapter was trained on, and every score here comes from, frames decoded on Linux x86 by the
  eval's pinned decoder (train.sh and eval.sh share it). macOS arm64 decodes the same videos to different pixels; the
  earlier Mac-decoded dev numbers stay in the record under that label and are not used here.
- One rule per arm: `scripts/fall_stream/configs/pick.json` holds `rule` (adapter: 0.25 s, 1 of 1, margin >= -1.125)
  and `rule_base` (base model: 0.5 s, 3 of 5, >= +0.875), both tuned on the Linux-decoded dev split and frozen before
  the read. eval.sh applies `rule_base` when ADAPTER is empty, so the base-model run of finetune.eval_command
  reproduces the baseline; report.json names the rule it used (`rule_key`).
- Prompted base model (prompt p1, fixed before any read): sealed F1 0.4601, look AUROC 0.4644 (0.4627 with the drop
  filter).
- Every row is what the eval command prints (report.json, also on stdout; all looks). PICK.md's pre-registered read
  leaves out the looks the drop filter marks, as on dev: look AUROC adapter 0.8323 [0.7502, 0.9034], base 0.4492 [0.3746, 0.5605]; the other rows
  are the same either way. Drop filter 81c19f7c, windows dropped per split across window configs (PICK.md): dev 48,
  screen 144, sealed 433, train 13, outside 152.
- Decoder: train.sh and eval.sh first pip-install the hash-pinned decoder wheel (eval_requirements.txt,
  --require-hashes) into their own scratch dir; the competition FAQ counts a pinned pip install at the start of the
  command as a patched image.
- SEED is recorded only: the margin is one forward pass per look (no sampling) and the clip bootstrap has a fixed seed
  (0), so every seed runs the same computation. Caught counts can be fractional: the rule is read at
  every phase of its stride and averaged.
- Linux-decoded dev (14 clips): adapter F1 0.76, base 0.44.

## How to reproduce

```bash
# 1. training (run.command): fetches the 62 pinned public training videos, decodes them and runs the pinned pose step
#    on this machine, then stock Halo SFT with configs/e2b_sft.yaml.tmpl rendered to OUT/train.yaml, run from OUT
#    (finetune.command). OUT: the optional argument, else a new dir under $TMPDIR. Prints "trained adapter: <dir>".
bash scripts/fall_stream/train.sh
# 2. eval (finetune.eval_command), one model and one seed per call. EVAL_DATA = the sealed bundle (finetune.eval_data): its clips.jsonl lists
#    the 83 sealed clips with the owner-applied labels (sha256
#    e3ca66e857d0fbf882e8e0cdcd13d169e2f4981fbb5dd8ec13aebb4b8ee16b69), the videos beside it;
#    ADAPTER = the adapter dir from step 1, empty for the base model (scored with pick.json rule_base). Each call is
#    cold: its own decoder install, decode, pose and model dir in a new dir it makes with mktemp -d under
#    $TMPDIR/halo_fall_stream_eval (path on stderr; EVAL_OUT is refused), report.json, alerts.jsonl and receipt.json in its result/.
EVAL_DATA=/data/fall_eval ADAPTER=/ckpt/adapter SEED=42 bash scripts/fall_stream/eval.sh
EVAL_DATA=/data/fall_eval ADAPTER= SEED=42 bash scripts/fall_stream/eval.sh
```

1 GPU; measured on RTX 6000 PRO (RTX PRO 6000 Blackwell). run.command takes 16 minutes from an empty scratch root and
HF cache.

## What it builds on

- [google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B), rev `433813a669639fd7eaa83155828e9000ed357d53`, Apache 2.0
- [Voxel51/GMNCSA24-FO](https://huggingface.co/datasets/Voxel51/GMNCSA24-FO), rev `2c010888a9f01f567c03805c316ed12cf7fc3844`, MIT (Paula Ramos (Voxel51), derived from GMDCSA24, E. Alam et al.)
- [yhqs06/fall-detection-posture-classification](https://huggingface.co/datasets/yhqs06/fall-detection-posture-classification), rev `c63c62ed0f11905e66cfe3fa44903f9195ce5930`, CC BY 4.0 (Patrick O. Ogbuitepu, University of Essex MSc dissertation, 2024)
- [PekingU/rtdetr_r50vd_coco_o365](https://huggingface.co/PekingU/rtdetr_r50vd_coco_o365), rev `457857cec8ac28ddede40ecee9eed2beca321af8`, Apache 2.0 (person detector of the frozen pose step)
- [usyd-community/vitpose-base-simple](https://huggingface.co/usyd-community/vitpose-base-simple), rev `a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45`, Apache 2.0 (keypoints of the frozen pose step)
- `whitecircle/halo` competition branch `f46dfdbb0bd1217101ed308fd449485d0602d01e`

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- 20 of 45 no-fall clips (44%) still raise a false alarm, 80.6 per monitored hour.
- One training seed was retrained on Linux frames and the sealed set was read once (repeats 1). The rules were tuned on
  14 dev clips; the sealed F1 intervals overlap slightly (base up to 0.5751, adapter from 0.5412).
- Two video sources, 38 sealed falls.
- A margin classifier over a fixed answer key, not a chat model.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
