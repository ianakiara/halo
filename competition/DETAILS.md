# Details

Companion to [SUBMISSION.md](SUBMISSION.md), which stays on one page and states only numbers the manifest holds.
This file carries forward the previous version of SUBMISSION.md, updated for this version: the method detail, the
receipts and the numbers that only a receipt holds. The receipts are in `competition/receipts/`.

Rounding: every reported point estimate is rounded to 4 decimals against the entry, never in its favour: the adapter's
number rounds down where higher is better and up where lower is better, and a baseline or comparator rounds the other
way. The intervals are copied as the eval command prints them (4 decimals), and the Repeats table below shows raw
values. Numbers moved by this rule: adapter clip F1 0.6666, adapter look AUROC 0.8271, adapter false alarms per hour
80.6147; the adapter's Linux dev F1 reads 0.7619, and 20 of 45 is 44.45%.

## What changed and why

A LoRA adapter on Gemma 4 E2B that detects falls in video. Every 0.25 s it looks at the last 2 s (4 frames plus the
person's pose written as text lines), answers "Does the person fall in this clip?", and the margin between the logits
of the two answer tokens drives a frozen alert rule. This entry claims fall detection only, not inactivity or medical
distress. In Halo it adds `scripts/fall_stream/`: `train.sh` rebuilds the training frames and pose from pinned public
videos and trains with stock Halo SFT (`configs/e2b_sft.yaml.tmpl`), and `eval.sh` is the eval command. On the sealed
set the adapter ranks looks far better than the base model and catches more falls while alarming on fewer no-fall
clips (Result).

## Result

Sealed set, 83 clips (38 fall, 45 no-fall), read 3 times per side (every reported metric and confidence interval
matched within a side): the adapter ranks looks far better than the base model (look AUROC **0.8271** [0.7481, 0.9027]
vs **0.4437** [0.3734, 0.5511]), catches 29 of 38 falls (base 24.5) and alarms on 20 of 45 no-fall clips (base 44).
Clip-level F1 of fall alerts: base model **0.4601** [0.335, 0.5751], with the adapter **0.6666** [0.5412, 0.7826]. An
alarm on every clip would score F1 0.6281 (arithmetic on the clip counts), inside the adapter's interval, so F1 alone
does not separate them; the false-alarm counts do. 95% CIs: clip bootstrap, 1000 draws. 1 GPU, seed 42, repeats 3. A 2
s look of 4 frames every 0.25 s, vision budget 70, pose lines, fp32 margin of the two answer tokens' logits; a fall
clip is caught when an alert fires inside its supplied fall span (any configured lead allowance included) or up to 2 s
after it, any alert in a no-fall clip is a false alarm. Labels: the eval used the supplied labels, reported as `base`;
the curve receipt records clip hash e3ca66e8.

| sealed point | base model | with the adapter | an alarm on every clip (reference) |
|---|---|---|---|
| look AUROC [95% CI] | 0.4437 [0.3734, 0.5511] | 0.8271 [0.7481, 0.9027] | not a ranking |
| fall clips caught, of 38 | 24.5 | 29 | 38 |
| no-fall clips with a false alarm, of 45 | 44 | 20 | 45 |
| clip F1 [95% CI] | 0.4601 [0.335, 0.5751] | 0.6666 [0.5412, 0.7826] | 0.6281 (precision 38/83, recall 1) |
| false alarms per monitored hour [95% CI] | 134.7776 [74.689, 283.3959] | 80.6147 [49.7825, 152.493] | |
| median time to alert, s [95% CI] | 2.125 [1.625, 2.65] | 1.044 [0.889, 1.293] | |

- Decode platform: the adapter was trained on, and every score here comes from, frames decoded on Linux x86 by the
  eval's pinned decoder (train.sh and eval.sh share it). 
- One rule per arm: `scripts/fall_stream/configs/pick.json` holds `rule` (adapter: 0.25 s, 1 of 1, margin >= -1.125)
  and `rule_base` (base model: 0.5 s, 3 of 5, >= +0.875), both tuned on the Linux-decoded dev split and frozen before
  the read. eval.sh applies `rule_base` when ADAPTER is empty, so the base-model run of finetune.eval_command
  reproduces the baseline; report.json names the rule it used (`rule_key`).

- The base-model and adapter columns come from the eval command's report.json (also on stdout; all looks), rounded
  against the entry; the alarm-on-every-clip column is a reference, not a result: arithmetic on the clip counts.
- Decoder: train.sh and eval.sh first pip-install the hash-pinned decoder wheel (eval_requirements.txt,
  --require-hashes) into their own scratch dir; the competition FAQ counts a pinned pip install at the start of the
  command as a patched image.
- Randomness. Training: SEED (train.sh, default 42; this adapter: 42) is the trainer's `seed` and `data_seed`
  (`scripts/fall_stream/configs/e2b_sft.yaml.tmpl`): the random state set at the start of training (LoRA dropout 0.05
  draws from it) and the order the training rows are drawn in. The training windows and their labels are a fixed file
  (`scripts/fall_stream/configs/windows_W2_F4_train_train.jsonl`), not drawn at run time. Eval: finetune.eval_command
  defaults SEED to 42 and records it in receipt.json and the run directory name. Scoring uses no token sampling: each
  look is scored once in a batched bf16 forward pass, with the margin of the two answer tokens' logits computed in
  fp32; scoring sets `torch.manual_seed(0)` and requests deterministic algorithms with `warn_only=True`
  (`scripts/fall_stream/lib/score_stream.py`). Scoring and the bootstrap use fixed seed 0, which does not depend on
  SEED. Exam generator: none; the eval reads a fixed clip list. Bootstrap: the 95% intervals resample clips with seed
  0, 1000 draws (`scripts/fall_stream/lib/tune_rule.py` bootstrap; `scripts/fall_stream/eval_stream.py` passes
  `--bootstrap 1000`). All results are measured outputs, receipts at `competition/receipts/`; the always-alert column
  is a reference, not a result: arithmetic on the clip counts. The eval command writes each arm's metrics and
  intervals to report.json and prints them to stdout, and the reported sealed values in `competition/submission.yaml`
  are those outputs rounded against the entry; the alarm-on-every-clip column is arithmetic on the clip counts (38
  falls, 45 no-fall) and the curve is a re-analysis of the recorded margins on a threshold grid, both in
  `competition/receipts/sealed_curve.json`; receipts at `competition/receipts/`.
- Caught counts can be fractional: the rule is read at every phase of its stride and averaged.
- Linux-decoded dev (14 clips): adapter F1 0.7619 at its frozen rule (`competition/receipts/dev_screen_low_fa.json`,
  owner labels and the drop filter).
- Falls caught against no-fall clips alarmed, at every threshold of each model's frozen rule shape (step 0.125):
  `competition/receipts/sealed_curve.json`. A descriptive re-analysis of the first read's recorded margins on that
  grid: the frozen rule's row matches the corresponding report metrics to the curve's precision, and the headline
  stays the frozen rule.
- Lower false-alarm settings, tuned on dev and read once on screen (`competition/receipts/dev_screen_low_fa.json`;
  owner labels and the drop filter 81c19f7c, the conditions the dev rule was tuned under, while the headline uses the
  eval's own labels and all looks): with at most 1 of the 5 dev no-fall clips alarmed, the adapter's rule catches 0 of
  9 dev falls (threshold -0.375) and 0 of 6 on the 10 screen clips; at 0 of 5 (threshold -0.25), the same. Neither of
  the two low-false-alarm settings caught a fall on dev or screen. A small-sample indication (14 + 10 clips), not a
  sealed result.

## How to reproduce

```bash
# 1. training (run.command): fetches the 62 pinned public training videos, decodes them and runs the pinned pose step
#    on this machine, then stock Halo SFT with configs/e2b_sft.yaml.tmpl rendered to OUT/train.yaml, run from OUT
#    (finetune.command). OUT: the optional argument, else a new dir under $TMPDIR. Prints "trained adapter: <dir>".
bash scripts/fall_stream/train.sh
# 2. eval (finetune.eval_command), one model and one seed per call. EVAL_DATA = the sealed bundle (finetune.eval_data): its clips.jsonl lists
#    the 83 sealed clips with their supplied labels, reported as `base` (the curve receipt
#    records clip hash e3ca66e857d0fbf882e8e0cdcd13d169e2f4981fbb5dd8ec13aebb4b8ee16b69), the videos beside it;
#    ADAPTER = the adapter dir from step 1, empty for the base model (scored with pick.json rule_base). Each call is
#    cold: its own decoder install, decode, pose and model dir in a new dir it makes with mktemp -d under
#    $TMPDIR/halo_fall_stream_eval (path on stderr; EVAL_OUT is refused), report.json, alerts.jsonl and receipt.json in its result/.
EVAL_DATA=/data/fall_eval ADAPTER=/ckpt/adapter SEED=42 bash scripts/fall_stream/eval.sh
EVAL_DATA=/data/fall_eval ADAPTER= SEED=42 bash scripts/fall_stream/eval.sh
```

1 GPU, RTX 6000 PRO (the timed run's GPU, NVIDIA RTX PRO 6000 Blackwell Server Edition, in
`competition/receipts/run_env.txt`). One cold run of run.command on the parent commit took 1873 s, rounded up to 32
minutes, with PIP=pip3 (the pod's Python environments have no pip module) and empty HF and scratch dirs
(`competition/receipts/run_minutes.json`).

## Limits

- Fall detection only: no claim on inactivity or medical distress.
- 20 of 45 no-fall clips (44.45%) still raise a false alarm, 80.6147 per monitored hour. The no-fall clips are staged
  activity clips from the two fall datasets, not hours of daily life, so this is not a rate for a home; false alarms
  on long everyday video are not measured. Neither of the two lower false-alarm settings tuned on dev caught a fall on
  dev or screen (above).
- The shipped adapter is one training run (seed 42), read 3 times; one eval report each for adapters labeled training
  seed 43 and 44 gives clip F1 0.6823 and 0.6521. The rules were tuned on 14 dev clips; the sealed F1 intervals
  overlap slightly (base up to 0.5751, adapter from 0.5412).
- Two video sources, 38 sealed falls.
- A margin classifier over a fixed answer key, not a chat model.

## Model and what it builds on

- Model: `google/gemma-4-E2B` (rev `433813a669639fd7eaa83155828e9000ed357d53`, Apache 2.0): the same value as
  `extra.model` in submission.yaml
- [google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B), rev `433813a669639fd7eaa83155828e9000ed357d53`,
  Apache 2.0
- [Voxel51/GMNCSA24-FO](https://huggingface.co/datasets/Voxel51/GMNCSA24-FO), rev
  `2c010888a9f01f567c03805c316ed12cf7fc3844`, MIT (Paula Ramos (Voxel51), derived from GMDCSA24, E. Alam et al.)
- [yhqs06/fall-detection-posture-classification](https://huggingface.co/datasets/yhqs06/fall-detection-posture-classification),
  rev `c63c62ed0f11905e66cfe3fa44903f9195ce5930`, CC BY 4.0 (Patrick O. Ogbuitepu, University of Essex MSc
  dissertation, 2024)
- [PekingU/rtdetr_r50vd_coco_o365](https://huggingface.co/PekingU/rtdetr_r50vd_coco_o365), rev
  `457857cec8ac28ddede40ecee9eed2beca321af8`, Apache 2.0 (person detector of the frozen pose step)
- [usyd-community/vitpose-base-simple](https://huggingface.co/usyd-community/vitpose-base-simple), rev
  `a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45`, Apache 2.0 (keypoints of the frozen pose step)
- `whitecircle/halo` competition branch `f46dfdbb0bd1217101ed308fd449485d0602d01e`

## Repeats and training seeds

The shipped eval command ran 3 times per side on the shipped seed-42 adapter and on the base model, each eval.sh call
in a fresh scratch dir it makes; every reported metric and confidence interval matched within a side (timing fields
such as eval_s_per_video_min vary). The two retrain receipts are one eval report each for adapters labeled training
seed 43 and 44; their training receipts are not shipped. Receipts: each run's report.json in
`competition/receipts/sealed_reads/` (aggregates only; the retrains' reports name the seed-42 pick, so only the file
name carries their seed). `AGGREGATE.json` (sha256 80f091fafe68663a) summarizes the three reports per side: per side
and metric the 3 values, whether they agree, and their mean with ordinary rounding (the manifest rounds against the
entry, as in Rounding above). Raw values as the eval prints them:

| receipt | clip F1 | look AUROC | caught | no-fall clips alarmed | false alarms per hour | median time to alert, s |
|---|---|---|---|---|---|---|
| run1_adapter_seed42.json | 0.6666666666666667 | 0.8271511344475521 | 29.0 | 20.0 | 80.61464749950788 | 1.044 |
| run1_base.json | 0.46009389671361506 | 0.443661624537941 | 24.5 | 44.0 | 134.77761378823973 | 2.125 |
| run2_adapter_seed42.json | 0.6666666666666667 | 0.8271511344475521 | 29.0 | 20.0 | 80.61464749950788 | 1.044 |
| run2_base.json | 0.46009389671361506 | 0.443661624537941 | 24.5 | 44.0 | 134.77761378823973 | 2.125 |
| run3_adapter_seed42.json | 0.6666666666666667 | 0.8271511344475521 | 29.0 | 20.0 | 80.61464749950788 | 1.044 |
| run3_base.json | 0.46009389671361506 | 0.443661624537941 | 24.5 | 44.0 | 134.77761378823973 | 2.125 |
| retrain_seed43_adapter.json | 0.6823529411764706 | 0.8227540350850742 | 29.0 | 18.0 | 80.61464749950788 | 1.0 |
| retrain_seed44_adapter.json | 0.6521739130434783 | 0.8309818895481057 | 30.0 | 24.0 | 90.69147843694635 | 0.8779999999999999 |
