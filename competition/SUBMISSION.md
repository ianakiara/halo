# Forecast or abstain with Muse Glimmer

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: `lovable`
- Team lead: @ianakiara
- Branch of the public fork that holds the final code: `ft/meta-ts-forecast`

## What changed and why

A forecasting service has to decide when it has enough history. We trained a rank-64 LoRA to return a forecast with bounds or a reason to abstain. An early checkpoint lost 7.8 points on our general check. We mixed 662 general examples into 2,880 time-series examples and changed several training settings. The selected checkpoint lost 0.6 points on that check.

## Result

In the [original H200 evaluation](receipts/ft_meta_ts_forecast/sealed_r3_summary.json), the adapter passed **315 of 450** cases and the base passed **211**. Of the 104 additional passes, 85 came from forecasts and 19 from synthetic abstention cases. On 48 sparse but usable series, false abstentions fell from 27 to 4. The classical ensemble passed 194 of the 300 forecast cases, ahead of the adapter’s 166.

The H200 comparison used one GPU, batch 64 and three greedy passes over the same cases with seeds 101–103. [A separate strict check](receipts/ft_meta_ts_forecast/matched_s101_b32.json) at batch 32 and seed 101 on one RTX PRO 6000 gave **194/450** for the base and **316/450** for the adapter. On the retrospective subset the counts were 142/355 and 248/355.

## How to reproduce

In the Halo image, with the model cache and one H200, run from the repository root.

```bash
bash scripts/ft_meta_ts_forecast/reproduce.sh
python -B -m scripts.ft_meta_ts_forecast.judge_eval --paired --split sealed --seeds 101,102,103 --batch-size 64
```

The original test contained 450 cases. We share 378 directly. The evaluator rebuilds the other 72 locally from a pinned Chronos source and verifies the full file before scoring. Training and development contain no exchange-rate series.

The first command trains on one H200 with seed 42, a 1,536-token limit and 32 examples per optimizer step. The second scores the pinned [step 110 adapter](https://huggingface.co/Anivashisht/halo-muse-glimmer-30b-ts-forecast-lora) alongside the base. [The manifest](submission.yaml) includes the portable trainer command for both revisions. [Details](SUBMISSION_DETAILS.md) cover retraining, inputs, checks and the supplemental evaluation.

Judges score the published adapter by running `finetune.eval_command` with `MODEL=Anivashisht/halo-muse-glimmer-30b-ts-forecast-lora`, which the evaluator pins to `extra.adapter_revision` (`22c1fc78`) and checks against the adapter digests; with `MODEL` unset it scores base and adapter on identical batches (`--paired`), and `MODEL=base` scores the base model alone.

## What it builds on

Stock [White Circle Halo](https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73), Chronos, UltraChat, GSM8K, MMLU and AQuA. See [source notices](cards/ft_meta_ts_forecast/SOURCES.md).

## Limits

Among the checkpoints that passed the recorded general probe, step 110 led step 222 by 158 to 156. One M1 development window repeats a scaled M3 training pattern with a three-month shift. A short-history case came from the same series. Both checkpoints passed all 20 short-history cases. Removing both linked cases leaves 156–157 passes versus 154–155 on the remaining 238. These are bounds from saved counts. [Check the bounds](receipts/ft_meta_ts_forecast/selection_bound.json).

One training seed. The three greedy passes reused the same 450 cases. The wider audit flagged 17 short cross-domain similarities in the test. [The screened subset](receipts/ft_meta_ts_forecast/full_id_audit.json) retains 355 test cases after removing full flagged groups and withholding a source pending attribution. General-500 informed selection. We cannot independently date the original choice relative to first scoring. Horizons are 5, 7, 8 and 12. The interval table covers only 7, 8 and 12.

## Platforms used

- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/ft-meta/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/9acf793ccdfb5442ee33a5809dc5e47556774bb7/public/ft-meta.
- Hugging Face: hosts this writeup (Space), the agent trajectories dataset, the adapter, the training data and the eval data.
- Brev: training and the sealed evaluation on one NVIDIA H200.
- RunPod: the batch-32 run and replay on one NVIDIA RTX PRO 6000.
- Coding agents: the code and writeup were developed with coding agents (OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-13; @anispiderman, 2026-12-12
