---
license: other
license_name: multiple-upstream-terms
license_link: SOURCES.md
tags:
  - halo-competition
  - white-circle-halo-competition
  - ft-meta
  - time-series
  - forecasting
  - abstention
---

# Forecast or abstain · training and evaluation data

Prepared for the **White Circle Halo Competition**, track `ft-meta`. [Source credits, notices and release limits](SOURCES.md) apply by component. The adapter’s license does not cover this collection.

| Snapshot | Content |
|---|---|
| [Training](https://huggingface.co/datasets/Anivashisht/halo-chronos-ts-forecast-abstain-train/tree/34e26f9464562a73f116cc2981eca04a78cfb381) | `train_anchored.jsonl` has 1,920 forecasts, 960 synthetic abstentions and 662 replay rows. Each of 331 retained model completions appears twice. |
| [Evaluation](https://huggingface.co/datasets/Anivashisht/halo-chronos-ts-forecast-abstain-eval) | `dev_eval.jsonl` has 240 development cases. The shared `sealed_eval.jsonl` has 250 forecastable cases and 128 synthetic abstention cases. |

Historical training used eight domains, development two and evaluation six. Each forecasting prompt contains observations, frequency, seasonality and a horizon. Labels come from classical forecasts or a known transformation. General examples contain Muse responses to UltraChat and GSM8K prompts. They are model outputs. Neither generation nor filtering made them human judgments.

The original test contained 450 cases. We share 378 directly. The evaluator rebuilds the other 72 locally from a pinned Chronos source and verifies the full file before scoring. Training and development contain no exchange-rate series. We withheld currency data pending confirmation of the original source notice. The competition branch records both digests in `scripts/ft_meta_ts_forecast/replay.json`. We report no score on 378 alone.

Among the checkpoints that passed the recorded general probe, step 110 led step 222 by 158 to 156. One M1 development window repeats a scaled M3 training pattern with a three-month shift. A short-history case came from the same series. Both checkpoints passed all 20 short-history cases. Removing both linked cases leaves 156–157 passes versus 154–155 on the remaining 238. These are bounds from saved counts. We would exclude this pair from future selection. A wider audit flagged another eight development cases and 17 short cross-domain matches in the original test. The conservative screen leaves 222 development cases and 355 test cases after dropping whole flagged groups and the currency source. The ranking on all 222 is unknown.

Across the original 450, horizon counts are 72 at 5, 72 at 7, 156 at 8 and 150 at 12. Only 7, 8 and 12 have training-derived multipliers. Of the forecastable cases, 48 have deliberately sparse observations. Synthetic corruptions have known causes, which may be harder to identify on real streams. No new confirmation examples are part of either historical snapshot.
