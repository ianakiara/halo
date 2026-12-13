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
| [Training](https://huggingface.co/datasets/Anivashisht/halo-chronos-ts-forecast-abstain-train/tree/5e8fc185aa5001506c6a44eb24b6156873ca330b) | `train_anchored.jsonl` has 1,920 forecasts, 960 synthetic abstentions and 662 replay rows. Each of 331 retained model completions appears twice. |
| [Evaluation](https://huggingface.co/datasets/Anivashisht/halo-chronos-ts-forecast-abstain-eval/tree/d7820612bf2bf66a0e8fffee4b50db0b80c061cb) | `dev_eval.jsonl` has 240 development cases. `sealed_eval.jsonl` has 300 forecastable cases and 150 synthetic abstention cases. |

Historical training used eight domains, development two and evaluation six. Each forecasting prompt contains observations, frequency, seasonality and a horizon. Labels come from classical forecasts or a known transformation. General examples contain Muse responses to UltraChat and GSM8K prompts. They are model outputs. Neither generation nor filtering made them human judgments.

The historical generator used one random stream. The submitted replay checks the exact frozen files. The revised builder uses separate streams and can build training rows alone. A shifted 45-observation pattern occurs in M3 training and M1 development. A related development trap shares that source. Exclude that development pair from any future clean selection, or draw a fresh development set. The recorded selection may tie after exclusion. The full reconstruction flagged another eight development rows and 17 original test rows. The conservative screen keeps 222 development cases and 355 test cases after excluding entire flagged groups plus the exchange-rate source pending attribution. The historical scores apply only to the original files.

Horizon counts are 72 at 5, 72 at 7, 156 at 8 and 150 at 12. Only 7, 8 and 12 have training-derived multipliers. Of the forecastable cases, 48 have deliberately sparse observations. Synthetic corruptions have known causes, which may be harder to identify on real streams. No new confirmation examples are part of either historical snapshot.
