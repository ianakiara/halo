---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
library_name: peft
datasets:
  - Anivashisht/halo-chronos-ts-forecast-abstain-train
  - Anivashisht/halo-chronos-ts-forecast-abstain-eval
tags:
  - halo-competition
  - white-circle-halo-competition
  - ft-meta
  - time-series-forecasting
  - abstention
  - lora
---

# Forecast or abstain with Muse Glimmer

A PEFT adapter for the **White Circle Halo Competition**, track `ft-meta`. Give it a sequence, frequency, seasonal period and requested horizon. It produces a point forecast with nominal 80% bounds and a confidence field, or abstains with a reason. The four abstention conditions are synthetic. A confidence field alone is insufficient for automated decisions.

Load [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7), attach this adapter at `22c1fc78eb6a53a8cbea74d5079dc528e2b5327a` and use the competition's Muse reasoning template and a low reasoning setting. The submitted Halo evaluator handles the template, JSON parsing and validation.

One H200 ran stock Halo SFT, seed 42, rank 64, alpha 128, dropout 0.05 and learning rate 8e-5. We selected step 110 from 222. There were 2,880 time-series examples and 331 distinct general completions each repeated twice.

In the historical 450-case H200 run the base passed 211 and the adapter passed 315. The adapter passed 166/300 forecast cases and gave the right abstention reason on 149/150 synthetic traps. A classical ensemble passed 194 forecast cases. Three greedy passes reused the same examples. Hardware and batch size affect results. A newer evaluator requires strict visible JSON. The matched check on one RTX PRO 6000 at batch 32 and seed 101 gave 194/450 for the base and 316/450 for the adapter. Restricting those predictions to 355 retained cases gave 142 and 248 passes, respectively. This is a retrospective check on the existing predictions.

Among the checkpoints that passed the recorded general probe, step 110 led step 222 by 158 to 156. One M1 development window repeats a scaled M3 training pattern with a three-month shift. A short-history case came from the same series. Both checkpoints passed all 20 short-history cases. Removing both linked cases leaves 156–157 passes versus 154–155 on the remaining 238. These are bounds from saved counts. General-500 also informed selection. The selection date relative to the first test score remains unverified. The audit flagged 17 short cross-domain matches on the test.

The original test contained 450 cases. We share 378 directly. The evaluator rebuilds the other 72 locally from a pinned Chronos source and verifies the full file before scoring. Training and development contain no exchange-rate series. See the dataset cards for source terms. The model license applies to the adapter.
