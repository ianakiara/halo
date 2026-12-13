---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
tags:
  - halo-competition
  - white-circle-halo-competition
  - time-series-forecasting
  - abstention
  - lora
  - ft-meta
---

# `Muse-Glimmer-30B` Anchored Time-Series Forecasting & Abstention LoRA

This PEFT LoRA adapter was built for the **White Circle Halo Competition** (`ft-meta` track).

- **Base Model:** [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache 2.0)
- **Training Recipe:** Stock Halo SFT LoRA (`r=64`, `alpha=128`, `lr=8e-5`, LM attention + MLP projections, step `110` of `222`) using `configs/ft_meta_ts_forecast/muse_glimmer_30b_ts_lora_anchored_r64.yaml`
- **Adapter Digest:** `checkpoint_fingerprint_sha256: 0b1209ef376b6bc6c1ccdf03b7effd0a09cdfd36a88ff35e0a277447ac6a9da4` (`adapter_weights_sha256: e1f1330e82d00e15f4954d9c2ed06e701782e981a9e32fbc765f325bda93e392`)
- **SEALED Results (450 items, 6 unseen domains, 3 repeats):** Calibrated pass rate `0.4689 -> 0.7000`, hallucination rate `0.1000 -> 0.0067`, median MASE `0.9608 -> 0.8253`, 80% coverage `0.5470 -> 0.8242`, strict JSON `0.9178 -> 1.0000`.
- **General-500 Non-Regression (G1, 500 live paired items):** `0.8980 -> 0.8920` (`delta = -0.0060`, `NON_REGRESSION_PASS`).
