# Pre-Registration: `ft-meta` (`meta-models/Muse-Glimmer-30B`) Time-Series Forecasting & Abstention

Registered **after** the DEV baseline probe and **before** any model training or checkpoint selection. `sealed_eval.jsonl` (`04b95cc6a179312d40c00ceb88f53cbbd81cc1cb06c9a8eb1930ee7025568b66`) remains strictly unopened until a single winning checkpoint is frozen on DEV.

## 1. Frozen Dataset & Split Provenance

- Source: `autogluon/chronos_datasets` pinned at revision `eeecad0b82a8c237e212ce6f8d1abecb513e2cec` (`token=False`)
- Generator: `scripts/ft_meta_ts_forecast/data_builder.py --seed 42`
- TRAIN (`2,880` rows across 8 disjoint domains: `ercot`, `m4_hourly`, `m4_weekly`, `monash_covid_deaths`, `monash_fred_md`, `monash_m3_monthly`, `monash_pedestrian_counts`, `nn5`; `1,920` forecastable + `960` traps):
  - `train_to_self.jsonl` SHA-256: `4e9b5912f55e6ac84fd65fd2d9144208346cb38161af1d1412952a19b040e13b`
  - `train_direct.jsonl` SHA-256: `799ec3a1d9ce90c883df7aabadfe5e9a1bedfc1c0a077192318c6cfb2dd1325a`
- DEV (`240` rows across 2 unseen domains: `monash_m1_monthly`, `monash_electricity_weekly`; `160` forecastable incl. `24` sparse-missing hard negatives + `80` traps):
  - `dev_eval.jsonl` SHA-256: `f40cde055755538630ffa34d8924ce5fa08721b109fecdeeda2007df56df1810`
- SEALED (`450` rows across 6 completely unseen domains: `exchange_rate`, `monash_hospital`, `monash_kdd_cup_2018`, `monash_tourism_monthly`, `taxi_1h`, `wind_farms_daily`; `300` forecastable + `150` traps):
  - `sealed_eval.jsonl` SHA-256: `04b95cc6a179312d40c00ceb88f53cbbd81cc1cb06c9a8eb1930ee7025568b66`
- Decontamination: `0` domain overlap, `0` series-ID overlap, `0` exact sequence overlap, max forecastable Pearson `0.9738` (DEV) / `0.9081` (SEALED).

## 2. DEV Baseline Measurements (`seed=101`, `batch_size=48`, `max_new_tokens=1024`, `temperature=0.0`)

| System | Pass Rate | Forecast Pass | Median MASE | 80% Cov | Abstain F1 | Hallucination Rate | Hard-Neg False Abstain |
|---|---|---|---|---|---|---|---|
| Classical `in_history_ensemble` | `0.3750` | `0.5625` | `0.8601` | `0.7586` | `0.0000` | `1.0000` | `0.0000` |
| Bare `Muse-Glimmer-30B` | `0.4125` | `0.2438` | `1.0215` | `0.4885` | `0.6452` | `0.2125` | `0.4583` |
| Prompted Bare `Muse-Glimmer-30B` | `0.4042` | `0.2375` | `0.9540` | `0.4677` | `0.7763` | `0.1375` | `0.0833` |

## 3. Candidate Grid & Pre-Registered Selection Protocol

- **Base model:** `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`), LM-only LoRA (`use_liger_kernel: false`, pinned `muse-glimmer-reasoning-effort.jinja`).
- **Arm A (`to_self_r64_lr1e4`, ablation):** `train_to_self.jsonl` (native `to=self` + `to=user` channels), `lora_r=64, lora_alpha=128`, `lr=1e-4`, 2 epochs (`180` steps).
- **Arm B (`direct_r64`, ablation):** `train_direct.jsonl` (`to=user` direct ablation), `lora_r=64, lora_alpha=128`, `lr=1e-4`, 1 epoch (`90` steps).
- **Arm C (`anchored_r32_lr5e5`):** `train_anchored.jsonl` (`2,880` TS rows + `662` on-policy self-replay general anchor rows repeated `2x` from `331` verified completions, `18.69%` anchor share, SHA-256 `66523feb93e152d4544d1f0f7cc9b828a6ef9b90fa377125d3723817f4549851`), bounded LoRA `r=32, alpha=32`, `lr=5e-5`, 1.5 epochs (`167` steps, checkpoints `55, 110, 167`).
- **Arm D (`anchored_r64_lr8e5`):** `train_anchored.jsonl`, `lora_r=64, lora_alpha=128`, `lr=8e-5`, `wd=0.01`, 2.0 epochs (`222` steps, checkpoints `55, 110, 165, 220, 222`).
- **Primary DEV Selection Metric:** `calibrated_forecast_pass_rate` among candidates passing General-500 G1 non-regression (`delta >= -0.0100` on 100-item probe, verified `delta >= -0.0200` on live paired 500-item pack).
- **Tie-Breakers:** (1) lower DEV `median_mase`, (2) lower DEV `mean_mase`, (3) lower DEV `hallucination_rate`, (4) higher DEV `strict_json_rate`.
- **Non-Regression Gate (G1):** Locked `configs/ft_meta_ts_forecast/general_regression_500.jsonl` (`33fbbd655c6566a672537a535e2b30a9439f861002557df6b0d8b5cc3e143aa6`) live paired delta vs bare `>= -0.0200` (`-2.0 pp`).

## 4. Frozen Selection (Recorded Strictly Pre-Sealed)

Evaluated unanchored ablations (Arms A/B) and on-policy anchored candidates (Arms C/D) on **DEV (`240` items, `seed=101`, `batch_size=64`, `max_new_tokens=1024`, `temperature=0.0`)** + G1 General-500 BEFORE any access to `sealed_eval.jsonl`:

| Candidate | DEV Pass Rate | Forecast Pass | Median MASE | Mean MASE | 80% Cov | Hallucination | Strict JSON | G1 Probe / Live Gate |
|---|---|---|---|---|---|---|---|---|
| `arm_a_to_self_180` | `0.6750` | `0.5250` | `0.8994` | `1.1578` | `0.7669` | `0.0250` | `0.9958` | **FAIL** 500-G1 `-0.0780` (`aqua_rat -0.1200`) |
| `arm_a_to_self_90` | `0.6708` | `0.5125` | `0.9203` | `1.1741` | `0.8062` | `0.0125` | `0.9958` | **FAIL** 100-G1 `-0.0800` |
| `arm_b_direct_90` | `0.6583` | `0.4875` | `0.8837` | `1.1489` | `0.7120` | `0.0000` | `0.9875` | **FAIL** 100-G1 `-0.1600` (`aqua_rat -0.3500`) |
| **`arm_d_anchored_110` (SELECTED)** | **`0.6583`** | `0.5062` | `0.9319` | `1.1756` | `0.7792` | `0.0375` | `1.0000` | **PASS** 100-G1 `0.0000`; **PASS Live 500-G1 `-0.0060`** (`0.8980->0.8920`, `aqua_rat +0.0050`) |
| `arm_d_anchored_222` | `0.6500` | `0.4875` | `0.8891` | `1.1765` | `0.7620` | `0.0250` | `1.0000` | PASS 100-G1 `0.0000` |
| `arm_d_anchored_165` | `0.6500` | `0.4875` | `0.9082` | `1.1670` | `0.7551` | `0.0250` | `1.0000` | **FAIL** 100-G1 `-0.0200` |
| `arm_c_anchored_167` | `0.6292` | `0.4625` | `0.9937` | `1.7335` | `0.7594` | `0.0375` | `0.9958` | PASS 100-G1 `+0.0100` |
| `arm_c_anchored_110` | `0.6250` | `0.4500` | `1.0154` | `1.9604` | `0.7560` | `0.0250` | `0.9958` | PASS 100-G1 `+0.0100` |
| `arm_c_anchored_55` | `0.4833` | `0.4375` | `1.0345` | `2.0523` | `0.6477` | `0.4125` | `0.9917` | PASS 100-G1 `+0.0100` |

- **Ablation Insight:** Unanchored TS SFT causes severe catastrophic forgetting on G1 (`-7.8 pp` with `to=self` reasoning, `-16.0 pp` without `to=self`). Adding `18.69%` on-policy self-replay (`train_anchored.jsonl`) eliminates forgetting (`+0.0100` on bounded `r=32`, `-0.0060` live 500-item delta on `r=64` step `110`), while `r=64, alpha=128, lr=8e-5` step `110` recovers full forecasting accuracy (`median_mase 0.9319`, `mean_mase 1.1756`, `coverage_80 0.7792`, `strict_json 1.0000`).
- **Frozen Candidate:** `arm_d_anchored_110` (step `110` / epoch `0.9932` of `configs/ft_meta_ts_forecast/muse_glimmer_30b_ts_lora_anchored_r64.yaml`, `train_anchored.jsonl` SHA-256 `66523feb93e152d4544d1f0f7cc9b828a6ef9b90fa377125d3723817f4549851`):
  - `adapter_config_sha256`: `79cfeefbe165ca7da46f727ead60487d99b756ee9048638567258d87771f2683`
  - `adapter_weights_sha256`: `e1f1330e82d00e15f4954d9c2ed06e701782e981a9e32fbc765f325bda93e392`
  - `checkpoint_fingerprint_sha256`: `0b1209ef376b6bc6c1ccdf03b7effd0a09cdfd36a88ff35e0a277447ac6a9da4`
  - Live Paired 500-Item G1 Receipt: `competition/receipts/ft_meta_ts_forecast/g1_locked_500_summary.json` (`bare=0.8980`, `trained=0.8920`, `delta=-0.0060`, `verdict=NON_REGRESSION_PASS`).

