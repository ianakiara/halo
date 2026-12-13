# Selection record and prospective confirmation

## Historical checkpoint selection

This file preserves the rationale recorded in `cac1b8a7`. That commit already included test results. It cannot establish which happened first. Treat the following as a retrospective account. No checkpoint has been changed during the repair.

The recorded rule ranked candidates by pass rate on 240 development items, subject to a General-500 probe within one percentage point of the base on 100 questions. The proposed tie breakers were lower median MASE, lower mean MASE, fewer forecasts on traps and higher strict JSON validity. A paired 500-question run had to stay within two points. This pack therefore participated in selection.

| Recipe | Checkpoints with development scores | 100-question probe change in percentage points |
|---|---|---|
| A, reasoning, rank 64, LR 1e-4 | 45, 90, 135, 180 | missing, −8, missing, −8 |
| B, direct, rank 64, LR 1e-4 | 45, 90 | missing, −16 |
| C, replay, rank 32, LR 5e-5 | 55, 110, 167 | +1, +1, +1 |
| D, replay, rank 64, LR 8e-5 | 110, 165, 222 | 0, −2, 0 |

[All 12 counts and the observed probe decisions](../../competition/receipts/ft_meta_ts_forecast/selection_sensitivity.json) come from the saved development receipts. A missing probe conveys no verdict. D110 led among documented probe passes, 158 vs 156 for D222. A135 had 160 and no probe. The full 500-question comparison for D110 was 449 vs 446 correct. These figures describe the original parser.

A shifted pattern links one training window to one development window. A second development row shares that source. Removing both can reduce the two-case lead to a tie. No individual development predictions are available here to resolve it. The full reconstruction also flagged eight other development rows. Removing all flagged groups excludes 18 rows, so the two-case bound alone cannot establish the ranking after screening.

## New confirmation protocol

The supplemental sample was fixed separately on 2026-12-13, before running either model on it. Its input SHA-256 is `aa83c265d98e323bf9335e7e0bece777188abe362f2e43eed82489323d2c9e0d`. The [builder](../../scripts/ft_meta_ts_forecast/confirmation.py) uses independent seeds derived from 20261213 and the Chronos revision in [submission.yaml](../../competition/submission.yaml).

- Take 16 unique hourly rideshare mean-price histories and 16 monthly car-parts histories, plus four instances of each of four synthetic abstention conditions. Keep the 16 traps in their parent clusters.
- Fix the base at `1297fd7dfeac4598948a5d15886968435c81c2b7` and D110 at `22c1fc78eb6a53a8cbea74d5079dc528e2b5327a`. Use one RTX PRO 6000, one paired pass at batch 32, seed 101, low reasoning, greedy decoding, cap 1,024 and identical prompts.
- Primary outcome is the adapter minus base difference in strict task passes divided by 48. Use a paired 95% percentile bootstrap over 32 source series with 2,000 replicates and seed 42. Report reason accuracy separately and keep all cases including invalid responses.
- Report either direction. No checkpoint, threshold, dataset, prompt or decoding changes after seeing outputs. Do not pool these cases into the original score. A hash verifies input identity. It supplies no model result.
