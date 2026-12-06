# ft pre-registration amendment 3: ft-nemotron / what was shipped (written after the sealed run, records only)

No rule, split, scorer or threshold changes. This file records what the pre-unseal selection receipt already fixed.

- **Shipped adapter:** `opd_r1_mid/checkpoint-46` (final step of a 1-epoch run), config `configs/ft_nemotron_sql/nemotron_3_5_lightning_self_distill_mid_1gpu.yaml` (LoRA r=32 / alpha 64, lr 7e-5, warmup 5, save every 10 steps; same OPD data `self_distill_train.jsonl` b5d8c5e4 as every run). The original `nemotron_3_5_lightning_self_distill_1gpu.yaml` (lr 1e-4, 3 epochs) is the first explored config.
- **Explored before the pick:** 3 configs (lr 1e-4 r32 3 ep; lr 3e-5 r16 1 ep; lr 7e-5 r32 1 ep), 12 saved checkpoints, about 7 screened on dev. Dev is therefore optimistic.
- **Disclosure:** ep1 was cut on the off-lock early pack and ep3 by judgment, never on the locked pack. That can only lose a candidate, not fake a win.
- **Claim deviation:** Section 1 named OPD followed by verifier + White Circle SMPO. The shipped adapter is OPD only; SMPO was not shipped and no partner track is claimed.
- **General evaluator:** the general receipts were produced by `691abebd`; the committed `scripts/ft_nemotron_sql/eval_general_regression.py` (`dc61d029`) is the same code after `ruff format`. Pack `configs/ft_nemotron_sql/general_regression_500.jsonl` (`33fbbd65`).
- **Config paths:** committed configs now use repo-relative `data/ft_nemotron_sql/...` and `runs/...` paths instead of the pod paths used during the run (no other key changed).
