# ft pre-registration amendment 2: ft-nemotron / G17 label-blind sealed dedup and general non-regression gate

Date: 2026-12-05 (before `sealed.jsonl` unseal; `sealed.jsonl` `149a062c...` remains strictly untouched and off-pod)
Amends: `configs/ft_nemotron_sql/PREREGISTRATION.md` (`06b36850`) & `configs/ft_nemotron_sql/PREREGISTRATION_AMENDMENT_1.md` (`f83629bc`)
Responding to: internal review against Halo `AGENTS.md:138@db5cca3f` and its dataset-licence check

## 1. Label-Blind Masked Near-Duplicate Sealed Filter (G17)
- **Status on `dev.jsonl`:** `near_dup_check.py` (`sha256: 116f973551cf59f853b69bacc19e9b2519fcf9527382e077fae93c10e158cb81`) verified **`0/200`** masked-exact or 8-gram Jaccard `>= 0.8` near-duplicates (`0/200` even at `>= 0.5`, median Jaccard `0.03`).
- **Automated label-blind rule (declared before touching `sealed.jsonl`):**
  - Run `python3 near_dup_check.py --train train.jsonl --eval sealed.jsonl --field prompt_bare --mask domain --ngram 8 --jaccard 0.8 --id task_id > sealed_dedup.json` (plus a second check with `--field buggy_sql --mask domain`; reads ONLY prompt/SQL, `domain`, and `task_id`; never answers or gold; prints no prompt text).
  - Drop any sealed item flagged as masked-exact OR 8-gram Jaccard `>= 0.8` against any `train.jsonl` item; pass `--drop-ids-json sealed_dedup.json` to `scripts/ft_nemotron_sql/compare_receipts.py` so the deduplicated sealed result is PRIMARY and the full unfiltered sealed result is reported beside it (`full_unfiltered`).
- **Dev vs Sealed naming (review note):** `compare_receipts.py --split-role dev` reports `DEV_PASS`/`DEV_FAIL`; `SHIP`/`NO_SHIP` is reserved strictly for `--split-role sealed` on a lock-matching pod.

## 2. General-Capability Non-Regression Check (Zero-OpenAI Public Pack)
- **Shared immutable pack (`halo-ft-general-regression-v1`, 500 items, zero OpenAI, 100% MIT + Apache-2.0, licence-checked in review):**
  - `300` stratified items across all 57 subjects from `cais/mmlu @ c30699e8356da336a370243923dbaf21066bb9fe` (`all/test`, `MIT`, eval-only)
  - `200` algebraic reasoning items (`A-E`) from `deepmind/aqua_rat @ 33301c6a050c96af81f63cad5562cb5363e88971` (`raw/test`, `Apache-2.0`, eval-only)
  - Locked `file_sha256`: `33fbbd655c6566a672537a535e2b30a9439f861002557df6b0d8b5cc3e143aa6` (`ids_sha256`: `caf646a7f5d84be83c667854740fc90114cfff4432e445050708ceb8a147c937`).
- **Evaluator & non-inferiority margin:**
  - Script: shared `eval_general_regression.py` (`sha256: a1f053193d681459bd0d2308539a80735e8a7d351ac7535e299d824d2207abdc`), comparing `bare` vs the winning trained checkpoint on the **same lock-matching pod (`venv_label` equal)**, symmetric `--apply-nemotron-h-patches` + `--enable-thinking-false`, identical chat template, `temperature=0.0`, `max_new_tokens=1024`, `batch_size=50`, `at_cap_rate <= 1%`.
  - **Margin:** `trained_strict >= bare_strict - 0.02` (`-2.0 pp` non-inferiority). Both overall and per-benchmark (`mmlu`, `aqua_rat`) strict & lenient deltas are reported; any breach below `-2.0 pp` is disclosed and mitigated (e.g., choosing earlier 1-epoch `opd_r1_ep1` over 3-epoch `opd_r1_ep3`) before unsealing `sealed.jsonl`.
