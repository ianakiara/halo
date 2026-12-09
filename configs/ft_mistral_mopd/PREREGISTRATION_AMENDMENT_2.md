# ft pre-registration amendment 2: ft-mistral / G17 label-blind sealed dedup, general non-regression gate, and Stage 2/3 consolidation details

Date: 2026-12-05 (before `sealed.jsonl` unseal; `sealed.jsonl` `b7a039f7...` remains strictly untouched and off-pod)
Amends: `configs/ft_mistral_mopd/PREREGISTRATION.md` & `configs/ft_mistral_mopd/PREREGISTRATION_AMENDMENT_1.md` (the designated reviewer's approval of v2 + C0)
Responding to: internal review against Halo `AGENTS.md:138@db5cca3f` and its dataset-licence check

## 1. Label-Blind Masked Near-Duplicate Sealed Filter (G17)
- **Motivation:** `near_dup_check.py` (`sha256: 116f973551cf59f853b69bacc19e9b2519fcf9527382e077fae93c10e158cb81`) found `10/200` `dev.jsonl` prompts were masked-exact / 8-gram Jaccard `>= 0.8` near-duplicates of `train.jsonl` after lower-casing, collapsing digits to `#`, and masking the `domain` field.
- **Automated label-blind rule (declared before touching `sealed.jsonl`):**
  - Run `python3 near_dup_check.py --train train.jsonl --eval sealed.jsonl --field prompt_bare --mask domain --ngram 8 --jaccard 0.8 --id task_id > sealed_dedup.json` (reads ONLY `prompt_bare`, `domain`, and `task_id`; never answers, gold, or labels; prints no prompt text).
  - Drop every sealed item flagged as masked-exact OR 8-gram Jaccard `>= 0.8` against any `train.jsonl` prompt.
  - Pass `--drop-ids-json sealed_dedup.json` to `scripts/ft_mistral_mopd/compare_mopd_4way.py`: the **deduplicated sealed result is PRIMARY** for the `SHIP` decision rule, and the **full unfiltered sealed result is reported beside it** (`full_unfiltered`).
- **Dev vs Sealed naming (review note):** `compare_mopd_4way.py --split-role dev` reports `DEV_PASS`/`DEV_FAIL` (unscored selection only); `SHIP`/`NO_SHIP` is reserved strictly for `--split-role sealed` on a lock-matching pod.

## 2. General-Capability Non-Regression Check (Zero-OpenAI Public Pack)
- **Shared immutable pack (`halo-ft-general-regression-v1`, 500 items, zero OpenAI, 100% MIT + Apache-2.0, licence-checked in review):**
  - `300` stratified items across all 57 subjects from `cais/mmlu @ c30699e8356da336a370243923dbaf21066bb9fe` (`all/test`, `MIT`, eval-only)
  - `200` algebraic reasoning items (`A-E`) from `deepmind/aqua_rat @ 33301c6a050c96af81f63cad5562cb5363e88971` (`raw/test`, `Apache-2.0`, eval-only)
  - Locked `file_sha256`: `33fbbd655c6566a672537a535e2b30a9439f861002557df6b0d8b5cc3e143aa6` (`ids_sha256`: `caf646a7f5d84be83c667854740fc90114cfff4432e445050708ceb8a147c937`).
- **Evaluator & non-inferiority margin:**
  - Script: shared `scripts/ft_mistral_mopd/eval_general_regression.py` (`ruff==0.9.10` formatted `dc61d029945980ed7e078e987c8b27fec4c49af0f27b822b2d9751580816cefd`, AST-identical to the reviewed `691abebd5ddf1ad7f524e0cab0128ed0e5317bba544ccc94507f26697e493e29`; pin progression from draft `a1f05319` -> `2bc2d597` [wired the canonical `venv_sha.py dc81a0bd` verbatim, security-reviewed] -> `691abebd` [added per-item `at_cap_count`, `uncapped_both_arms` row, and stricter strict+lenient full+uncapped decision check; verified `0/500` strict/lenient item diffs vs `2bc2d597` on both `bare` and `unified_mopd_wc`]), comparing `bare` vs the winning `unified_mopd` checkpoint on the **same lock-matching pod (`venv_label` equal)**, identical neutral system prompt (`"You are a helpful, accurate assistant."`), identical chat template, `temperature=0.0`, `max_new_tokens=2048`, `batch_size=50`, `at_cap_rate <= 1%`.
  - **Margin:** `trained_strict >= bare_strict - 0.02` AND `trained_lenient >= bare_lenient - 0.02` (`-2.0 pp` non-inferiority on full 500 items; `uncapped_both_arms` row reported beside, never deciding). Both overall and per-benchmark (`mmlu`, `aqua_rat`) strict & lenient deltas are reported; any breach below `-2.0 pp` is disclosed and mitigated (e.g., selecting an earlier checkpoint or mixing replay) rather than silently shipped.

## 3. Declared Training Consolidation Details (Strictly From `train.jsonl` `210bd5e8...`)
- **Stage 2 Token-Balanced Unified MOPD (`unified_mopd_bal`):** Interleaves `1x` `spec_a_opd_train.jsonl` (tool_use, 320 rows) with `2x` `spec_b_opd_train.jsonl` (guardrail, 640 rows = 960 rows total, all strictly from `train.jsonl`) to balance domain output token share (`67.3%` tool_use / `32.7%` guardrail instead of `80.4% / 19.6%`).
- **Stage 3 Live White Circle SMPO Polish (`unified_mopd_wc`):** Audited `960` on-policy `train.jsonl` rollouts (`bare` 640 + `spec_a` 320 guardrail) via live White Circle (`640` live calls, `0` errors, `75` live policy flags -> `531` SMPO pairs `a3ab13a4...`, zero WC calls at eval), trained 1 epoch via Halo `scripts/training/preference/smpo.py`, and composed into a single bit-exact standard PEFT adapter (`r=128, lora_alpha=256`, `max_abs_err < 1e-5`).
- Selection between `unified_mopd_bal` and `unified_mopd_wc` is made strictly on `dev.jsonl` + general non-regression BEFORE `sealed.jsonl` is unsealed; only the single chosen checkpoint is evaluated once on `sealed.jsonl` alongside `bare`, `prompted_bare`, `spec_a`, and `spec_b` inside the lock-matching venv.
