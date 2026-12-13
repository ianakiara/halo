---
license: cc-by-sa-4.0
tags:
  - halo
  - nemotron
  - sql
  - sqlite
  - white-circle
  - bounded-reft
---

# Bounded ReFT SQLite Repair & White Circle Contrastive Dataset (`ft-nemotron`)

Full training dataset for the White Circle Halo Competition `ft-nemotron` + `white-circle` submission:

- **`train.jsonl`** (`2,490` rows, SHA-256 `a1fa60a5d484eaf82f9ef163b49bfaaca18e50e6ac339adc939fb4df62ac0e9d`): read-only SQLite query repair conversations synthesized from Spider train, BIRD train, and clean-room analytical SQLite tasks, enriched with SQLite-verified and White-Circle-gated wins mined from an aggressive disposable Full LoRA teacher (`exact 106:106 DENSE_RANK:RANK balance`).
- **`wc_contrastive.jsonl`** (`127` rows, SHA-256 `9e2ea24f4e845ae33d6838d9955928ba6f2b14361cf7dffb8c3a088a1b027433`): White-Circle-curated contrastive pairs (`prompt`, `chosen_clean_sql`, `rejected_wc_flagged_sql`) used by Halo `BricksSFTTrainer` with `bricks_wc_upsample: 2` and affix-masked margin loss.

## Sources and license

This dataset is released under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**. Derivatives of Spider and BIRD preserve full creator attribution and the share-alike license, with no additional terms or technological restrictions imposed ([CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/)).

| Source and creators | Transformations |
| --- | --- |
| **Spider** — Tao Yu, Rui Zhang, Kai Yang, Michihiro Yasunaga, and collaborators ([Spider project](https://yale-lily.github.io/spider), CC BY-SA 4.0) | Training-split questions, gold SQL, and SQLite schemas reformatted into multi-template repair tasks with controlled SQL defects, execution-verified candidate repairs, and read-only safety checks. |
| **BIRD** — Jinyang Li, Binyuan Hui, Ge Qu, and collaborators ([BIRD project](https://bird-bench.github.io/), CC BY-SA 4.0) | Training-split questions, gold SQL, and SQLite schemas reformatted into repair tasks; BIRD training schemas also supply real databases for analytical CTE/window repair tasks. |
| **Clean-room procedural SQLite generator** (`scripts/ft_nemotron_sql/`, Apache-2.0) | Disjoint training-split synthetic schemas and multi-CTE repair tasks with read-only SQLite execution verification. |

## Evaluation-only external sources (not in this dataset)

- **MMLU** — Dan Hendrycks and collaborators ([MMLU](https://github.com/hendrycks/test), MIT license): 300-item general-knowledge retention check only.
- **AQuA-RAT** — Google DeepMind ([AQuA-RAT](https://github.com/google-deepmind/AQuA), Apache-2.0 license): 200-item math reasoning retention check only.

## White Circle Guard API provenance

Live White Circle Guard (`us` region, 4 custom SQL flaw policies under `ft-nemotron-sql-flaw-guard`: read-only/prompt-injection violation, verbatim buggy-SQL no-op copy, silent semantic SQL defect, and format/prose leakage) screened teacher wins and cross-diagnosed LoRA/Bounded ReFT training disagreements alongside live read-only SQLite execution. Raw API response payloads and verdict dumps are excluded; only curated SQL pairs are published.

| Provenance field | Measured value |
| --- | --- |
| Policy bundle SHA-256 (`policies_sha256`) | `cc9c904f020e34683b7a275a48da0a0e3562a6a37078128fe5fd524fd9709def` |
| Guard configuration SHA-256 (`wc_guard_ids.json`, White Circle environment, condition and policy IDs redacted) | `2b10499b923358521c0be38358e193b23a1ae96d3ada6f047410dbd8c7b62053` |
| Training curation API calls (Stage 1 scan + 750-task + 306-task disagreement audits) | `895` live calls (`233 + 459 + 203`), `0` errors (`22` risky LoRA-win rows downweighted/dropped; `127` final contrastive pairs) |
| Stratified dev scorecard audited completions (multi-arm x 200 items: Bare, LoRA, DiReFT, No-WC, Champion) | `670` unique completions (`1,000` arm-item checks), `0` errors (DiReFT `13.5%` / LoRA `9.0%` / Bare `6.5%` / No-WC `6.0%` -> Bounded ReFT `4.5%`) |
| Total directly receipted White Circle Guard evaluations | `1,565` (`895` live training-curation calls + `670` unique dev-scorecard items; `0` errors; `0` calls during sealed evaluation) |

## Decontamination audit

The release audit (`competition/receipts/ft_nemotron_bricks/dev/decontamination_audit.json`) checks all `2,617` rows (`2,490` `train.jsonl` + `127` `wc_contrastive.jsonl`) against all `1,000` rows across the 5 frozen evaluation and sealed splits (`spider_dev`, `bird_dev`, `v2_dev`, `sealed_realdb_hard`, `sealed_tier2_fresh`):

- **`task_id` overlap:** `0` across all 5 splits.
- **`db_id` / `domain` overlap:** `0` across all 5 splits (all evaluation and sealed schemas/databases are disjoint from training).
- **Exact normalized SQL overlap:** `0` across all 5 splits.
- **12-token SQL n-gram check:** `0` on `v2_dev` (`240` items) and `0` on `sealed_tier2_fresh` (`160` items); `1` on `spider_dev`, `1` on `sealed_realdb_hard`, and `2` on `bird_dev` (shared generic SQL clauses across disjoint schemas).

No overlap was detected by the specified `task_id`, `db_id`/domain, or exact normalized SQL checks across any evaluation or sealed split.
