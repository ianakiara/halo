---
license: other
license_name: mit-plus-generated
license_link: THIRD_PARTY_NOTICES.md
language:
  - en
size_categories:
  - 1K<n<10K
task_categories:
  - text-generation
  - text-classification
tags:
  - halo
  - ft-gpt-oss
  - preference-judging
  - reward-modeling
  - synthetic
---

# FastJudge-gpt-oss-20b GenRM Corpus — White Circle Halo Competition (`ft-gpt-oss`)

Built for the **White Circle Halo Competition**, track `ft-gpt-oss`.

## Dataset Summary

A `2,472`-row (`2,224` train + `248` val) A/B position-balanced generative critique-and-judge corpus for training local pairwise preference judges with Halo SFT. Every pair is verified by blind 2-teacher unanimous consensus (`deepseek/deepseek-v4.1-flash-1017` + `openai/gpt-6-luna` via OpenRouter) and doubled with exact `(A,B)` + `(B,A)` position symmetry.

## Pinned Splits & Integrity Receipts

- **`sft_train.jsonl`:** `2,224` rows (`1,112` winner `A`, `1,112` winner `B`, `1,112` unique prompts), SHA-256 `5172e60aa632d4fbafa3830c67cb9b52736546fb00f8d886b7bcb10765b408b5`
  - Slices: `chat_hard_instruction` (`712`), `safety_refusal` (`682`), `chat_general` (`582`), `reasoning_math_code` (`248`)
- **`sft_val.jsonl`:** `248` rows (`124` winner `A`, `124` winner `B`, `124` unique prompts), SHA-256 `e8fa10d6140d7461dfd110e177dbc84903676c807c1c5a45d3d7820d19183031`
- **Source mix (`1,236` consensus pairs):** `452` decontaminated `Anthropic/hh-rlhf` (MIT; `145` flipped labels repaired), `556` targeted pairs via `openai/gpt-6-luna`, `228` targeted pairs via `deepseek/deepseek-v4.1-flash-1017`
- **Anti-contamination verification (`verify_corpus_report.json` + separate scans by two designated reviewers):**
  - RewardBench v1 (`allenai/reward-bench`, all `2,985` items, `ff3af90a`): the implemented RB1 overlap checks (dated PREREG section 2 amendment) (the builder filter and `verify_corpus_and_overlap.py` on train and validation; rules in the PREREG section 2 amendment) find `0` matches, and a separate run of the verifier at 8 grams also finds `0`; their n-gram indexes hold RB1 prompts only. A post-hoc response-inclusive scan (train and validation prompts, joined responses and the full assistant JSON as saved in the SFT files, capped at export, vs uncapped RB1 prompts and joined chosen and rejected text) finds `50` items at 8 grams (`49` of the `2,824` scored, `1` in the excluded `160`) and `3` at 10 grams, all among the `49`. After excluding the `49` (`2,775` items), the maximum absolute change is `0.28 pp` across the listed overall RB1 trained-minus-base score deltas and `0.51 pp` across category deltas, which all stay positive (`rb1_8gram_exclusion_sensitivity_vllm.json`).
  - `0` exact / `0` 10-gram prompt overlaps (`0` short-prompt leaks) vs all `1,865` `allenai/reward-bench-2` items (`7ff08853`, `build_eval_index` protocol; blind receipt `verify_rb2_decontamination_receipt.json` SHA `c6a0c675`). Under a stricter response-indexed scan across all RB2 prompts and responses: train `10`-gram `4` rows (`2` A/B twin pairs: `0` prompt-to-prompt, `2` prompt-vs-resp, `2` resp-vs-resp), `8`-gram `42` rows; val `10`-gram `0`, `8`-gram `2` rows (`36` non-Ties RB2 items hashed in `c6a0c675` for PREREG §5.6 exclusion sensitivity).
  - `0` train/val prompt overlaps; `0` invalid JSON targets; `0` internal teacher/ID leaks
  - Length balance across `1,236` pairs: median chosen/rejected ratio `1.0125` in characters (`1.000` in words), chosen-longer rate `52.02%` in characters (receipt: `length_ratio_receipt.json`, script `measure_length_ratio.py`)

## Licensing & Third-Party Attribution

- Source prompts/pairs from `Anthropic/hh-rlhf` (MIT, Copyright (c) 2022 Anthropic); its copyright and permission notice is reproduced in `THIRD_PARTY_NOTICES.md`, which ships with this card.
- Consensus critiques and targeted synthetic pairs generated via OpenRouter (`deepseek/deepseek-v4.1-flash-1017` and `openai/gpt-6-luna`; PREREG section 4 provider-terms note acknowledged by the owner prior to public release).
- Code (`scripts/competition/ft_gpt_oss_datadoctor/`) separate from Halo under Apache-2.0.
