---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
library_name: peft
language:
  - en
tags:
  - halo
  - ft-gpt-oss
  - reward-model
  - generative-judge
---

# FastJudge-gpt-oss-20b (LoRA Adapter) — White Circle Halo Competition (`ft-gpt-oss`)

FastJudge ranks two replies to a prompt. We fine-tuned `unsloth/gpt-oss-20b-BF16` using stock Halo LoRA SFT (`scripts/training/sft.py`, unchanged `halo/`) to return a short JSON verdict.

## Model Summary

- **Base model:** `unsloth/gpt-oss-20b-BF16` at revision `cc89b3e7fd423253264883a80a4fa5abc619649f` (Apache-2.0 mirror of `openai/gpt-oss-20b`)
- **Adapter:** LoRA `r=16`, `alpha=32`, `dropout=0.05` on `q_proj`, `k_proj`, `v_proj`, `o_proj`
- **Method:** Stock Halo 1-GPU LoRA SFT (`configs/ft_gpt_oss_datadoctor/ft_gpt_oss_20b_datadoctor_1gpu.yaml`, `flex_attention`, `reset_sinks: false`, `moe_balancing: none`, `use_grouped_gemm: false`, `max_length: 4096`, `lr=1e-4`, cosine, 2 epochs, seed `17`, fixed final checkpoint)
- **Chat template:** `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja` (zero `strftime_now`, used for training and primary evaluation)
- **Training data:** The file contained `2,224` A/B-balanced rows (`1,112 A / 1,112 B`, SHA-256 `5172e60aa632d4fbafa3830c67cb9b52736546fb00f8d886b7bcb10765b408b5`). We found `0` matches under the implemented RB1 overlap checks (dated PREREG section 2 amendment) against all `2,985` `allenai/reward-bench` items (`ff3af90a`; RB1 prompts only are n-gram indexed; a post-hoc response-inclusive scan finds `49` of the `2,824` scored items at 8 grams, and after excluding them the maximum absolute change across the listed overall RB1 trained-minus-base score deltas is `0.28 pp`, `rb1_8gram_exclusion_sensitivity_vllm.json`; see the PREREG section 2 amendment) and `0` exact / `0` 10-gram prompt overlaps (`0` short-prompt leaks) against all `1,865` `allenai/reward-bench-2` items (`7ff08853`, `build_eval_index` protocol, blind receipt `c6a0c675`; stricter response-indexed scan: train `10`-gram `4` rows / `0` prompt-to-prompt, `8`-gram `42` rows, val `8`-gram `2` rows; all `36` matched non-Ties RB2 items hashed for PREREG §5.6 sensitivity exclusion). Excluding these 36 items left +22.92 pp on vLLM pass 1. A second scan included critiques and flagged 37 items. Excluding those left +22.88 pp on pass 1.
- Halo trained on 2,112 rows. Reconstructing the internal validation split placed reversed copies of 104 of 112 validation rows in training. We used the fixed final checkpoint. The separate 124-pair validation file stayed outside training.
- **Checkpoint SHA-256:** `360f459d8ab23896367694b7329ca6f92e1cb64e823c6146e9c181662318ee97` (`adapter_model.safetensors`, fixed 2-epoch `checkpoint-264`, `264/264` steps in `13.4 min` / `803.7 s`, final train loss `0.8163`)
- **License:** Inherits base model license (`Apache-2.0`); training code separate from Halo under `Apache-2.0`; stock Halo trainer under the Halo License.

## Evaluation Results

Point estimates and p-values below use the same conservative rounding as `competition/submission.yaml`. Confidence intervals retain their receipt precision.

**Evaluation history.** Our December 8 plan called for one evaluation and prohibited repeats if more than 1% of base replies reached 1,024 tokens. The original Hugging Face run gained +21.10 pp on RB2 with 2.22% base cap hits. The three later vLLM measurements went beyond that plan to test the submission engine and measure repeatability. They used the same checkpoint and 1,763 items. We excluded 102 Ties items without the planned diagnostic.

**Token-limit sensitivity.** The historical parser accepted two capped base replies on vLLM pass 3. Rejecting them leaves the counts of items with all three wins unchanged. New evaluations reject capped replies. See `scripts/competition/ft_gpt_oss_datadoctor/receipts/audit_sensitivity.json` for the post-hoc checks.

- **Primary task (`allenai/reward-bench-2`, 1,763 non-Ties items, best-of-four, one HF read and three vLLM passes, 1,024 tokens, r1 receipt `9fff87aa`).** The preferred reply must beat all three alternatives in the blind order for seed 17. Only vLLM passes enter the pooled result.
  - **3-pass pooled primary:** Blind micro all-3 **`46.21% -> 68.10%`** (`+21.89 pp`; per pass r1/r2/r3 `46.06/46.86/45.72% -> 68.74/67.66/67.89%`).
  - **Speed & format (pass r1):** `1.90×` faster (`11.1 -> 5.9 min`; `211.4 -> 84.7` mean tokens), strict JSON `61.31% -> 99.65%`, at-cap `1.95% -> 0.05%`, A/B position consistency `61.51% -> 82.69%` (`+21.19 pp` all; `75.60% -> 83.20%` valid-only). Runaway loops at the token limit fell from 194 to 5 on pass 1, 183 to 6 on pass 2 and 208 to 7 on pass 3 (10,578 calls per model per pass).
  - **Accuracy (pass r1):** Blind micro all-3 **`46.06% -> 68.74%`** (`+22.68 pp [+20.13, +25.13]`, McNemar `517:117`, `p=6.95e-61`; macro `41.45% -> 61.99%`, all 5 subsets up), Swap micro all-3 **`50.32% -> 67.72%`** (`+17.41 pp [+14.86, +19.85]`, `p=2.48e-39`), Swap-Strict **`31.37% -> 57.68%`** (`+26.31 pp`, `p=9.75e-83`).
  - **Both verdicts readable (item-clustered over RB2 items, pass r1):** Call-level JV **`+4.84 pp [+3.85, +5.82]`** (`9,348` calls / `1,746` items; `81.18% -> 86.01%`), subset-reweighted **`+4.67 pp [+3.70, +5.57]`** (Focus `+8.66 pp` [`2,723` calls, `492/495` items], Factuality `+5.52 pp` [`2,534` calls, `475/475` items], Safety `+3.57 pp` [`2,519` calls, `449/450` items], Math `-0.64 pp` [`789` calls, `171/183` items], Precise IF `-1.03 pp` [`783` calls, `159/160` items]), lenient-plus JV **`+4.54 pp [+3.59, +5.49]`** / reweighted **`+4.52 pp [+3.57, +5.53]`**, item-level strict all-3 JV **`49.15% -> 65.11%`** (`+15.96 pp`, `1,115` items), PREREG §5.6 36-item exclusion JV **`+4.91 pp [+3.93, +5.91]`** (`claim_verdict: better_judge`).
  - **Secondary `G0_cot` (`300` RB2 items, HF run, planned budgets of `2,048` tokens for the base with low reasoning and `1,024` for FastJudge with reasoning off):** Under PREREG §5.4 constraint-aware re-parse (`96.45%` valid, `783` rescued; raw frozen `+52.66 pp` strict is format-driven), FastJudge with reasoning off still gained on all 3 metrics — Blind `+7.33 pp` (`p=0.029`), Swap `+8.33 pp` (`p=0.012`), Swap-Strict `+7.00 pp` (`p=0.040`) — with mean tokens per call falling from `246.39` to `85.15` (base/trained ratio `2.89×`).
- **Method-informed secondary (`allenai/reward-bench` v1, `2,824` unseen items / `5,648` unseen calls, `1024` tokens, receipt `72e39692`):**
  - **Speed & format:** over all `5,970` calls, `2.03×` faster (`5.7 -> 2.9 min`; `199.5 -> 77.3` mean tokens), strict JSON `65.87% -> 99.29%`, at-cap `1.72% -> 0.02%`; on the `2,824` unseen items, A/B position consistency `68.60% -> 88.24%` (`+19.65 pp` all; `83.25% -> 89.25%` valid-only).
  - **Accuracy:** Blind `74.58% -> 83.68%` (`+9.11 pp`, McNemar `p=9.7e-36`), Swap Vote `78.96% -> 85.79%` (`+6.84 pp`, conservative bounds in `competition/SUBMISSION_DETAILS.md` under “RB1 Swap Vote bounds”, all 4 categories up), Registered call-level `+11.61 pp [+10.39, +12.92]`, Jointly-Valid call-level **`+3.06 pp [+2.01, +4.11]`** (`2,680` items; `85.26% -> 88.31%`; subset-reweighted `+2.75 pp [+1.63, +3.78]`; lenient-plus JV call-level `+2.73 pp [+1.66, +3.76]`, reweighted `+2.78 pp [+1.79, +3.76]`; `math-prm -3.56 pp`, `alpacaeval-easy -2.21 pp`, `mt-bench-med -1.70 pp`; `claim_verdict: better_judge`).

## Limitations & Disclosures

- Both primary arms used `gpt-oss-multiturn.jinja` with reasoning off. We limited each prompt to 1,600 characters and each reply to 2,000. At least one duel exceeded those limits on 1,040 of 1,763 items. Scores depend on those settings. On calls with two readable choices, RB2 Precise IF declined in all three passes. Math declined in passes 1 and 3.
- **Method-informed RB v1 disclosure:** Prior recipe tuning used `allenai/reward-bench` v1 on a different `0.6B` model, and `160` RB v1 items were used once to benchmark OpenRouter teachers (strictly excluded, leaving `2,824` items due to upstream duplicate ID `rb-3692`). We reserved RB2 for evaluation.
- The same OpenRouter models (`deepseek/deepseek-v4.1-flash-1017` and `openai/gpt-6-luna`) judged the 1,236 retained pairs and generated 784 of them. We reversed 145 HH-RLHF preferences by model agreement. See PREREG section 4 for the provider-terms decision.
- We did not establish general assistant performance on a formal benchmark. Use FastJudge for pairwise preference research. Avoid autonomous safety-critical, legal or medical decisions.
