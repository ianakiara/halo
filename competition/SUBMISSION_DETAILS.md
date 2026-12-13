# Submission details: ft-gpt-oss

Linked from [`SUBMISSION.md`](SUBMISSION.md), which is kept to one page. The sections below hold the long-form text
that `SUBMISSION.md` carried before the one-page trim, with numbers rounded against the entry and claims a review found
wrong corrected in place, plus the source of each seed in its Randomness line. Receipts are under
`scripts/competition/ft_gpt_oss_datadoctor/receipts/`.
Derived figures in this file, computed from the measured values in those receipts: the percentage-point (`pp`) gains,
the speed and token ratios (`1.90x`, `2.49x`, `2.03x`) and the per-subset reweighted deltas.

## Rounding

- Every number in `submission.yaml`, `SUBMISSION.md` and this file is rounded against the entry (f46dfdbb
  `AGENTS.md:79`) from the exact counts in the receipts: the trained arm's rates and the gains down, the base arm's
  rates up where higher is better, the other way where lower is better (wall minutes), and losses away from zero (for
  example `1212/1763` -> `68.74%`, `812/1763` -> `46.06%`). Confidence intervals are printed as the receipts print
  them; a shortened p-value is rounded up. Values a receipt prints without an exact count (the
  subset-reweighted rates, medians) keep the receipt's printed precision; wall times and mean token counts
  are rounded from the per-arm receipts' values (`receipts/rb2_1024_vllm_arm_aggregates.json`). The frozen scorer (`score_rb2_all3_duels_report.py:103-115`) rounds with
  Python `round()`, so its trained headline reads `68.75`.

### RB1 Swap Vote bounds

The [RB1 receipt](../scripts/competition/ft_gpt_oss_datadoctor/receipts/rb1_1024_vllm_comparison_and_validity.json) records the two scores to the nearest 0.01 percentage point.
The [scorer](../scripts/competition/ft_gpt_oss_datadoctor/compare_rb1_receipts_report.py#L83-L84) rounds each arm before
[it subtracts the scores](../scripts/competition/ft_gpt_oss_datadoctor/compare_rb1_receipts_report.py#L301).
Each arm can differ from its recorded score by up to 0.005 points. To avoid overstating the gain, we use
the upper bound for the base and the lower bound for the trained model. We subtract these bounds before
rounding the base up and the trained score and gain down to two decimal places.

The table uses the `Overall` fields under `compare_rb1.comparisons.swap_vote_score`.

| Swap Vote on 2,824 unseen items | Receipt | Conservative calculation | Reported bound |
| --- | ---: | ---: | ---: |
| Base | 78.95% | 78.95 + 0.005 = 78.955 | ≤ 78.96% |
| Trained | 85.80% | 85.80 − 0.005 = 85.795 | ≥ 85.79% |
| Gain | +6.85 pp | 85.795 − 78.955 = 6.840 | ≥ +6.84 pp |

## Randomness sources

- Training seed `17` (`configs/ft_gpt_oss_datadoctor/ft_gpt_oss_20b_datadoctor_1gpu.yaml:46`; recorded in
  `receipts/g1_sft_train_receipt.json`): Halo seeds Python, NumPy and Torch before model and trainer construction
  (`halo/entrypoints/run_setup.py:129`). It sets the random part of LoRA initialization (PEFT draws `lora_A` and zeros
  `lora_B`), the LoRA dropout masks (`lora_dropout: 0.05`, config `:22`; this SFT path leaves dropout on) and, with no
  `data_seed` set, the training sampler's row order (`halo/trainers/loop/dataloaders.py:294-303`).
- Internal eval split: `test_size: 0.05` (config `:17`) cuts `2,112` train / `112` internal eval rows at Halo's fixed
  split seed `42` (`halo/data/sources/loading.py:52-55`, `:130-139`).
- bf16 AdamW stochastic rounding: fixed key `0xB165EED` mixed with the optimizer step and a hash of the parameter name
  (`halo/optimizers/adamw_bf16.py:33`; `halo/optimizers/stochastic_rounding.py:28-46`).
- Corpus build (`scripts/competition/ft_gpt_oss_datadoctor/build_datadoctor_gptoss_corpus.py`): seed `42` shuffles the
  prepared `Anthropic/hh-rlhf` rows before the candidate cut (`:413-416`); seed `101` draws each teacher's A/B flip per
  candidate (`:484-486`); seed `17` shuffles each slice's consensus pairs before the 10% separate validation split, then
  shuffles the exported training rows (validation rows keep their order) (`:574-589`). OpenRouter generation (temperature `0.85`) and teacher judging (temperature `0.0`)
  send no request seed (`:154-176`, `:263-282`); the corpus receipts pin the outputs by sha256 instead.
- Teacher-selection draw: seed `77` drew the `160` RewardBench v1 items used once to pick the teachers
  (`eval_rewardbench_genrm.py:152-185`); the frozen list `docs/excluded_teacher_bench_160_ids.json` records the seed and
  ids, and the RB1 command excludes them.
- Both engines use greedy decoding (HF `do_sample=False` in `eval_rewardbench_genrm.py`, `_generate_batch_hf`, and vLLM
  `temperature=0.0` in `_generate_vllm`). The vLLM launcher also passes `--seed 0`
  (`serve_vllm.py:84-88`).
- Orientation seeds `17`, `29`, `43` (`run_submission_eval.py`, `main`, `--seeds`) set each duel's blind A/B order (an RB2 row is
  one duel, `<item_id>::d0..d2`) from the low bit of the first byte of `sha256("<seed>:<row_id>")`
  (`eval_rewardbench_genrm.py:122-124`). Swap mode generates each order once per arm and scores the same replies under
  every seed, so the seeds vary only which order counts as the blind read, never the generated text.
  `result.repeats` is `3`: three generation passes per arm on vLLM (r1, r2, r3; `receipts/rb2_repeats/`), which differ
  Greedy vLLM at concurrency 128 can vary between passes. For `blind_hit`, `eval_rewardbench_genrm.py` selects the reply in `run_eval` using `seeds[0]`,
  `17` by default.
- Exams: RewardBench-2 is the fixed public set at its pinned revision, all three rejects per non-Ties item
  (`build_rb2_all3_duels.py:48-82`), with no generator. The `rb2_300` slice takes, per subset, the items that rank
  first by `sha256("rb2-cot300-20261208:<subset>|<item_id>")` up to proportional quotas
  (`build_rb2_cot_300_manifest.py:69-71`, quotas `:27-37`; `docs/rb2_cot300_manifest.json`); `rb2_quick` ranks the
  `300` within each subset by `sha256("rb2-quick-20261208:<item_id>")` (`docs/PREREG_FT_GPT_OSS_DATADOCTOR.md:119`;
  `docs/rb2_quick120_manifest.json`). The S2 loop set's receipt records its source file, sha256 and index range
  (`receipts/loop_rate_hand_read.json:206-222`), not a selection seed.
- Bootstrap: the all-3 scorer resamples paired item differences with `default_rng(20261208)`, `2,000` draws
  (`score_rb2_all3_duels_report.py:149-151`); the validity addendum uses seed `0` (call-level, item-clustered), `1`
  (subset-reweighted) and `2` (item-level strict all-3), `2,000` draws each (`score_validity_addendum.py`,
  `_cluster_view`, `_subset_reweighted_jv` and `_rb2_item_level_jv`). The McNemar and sign tests use exact p-values. For the HF hand check, we sampled `20` flagged base
  replies with `random.Random(17)` (`receipts/loop_rate_hand_read.json:224`).

## What changed and why

**FastJudge-gpt-oss-20b** compares two replies and learns to return a short JSON verdict. In vLLM pass 1 on RewardBench 2 (RB2), FastJudge returned strict JSON on 10,541 of 10,578 calls (99.65%). Of the 37 remaining replies, 36 had no readable winner. When we reversed the replies, FastJudge chose the same winner on 82.69% of duels, up from 61.51% for the base model.

We used stock Halo LoRA SFT (`scripts/training/sft.py`, unchanged `halo/`) on one RTX PRO 6000 Blackwell. With the data ready, two epochs took 13.4 min (803.7 s). We used the fixed final `checkpoint-264` (adapter SHA-256 prefix `360f459d`).

**Labeling.** We kept 1,236 pairs where `deepseek/deepseek-v4.1-flash-1017` and `openai/gpt-6-luna` agreed via OpenRouter. We reversed 145 of 452 HH-RLHF preferences when both chose the other reply. These are model preferences. The teachers also generated 784 retained pairs, so each synthetic pair had its generator as one of its judges. We discarded synthetic reversals. The 2,472 retained votes exclude discarded candidates. Total API requests, cost and the upstream HH-RLHF revision are unverified (`decontamination_receipt.json`).

**Training rows.** The export includes each pair in both orders. The training file has 2,224 rows (1,112 A and 1,112 B, SHA-256 prefix `5172e60a`). Halo trained on 2,112. The separate validation file contains 124 other pairs. Training and primary evaluation use `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja` with fixed date handling. Both models saw each duel in both orders.

Decontamination: `0` matches under the implemented RB1 overlap checks (dated PREREG section 2 amendment) against all `2,985` `allenai/reward-bench` rows (`ff3af90a`; their n-gram indexes hold RB1 prompts only) and `0` exact / `0` 10-gram prompt overlaps (`0` short-prompt leaks) vs all `1,865` `allenai/reward-bench-2` rows (`7ff08853`, `build_eval_index` protocol, receipt `c6a0c675`; stricter response-indexed scan: train `10`-gram `4` rows / `0` prompt-to-prompt, `8`-gram `42` rows, val `8`-gram `2` rows; all `36` matched non-Ties RB2 items excluded in the PREREG §5.6 sensitivity below). A post-hoc response-inclusive scan of train and validation finds `50` RB1 items at 8 grams (`49` of the `2,824` scored, `1` in the excluded `160`) and `3` at 10 grams; excluding the `49` moves the listed overall RB1 trained-minus-base deltas by at most `0.28 pp` and category deltas by at most `0.51 pp`, all still positive (`rb1_8gram_exclusion_sensitivity_vllm.json`).

## Result

**Primary task.** We scored `allenai/reward-bench-2` on 1,763 items with three alternatives each. We excluded 102 Ties items and did not report the separate tie diagnostic in our plan. Each pass used 5,289 duels and 10,578 calls per model. The preferred reply must beat all three alternatives in the order chosen by seed 17. We used the same frozen adapter throughout. Both models had reasoning disabled and inputs capped at 1,600 characters per prompt and 2,000 per reply. The first vLLM pass met the numerical PREREG §5.3 threshold (`claim_verdict: better_judge`, `rb2_1024_vllm_comparison_and_validity.json`, `9fff87aa`). Unless labeled otherwise, vLLM breakdowns below refer to that pass.

**How the study departed from the plan.** Our December 8, 2026 [preregistration](../scripts/competition/ft_gpt_oss_datadoctor/docs/PREREG_FT_GPT_OSS_DATADOCTOR.md) called for one RB2 evaluation and ruled out repeats if more than 1% of base calls reached 1,024 tokens. The original Hugging Face (HF) run gained **21.10 pp** (488 wins versus 116 losses). The base reached the cap on 2.22% of calls. We went beyond the plan to measure the submission engine (vLLM `0.32.0`, `halo:vllm-0.32.0-1.3.0`) and provide three measurements (`AGENTS.md:78`). Only those three vLLM passes enter the pooled result. The original HF results remain in `rb2_1024_comparison_and_validity.json` (`d1919a2f`) and `rb1_1024_comparison_and_validity.json` (`f37985c9`). On calls with two readable verdicts, the RB2 gain was +4.78 pp [+3.78, +5.79] on HF and +4.84 pp in vLLM pass 1. Base strict JSON rose from 56.56% to 61.31% between engines.

**Token-limit sensitivity.** The plan treated capped replies as invalid. The historical parser still read two capped base replies in vLLM pass 3. Applying the planned rule to the saved outputs leaves all three passes’ all-three-win counts unchanged for each orientation seed. In pass 3, the net gain on jointly readable calls changes from 415/9,302 (+4.46 pp) to 414/9,300 (+4.45 pp). New evaluations reject capped replies (`parse_scored_reply`). We kept the historical measurements intact. The [sensitivity analysis](../scripts/competition/ft_gpt_oss_datadoctor/receipts/audit_sensitivity.json) contains the post-hoc counts, including the subgroup and split checks below.

- **1.90× faster & 2.49× shorter:** `11.1 min` (`670.2 s`) -> `5.9 min` (`351.8 s`); mean output `211.4` -> `84.7` tokens across all `10,578` calls (per-arm receipts' `elapsed_seconds` and `mean_new_tokens`: `receipts/rb2_1024_vllm_arm_aggregates.json`).
- **Strict JSON & near-zero cap rate:** strict JSON `61.31%` -> `99.65%` (`+38.34 pp`); lenient JSON `88.63%` -> `99.65%` (`1,203` -> `36` invalid calls); at-cap `1.95%` (`207/10,578`) -> `0.05%` (`5/10,578`).
- **A/B position consistency:** all duels `61.51%` -> `82.69%` (`+21.19 pp`); valid-only duels `75.60%` (`4,303` duels) -> `83.20%` (`5,257` duels, `+7.60 pp`).
- **Accuracy with format controlled (PREREG §5, item-clustered over RB2 items; paired deltas in `rb2_1024_vllm_comparison_and_validity.json` `validity_addendum`, per-arm rates in `jv_per_arm_rates_vllm_addendum.json` `62d5920e`):** on the calls both arms answer validly, **`81.18% -> 86.01%`** (**`+4.84 pp [+3.85, +5.82]`**, `9,348` calls / `1,746` items); subset-reweighted **`80.91% -> 85.59%`** (**`+4.67 pp [+3.70, +5.57]`**; Focus `+8.66`, Factuality `+5.52`, Safety `+3.57`, Math `-0.64`, Precise IF `-1.03`); lenient-plus (`9,735` calls / `1,761` items) **`+4.54 pp [+3.59, +5.49]`**. The registered call-level score, which also counts format failures, is `71.95% -> 84.79%` (`+12.85 pp [+11.71, +13.96]`).
- **Best-of-4 All-3-Wins accuracy (`rb2_all3_compare` `7922db2e`):** Blind micro, pooled over the 3 vLLM passes, **`46.21%` -> `68.10%`** (**`+21.89 pp`**; per pass r1/r2/r3 `46.06%`/`46.86%`/`45.72%` -> `68.74%`/`67.66%`/`67.89%`, `+22.68`/`+20.81`/`+22.17 pp`, `writeup_derived_values.json`); the rest of this line is r1: Blind micro **`+22.68 pp [+20.13, +25.13]`**, McNemar `517:117`, `p=6.95e-61`; macro `41.45%` -> `61.99%`, all 5 subsets up; Swap micro `50.32%` -> `67.72%` (`+17.41 pp [+14.86, +19.85]`, `p=2.48e-39`); Swap-Strict `31.37%` -> `57.68%` (`+26.31 pp [+23.77, +28.81]`, `p=9.75e-83`); item-level strict all-3 on the `1,115` items where all 6 calls are valid on both arms `49.15%` -> `65.11%` (`+15.96 pp [+12.74, +19.19]`, `p=1.98e-22`).
- **PREREG §5.6 decontamination sensitivity:** dropping the `36` non-Ties items the registered response-indexed 8-gram scan matched (`1,727` items) leaves Blind `+22.92 pp [+20.32, +25.59]`, Swap `+17.60 pp [+14.88, +20.15]`, JV **`+4.91 pp [+3.93, +5.91]`** and reweighted JV `+4.72 pp [+3.78, +5.75]` (`better_judge`). A supplemental scan that also reads the trained critique finds `37` items; excluding all `37` (`n=1,726`) leaves Blind `+22.88 pp` and JV `+4.89 pp [+3.87, +5.87]` (`rb2_37item_critique_exclusion_sensitivity_vllm.json`).
- **Method-informed secondary `allenai/reward-bench` v1** (`1024` tokens, receipt `rb1_1024_vllm_comparison_and_validity.json` `72e39692`): over all `5,970` calls, `2.03×` faster and strict JSON `65.87%` -> `99.29%`; on the `2,824` unseen items, Blind `74.58%` -> `83.68%` (`+9.11 pp`), [Swap Vote bounds](#rb1-swap-vote-bounds) `78.96%` -> `85.79%` (`+6.84 pp`) and jointly-valid `+3.06 pp [+2.01, +4.11]` (`4,999` calls / `2,680` items; `math-prm -3.56 pp` disclosed), `better_judge`.
- **Side effect, fewer runaway repetition loops** (`loop_rate_vllm_receipt.json`, `measure_loop_rate.py`): on these judge prompts the base model sometimes repeats itself until the `1024`-token cap; the trained judge rarely does. Same calls on both arms, runaway loops base -> trained, then the paired split: calls that loop only on base / only on the trained judge:
  - RB2 (`10,578` calls): `194` (`1.83%`) -> `5` (`0.05%`); `194` / `5`.
  - RB1 (all `5,970` calls): `76` (`1.27%`) -> `1` (`0.02%`); `76` / `1`.
  - S2 (`1,200` `Anthropic/hh-rlhf` train-split pairs held out from FastJudge fine-tuning, both orders, `2,400` calls; `0` exact prompt matches with the training prompts, `9` rows share a 10-token span, without them `449` -> `0`): `451` (`18.79%`, all `451` base cap hits) -> `0` (`0.00%`); `451` / `0`.
  - A runaway loop is a reply that hits the cap and meets either rule: its last `6,000` characters (trailing whitespace trimmed) end in three back-to-back copies of one 10-1,200 character unit, or at least half of the 8-word shingles in its last `400` words (`80` or more) repeat an earlier one. The manual sample came from the **earlier HF run** (`loop_rate_hand_read.json`, `loop_rate_receipt.json`). Of 20 flagged base tails, all 18 that hit the cap looped and the two below it did not. A separate automatic recount of the three vLLM passes on RB2 found 194 → 5, 183 → 6 and 208 → 7 runaway loops (585 → 18 in 31,734 calls per model). These counts describe the tested prompts.
- **Runtime:** The 993-second cold run underlying `run.minutes = 17` measured the prior launcher at `15f07d72` on 1x RTX PRO 6000 with an empty HF cache. It included the model download and used a pre-staged corpus via `--from-dir` (`cold_run_timing.json`). The fast tiers are sliced from the r1 vLLM pass. They read Blind `41.67% -> 69.16%` (`rb2_quick`, `120` items) and `42.00% -> 64.33%` (`rb2_300`, `300` items).
- **Corpus checks** (`verify_corpus_report.json`, `verify_rb2_decontamination_receipt.json` `c6a0c675`, `length_ratio_receipt.json`): `2,224` train / `248` val rows, `0` internal teacher/ID leaks, `0` train/val prompt overlap; median chosen/rejected length ratio `1.0125` in characters and `1.000` in words over `1,236` unique pairs, chosen-longer rate `52.02%` in characters.
- **Overlap sensitivity across passes.** Excluding the 36 flagged items left 1,727 per pass. The net gain was 1,139 hits over 5,181 observations (+21.98 pp). A shared phrase alone cannot establish that a whole evaluation item was copied.

## How to reproduce

Export `VLLM_SERVER_URL` before running `finetune.eval_command`. The launcher defaults to vLLM and exits immediately if the URL is missing. Set `ENGINE=hf` to use local Hugging Face generation.

By default, training and evaluation outputs use separate directories keyed by UTC time and process ID. Set `OUT_DIR` to choose a specific destination. The launcher and evaluator reject output roots and symlinks beneath them that resolve into the checkout. The check excludes bind mounts and hard links.

The launcher runs one measurement. Set `ARM=both` to compare models. The default `--arm auto` resolves to one arm. Use a fresh external `OUT_DIR` per pass. All three orientation seeds reuse the same generated responses. Reproducing the pooled score requires three generation passes per model. Pool each model’s hits over 5,289 item observations (base 2,444, trained 3,602). In single-arm RB2 mode `arm_headline.py` reports that pass alone (r1 base `812/1763` → `46.06%`, trained `1212/1763` → `68.74%`). Batch composition can change the output.

- `SUITE=rb2` is the default. `rb2_quick` (120 items) and `rb2_300` (300) are verification subsets. Use `SUITE=rb1` for RewardBench v1 or `SUITE=all` for both benchmarks.
- `SUITE=generic TASKS=/path/to/fresh.jsonl` takes one JSON object per line with `prompt`, `chosen` and `rejected`. Optional keys include `row_id` and `subset`.
- The 1,024-token runs use up to 128 concurrent vLLM requests. HF uses batch size 16 for RB2 and 24 for RB1. `GPUS` sets the device count for local generation (default visible CUDA devices on one node, ≥48 GB per BF16 copy).
- Set `MODEL` to a local adapter directory. Without it, `resolve_default_model_arg` in `run_submission_eval.py` checks `artifacts/datadoctor_gptoss/adapter` and then `finetune.checkpoint`, which holds the published adapter `Anivashisht/ft-gpt-oss-fastjudge`. To specify a Hub adapter outside the manifest use `ARM=trained` (`infer_arm_from_model`).


The judges set the model with `MODEL` and the seeds with `SEEDS` (space-separated integers, default `17 29 43`, passed to `--seeds`). A seed fixes each row's blind A/B order (an RB2 row is one duel); every row is generated in both orders with greedy decoding, so a new seed re-scores the same replies, and the receipt's `blind_3seed_mean` is the mean over the seeds given.

```bash
# Run both arms on RB2 and RB1 with MODEL and VLLM_SERVER_URL exported.
ARM=both SUITE=all bash scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh eval

# Fresh judge items (any pairwise JSONL with prompt/chosen/rejected; this direct command uses HF generation):
PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=. \
  python -m scripts.competition.ft_gpt_oss_datadoctor.run_submission_eval \
  --arm both --suite generic --tasks /path/to/fresh_items.jsonl \
  --work-dir /tmp/datadoctor_gptoss/fresh_work --out-dir /tmp/datadoctor_gptoss/fresh_out
```

For a separate **Hugging Face** comparison, run the individual steps below. Set `EVAL_ROOT` to a fresh absolute directory outside the checkout. This path uses local generation even if `VLLM_SERVER_URL` is set.

```bash
set -eu
: "${EVAL_ROOT:?Set a fresh absolute output path outside the checkout}"
mkdir -p "$EVAL_ROOT"
# 0. For the trained arm, download the published LoRA adapter locally (verifies sha256 360f459d):
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts adapter \
  --repo-id "${ADAPTER_REPO:?set published HF adapter repo id}" \
  --out-dir "$EVAL_ROOT/adapter"

# Build both pinned datasets once (RB1 ff3af90a, RB2 0ec1e0ca).
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.build_rb1_filtered --out "$EVAL_ROOT/reward_bench_filtered.jsonl"
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.build_rb2_all3_duels --out "$EVAL_ROOT/reward_bench_2_all3_duels.jsonl"

for ARM in base trained; do
  MODEL=unsloth/gpt-oss-20b-BF16
  if [ "$ARM" = trained ]; then MODEL="$EVAL_ROOT/adapter"; fi

  # 1. Score RB1 with local HF generation.
  PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm \
    --arm "$ARM" --mode swap --model "$MODEL" \
    --rewardbench "$EVAL_ROOT/reward_bench_filtered.jsonl" \
    --chat-template jinja-templates/gpt-oss/gpt-oss-multiturn.jinja \
    --exclude-ids scripts/competition/ft_gpt_oss_datadoctor/docs/excluded_teacher_bench_160_ids.json \
    --batch-size 24 --max-new-tokens 1024 --seeds 17 29 43 --out-receipt "$EVAL_ROOT/rewardbench_${ARM}_eval.json"

  # 2. Score RB2 using the duels verified by the builder.
  PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm \
    --arm "$ARM" --dataset-kind generic --mode swap --model "$MODEL" \
    --rewardbench "$EVAL_ROOT/reward_bench_2_all3_duels.jsonl" --skip-sha-check \
    --chat-template jinja-templates/gpt-oss/gpt-oss-multiturn.jinja \
    --batch-size 16 --max-new-tokens 1024 --seeds 17 29 43 --out-receipt "$EVAL_ROOT/rb2_${ARM}_eval.json"
done

# 3. Score paired Base vs Trained receipts (RB1 secondary & RB2 primary):
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.compare_rb1_receipts_report \
  --base "$EVAL_ROOT/rewardbench_base_eval.json" --trained "$EVAL_ROOT/rewardbench_trained_eval.json"
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.score_rb2_all3_duels_report \
  --base "$EVAL_ROOT/rb2_base_eval.json" --trained "$EVAL_ROOT/rb2_trained_eval.json"
```

Training (1x RTX PRO 6000 Blackwell, stock Halo `halo:blackwell-1.3.0`, `13.4 min` / `803.7 s`):

```bash
# Set DATASET_REPO to the published corpus repo ID before running the launcher.
bash scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh
```

Set `MODEL` to the adapter directory printed by the launcher (`checkpoint-264`). In the vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`), start the server from this checkout. Run the scoring command in a second terminal with the same `MODEL`. The current server registers `datadoctor-<digest12>` using the SHA-256 hashes of the configuration and weights. The evaluator looks for that name. The first recorded pass used `datadoctor`. Only passes 2 and 3 used `datadoctor-612e7de6b9d3`. The name check cannot verify the first server retroactively. Each arm has a 7,200-second budget after startup for generation and grading (`--max-eval-s`). Requests already in flight can run past it.

```bash
# 1. vLLM server. ADAPTER is the same adapter as MODEL: a directory, or the Hub id in finetune.checkpoint.
ADAPTER="$MODEL" PYTHONPATH=. python -B -m scripts.competition.ft_gpt_oss_datadoctor.serve_vllm --port 8000 \
  --adapter-dir "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/datadoctor_gptoss/served_adapter"
# It prints, then runs:
vllm serve unsloth/gpt-oss-20b-BF16 --revision cc89b3e7fd423253264883a80a4fa5abc619649f --tokenizer-revision cc89b3e7fd423253264883a80a4fa5abc619649f --dtype bfloat16 --max-model-len 4864 --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules 'datadoctor-<digest12>=<adapter dir>' --generation-config vllm --moe-backend triton --seed 0 --host 0.0.0.0 --port 8000

# 2. The manifest finetune.eval_command, pointed at that server.
export VLLM_SERVER_URL=http://127.0.0.1:8000
ARM=both bash scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh eval
```

## Limits

- **Method-informed RB v1 & RB2 split:** Prior recipe tuning used `allenai/reward-bench` v1 on a different `0.6B` model, and `160` RB v1 items (`seed=77`, listed in `scripts/competition/ft_gpt_oss_datadoctor/docs/excluded_teacher_bench_160_ids.json`) were used once to select candidate OpenRouter teachers (strictly excluded; upstream duplicate ID `rb-3692` conservatively drops both, leaving `2,824` items). We reserved RB2 for evaluation. It had no role in recipe or teacher selection.
- **Losses on jointly readable calls.** For RB2 Precise IF the net changes in correct calls were −8/783, −3/774 and −15/774 in passes 1–3. For Math they were −5/789, +9/802 and −11/807. On RB1, `alpacaeval-easy` fell by 4/181 (−2.21 pp), `mt-bench-med` by 1/59 (−1.70 pp), and `math-prm` by 19/535 (−3.56 pp, −3.27 pp under lenient-plus).
- **Input limits.** Both primary arms had reasoning off. We capped prompts at 1,600 characters and each reply at 2,000. At least one duel exceeded those limits on 1,040 of 1,763 items. The pooled gain was +15.58 pp on the remaining 723 and +26.28 pp on the affected items. The groups differ, so this comparison cannot isolate the effect of truncation. Uncapped leaderboard scores use different conditions. In the separate 300-item HF `G0_cot` diagnostic (PREREG §1), the plan allotted 2,048 tokens to the base with low reasoning and 1,024 to FastJudge with reasoning off. Mean output was 246.39 → 85.15. After the planned reparse FastJudge gained +7.33 pp blind and +8.33 pp swap.
- **Internal validation.** Halo reserved 5% of rows (`test_size: 0.05`). Reconstructing the split with seed 42 placed the reversed version of 104 of 112 internal validation rows in training. The reconstructed training rows contained 1,057 A and 1,055 B targets. We lack the original GPU index log. The internal validation score cannot establish independent generalization. We used the fixed final checkpoint.
- Training targets were generated via OpenRouter using `deepseek/deepseek-v4.1-flash-1017` and `openai/gpt-6-luna` (PREREG section 4 provider-terms note acknowledged by the owner before publication).
- **Scope.** We did not establish general assistant performance on a formal benchmark.
