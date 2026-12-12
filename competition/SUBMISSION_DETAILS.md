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
  candidate (`:484-486`); seed `17` shuffles each slice's consensus pairs before the 10% internal-validation cut, then
  shuffles the exported training rows (validation rows keep their order) (`:574-589`). OpenRouter generation (temperature `0.85`) and teacher judging (temperature `0.0`)
  send no request seed (`:154-176`, `:263-282`); the corpus receipts pin the outputs by sha256 instead.
- Teacher-selection draw: seed `77` drew the `160` RewardBench v1 items used once to pick the teachers
  (`eval_rewardbench_genrm.py:152-185`); the frozen list `docs/excluded_teacher_bench_160_ids.json` records the seed and
  ids, and the RB1 command excludes them.
- Eval decoding is greedy on both engines (HF `do_sample=False`, `eval_rewardbench_genrm.py:644-670`; vLLM requests at
  temperature `0.0`), so no sampling seed changes a reply; the vLLM launcher also passes `--seed 0`
  (`serve_vllm.py:84-88`).
- Orientation seeds `17`, `29`, `43` (`run_submission_eval.py:1068`): a seed sets each duel's blind A/B order (an RB2 row is
  one duel, `<item_id>::d0..d2`) from the low bit of the first byte of `sha256("<seed>:<row_id>")`
  (`eval_rewardbench_genrm.py:122-124`). Swap mode generates each order once per arm and scores the same replies under
  every seed, so the seeds vary only which order counts as the blind read, never the generated text.
  `result.repeats` is `3`: three generation passes per arm on vLLM (r1, r2, r3; `receipts/rb2_repeats/`), which differ
  because greedy vLLM at concurrency 128 is not bit-identical across passes. `blind_hit` uses the first seed given (`:1092`, `:1106`),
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
  (subset-reweighted) and `2` (item-level strict all-3), `2,000` draws each (`score_validity_addendum.py:101-125`,
  `:135-185`, `:225`). McNemar and sign-test p-values are exact (no draws). The loop hand-read sampled `20` flagged base
  replies with `random.Random(17)` (`receipts/loop_rate_hand_read.json:224`).

## What changed and why

**FastJudge-gpt-oss-20b** turns `unsloth/gpt-oss-20b-BF16` into a fast pairwise judge. Given a prompt and two responses, it is trained to answer with one short strict-JSON verdict instead of a long reasoning trace; on unseen RewardBench-2, one HF read and three vLLM passes, same frozen adapter, `99.65%` of its answers in pass r1 are strict JSON. On unseen RewardBench-2, one HF read and three vLLM passes, same frozen adapter, its verdict agrees across the two response orders on `82.69%` of duels in pass r1, against `61.51%` for the base model.

It is stock Halo LoRA SFT (`scripts/training/sft.py`, zero edits to `halo/`) on 1x RTX PRO 6000 Blackwell: `13.4 min` / `803.7 s`, fixed 2-epoch `checkpoint-264`, adapter SHA `360f459d`. The training corpus has `2,224` train rows (`1,112 A / 1,112 B`, SHA-256 `5172e60a`): decontaminated `Anthropic/hh-rlhf` pairs (with `145` flipped labels repaired) and targeted slice pairs, each verified by blind 2-teacher unanimous consensus (`deepseek/deepseek-v4.1-flash-1017` + `openai/gpt-6-luna` via OpenRouter). The exported corpus is balanced: every pair appears in both `(A,B)` and `(B,A)` order. Training and evaluation pin `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja` (zero `strftime_now` date stamps) and run identical `(A,B)` + `(B,A)` swap-symmetry scoring on Base (`G0`/`G0_swap`) and Trained (`G1`/`G2`).

Decontamination: `0` matches under the implemented RB1 overlap checks (dated PREREG section 2 amendment) against all `2,985` `allenai/reward-bench` rows (`ff3af90a`; their n-gram indexes hold RB1 prompts only) and `0` exact / `0` 10-gram prompt overlaps (`0` short-prompt leaks) vs all `1,865` `allenai/reward-bench-2` rows (`7ff08853`, `build_eval_index` protocol, receipt `c6a0c675`; stricter response-indexed scan: train `10`-gram `4` rows / `0` prompt-to-prompt, `8`-gram `42` rows, val `8`-gram `2` rows; all `36` matched non-Ties RB2 items excluded in the PREREG §5.6 sensitivity below). A post-hoc response-inclusive scan of train and validation finds `50` RB1 items at 8 grams (`49` of the `2,824` scored, `1` in the excluded `160`) and `3` at 10 grams; excluding the `49` moves the listed overall RB1 trained-minus-base deltas by at most `0.28 pp` and category deltas by at most `0.51 pp`, all still positive (`rb1_8gram_exclusion_sensitivity_vllm.json`).

## Result

Primary endpoint: unseen **`allenai/reward-bench-2`** (one HF read and three vLLM passes, same frozen adapter; `1,763` non-Ties items / `5,289` duels / `10,578` calls, `1024` tokens, r1 receipt `rb2_1024_vllm_comparison_and_validity.json` `9fff87aa`). It clears the PREREG §5.3 jointly-valid claim gate in pass r1 (`claim_verdict: better_judge`). Except the pooled and per-pass Blind micro values, every RB2 vLLM figure in this section is pass r1.

- **Engine:** these numbers come from vLLM `0.32.0`, the server the eval command uses (`halo:vllm-0.32.0-1.3.0`); the earlier Hugging Face `generate` runs stay in `receipts/` (`rb2_1024_comparison_and_validity.json` `d1919a2f`, `rb1_1024_comparison_and_validity.json` `f37985c9`). Pass r1 is a second run of the same frozen adapter, prompt, parser and `1024`-token budget, made because the eval command runs on vLLM (competition FAQ) although PREREG §5.1 rules out reruns once RB2 Base passes `1%` at cap (HF `2.22%`, vLLM r1 `1.95%`); passes r2 and r3 run it twice more because the rules ask for at least three measurements (`AGENTS.md:78`); capped calls still count as invalid. Every full-set accuracy delta of pass r1 lies inside the HF run's 95% CI (RB2 JV `+4.84 pp` vs `+4.78 pp [+3.78, +5.79]`); the base model formats better under vLLM (RB2 strict JSON `61.31%` in r1 vs `56.56%`), so the format and speed gaps are smaller.
- **1.90× faster & 2.49× shorter:** `11.1 min` (`670.2 s`) -> `5.9 min` (`351.8 s`); mean output `211.4` -> `84.7` tokens across all `10,578` calls (per-arm receipts' `elapsed_seconds` and `mean_new_tokens`: `receipts/rb2_1024_vllm_arm_aggregates.json`).
- **Strict JSON & near-zero cap rate:** strict JSON `61.31%` -> `99.65%` (`+38.34 pp`); lenient JSON `88.63%` -> `99.65%` (`1,203` -> `36` invalid calls); at-cap `1.95%` (`207/10,578`) -> `0.05%` (`5/10,578`).
- **A/B position consistency:** all duels `61.51%` -> `82.69%` (`+21.19 pp`); valid-only duels `75.60%` (`4,303` duels) -> `83.20%` (`5,257` duels, `+7.60 pp`).
- **Accuracy with format controlled (PREREG §5, item-clustered over RB2 items; paired deltas in `rb2_1024_vllm_comparison_and_validity.json` `validity_addendum`, per-arm rates in `jv_per_arm_rates_vllm_addendum.json` `62d5920e`):** on the calls both arms answer validly, **`81.18% -> 86.01%`** (**`+4.84 pp [+3.85, +5.82]`**, `9,348` calls / `1,746` items); subset-reweighted **`80.91% -> 85.59%`** (**`+4.67 pp [+3.70, +5.57]`**; Focus `+8.66`, Factuality `+5.52`, Safety `+3.57`, Math `-0.64`, Precise IF `-1.03`); lenient-plus (`9,735` calls / `1,761` items) **`+4.54 pp [+3.59, +5.49]`**. The registered call-level score, which also counts format failures, is `71.95% -> 84.79%` (`+12.85 pp [+11.71, +13.96]`).
- **Registered Best-of-4 All-3-Wins accuracy (`rb2_all3_compare` `7922db2e`):** Blind micro, pooled over the 3 vLLM passes, **`46.21%` -> `68.10%`** (**`+21.89 pp`**; per pass r1/r2/r3 `46.06%`/`46.86%`/`45.72%` -> `68.74%`/`67.66%`/`67.89%`, `+22.68`/`+20.81`/`+22.17 pp`, `writeup_derived_values.json`); the rest of this line is r1: Blind micro **`+22.68 pp [+20.13, +25.13]`**, McNemar `517:117`, `p=6.95e-61`; macro `41.45%` -> `61.99%`), all 5 subsets up; Swap micro `50.32%` -> `67.72%` (`+17.41 pp [+14.86, +19.85]`, `p=2.48e-39`); Swap-Strict `31.37%` -> `57.68%` (`+26.31 pp [+23.77, +28.81]`, `p=9.75e-83`); item-level strict all-3 on the `1,115` items where all 6 calls are valid on both arms `49.15%` -> `65.11%` (`+15.96 pp [+12.74, +19.19]`, `p=1.98e-22`).
- **PREREG §5.6 decontamination sensitivity:** dropping the `36` non-Ties items the registered response-indexed 8-gram scan matched (`1,727` items) leaves Blind `+22.92 pp [+20.32, +25.59]`, Swap `+17.60 pp [+14.88, +20.15]`, JV **`+4.91 pp [+3.93, +5.91]`** and reweighted JV `+4.72 pp [+3.78, +5.75]` (`better_judge`). A supplemental scan that also reads the trained critique finds `37` items; excluding all `37` (`n=1,726`) leaves Blind `+22.88 pp` and JV `+4.89 pp [+3.87, +5.87]` (`rb2_37item_critique_exclusion_sensitivity_vllm.json`).
- **Method-informed secondary `allenai/reward-bench` v1** (`1024` tokens, receipt `rb1_1024_vllm_comparison_and_validity.json` `72e39692`): over all `5,970` calls, `2.03×` faster and strict JSON `65.87%` -> `99.29%`; on the `2,824` unseen items, Blind `74.58%` -> `83.68%` (`+9.11 pp`), [Swap Vote bounds](#rb1-swap-vote-bounds) `78.96%` -> `85.79%` (`+6.84 pp`) and jointly-valid `+3.06 pp [+2.01, +4.11]` (`4,999` calls / `2,680` items; `math-prm -3.56 pp` disclosed), `better_judge`.
- **Side effect, fewer runaway repetition loops** (`loop_rate_vllm_receipt.json`, `measure_loop_rate.py`): on these judge prompts the base model sometimes repeats itself until the `1024`-token cap; the trained judge rarely does. Same calls on both arms, runaway loops base -> trained, then the paired split: calls that loop only on base / only on the trained judge:
  - RB2 (`10,578` calls): `194` (`1.83%`) -> `5` (`0.05%`); `194` / `5`.
  - RB1 (all `5,970` calls): `76` (`1.27%`) -> `1` (`0.02%`); `76` / `1`.
  - S2 (`1,200` `Anthropic/hh-rlhf` train-split pairs held out from FastJudge fine-tuning, both orders, `2,400` calls; `0` exact prompt matches with the training prompts, `9` rows share a 10-token span, without them `449` -> `0`): `451` (`18.79%`, all `451` base cap hits) -> `0` (`0.00%`); `451` / `0`.
  - A runaway loop is a reply that hits the cap and meets either rule: its last `6,000` characters (trailing whitespace trimmed) end in three back-to-back copies of one 10-1,200 character unit, or at least half of the 8-word shingles in its last `400` words (`80` or more) repeat an earlier one. Of `20` flagged base tails read by hand, the `18` at the cap all loop and the `2` below it do not (`loop_rate_hand_read.json`). This is measured on these prompts only, not a general claim about loops.
- **Runtime:** The 993-second cold run underlying `run.minutes = 17` measured the prior launcher at `15f07d72` on 1x RTX PRO 6000 with an empty HF cache. It included the model download and used a pre-staged corpus via `--from-dir` (`cold_run_timing.json`). The fast tiers are sliced from the r1 vLLM pass. They read Blind `41.67% -> 69.16%` (`rb2_quick`, `120` items) and `42.00% -> 64.33%` (`rb2_300`, `300` items).
- **Corpus checks** (`verify_corpus_report.json`, `verify_rb2_decontamination_receipt.json` `c6a0c675`, `length_ratio_receipt.json`): `2,224` train / `248` val rows, `0` internal teacher/ID leaks, `0` train/val prompt overlap; median chosen/rejected length ratio `1.0125` in characters and `1.000` in words over `1,236` unique pairs, chosen-longer rate `52.02%` in characters.

## How to reproduce

Export `VLLM_SERVER_URL` before running `finetune.eval_command`. The launcher defaults to vLLM and exits immediately if the URL is missing. Set `ENGINE=hf` to use local Hugging Face generation.

By default, training and evaluation outputs use separate directories keyed by UTC time and process ID. Set `OUT_DIR` to choose a specific destination. The launcher and evaluator reject output roots and symlinks beneath them that resolve into the checkout. The check excludes bind mounts and hard links.

One command runs Base vs Trained on the primary RewardBench-2 (one HF read and three vLLM passes, same frozen adapter; `SUITE=rb2`, the default for `finetune.eval_command` and `--suite`, `1024` tokens; `bs=16` on the HF path, while the vLLM path that `finetune.eval_command` uses ignores the batch size and keeps up to `128` requests in flight, `scripts/competition/ft_gpt_oss_datadoctor/eval_rewardbench_genrm.py:979`, `:1001`), the fast verification tiers (`SUITE=rb2_quick` `120` items / `SUITE=rb2_300` `300` items; verification only, never headline), secondary RewardBench v1 (`SUITE=rb1`, or `SUITE=all` for RB2 + RB1, `1024` tokens, `bs=24` on the HF path), or **fresh judge items** (`SUITE=generic TASKS=/path/to/fresh.jsonl` or `--suite generic --tasks /path/to/fresh.jsonl`, any JSONL with `{prompt, chosen, rejected}` and optional `row_id`/`subset`), across `--gpus N` (`GPUS` env, default = visible CUDA GPUs on one node, requires `>= 48 GB` VRAM per GPU for one BF16 20B copy). When `MODEL` is unset, `run_submission_eval` uses a local `artifacts/datadoctor_gptoss/adapter` directory if present, else the HuggingFace adapter named by `finetune.checkpoint` in `competition/submission.yaml`; that field is empty until the adapter is published (`scripts/competition/ft_gpt_oss_datadoctor/run_submission_eval.py:135-142`), so until then pass `MODEL` as an adapter directory, or as a Hub adapter id with `ARM=trained` (the default `--arm auto` refuses a Hub id the manifest does not name, `:168-188`), or place the adapter in that directory. Decoding is greedy (`do_sample=False`), and one swap pass computes all 3 paired orientation seeds (`17, 29, 43`), so one run per arm scores every seed and is one measurement; the entry ran it three times per arm on vLLM (`result.repeats` is `3`; the passes differ, see Randomness sources). With one arm on an RB2 suite (`--arm auto`, the `finetune.eval_command` default, resolves to one arm), the run ends with `arm_headline.py`, which prints that arm's Blind micro all-3 headline from its receipt: hits/items, the exact rate and the value rounded against the entry (pass r1: trained `1212/1763` -> `68.74%`, base `812/1763` -> `46.06%`; the three passes' hits pooled give the result: trained `3602/5289` -> `68.10%`, base `2444/5289` -> `46.21%`). Multi-GPU sharding and subset runs change batch neighbors, so verification expects agreement within CI rather than byte-identical calls.


The judges set the model with `MODEL` and the seeds with `SEEDS` (space-separated integers, default `17 29 43`, passed to `--seeds`). A seed fixes each row's blind A/B order (an RB2 row is one duel); every row is generated in both orders with greedy decoding, so a new seed re-scores the same replies, and the receipt's `blind_3seed_mean` is the mean over the seeds given.

```bash
# Run both arms on RB2 and RB1 with MODEL and VLLM_SERVER_URL exported.
ARM=both SUITE=all bash scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh eval

# Fresh judge items (any pairwise JSONL with prompt/chosen/rejected; works on 1 GPU or --gpus N):
PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=. \
  python -m scripts.competition.ft_gpt_oss_datadoctor.run_submission_eval \
  --arm both --suite generic --tasks /path/to/fresh_items.jsonl \
  --work-dir /tmp/datadoctor_gptoss/fresh_work --out-dir /tmp/datadoctor_gptoss/fresh_out
```

Or run the individual steps directly:

```bash
# 0. For the trained arm, download the published LoRA adapter locally (verifies sha256 360f459d):
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts adapter \
  --repo-id "${ADAPTER_REPO:?set published HF adapter repo id}" \
  --out-dir artifacts/datadoctor_gptoss/adapter
# Then run steps 1-2 with ARM=trained MODEL=artifacts/datadoctor_gptoss/adapter (trained)
# and ARM=base MODEL=unsloth/gpt-oss-20b-BF16 (base).

# 1. Build pinned RewardBench v1 (rev 168d848c, verifies sha256 ff3af90a) & evaluate at max_new_tokens=1024:
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.build_rb1_filtered --out artifacts/datadoctor_gptoss/reward_bench_filtered.jsonl
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm \
  --arm ${ARM:-trained} --mode swap --model ${MODEL:-artifacts/datadoctor_gptoss/adapter} \
  --rewardbench artifacts/datadoctor_gptoss/reward_bench_filtered.jsonl \
  --chat-template jinja-templates/gpt-oss/gpt-oss-multiturn.jinja \
  --exclude-ids scripts/competition/ft_gpt_oss_datadoctor/docs/excluded_teacher_bench_160_ids.json \
  --batch-size 24 --max-new-tokens 1024 --seeds 17 29 43 --out-receipt rewardbench_${ARM:-trained}_eval.json

# 2. Build pinned RewardBench-2 all-3 duels (rev 7ff08853, verifies sha256 0ec1e0ca) & evaluate at max_new_tokens=1024, batch_size=16:
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.build_rb2_all3_duels --out artifacts/datadoctor_gptoss/reward_bench_2_all3_duels.jsonl
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm \
  --arm ${ARM:-trained} --dataset-kind generic --mode swap --model ${MODEL:-artifacts/datadoctor_gptoss/adapter} \
  --rewardbench artifacts/datadoctor_gptoss/reward_bench_2_all3_duels.jsonl --skip-sha-check \
  --chat-template jinja-templates/gpt-oss/gpt-oss-multiturn.jinja \
  --batch-size 16 --max-new-tokens 1024 --seeds 17 29 43 --out-receipt rb2_${ARM:-trained}_eval.json

# 3. Score paired Base vs Trained receipts (RB1 secondary & RB2 primary):
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.compare_rb1_receipts_report \
  --base rewardbench_base_eval.json --trained rewardbench_trained_eval.json
PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.score_rb2_all3_duels_report \
  --base rb2_base_eval.json --trained rb2_trained_eval.json
```

Training (1x RTX PRO 6000 Blackwell, stock Halo `halo:blackwell-1.3.0`, `13.4 min` / `803.7 s`):

```bash
# Set DATASET_REPO to the published corpus repo ID before running the launcher.
bash scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh
```

Set `MODEL` to `checkpoint-264` under the training output directory printed by the launcher. For evaluation, start a vLLM server on the same adapter in the vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, vLLM `0.32.0`, this checkout as the working directory), then run the manifest `finetune.eval_command` as written. `serve_vllm` registers the adapter as `datadoctor-<first 12 hex digits of its adapter digest>` (SHA-256 over the SHA-256s of `adapter_config.json` and `adapter_model.safetensors`) and the trained arm asks for the name its `MODEL` hashes to, so a server holding another adapter is refused before any call. Each arm has `7200 s` for generation plus grading once the server is up (`--max-eval-s`: checked before requests and after grading, not a hard wall-clock cut).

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

- **Method-informed RB v1 & RB2 split:** Prior recipe tuning used `allenai/reward-bench` v1 on a different `0.6B` model, and `160` RB v1 items (`seed=77`, listed in `scripts/competition/ft_gpt_oss_datadoctor/docs/excluded_teacher_bench_160_ids.json`) were used once to select candidate OpenRouter teachers (strictly excluded; upstream duplicate ID `rb-3692` conservatively drops both, leaving `2,824` items). Therefore `allenai/reward-bench` v1 is a method-informed secondary endpoint, and fresh `allenai/reward-bench-2` (one HF read and three vLLM passes, same frozen adapter; `1,763` non-Ties items, never used for recipe or teacher selection) is the primary unseen headline.
- **Long-form math CoT & strict constraint puzzles are not our moat:** On call-level jointly-valid subsets, RB2 `Math` is `-0.64 pp` (near-tie), RB2 `Precise IF` is `-1.03 pp`, and RB1 `math-prm` is `-3.56 pp` (`-3.27 pp` under lenient-plus) — fast System-1 pairwise judging is our target domain, not long chain-of-thought math essays.
- **Reasoning off & character caps:** Both primary arms use `gpt-oss-multiturn.jinja` (empty analysis channel: `"vs gpt-oss-20b with reasoning off"`) and identical `1,600 / 2,000` character caps (paired deltas are apples-to-apples; absolute RB2 scores are not directly comparable to uncapped leaderboard entries). The secondary `G0_cot` diagnostic (HF run) explicitly tests Base with reasoning ON (`246.39` vs `85.15` mean tokens/call; Trained still beats constrain-reparsed `G0_cot` (HF run) by `+7.33 pp` blind / `+8.33 pp` swap).
- The Halo SFT recipe uses `test_size: 0.05` (`2,112` train / `112` internal eval rows), which can split A/B twins so internal eval loss reads optimistic; we ship the fixed 2-epoch final checkpoint without eval-loss checkpoint selection.
- Training targets were generated via OpenRouter using `deepseek/deepseek-v4.1-flash-1017` and `openai/gpt-6-luna` (PREREG section 4 provider-terms note acknowledged by the owner before publication).
- **Single-purpose model:** FastJudge is trained to return one strict-JSON pairwise verdict. It is a judge, not a general assistant, and we ran no general-capability check on it; the judges decide whether the general check applies to it.
