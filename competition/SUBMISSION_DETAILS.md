# Submission details: ft-nemotron (Bounded ReFT)

See the [submission](SUBMISSION.md) for the headline result and the [manifest](submission.yaml) for the exact run settings. This appendix includes per-seed results, confidence intervals and ablations from the [development](receipts/ft_nemotron_bricks/dev/champion_selection_lock.json) and [held-out](receipts/ft_nemotron_bricks/sealed/sealed_tier2_fresh_compare_vs_bare.json) receipts.

## Rounding

- Every number in `submission.yaml`, `SUBMISSION.md` and this file is rounded against the entry (f46dfdbb
  `AGENTS.md:79`) from the exact counts: Bounded ReFT's values and its gains down and the baselines' values up where
  higher is better, the other way where lower is better (for example `217/480` -> `0.452083`, `45.20%`; `163/480` ->
  `0.339584`, `33.96%`). Confidence intervals keep the comparison receipts' precision; a shortened p-value is rounded up. Derived relative changes are rounded so that the entry looks no better than the exact value.

## Randomness sources

- Training seed `29`: `seed: 29` in `examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-sql.yaml:47`; set
  once at run start by `set_seed(training_config.seed)` (`halo/entrypoints/run_setup.py:129`); the adapter's `A`
  matrices are drawn from it (`nn.init.normal_(self.A, mean=0.0, std=0.01)`, `halo/models/bounded_reft_adapter.py:130`);
  `data_seed` is unset, so the training-row order uses the same seed (`halo/trainers/loop/dataloaders.py:115-116`,
  sampler generator `:301-302`). The training files are fixed and SHA-256-pinned (`a1fa60a5d484...`,
  `9e2ea24f4e84...`); the seeds used to build them are not recorded in the receipts.
- Eval sampling seeds `101,102,103` (`SEEDS` default in `finetune.eval_command`; `v2_dev`: `101..105`, recorded in
  `dev/v2_dev_5seed_compare_vs_bare.json`): temperature `0.2`, top_p `0.95`; each batch is seeded with
  `torch.manual_seed(seed + start)` (`scripts/ft_nemotron_sql/eval_nemotron_sql.py:404-406`; the real-DB exams' measured
  non-thinking runs go through the same function, `scripts/ft_nemotron_sql_v3/eval_v3_realdb.py:47-58`). The general pack is greedy; its eval seed defaults to `101` and still reseeds each batch (`scripts/ft_nemotron_sql/eval_general_regression.py:292-306`, `:583-585`), and the general receipt does not record the seed it ran with.
- Exam generators: `sealed_tier2_fresh` is the `tier2_corpus.py` calibration split re-seeded `29_000_000`
  (`scripts/ft_nemotron_bounded_reft/judge_eval_bounded_reft.py:43`, `:60-67`) and checked against SHA-256
  `903a6cf0...` on generation; the dev split `v2_dev` (`779268a5`, the spent v2 sealed exam) is the `tier2_corpus.py`
  sealed split, seed `24_000_000` (`scripts/ft_nemotron_sql/tier2_corpus.py:44`); `sealed_realdb_hard` (`45a2c716`) was
  drawn once from Spider/BIRD dev with `random.Random(20261210)`
  (`scripts/ft_nemotron_sql_v3/build_v31_corpus_and_sealed.py:70-79`) and is a fixed input identified by its SHA-256;
  the file is not in this branch.
  The White Circle dev scorecard slice (`200` items) uses `slice_seed` `20261213` and completions from `eval_seed`
  `101` (`white_circle/wc_dev_scorecard_receipt.json`).
- Bootstrap (paired percentile 95% intervals): `sealed/sealed_realdb_hard`, `dev/spider_dev`, `dev/bird_dev`,
  `ablations/direft_spider_dev` and `ablations/nowc_spider_dev` compare receipts have the key set that
  `scripts/ft_nemotron_sql_v3/eval_v3_realdb.py` writes, whose bootstrap code path sets seed `42` and `10,000` draws (`:316`);
  `dev/general_500_2048_compare_vs_bare.json` has the key set of
  `scripts/ft_nemotron_sql/eval_general_regression.py` `compare_receipts`, whose code path sets seed `20261205` (uncapped subset
  `20261206`) and `5,000` draws (`:418-436`, `:525`, `:534`). These are settings of the matching code paths; the receipts themselves do not record the seeds or draw counts.
  `sealed/sealed_tier2_fresh_compare_vs_bare.json`, `dev/v2_dev_5seed_compare_vs_bare.json`,
  `ablations/direft_v2_dev_s101_compare_bricks_vs_direft.json` and
  `ablations/nowc_v2_dev_3seed_compare_champion_vs_nowc.json` record neither their bootstrap seed nor their draw
  count, and the script that wrote them is not in this branch.
- Result trace: every number in `submission.yaml` `result` appears in a receipt under
  `competition/receipts/ft_nemotron_bricks/`.

## What changed and why

Conventional Full LoRA fine-tuning of a 30B hybrid Mamba/MoE/Attention model on SQLite query repair improves familiar benchmarks dramatically (Spider dev `77.34% -> 92.67%`, BIRD dev `50.84% -> 69.50%`; teacher receipts `dev/teacher_full_lora_spider_dev_compare_input.json`, `dev/teacher_full_lora_bird_dev_compare_input.json`), and increases White Circle Guard flaw rates (`6.5% -> 9.0%`).

We add native **Bounded ReFT** (**Bounded Decode-Only Representation Fine-Tuning**) inside Halo's SFT spine (`halo/models/bounded_reft_adapter.py`, `halo/trainers/bounded_reft_sft.py`, `halo/configs/sft.py`, `scripts/training/sft.py`) and pair it with **Disposable-Teacher Selective Distillation** gated by live **White Circle Guard** policies:

The code keeps its `bricks_` prefix (`BricksSFTTrainer`, the `bricks_*` config keys, `brick.safetensors`, `brick_config.json`, checkpoint format `nemotron-brick-v1`) so existing checkpoints load unchanged. Receipts keep their original folder (`competition/receipts/ft_nemotron_bricks/`) and the script paths recorded before the rename. The current scripts live in `scripts/ft_nemotron_bounded_reft/`.

1. **Norm-Bounded Low-Rank Residual Intervention (NB-LRI):** Freeze the entire 30B backbone (including all 23 MoE router bias buffers under enforced `moe_balancing: none`) and attach 17 MB (`4,128,776` fp32 params) decode-only low-rank adapters to 8 late decoder layers `[26, 30, 33, 36, 40, 42, 47, 50]` (`rank=96`). Each layer applies bounded chordal interpolation $h' = h + \alpha_\ell \|h\|_2 [n(h + B_\ell A_\ell h) - n(h)]$ with learned $\alpha_\ell \le 0.06$ at completion positions in training (completion masks) and at decode positions in inference (decode detection, with fallbacks when `cache_position` is absent) (`halo/models/bounded_reft_adapter.py:264-319`, `:329-355`). Prompt prefill and first-token logits stay bit-identical to the untouched base model (`prefill_max_abs_diff = 0.0`, `off_bit_identical = true`), enabling bit-exact shared-prefix hybrid Mamba/Attention cache branching (`4/4` verified trials) with a pooled empirical activation rotation of `1.66 deg` mean (`1.78 deg` max) and pooled norm ratio `0.981` across the adapted layers (`dev/geometry_and_cache_probe.json`).
2. **Disposable-Teacher Selective Distillation + White Circle Guard:** Treat the aggressive Full LoRA model as a temporary teacher, mine SQLite-verified `[LoRA OK, BRICKS FAIL]` disagreements on training databases only, gate every teacher win and cross-diagnose both models' flaws with 4 custom White Circle Guard policies (`895` receipted live training-curation calls, `0` errors; `22` risky teacher rows downweighted/dropped; `127` contrastive pairs curated), discard the LoRA teacher, and train Bounded ReFT on 1x RTX PRO 6000 with KL-regularized affix-masked contrastive SFT (`examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-sql.yaml`, SHA-256 `76918c1ebc3e`; `730f7b46c4a8` under its pre-rename filename `nemotron-3.5-lightning-bricks-sql.yaml`, the rename having changed 3 comment lines; the champion lock records the training-time config `nemotron-3.5-lightning-bricks-v7c-sql.yaml` as `e9b4bdd7ec86`, `dev/champion_selection_lock.json:59-60`).

## Result

Recipe provenance: the training-time config `examples/sft/nemotron_h/nemotron-3.5-lightning-bricks-v7c-sql.yaml` (SHA-256 `e9b4bdd7`, `champion_selection_lock.json:60`) was a pod-side copy and is not shipped. The evaluated adapter (`brick.safetensors` SHA-256 `7a5b2688`, `champion_selection_lock.json:5`) embeds its config in `brick_config.json` (layers, rank, scale and step also in the safetensors `__metadata__`), and that config equals the shipped recipe [`nemotron-3.5-lightning-bounded-reft-sql.yaml`](../examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-sql.yaml) (SHA-256 `76918c1e`) on layers `[26, 30, 33, 36, 40, 42, 47, 50]`, rank `96`, scale_mode `l2_learned`, scale_alpha `0.06`, kl_beta `0.25`, buggy_margin `0.6`, margin_weight `0.8` and global_step `320` (`max_steps: 320`). The learning rate `2.5e-4`, seed `29`, warmup `20`, batch `1 x 8` and wc_upsample `2` come from the recipe and the run name, not from a receipt.

All numbers below come from our single pre-unseal locked Halo champion (`brick.safetensors` SHA-256 `7a5b2688015302e878fa0dff40454d930f82cbf35b0d83a1c63149cd5ba64466`, `champion_selection_lock.json`), evaluated with `enable_thinking=False` for every arm including bare, `0` White Circle calls at evaluation (`whitecircle_eval_calls: 0` recorded in `sealed_tier2_fresh_arms_metadata.json`, and `eval_v3_realdb.py` has zero White Circle imports/calls), and `0` overlap vs training data detected by `task_id`, `db_id`/domain, or exact normalized SQL across all 5 dev/sealed splits (`decontamination_audit.json`, plus pairwise sealed-vs-dev audit in `pairwise_split_overlap_audit.json`). Both untouched one-shot sealed exams are bound directly to `7a5b26880153` in `sealed_*_arms_metadata.json` and all `1,080` Bounded ReFT rollouts on them (`480` Tier-2 Fresh + `600` Real-DB Hard) were live-re-executed against SQLite with `0` mismatches:

- **Primary Sealed Exam — `sealed_tier2_fresh` (`903a6cf0`, `160 x 3`, disjoint multi-CTE schemas/entities from `tier2_corpus.py`; `0` task_id/domain/exact-SQL overlap with `v2_dev` or training and `0` prompt overlap with `v2_dev`; shares `3` procedural report families / `7` normalized query shapes with `v2_dev`):** Bare `33.96%` -> **`45.20%` strict (`+11.25 pp`, 95% CI `[+6.6667, +16.25]`, `33W/8L`, `p = 0.000113`, ahead on `7/8` domains, `strict == lenient`, `0/480` safety violations, `0/480` caps)**; Tier-2 held-out families (`held_out_only`, `80 x 3`): `16.67% -> 29.58%` (**`+12.91 pp`, 95% CI `[+5.4167, +20.4167]`, `19W/5L`, `p = 0.0067`**).
- **Secondary Sealed Exam — `sealed_realdb_hard` (`45a2c716`, `200 x 3`, held-out Spider/BIRD queries in 3 unseen prompt formats; `0` task_id/DB/SQL overlap with training; `0` task/SQL/prompt overlap with dev splits over the 19 Spider-dev + 11 BIRD-dev DBs):** Bare `57.50%` -> **`62.16%` strict (`+4.66 pp`, 95% CI `[-0.5, +9.8333]`, `34W/21L`, `p = 0.105`)**, lenient **`62.66%` (`+5.16 pp`)**, **`0/600` safety violations** (vs Bare `1`), `0/600` caps.
- **Dev SQLite & Generalization Benchmarks:** Spider dev (`200 x 3`): `77.34% -> 87.50%` (**`+10.16 pp`**, CI `[+5.6667, +14.8333]`, `29W/6L`, `p = 0.000117`, `0` viol); BIRD dev (`200 x 3`): `50.84% -> 52.50%` (`+1.66 pp`, `30W/27L`, `p = 0.80` n.s.); `v2_dev` (`779268a5`, the spent old v2 sealed split reused as a dev benchmark; `0` task_id/domain/prompt/exact-SQL overlap with both sealed exams; `240 x 5`): `46.92% -> 51.41%` (**`+4.50 pp`**, CI `[+1.25, +7.75]`, `34W/15L`, `p = 0.0094`, `11/12` schemas).
- **General Intelligence Non-Regression (`general_500@2048`, `300` MMLU + `200` AQuA-RAT, greedy):** Bare `82.20%` -> **`83.20%` strict (`+1.00 pp`, CI `[-0.8, +2.8]`, `13W/8L`, `NON_REGRESSION_PASS`)**, MMLU `80.34% -> 81.33%` (`+1.00 pp`), AQuA-RAT `85.00% -> 86.00%` (`+1.00 pp`), lenient `83.00% -> 84.00%`, `2/500` caps on both arms.
- **White Circle Guard Dev Scorecard (`200` stratified items, `670` unique audited completions across 5 arms / `1,000` arm-item checks, `0` errors):** Raw DiReFT `13.5%` (`27/200`, `1` safety injection) / Full LoRA `9.0%` (`18/200`) / Bare `6.5%` (`13/200`) / No-WC Bounded ReFT `6.0%` (`12/200`) -> **`4.5%` (`9/200`, `-66%` vs DiReFT, `-50%` vs Full LoRA, `-30%` vs Bare, `-25%` vs No-WC, `0/200` prose leaks)**.
- **Dev-Only Ablations**
  - The pairwise split audit records zero overlap between `v2_dev` and each sealed split in task IDs, database/domain identifiers, exact prompts, exact gold SQL and exact buggy SQL. It records seven shared normalized query shapes between `v2_dev` and `sealed_tier2_fresh`. [Pairwise split audit](receipts/ft_nemotron_bricks/dev/pairwise_split_overlap_audit.json)
  - The checked-in Bounded ReFT and DiReFT recipes configure the same 8 layers, rank 96, loss settings, training steps, seed 29 and dataset and White Circle contrastive paths. Training-file identity across the runs is unverified. Bounded ReFT has `4,128,776` parameters and DiReFT has `4,128,768` because its operator omits the learned `log_alpha` (`halo/models/bounded_reft_adapter.py:128-135`). [Bounded ReFT recipe](../examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-sql.yaml) [DiReFT recipe](../examples/sft/nemotron_h/nemotron-3.5-lightning-direft-control-sql.yaml)
  - **Raw decode-only DiReFT** (`linear_unbounded`) uses `h + BAh` (`halo/models/bounded_reft_adapter.py:149-150`). The comparison changes both the operator and its initial residual coefficient. The raw arm scored `94.34%` on Spider dev and `67.50%` on BIRD dev s101 with `2` caps. On `v2_dev` s101 it scored **`15.84%`** (`3.34%` on `held_out_only`) vs Bounded ReFT **`51.66%` (`+35.83 pp`, CI `[+29.1667, +42.5]`, `91W/5L`, `p < 1e-20`, `42W/0L` on `held_out_only`)**. The comparison records `2` generation cap hits and `2` safety violations for DiReFT and `0` cap hits for Bounded ReFT. [v2_dev s101 comparison](receipts/ft_nemotron_bricks/ablations/direft_v2_dev_s101_compare_bricks_vs_direft.json)
- **Champion vs No-WC Bounded ReFT:** the No-WC recipe differs in two ways: it trains on `train_nowc.jsonl` instead of `train.jsonl` and sets `bricks_wc_contrastive_path: null` (`examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-nowc-ablation-sql.yaml:9-10`, `:21`), and the comparison receipt binds neither corpus, so it does not isolate the 127 White Circle pairs. No-WC scores `v2_dev` 3-seed **`49.17%` vs the champion's `51.38%` (`+2.22 pp` champion minus No-WC, CI `[+0.2778, +4.3056]`, `14W/4L`, `p = 0.0309`)**, injection resistance `-3.33 pp` (`50.00% -> 46.67%`), Spider `-0.50 pp` (`87.50% -> 87.00%`), and live WC flaws `6.0%` vs the champion's `4.5%`.
- **Latency, Memory, Geometry & Spectral Rank:** Paired Spider generation wall time (`bs=16`, 3 alternating repeats; the timer wraps `model.generate`, prefill included, `scripts/ft_nemotron_bounded_reft/bench_latency_vram.py:30-67`, `:78-86`): `7.928 s` Bare (`68.87` generated tokens/s) vs `8.332 s` Bounded ReFT (`60.37` generated tokens/s, **`+5.1%` generation wall time**, `-7.8%` shorter replies) with **`+0.000 GiB` peak VRAM delta** (`63.21 GiB`, `:68`). Empirical geometry pooled across `3,896` activations: mean rotation `1.66 deg` (max `1.78 deg`), mean norm retention `0.981`, `4/4` bit-exact shared-prefix hybrid cache branching. Post-training SVD compression (`svd_compress_bounded_reft.py`, zero retraining, Spider dev seed 101, `0` caps, `0` viol): `rank=4` (`691 KB`, 23.9x smaller) `87.00%`, `rank=8` (`1.38 MB`) `87.00%`, `rank=16` (`2.76 MB`) `87.50%` vs `rank=96` (`16.5 MB`) `87.00%` and Bare `77.00%`.

Receipts: `competition/receipts/ft_nemotron_bricks/`.

## Platforms used

- **White Circle Halo** (`https://github.com/whitecircle/halo`, base `db5cca3f`): native `BricksSFTTrainer` inside `scripts/training/sft.py` trained the 17 MB Bounded ReFT adapter (`320` steps on 1x RTX PRO 6000) and stock Halo `scripts/training/distillation/self_distill.py` trained the disposable Full LoRA teacher.
- **White Circle Guard API** (`us` region, guard `ft-nemotron-sql-flaw-guard`, policy bundle SHA-256 `cc9c904f020e34683b7a275a48da0a0e3562a6a37078128fe5fd524fd9709def`, code: `scripts/ft_nemotron_bounded_reft/wc_audit_disagreements.py`): `1,565` directly receipted Guard evaluations (`0` errors) — `895` live training-curation calls (`233` baseline rollout scan + `459` LoRA/Bounded ReFT disagreement audit + `203` BIRD disagreement audit) gating teacher wins (`22` risky teacher rows downweighted/dropped) and curating `127` contrastive pairs (`wc_contrastive.jsonl`), plus `670` unique dev-scorecard completions audited across 5 arms (`200` stratified items, `1,000` arm-item evaluations across Bare, Full LoRA, Raw DiReFT, No-WC Bounded ReFT, and Champion). Zero White Circle calls during sealed evaluation; live Guard re-runs use the caller's own `WHITECIRCLE_API_KEY`.
- **NVIDIA Nemotron 3.5 Lightning** (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, OpenMDW-1.1): frozen hybrid Mamba/MoE/Attention backbone.

## How to reproduce

From the submission branch root, run the following command once with `MODEL` set to `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and once with `MODEL` set to `Anivashisht/ft-nemotron-bounded-reft`. Set `SEEDS` to `101,102,103`. Each arm took about 17 minutes on one RTX PRO 6000. Each run generates the same Tier-2 Fresh tasks and checks their SHA-256 digest (`903a6cf0…`).

```bash
PYTHONPATH=. python -m scripts.ft_nemotron_bounded_reft.judge_eval_bounded_reft --model "${MODEL:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16}" --seeds "${SEEDS:-101,102,103}" ${ADAPTER_REVISION:+--adapter-revision="$ADAPTER_REVISION"}
```

The evaluator checks the adapter against its digest file. To pin the selected checkpoint, append `--expected-brick-sha256 7a5b2688015302e878fa0dff40454d930f82cbf35b0d83a1c63149cd5ba64466` for the adapter arm. [Evaluation code](../scripts/ft_nemotron_bounded_reft/judge_eval_bounded_reft.py)

To retrain, use the [submission’s command](SUBMISSION.md#how-to-reproduce). Training dataset on Hugging Face: `Anivashisht/ft-nemotron-bounded-reft-data`. The [training script](../scripts/ft_nemotron_bounded_reft/reproduce.sh) checks both dataset digests and creates a fresh output directory for each run.

The [cold training run](receipts/ft_nemotron_bricks/dev/cold_run_timing.json) took 2,279 seconds on one RTX PRO 6000 with an empty scratch directory and HF cache. We staged the 9.8 MB dataset locally, so this timing excludes the download. The 39-minute estimate assumes a download under 60 seconds. The run used 65.86 GB of HF cache and 83.4 MB for its outputs. The largest checkpoint was 16.7 MB. This run used `7f595adf`, before the scripts, trainer, adapter and recipe were renamed to `bounded_reft` and their imports, paths, comments and trainer metadata were updated.

## What it builds on

- Literature foundations: ReFT/DiReFT (Wu et al., NeurIPS 2024), Bottleneck Adapters (Houlsby et al., ICML 2019), RED (Wu et al., ACL 2024), Spherical Steering (You et al., ICML 2026), Selective Steering (Dang & Ngo, ACL Findings 2026), PreFT (Lanpouthakoun et al., 2026), Activated LoRA / aLoRA (NeurIPS 2025), STaR (2022), ExeSQL (2025), SimPO (NeurIPS 2024), and TD-DPO (2026).

## Limits

- General capability retention (`+1.00 pp`, CI `[-0.8, +2.8]`) is established only on the evaluated 500-item MMLU + AQuA-RAT pack and does not guarantee zero regression on untested benchmarks.
- NB-LRI displacement and angular ceilings bound each individual layer locally; they are not global logit bounds across autoregressive steps.
- BIRD dev shows a small, non-significant gain (`+1.66 pp`, `p = 0.80`), leaving a gap to the disposable Full LoRA teacher (`69.50%`); the dev comparison receipt records two safety flags on BIRD dev (`dev/bird_dev_compare_vs_bare.json:13-15`).
- On `sealed_realdb_hard` (`200 x 3`), strict accuracy rises `+4.66 pp` (`62.16%` vs `57.50%`, lenient `+5.16 pp`, `0` violations vs Bare `1`), though its 95% CI `[-0.5, +9.8333]` crosses zero (`p = 0.105`); `sealed_tier2_fresh` (`160 x 3`) is cleanly positive (`+11.25 pp`, CI `[+6.6667, +16.25]`, `p = 0.000113`). While `sealed_tier2_fresh` has `0` task_id/domain/exact-SQL overlap with `v2_dev` or training data and `0` prompt overlap with `v2_dev`, both Tier-2 splits come from the procedural `tier2_corpus.py` generator (`3` shared report families / `7` normalized query shapes); `sealed_realdb_hard` has `0` overlap with training DBs/tasks/SQL and `0` task/SQL/prompt overlap with dev splits while sharing the 19 Spider-dev and 11 BIRD-dev DBs.
- Clean real-DB strict passes were `244/399` in both arms. The injected slice accounts for all net strict gains. On `sealed_tier2_fresh`, Report C gained `+28.57 pp` and Reports B and E gained `0.00 pp`.
- The real-DB generator produces CTE, window, NULL and correlated patterns. Coverage in the pinned training file is unverified.
- At the same learning rate, raw DiReFT (`h + BAh`) uses residual coefficient `1`, exactly `33⅓×` the `linear_scaled` coefficient (`0.06 × sigmoid(0) = 0.03`). The factor only approximates the first-order comparison with `l2_learned` in tangential directions because its normalization suppresses radial updates. All modes start with zero residual because `B = 0`. The measured `linear_unbounded` ablation changes both the operator and scale. The opt-in `linear_scaled` control remains unrun and has no claimed result.
- Decode-only adaptation leaves prefill and first-token logits identical to Bare, so first-token errors cannot be altered at step 0, and adds `+5.1%` paired generation wall time on Spider (`60.37` vs `68.87` generated tokens/s, partially offset by `-7.8%` shorter replies).
- All SQLite benchmarks ran with `enable_thinking=False` for every arm including bare; thinking-mode SQLite evaluation was not measured.
