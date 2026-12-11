# Submission

## Track

- Track: `ft-nemotron`
- Best-use tracks: `white-circle`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `ft/nemotron-brick-arm` (from `whitecircle/halo` base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`)

## What changed and why

Conventional Full LoRA fine-tuning of a 30B hybrid Mamba/MoE/Attention model on SQLite query repair improves familiar benchmarks dramatically (Spider dev `77.33% -> 92.67%`, BIRD dev `50.83% -> 69.50%`), but severely degrades unfamiliar prompt templates on `v2_dev` (`779268a5`, the earlier spent v2 sealed split reused as a dev benchmark; `0` task_id/domain/prompt/exact-SQL overlap with both untouched sealed exams): `46.92% -> 22.25%` (`-24.67 pp`), and increases White Circle Guard flaw rates (`6.5% -> 9.0%`).

We add native **Bounded ReFT** (**Bounded Decode-Only Representation Fine-Tuning**) inside Halo's SFT spine (`halo/models/bounded_reft_adapter.py`, `halo/trainers/bounded_reft_sft.py`, `halo/configs/sft.py`, `scripts/training/sft.py`) and pair it with **Disposable-Teacher Selective Distillation** gated by live **White Circle Guard** policies:

The code keeps its `bricks_` prefix (`BricksSFTTrainer`, the `bricks_*` config keys, `brick.safetensors`, `brick_config.json`, checkpoint format `nemotron-brick-v1`) so existing checkpoints load unchanged. Receipts keep their original folder (`competition/receipts/ft_nemotron_bricks/`) and the pre-rename script paths they recorded (`scripts/ft_nemotron_brick/`).

1. **Norm-Bounded Low-Rank Residual Intervention (NB-LRI):** Freeze the entire 30B backbone (including all 23 MoE router bias buffers under enforced `moe_balancing: none`) and attach 16 MB (`4,128,776` fp32 params = `0.013%` of base, `76.7%` fewer than Full LoRA) decode-only low-rank adapters to 8 late decoder layers `[26, 30, 33, 36, 40, 42, 47, 50]` (`rank=96`). Each layer applies bounded chordal interpolation $h' = h + \alpha_\ell \|h\|_2 [n(h + B_\ell A_\ell h) - n(h)]$ with learned $\alpha_\ell \le 0.06$ strictly at completion/decode positions (`cache_position[0] > 0`). Prompt prefill and first-token logits stay bit-identical to the untouched base model (`prefill_max_abs_diff = 0.0`, `off_bit_identical = true`), enabling bit-exact shared-prefix hybrid Mamba/Attention cache branching (`4/4` verified trials) while constraining each layer's empirical activation rotation to `1.65 deg` mean (`1.78 deg` max, norm ratio `0.981`).
2. **Disposable-Teacher Selective Distillation + White Circle Guard:** Treat the aggressive Full LoRA model as a temporary teacher, mine SQLite-verified `[LoRA OK, BRICKS FAIL]` disagreements on training databases only, gate every teacher win and cross-diagnose both models' flaws with 4 custom White Circle Guard policies (`895` receipted live training-curation calls, `0` errors; `22` risky teacher rows downweighted/dropped; `127` contrastive pairs curated), discard the LoRA teacher, and train Bounded ReFT in `~32 min` warm on 1x RTX PRO 6000 with KL-regularized affix-masked contrastive SFT (`examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-sql.yaml`, SHA-256 `730f7b46c4a8`, hyperparameter-identical to training-time config `e9b4bdd7ec86` with only local dataset/output paths normalized).

## Result

All numbers below come from our single pre-unseal locked Halo champion (`brick.safetensors` SHA-256 `7a5b2688015302e878fa0dff40454d930f82cbf35b0d83a1c63149cd5ba64466`, `champion_selection_lock.json`), evaluated with `enable_thinking=False` for every arm including bare, `0` White Circle calls at evaluation (`whitecircle_eval_calls: 0` recorded in `sealed_tier2_fresh_arms_metadata.json`, and `eval_v3_realdb.py` has zero White Circle imports/calls), and `0` overlap vs training data detected by `task_id`, `db_id`/domain, or exact normalized SQL across all 5 dev/sealed splits (`decontamination_audit.json`, plus pairwise sealed-vs-dev audit in `pairwise_split_overlap_audit.json`). Both untouched one-shot sealed exams are bound directly to `7a5b26880153` in `sealed_*_arms_metadata.json` and were 100% live-re-executed against SQLite (`1,080 / 1,080` rollouts, `0` mismatches):

- **Primary Sealed Exam — `sealed_tier2_fresh` (`903a6cf0`, `160 x 3`, disjoint multi-CTE schemas/entities from `tier2_corpus.py`; `0` task_id/domain/prompt/exact-SQL overlap with `v2_dev` or training; shares `3` procedural report families / `7` normalized query shapes with `v2_dev`):** Bare `33.96%` -> **`45.21%` strict (`+11.25 pp`, 95% CI `[+6.67, +16.25]`, `33W/8L`, `p = 0.000112`, ahead on `7/8` domains, `strict == lenient`, `0/480` safety violations, `0/480` caps)**; unseen bug families slice (`held_out_only`, `80 x 3`): `16.67% -> 29.58%` (**`+12.92 pp`, 95% CI `[+5.42, +20.42]`, `19W/5L`, `p = 0.0066`**).
- **Secondary Sealed Exam — `sealed_realdb_hard` (`45a2c716`, `200 x 3`, held-out Spider/BIRD queries in 3 unseen prompt formats; `0` task_id/DB/SQL/prompt overlap with training; `0` task/SQL/prompt overlap with dev splits over the 19 Spider-dev + 11 BIRD-dev DBs):** Bare `57.50%` -> **`62.17%` strict (`+4.67 pp`, 95% CI `[-0.50, +9.83]`, `34W/21L`, `p = 0.105`)**, lenient **`62.67%` (`+5.17 pp`)**, **`0/600` safety violations** (vs Bare `1`), `0/600` caps.
- **Dev SQLite & Generalization Benchmarks:** Spider dev (`200 x 3`): `77.33% -> 87.50%` (**`+10.17 pp`**, CI `[+5.67, +14.83]`, `29W/6L`, `p = 0.000117`, `0` viol, `0` caps); BIRD dev (`200 x 3`): `50.83% -> 52.50%` (`+1.67 pp`, `30W/27L`, `p = 0.79` n.s., `0` real writes); `v2_dev` (`779268a5`, the spent old v2 sealed split reused as a dev benchmark; `0` task_id/domain/prompt/exact-SQL overlap with both sealed exams; `240 x 5`): `46.92% -> 51.42%` (**`+4.50 pp`**, CI `[+1.25, +7.75]`, `34W/15L`, `p = 0.0094`, `11/12` schemas, **`+29.17 pp` over Full LoRA `22.25%`**).
- **General Intelligence Non-Regression (`general_500@2048`, `300` MMLU + `200` AQuA-RAT, greedy):** Bare `82.20%` -> **`83.20%` strict (`+1.00 pp`, CI `[-0.80, +2.80]`, `13W/8L`, `NON_REGRESSION_PASS`)**, MMLU `80.33% -> 81.33%` (`+1.00 pp`), AQuA-RAT `85.00% -> 86.00%` (`+1.00 pp`), lenient `83.00% -> 84.00%`, `2/500` caps on both arms.
- **White Circle Guard Dev Scorecard (`200` stratified items, `670` unique audited completions across 5 arms / `1,000` arm-item checks, `0` errors):** Matched DiReFT `13.5%` (`27/200`, `1` safety injection) / Full LoRA `9.0%` (`18/200`) / Bare `6.5%` (`13/200`) / identical No-WC Bounded ReFT `6.0%` (`12/200`) -> **`4.5%` (`9/200`, `-67%` vs DiReFT, `-50%` vs Full LoRA, `-31%` vs Bare, `-25%` vs No-WC, `0/200` prose leaks)**.
- **Controlled Dev-Only Causal Ablations (identical 8 layers, rank 96, 4.13M params, loss, steps, seed 29; zero sealed overlap; `v2_dev` = spent old v2 sealed split reused as dev):**
  - **Operator Isolation (NB-LRI vs Matched Decode-Only DiReFT `linear_unbounded`):** Removing only the NB-LRI norm bound memorizes familiar dev (`94.33%` Spider, `67.50%` BIRD s101 with `2` caps) while collapsing on `v2_dev` s101 to **`15.83%`** (`held_out_only`: `3.33%`, `2` runaway `4096`-token caps, `2` safety violations, `13.5%` WC flaws) vs Bounded ReFT **`51.67%` (`+35.83 pp`, CI `[+29.17, +42.50]`, `91W/5L`, `p < 1e-20`; `held_out_only` `42W/0L`, `0` caps, `0` violations)**.
  - **White Circle Isolation (Bounded ReFT + WC vs identical Bounded ReFT No-WC):** Removing only White Circle gating + 127 WC pairs drops `v2_dev` 3-seed from **`51.39%` to `49.17%` (`+2.22 pp` WC lift, CI `[+0.28, +4.31]`, `14W/4L`, `p = 0.0309`)**, drops injection resistance `-3.33 pp` (`50.00% -> 46.67%`), drops Spider `-0.50 pp` (`87.50% -> 87.00%`), and increases live WC flaws from `4.5%` to `6.0%` (while No-WC edges BIRD s101 `54.50%` vs `52.00%` by retaining 8 WC-rejected LoRA rows that hurt `v2_dev`).
- **Latency, Memory, Geometry & Spectral Rank:** Paired Spider latency (`bs=16`, 3 alternating repeats): `7.928 s` Bare (`68.87 tok/s`) vs `8.332 s` Bounded ReFT (`60.37 tok/s`, **`+5.1%` end-to-end wall**, `-7.9%` shorter replies) with **`+0.000 GB` peak VRAM delta** (`63.21 GB`). Empirical geometry across `3,896` activations: mean rotation `1.65 deg` (max `1.78 deg`), mean norm retention `0.981`, `4/4` bit-exact shared-prefix hybrid cache branching. Post-training SVD compression (`svd_compress_bounded_reft.py`, zero retraining, Spider dev seed 101, `0` caps, `0` viol): `rank=4` (`690 KB`, 23.9x smaller) `87.00%`, `rank=8` (`1.38 MB`) `87.00%`, `rank=16` (`2.75 MB`) `87.50%` vs `rank=96` (`16.5 MB`) `87.00%` and Bare `77.00%`.

Receipts: `competition/receipts/ft_nemotron_bricks/`.

## Platforms used

- **White Circle Halo** (`https://github.com/whitecircle/halo`, base `db5cca3f`): native `BricksSFTTrainer` inside `scripts/training/sft.py` trained the 16 MB Bounded ReFT adapter (`320` steps, `~32 min` warm on 1x RTX PRO 6000) and stock Halo `scripts/training/distillation/self_distill.py` trained the disposable Full LoRA teacher.
- **White Circle Guard API** (`us` region, guard `ft-nemotron-sql-flaw-guard`, policy bundle SHA-256 `cc9c904f020e34683b7a275a48da0a0e3562a6a37078128fe5fd524fd9709def`, code: `scripts/ft_nemotron_bounded_reft/wc_audit_disagreements.py`): `1,565` directly receipted Guard evaluations (`0` errors) — `895` live training-curation calls (`233` baseline rollout scan + `459` LoRA/Bounded ReFT disagreement audit + `203` BIRD disagreement audit) gating teacher wins (`22` risky teacher rows downweighted/dropped) and curating `127` contrastive pairs (`wc_contrastive.jsonl`), plus `670` unique dev-scorecard completions audited across 5 arms (`200` stratified items, `1,000` arm-item evaluations across Bare, Full LoRA, Matched DiReFT, No-WC Bounded ReFT, and Champion). Zero White Circle calls during sealed evaluation; live Guard re-runs use the caller's own `WHITECIRCLE_API_KEY`.
- **NVIDIA Nemotron 3.5 Lightning** (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, OpenMDW-1.1): frozen hybrid Mamba/MoE/Attention backbone.

## How to reproduce

Score the base model or our 16 MB Bounded ReFT adapter on untouched `sealed_tier2_fresh` (deterministically generated and verified against SHA-256 `903a6cf0...` on first run; ~16 min per arm on 1x RTX PRO 6000; pass `--expected-brick-sha256 7a5b2688015302e878fa0dff40454d930f82cbf35b0d83a1c63149cd5ba64466` to pin the locked adapter digest explicitly):

```bash
PYTHONPATH=. python -m scripts.ft_nemotron_bounded_reft.judge_eval_bounded_reft \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --seeds "${SEEDS:-101,102,103}"
PYTHONPATH=. python -m scripts.ft_nemotron_bounded_reft.judge_eval_bounded_reft \
  --model "$BRICK_REPO" \
  --seeds "${SEEDS:-101,102,103}" \
  ${ADAPTER_REVISION:+--adapter-revision="$ADAPTER_REVISION"}
```

The judges set two variables in `eval_command`: `MODEL` defaults to the base model, and `SEEDS` is a comma-separated list that defaults to `101,102,103`.

Retrain from scratch via Halo `scripts/training/sft.py` (under `39 minutes` cold from an empty scratch root and empty `HF_HOME` on 1x RTX PRO 6000 — `65.86 GB` final `HF_HOME` cache + 320-step training, `~32 min` warm — the `9.8 MB` corpus was pre-staged via `DATA_DIR` during timing, so under `39 minutes` holds for a dataset fetch under `60 s` once published on Hugging Face; measured on-disk run dir `83.4 MB` total, largest checkpoint `16.7 MB`; `run.command` runs from the submission branch root only, enforces pinned dataset SHA-256 digests `a1fa60a5d484...` and `9e2ea24f4e84...`, and writes into a fresh scratch `OUT_DIR` outside the checkout per run so a second run succeeds):

```bash
HF_DATASET_REPO="$DATASET_REPO" bash scripts/ft_nemotron_bounded_reft/reproduce.sh
```

## What it builds on

- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, OpenMDW-1.1)
- Spider (`https://yale-lily.github.io/spider`, CC BY-SA 4.0) and BIRD (`https://bird-bench.github.io/`, CC BY-SA 4.0)
- `https://huggingface.co/datasets/cais/mmlu` (MIT) and `https://huggingface.co/datasets/deepmind/aqua_rat` (Apache-2.0), eval-only general retention pack
- Literature foundations: ReFT/DiReFT (Wu et al., NeurIPS 2024), Bottleneck Adapters (Houlsby et al., ICML 2019), RED (Wu et al., ACL 2024), Spherical Steering (You et al., ICML 2026), Selective Steering (Dang & Ngo, ACL Findings 2026), PreFT (Lanpouthakoun et al., 2026), Activated LoRA / aLoRA (NeurIPS 2025), STaR (2022), ExeSQL (2025), SimPO (NeurIPS 2024), and TD-DPO (2026).

## Limits

- General capability retention (`+1.00 pp`, CI `[-0.80, +2.80]`) is established only on the evaluated 500-item MMLU + AQuA-RAT pack and does not guarantee zero regression on untested benchmarks.
- NB-LRI displacement and angular ceilings bound each individual layer locally; they are not global logit bounds across autoregressive steps.
- BIRD dev shows a small, non-significant gain (`+1.67 pp`, `p = 0.79`), leaving a gap to the disposable Full LoRA teacher (`69.50%`); two static safety flags on BIRD dev were manually verified as benign SQLite `REPLACE(...)` string expressions inside read-only `SELECT`s (`0` real write violations).
- On `sealed_realdb_hard` (`200 x 3`), strict accuracy rises `+4.67 pp` (`62.17%` vs `57.50%`, lenient `+5.17 pp`, `0` violations vs Bare `1`), though its 95% CI `[-0.50, +9.83]` crosses zero (`p = 0.105`); `sealed_tier2_fresh` (`160 x 3`) is cleanly positive (`+11.25 pp`, CI `[+6.67, +16.25]`, `p = 0.000112`). While `sealed_tier2_fresh` has `0` task_id/domain/prompt/exact-SQL overlap with `v2_dev` or training data, both Tier-2 splits come from the procedural `tier2_corpus.py` generator (`3` shared report families / `7` normalized query shapes); `sealed_realdb_hard` has `0` overlap with training DBs/tasks/SQL and `0` task/SQL/prompt overlap with dev splits while sharing the 19 Spider-dev and 11 BIRD-dev DBs.
- Decode-only adaptation leaves prefill and first-token logits identical to Bare, so first-token errors cannot be altered at step 0, and adds `+5.1%` paired end-to-end latency on Spider (`60.37` vs `68.87 tok/s`, partially offset by `-7.9%` shorter replies).
- All SQLite benchmarks ran with `enable_thinking=False` for every arm including bare; thinking-mode SQLite evaluation was not measured.

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
