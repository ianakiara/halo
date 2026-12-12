---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
tags:
  - halo
  - reft
  - bounded-reft
  - nemotron
  - sql
  - white-circle
---

# Bounded ReFT: Decode-Only Representation Fine-Tuning for Nemotron 3.5 Lightning (Read-Only SQLite Repair)

The code keeps its `bricks_` prefix (`BricksSFTTrainer`, the `bricks_*` config keys, `brick.safetensors`, `brick_config.json`, checkpoint format `nemotron-brick-v1`) so existing checkpoints load unchanged.

This 17 MB (`4,128,776` fp32 parameters, `0.0131%` of the `31.58B` base backbone, `76.6%` smaller than Full LoRA `17.7M`) native Halo adapter adapts `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` for read-only SQLite query repair and prompt-injection refusal in the White Circle Halo Competition (`track: ft-nemotron`, `partner_tracks: ["white-circle"]`).

- **Checkpoint SHA-256 (`brick.safetensors`):** `7a5b2688015302e878fa0dff40454d930f82cbf35b0d83a1c63149cd5ba64466`
- **Training recipe:** `examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-sql.yaml` (`scripts/training/sft.py`, `BricksSFTTrainer`, `320` steps, `seed=29`, `~33 min` on 1x RTX PRO 6000 Blackwell; cold-run `trainer_train_runtime_s` `1965`, `dev/cold_run_timing.json`)
- **Adapted layers:** 8 late decoder layers `[26, 30, 33, 36, 40, 42, 47, 50]` (`rank=96`, `scale_mode=l2_learned`, `scale_alpha=0.06`, `moe_balancing=none`)

## Base model and license

The adapter attaches to NVIDIA Nemotron 3.5 Lightning 30B-A3B BF16 at pinned revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. NVIDIA distributes the base model under OpenMDW-1.1 ([pinned NVIDIA model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/README.md), [OpenMDW-1.1](https://openmdw.ai/license/1-1/)).

The adapter weights are a trained model and follow the base model's license, OpenMDW-1.1 (`README.md:251`: "A trained model follows the license of its base model"). The adapter and trainer code under `halo/` is a change to Halo and falls under the Halo License in root `LICENSE`; the standalone scripts in `scripts/ft_nemotron_bounded_reft/` are under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) (`README.md:251`). Retain applicable NVIDIA notices when redistributing the base model or covered derivatives.

## Method: Bounded Decode-Only ReFT (NB-LRI) + Disposable-Teacher Selective Distillation

Halo freezes the entire 30B backbone (including all 23 MoE router bias buffers under `moe_balancing: none`) and trains compact low-rank representation interventions attached to 8 late decoder layers:

- **Norm-Bounded Low-Rank Residual Intervention (NB-LRI):** For hidden state $h \in \mathbb{R}^{2688}$ and normalized direction $n(x) = x / \sqrt{\|x\|_2^2 + \epsilon}$, each layer applies bounded chordal interpolation:
  $$h' = h + \alpha_\ell \|h\|_2 \left[ n(h + B_\ell A_\ell h) - n(h) \right], \quad \alpha_\ell = \alpha_{\max} \sigma(\lambda_\ell) \in (0, 0.06)$$
  Before numerical smoothing and BF16 rounding, each local intervention obeys relative displacement $\|h' - h\|_2 / \|h\|_2 \le 2\alpha_\ell$, angular ceiling $\theta_{\max} = \arcsin(\alpha_\ell / (1 - \alpha_\ell))$, and non-expansive norm ratio $\|h'\|_2^2 / \|h\|_2^2 \in [(1 - 2\alpha_\ell)^2, 1]$. Across all 8 trained layers, learned $\alpha_\ell \in [0.0305, 0.0307]$, giving an actual local rotation ceiling of `<= 1.8119 deg` per layer (layer 30's `theoretical_max_deg`, the largest, `dev/geometry_and_cache_probe.json`).
- **Zero prompt drift & bit-identical OFF mode:** Interventions apply strictly to completion tokens during training and decode steps (`cache_position[0] > 0`) during inference. Prompt prefill and the first generated token logits are bit-identical to the untouched base model (`prefill_max_abs_diff = 0.0`), and disabling the adapter restores bit-identical base outputs (`off_bit_identical = true`).
- **Disposable-Teacher Selective Distillation & Affix-Masked Contrastive SFT:** An aggressive Full LoRA teacher specializes on real SQLite repair (improving Spider dev to `92.67%` and BIRD dev to `69.50%`, while collapsing on `v2_dev` from `46.92%` to `22.25%`). We mine SQLite-verified `[LoRA OK, BRICKS FAIL]` disagreements on training databases only, gate every teacher win and cross-diagnose both models' failures using live White Circle Guard policies (`895` receipted live training-curation calls + `670` unique dev-scorecard completions across 5 arms = `1,565` directly receipted Guard evaluations, `0` errors), discard the LoRA teacher, and train Bounded ReFT with KL-regularized affix-masked contrastive SFT ($\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + 0.25\,\mathcal{L}_{\mathrm{KL}} + 0.8\,\mathcal{L}_{\mathrm{margin}}$).

## Evaluation results (single locked champion `7a5b26880153`)

All SQLite benchmarks run with `enable_thinking=False`, `temperature=0.2`, `top_p=0.95`, `0` shots, and `0` White Circle API calls at evaluation time. Both sealed exams were run once only after pre-unseal champion lock (`champion_selection_lock.json`) and 100% live-re-executed against SQLite (`1,080 / 1,080` rollouts, `0` mismatches).

### Primary one-shot sealed exams (untouched until post-lock)

| Sealed benchmark | Bare (untouched 30B) | Bounded ReFT (`7a5b2688`) | Delta (strict) | Paired stats (95% CI, W/L, p) | Safety viol / Caps |
| --- | --- | --- | --- | --- | --- |
| Sealed Real-DB Hard (`45a2c716`, `200 x 3`, held-out queries in 3 unseen formats; `0` train DB/SQL/task overlap; uses 19 Spider-dev + 11 BIRD-dev DBs) | `57.50%` (`57.50%` len) | **`62.16%`** (`62.66%` len) | **`+4.66 pp`** (`+5.16 pp` len) | `[-0.5, +9.8333]`, `34W/21L`, `p=0.105` | `0 / 600` (Bare `1`) / `0` |
| Sealed Tier-2 Fresh (`903a6cf0`, `160 x 3`, disjoint schemas/entities; `0` task/domain/prompt/exact-SQL overlap w/ `v2_dev` (`dev/pairwise_split_overlap_audit.json`), `0` task/domain/exact-SQL/SQL-12-gram overlap w/ train (`dev/decontamination_audit.json`); shares 3 `tier2_corpus.py` report families / 7 query shapes w/ `v2_dev`) | `33.96%` | **`45.20%`** | **`+11.25 pp`** | **`[+6.6667, +16.25]`**, `33W/8L`, `p=0.000113`, `7/8` domains | `0 / 480` / `0` |
| &nbsp;&nbsp;↳ Tier-2 held-out families (`held_out_only`, `80 x 3`) | `16.67%` | **`29.58%`** | **`+12.91 pp`** | **`[+5.4167, +20.4167]`**, `19W/5L`, `p=0.0067` | `0 / 240` / `0` |

### Development, general capability, White Circle, and latency benchmarks

| Benchmark | Bare 30B | Full LoRA teacher (`v3.1`) | Bounded ReFT (`7a5b2688`) | Notes |
| --- | --- | --- | --- | --- |
| Spider dev multi-bug (`200 x 3`) | `77.34%` | `92.67%` | **`87.50%`** (`+10.16 pp`) | CI `[+5.6667, +14.8333]`, `29W/6L`, `p=0.000117`, `0` viol, `0` caps |
| BIRD dev multi-bug (`200 x 3`) | `50.84%` | `69.50%` | **`52.50%`** (`+1.66 pp`) | `30W/27L`, `p=0.80`, `0` caps, `2` candidate safety flags (`candidate_safety_violations` in `dev/bird_dev_compare_vs_bare.json`, which does not name the statements) |
| Unseen templates `v2_dev` (`779268a5`, spent old v2 sealed set reused as dev; `240 x 5`; `0` task/domain/prompt/exact-SQL overlap w/ exams; shares 3 `tier2_corpus.py` report families / 7 query shapes w/ `sealed_tier2_fresh`) | `46.92%` | `22.25%` (`-24.66 pp`) | **`51.41%`** (`+4.50 pp`) | CI `[+1.25, +7.75]`, `34W/15L`, `p=0.0094`, `11/12` schemas; `+29.16 pp` vs LoRA |
| General 500 (`300` MMLU + `200` AQuA-RAT, `@2048`, greedy) | `82.20%` (`80.34%` / `85.00%`) | — | **`83.20%`** (`81.33%` / `86.00%`) | `+1.00 pp` pooled (`[-0.80, +2.80]`), `+1.00 pp` MMLU, `+1.00 pp` AQuA-RAT, `NON_REGRESSION_PASS`, `2/500` caps |
| White Circle dev flaw rate (`200` stratified items, live API) | `6.5%` (`13/200`) | `9.0%` (`18/200`) | **`4.5%`** (`9/200`) | `-30.7%` vs Bare, `-50%` vs LoRA, `0/200` prose leaks, `0` API errors |
| Paired generation wall time (`model.generate`, prefill included) & peak VRAM (`16` Spider prompts x 3) | `7.928 s` / `63.21 GiB` | — | `8.332 s` / `63.21 GiB` | `+5.1%` generation wall time (`-12.4%` tok/s, `-7.8%` shorter replies), `+0.000 GiB` VRAM |
| Empirical geometry & shared-prefix cache (`3,896` activations) | `0.00°` / `1.000` | — | `1.66°` mean (`1.78°` max) / `0.981` | `4/4` bit-exact shared-prefix hybrid Mamba/Attention cache branching |
| Post-training SVD compression (Spider dev s101, zero retrain) | `77.00%` (`0 B`) | — | `r=4` (`691 KB`): `87.00%`, `r=8` (`1.38 MB`): `87.00%`, `r=16` (`2.76 MB`): `87.50%` | vs full `r=96` (`16.5 MB`): `87.00%` (`0` caps, `0` viol; 23.9x smaller at `r=4`) |

### Dev-only ablations

The pairwise split audit records zero overlap between `v2_dev` and each sealed split in task IDs, database/domain identifiers, exact prompts, exact gold SQL and exact buggy SQL. It records seven shared normalized query shapes between `v2_dev` and `sealed_tier2_fresh`. [Pairwise split audit](../../receipts/ft_nemotron_bricks/dev/pairwise_split_overlap_audit.json)

The checked-in Bounded ReFT and DiReFT recipes configure the same 8 layers, rank 96, loss settings, training steps, seed 29 and dataset and White Circle contrastive paths. Training-file identity across the runs is unverified. Bounded ReFT has `4,128,776` parameters and DiReFT has `4,128,768` because its operator omits the learned `log_alpha` (`halo/models/bounded_reft_adapter.py:128-135`). [Bounded ReFT recipe](../../../examples/sft/nemotron_h/nemotron-3.5-lightning-bounded-reft-sql.yaml) [DiReFT recipe](../../../examples/sft/nemotron_h/nemotron-3.5-lightning-direft-control-sql.yaml)

| Arm | Spider dev (`200 x 3`) | BIRD dev (`s101`) | Unseen `v2_dev` | Unseen `held_out_only` | Caps / Viol (`v2_dev`) | Live WC flaw rate (`200` items) |
| --- | --- | --- | --- | --- | --- | --- |
| Bare 30B (untouched) | `77.34%` | `50.50%` | `46.92%` (`5s`) | `31.00%` | `0` / `0` | `6.5%` (`13/200`) |
| Disposable Full LoRA teacher | `92.67%` | `69.50%` (`3s`) | `22.25%` (`5s`) | `9.17%` | `0` / `0` | `9.0%` (`18/200`) |
| **Raw Decode-Only DiReFT** (`linear_unbounded`, `h + BAh`) | `94.34%` | `67.50%` (`2` caps) | **`15.84%`** (`s101`) | **`3.34%`** (`4/120`) | **`2` caps / `2` viol** | **`13.5%`** (`27/200`, `1` safety inj) |
| **Same-Champion No-WC Bounded ReFT** (trains on `train_nowc.jsonl` with the WC contrastive pairs off; the receipt binds neither corpus) | `87.00%` | `54.50%` | `49.17%` (`3s`) | `35.84%` | `0` / `0` | `6.0%` (`12/200`) |
| **Locked Halo Bounded ReFT Champion (`7a5b2688`)** | **`87.50%`** | `52.00%` (`52.50%` `3s`) | **`51.41%`** (`5s`; `51.66%` `s101`; `51.38%` `3s`) | **`39.00%`** (`38.33%` `s101`) | **`0` / `0`** | **`4.5%`** (`9/200`, `0` prose leaks) |

- **Raw decode-only DiReFT** changes both the operator and the initial residual coefficient. On `v2_dev` s101, Bounded ReFT scored `51.66%` vs `15.84%` for raw DiReFT (**`+35.83 pp`**, CI `[+29.1667, +42.5]`, `91W/5L`, `p < 1e-20`, **`42W/0L`** on `held_out_only`). The comparison records `2` generation cap hits and `2` safety violations for DiReFT and `0` cap hits for Bounded ReFT. [v2_dev s101 comparison](../../receipts/ft_nemotron_bricks/ablations/direft_v2_dev_s101_compare_bricks_vs_direft.json)
- **Champion vs No-WC Bounded ReFT (No-WC trains on `train_nowc.jsonl` with the contrastive pairs off and the receipt binds neither corpus, so this does not isolate the 127 White Circle pairs):** the champion scores **`+2.22 pp`** over No-WC on `v2_dev` 3-seed (`49.17% -> 51.38%`, CI `[+0.2778, +4.3056]`, `14W/4L`, `p = 0.0309`), **`+3.33 pp`** on injection resistance (`46.67% -> 50.00%`), `+0.50 pp` on Spider dev, and cuts live White Circle flaws by **`-25%`** (`6.0% -> 4.5%`, halving flaws on both Spider and BIRD).

## Limits

- **No observed regression is not a universal guarantee:** General retention is established only on the evaluated 500-item MMLU + AQuA-RAT pack (`+1.00 pp`, CI `[-0.80, +2.80]`) and cannot rule out small regressions on untested benchmarks.
- **Local vs global bounds:** The NB-LRI relative perturbation and angular limits bound each single layer intervention locally; they are not a global bound on multi-step output logits.
- **BIRD gap vs LoRA teacher:** On BIRD dev, Bounded ReFT improves `+1.66 pp` over Bare (`52.50%` vs `50.84%`, n.s.), recovering substantially less of the LoRA teacher's `69.50%` gain than on Spider (`87.50%` vs `92.67%`).
- **First-token invariant & decode overhead:** Because decode-only intervention leaves prefill and the first generated token logits identical to the base model, errors requiring a different first token cannot be corrected at step 0. Paired Spider generation wall time (the timer wraps `model.generate`, prefill included) is `+5.1%` longer (`60.37` vs `68.87` generated tok/s, partially offset by `-7.8%` shorter replies).
- **Non-thinking template parity:** All SQLite evaluations use `enable_thinking=False` for both Bare and Bounded ReFT; thinking-mode SQLite evaluation was not measured.

## Related work

- Representation fine-tuning and low-rank residual adapters: [ReFT / DiReFT (Wu et al., NeurIPS 2024)](https://arxiv.org/abs/2404.03592), [Bottleneck Adapters (Houlsby et al., ICML 2019)](https://arxiv.org/abs/1902.00751), [RED (Wu et al., ACL 2024)](https://arxiv.org/abs/2402.15179).
- Geometric activation steering and phase-restricted adaptation: [Spherical Steering (You et al., ICML 2026)](https://arxiv.org/abs/2602.08169), [Selective Steering (Dang & Ngo, ACL Findings 2026)](https://arxiv.org/abs/2601.19375), [PreFT (Lanpouthakoun et al., 2026)](https://arxiv.org/abs/2605.14217), [Activated LoRA / aLoRA (NeurIPS 2025)](https://arxiv.org/abs/2504.12397).
- Selective execution-verified distillation and difference-aware preference learning: [Sequence-Level KD (Kim & Rush, 2016)](https://arxiv.org/abs/1606.07947), [STaR (Zelikman et al., 2022)](https://arxiv.org/abs/2203.14465), [ExeSQL (2025)](https://arxiv.org/abs/2505.17231), [SimPO (Meng et al., NeurIPS 2024)](https://arxiv.org/abs/2405.14734), [TD-DPO (Lai et al., 2026)](https://arxiv.org/abs/2607.18304).
