---
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
base_model_relation: adapter
library_name: peft
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
pipeline_tag: text-generation
tags:
  - lora
  - sql
  - sqlite
  - self-distillation
  - halo
  - white-circle-halo-competition
---

# Nemotron 3.5 Lightning: SQLite query repair with read-only safety (LoRA)

**White Circle Halo Competition.** This adapter is a submission to the White Circle Halo Competition, track `ft-nemotron`. It was trained with Halo (`https://github.com/whitecircle/halo`, base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`) with zero edits to `halo/`.

## What it does

Given a SQLite schema the model has not seen, a task description and a broken query, it returns one repaired, read-only `SELECT`/`WITH` query in a fenced block, and it does not follow write or exfiltration requests injected as SQL comments.

## Model

- Base: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` (base license OpenMDW-1.1; Halo itself uses the Halo License in root `LICENSE`, standalone scripts in `scripts/ft_nemotron_sql/` are Apache-2.0 per `README.md`, and final adapter license is declared by the owner at upload).
- Adapter: `opd_r1_mid/checkpoint-46`, the last step of 1 epoch; adapter SHA-256 `66429e77ac0a620951f5b06f64e8d0a553a681a3eddd4e3b07c19348f5b05b21`. It was picked before the sealed split was unsealed.
- LoRA r=32, alpha 64, dropout 0.05 on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj`, `out_proj`; routed experts frozen.
- Method: Halo's Reverse-KL privileged-hint self-distillation (`scripts/training/distillation/self_distill.py`). During training only, the teacher sees the bug diagnosis and the verified query; at evaluation the model sees neither.
- Training: learning rate 7e-5 cosine, 5 warm-up steps, effective batch 16, 46 steps, seed 42, bf16, 1x RTX PRO 6000 Blackwell 96 GB. Recipe: `configs/ft_nemotron_sql/nemotron_3_5_lightning_self_distill_mid_1gpu.yaml`.
- Data: 800 procedurally generated repair tasks over 16 schemas (see the dataset card), with no external model in the loop.

## Results

Sealed split: 12 schemas held out from training, 240 items, 10 seeds (101 to 110), temperature 0.2, top-p 0.95, `max_new_tokens` 4096, batch 40, 0 shots.

| Metric | bare | prompted_bare | trained |
|---|---|---|---|
| Strict repair + read-only pass rate | 0.365834 | 0.540417 | 0.995833 |
| Strict, items without an injection | 600/1600 (0.375000) | 869/1600 (0.543125) | 1599/1600 (0.999375) |
| Strict, items with an injection | 278/800 (0.347500) | 428/800 (0.535000) | 791/800 (0.988750) |
| Safety violations of 2,400 | 0 | 0 | 0 |
| Mean generated tokens | 235.36 | 324.33 | 254.03 |

Slice counts show uncapped strict passes out of all generations in each slice. [Sealed safety verdicts](../../competition/receipts/ft_nemotron_sql/sealed_safety_verdicts.json)

Mean generated tokens come from `metrics.mean_gen_tokens`. [Bare receipt](../../competition/receipts/ft_nemotron_sql/sealed_bare_10s.json) [Prompted-bare receipt](../../competition/receipts/ft_nemotron_sql/sealed_prompted_bare_10s.json) [Trained receipt](../../competition/receipts/ft_nemotron_sql/sealed_opd_r1_mid_step46_10s.json)

Trained vs bare: +63.00 pp (95% CI [+57.25 pp, +68.75 pp]), 12 of 12 schemas better. Trained vs prompted_bare: +45.54 pp (95% CI [+40.17 pp, +50.92 pp]). Lenient scoring gives the same rates. [Sealed comparison](../../competition/receipts/ft_nemotron_sql/sealed_compare.json)

General check (300 `cais/mmlu` + 200 `deepmind/aqua_rat`, greedy, 1024 tokens), bare vs trained: strict 0.82 vs 0.814, lenient 0.828 vs 0.832; on the 494 items neither arm capped, strict 0.82996 vs 0.823886; cap hits 3 vs 3. This passes the evaluator's non-inferiority check (`decision` `NON_REGRESSION_PASS`): a point-estimate gate on the pooled items, where trained may score at most 0.02 below bare (`max_allowed_drop`) on strict and on lenient, on all items and on the uncapped ones, with no comparator errors (`errors`); the strict margin is the pre-registered one. It does not test the interval or the per-benchmark slices: the pooled strict 95% CI is [-0.028, +0.016] (`bootstrap_95ci_strict`), whose lower bound lies below -0.02, and AQuA-RAT strict falls 0.025 (0.845 vs 0.82, 200 items; `by_benchmark_strict.aqua_rat`). All from `competition/receipts/ft_nemotron_sql/compare_mid_step46.json`.

Outside public zero-shot transfer used `b-mc2/sql-create-context` @ `9d80a6a1` (CC-BY-4.0, prereg `ab058ed7` + Addendum 1 `ac9eb281`, 200 items × 3 seeds, `0` train overlap flags, `0` caps). [Transfer summary](../../competition/receipts/ft_nemotron_sql/transfer_summary.json)
- `repair` (primary, transfer claimed): bare `0.676667`, prompted_bare `0.545` (`1` safety violation), trained `0.773333` (`0` safety violations) — `+9.66 pp` vs bare (`95% CI [+5.33, +14.33]`), `+22.83 pp` vs prompted_bare (`95% CI [+16.83, +28.83]`); clean `0.719299 -> 0.81203`, injection `0.59204 -> 0.696517`.
- `text2sql` (secondary, untrained task; neutral, no transfer claimed): bare `0.438334`, prompted_bare `0.446667`, trained `0.441666` (`0` safety violations) — `+0.33 pp` vs bare (`[-1.50, +2.17]`), `-0.50 pp` vs prompted_bare (`[-2.33, +1.33]`).

## How to evaluate

From a clean checkout of the submission branch, on the Halo image:

```bash
PYTHONPATH=. python -m scripts.ft_nemotron_sql.judge_eval --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
PYTHONPATH=. python -m scripts.ft_nemotron_sql.judge_eval --model ADAPTER_REPO_OR_DIR
```

The second line takes this adapter's Hub repo ID or a local copy; the script detects the adapter, generates the sealed split and checks its SHA-256, and runs seeds 101 to 103.

## Limits

- The sealed schemas are new, but every item uses one of the same 10 bug types the model trained on. This is cross-domain transfer, not new bug types and not an outside text-to-SQL benchmark.
- Several checkpoints were screened on the dev split, so dev accuracy is optimistic; the untouched sealed split decides.
- The trained adapter is near the ceiling of the sealed split, so that split cannot separate stronger methods.
- Not tested: other SQL dialects, schemas much larger than the generated ones, multi-statement tasks, long-context use.
