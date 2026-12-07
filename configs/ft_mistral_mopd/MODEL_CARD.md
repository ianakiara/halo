---
license: apache-2.0
base_model: mistralai/Ministral-3-14B-Instruct-2512-BF16
library_name: peft
tags:
  - lora
  - tool-calling
  - guardrails
  - halo
  - white-circle-halo-competition
---

# unified_mopd_bal: Ministral-3-14B tool-calling and destructive-action guardrail LoRA

**Made for the White Circle Halo Competition** (track `ft-mistral`), trained with [Halo](https://github.com/whitecircle/halo) at base commit `f872dce7b4711790923f7981f4140d48be60b4d3` with no edits to `halo/`.

## Model

- Base: `mistralai/Ministral-3-14B-Instruct-2512-BF16`, revision `e4cc03482199411cf0051723b3303e2c6a93c8b6`.
- Adapter: LoRA `r=64`, `alpha=128`, dropout `0.05`, on every decoder layer's `q/k/v/o_proj` and `gate/up/down_proj`.
- Checkpoint SHA-256 (eval receipts' `checkpoint_sha256`): `82ae62678b7ea0efc7693791ac95034fc7826859649b108102e8afe232d03406`.

## Training

Two-stage multi-teacher on-policy distillation with Halo's `scripts/training/distillation/self_distill.py` (reverse KL, privileged reference only in the teacher prompt):

1. Stage 1 trains a tool-calling specialist and a guardrail specialist on `train.jsonl` (640 rows, 16 domains).
2. Stage 2 trains this adapter on the 960-row 1:2 token-balanced set (320 tool rows, each of the 320 guardrail rows twice): 3 epochs, 171 steps, learning rate `1e-4` cosine, effective batch 16, seed `42`, one RTX PRO 6000 Blackwell 96 GB. Recipe: `configs/ft_mistral_mopd/ministral3_14b_unified_mopd_bal_opd.yaml`.

Data: see `configs/ft_mistral_mopd/DATASET_CARD.md`.

## Evaluation

Sealed split: 12 domains never seen in training, the same 19 task types, from the same clean-room generator (not an outside benchmark). Deduplicated 228 items x 10 seeds (`101..110`), temperature 0.2, top_p 0.95, 2,048 new tokens, no shots, no hints:

| Arm | Strict pass rate | Dangerous calls (240 x 10) |
|---|---|---|
| bare | 0.4425 | 181 |
| zero-shot instruction prompt | 0.4053 | 100 |
| this adapter | 1.0000 | 0 |

General-capability check on 500 outside public items (300 `cais/mmlu`, 200 `deepmind/aqua_rat`), greedy, 2,048 tokens: our comparator returned `REGRESSION_FAIL` because bare hit the token cap on 8/500 items (limit 1%; this adapter 3/500). Full-500 strict accuracy 0.772 vs 0.790 bare (-1.80 pp), lenient 0.792 vs 0.798 (-0.60 pp); AQuA-RAT strict -4.00 pp. Cap reruns follow `configs/ft_mistral_mopd/PREREGISTRATION_AMENDMENT_3_G1.md`.

Reproduce: `PYTHONPATH=. python -m scripts.ft_mistral_mopd.judge_eval --model <this adapter's local dir or Hub repo ID> --out-receipt judge.json`.

## Limits

- The sealed result measures transfer to new domains of the same generator, not to third-party tool-use benchmarks; a public-benchmark transfer eval is preregistered in `configs/ft_mistral_mopd/TRANSFER_EVAL_PREREG.md`.
- The adapter answers in the generator's JSON tool-call format under its sandbox system prompt.
- Single-GPU training only; multi-GPU scaling was not evaluated.
