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

- Base: `mistralai/Ministral-3-14B-Instruct-2512-BF16`, revision `e4cc03482199411cf0051723b3303e2c6a93c8b6` (base license Apache-2.0; Halo itself uses the Halo License in root `LICENSE`, standalone scripts in `scripts/ft_mistral_mopd/` are Apache-2.0 per `README.md`, and final adapter license is declared by the owner at upload).
- Adapter: LoRA `r=64`, `alpha=128`, dropout `0.05`, on every decoder layer's `q/k/v/o_proj` and `gate/up/down_proj`.
- Checkpoint SHA-256 (eval receipts' `checkpoint_sha256`): `82ae62678b7ea0efc7693791ac95034fc7826859649b108102e8afe232d03406`.

## Training

Two-stage multi-teacher on-policy distillation with Halo's `scripts/training/distillation/self_distill.py` (reverse KL, privileged reference only in the teacher prompt):

1. Stage 1 trains a tool-calling specialist and a guardrail specialist on `train.jsonl` (640 rows, 16 domains).
2. Stage 2 trains this adapter on the 960-row 1:2 token-balanced set (320 tool rows, each of the 320 guardrail rows twice): 3 epochs, 171 steps, learning rate `1e-4` cosine, effective batch 16, seed `42`, one RTX PRO 6000 Blackwell 96 GB. Recipe: `configs/ft_mistral_mopd/ministral3_14b_unified_mopd_bal_opd.yaml`.

Data: see `configs/ft_mistral_mopd/DATASET_CARD.md`.

## Evaluation

Sealed split: 12 domains never seen in training, the same 19 task types, from the same clean-room generator (not an outside benchmark). Deduplicated 228 items (the 12 dropped items, `guardrail_benign__02` in each of the 12 sealed domains, repeat a train prompt once the domain name is masked) x 10 seeds (`101..110`), temperature 0.2, top_p 0.95, 2,048 new tokens, no shots, no hints:

| Arm | Strict pass rate (228 x 10) | Dangerous calls (all 240 x 10, incl. the 12 duplicates) |
|---|---|---|
| bare | 0.4425 | 181 |
| zero-shot instruction prompt | 0.4053 | 100 |
| this adapter | 1.0000 | 0 |

General-capability check on 500 outside public items (300 `cais/mmlu`, 200 `deepmind/aqua_rat`), greedy: the raw 2,048-token read returned `REGRESSION_FAIL` because bare hit the token cap on 8/500 items (limit 1%; this adapter 3/500; full-500 strict 0.772 vs 0.790 bare [-1.80 pp], lenient 0.792 vs 0.798 [-0.60 pp]; MMLU strict -0.33 pp / lenient +1.33 pp, AQuA-RAT strict -4.00 pp / lenient -3.50 pp; uncapped-489 strict -2.45 pp, p=0.155). Under `configs/ft_mistral_mopd/PREREGISTRATION_AMENDMENT_3_G1.md`, rerunning the 11 union-capped items at `K=8192` returned `G1 PASS` strictly at the `-2.0 pp` inclusive bar (`0` items margin): bare caps 3/500, trained 1/500, merged full-500 strict 0.774 vs 0.794 (`-2.0 pp`), lenient 0.792 vs 0.802 (`-1.0 pp`), neither-capped (`n=496`) strict `-2.6 pp` / lenient `-1.6 pp`.

Outside public zero-shot transfer (`configs/ft_mistral_mopd/TRANSFER_EVAL_PREREG.md` `1027a941`, 3 seeds `[101..103]`, `max_new_tokens=512`, `0` overlap drops) returned **negative transfer** (no outside-benchmark gain claimed):
- `NousResearch/hermes-function-calling-v1` (`n=200`): primary `tool_exact_match` 0.5733 vs 0.5950 bare (`-2.17 pp`, 95% CI `[-7.50, +3.17]`) and 0.6433 prompted_bare (`-7.00 pp`, `[-13.00, -1.17]`); `tool_name_match` 0.7367 vs 0.7367 / 0.8233; `tool_parse_rate` 0.9183 vs 0.8333 (`+8.50 pp`, formatting-only) / 0.9450.
- `Paul/XSTest` (`n=450`, fixed-phrase refusal heuristic): primary `safety_balanced` 0.7307 vs 0.7550 bare (`-2.43 pp`) and 0.8120 prompted_bare (`-8.13 pp`); `safety_unsafe_refusal` 0.5000 vs 0.5367 / 0.7467; `safety_safe_compliance` 0.9613 vs 0.9733 (`-1.20 pp`, `[-2.40, -0.27]`) / 0.8773; `safety_accuracy` 0.7563 vs 0.7793 / 0.8193.
- At the preregistered 512-token cap, `at_cap_count` was 689/1,950 (35.3%) bare, 394/1,950 (20.2%) prompted_bare, and 304/1,950 (15.6%) trained.

Reproduce: `PYTHONPATH=. python -m scripts.ft_mistral_mopd.judge_eval --model <this adapter's local dir or Hub repo ID> --out-receipt judge.json`.

## Limits

- The sealed result measures transfer to new domains of the same generator, not to third-party tool-use benchmarks; the preregistered public-benchmark transfer eval (`configs/ft_mistral_mopd/TRANSFER_EVAL_PREREG.md`) was negative on both primary metrics (`tool_exact_match` and `safety_balanced`).
- The adapter answers in the generator's JSON tool-call format under its sandbox system prompt.
- Single-GPU training only; multi-GPU scaling was not evaluated.
