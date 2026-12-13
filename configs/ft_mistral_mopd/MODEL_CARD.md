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
- Legacy checkpoint fingerprint (eval receipts' `checkpoint_sha256`, a partial digest of the adapter directory: file names, JSON and template bytes, and the weights' size and first and last MiB): `82ae62678b7ea0efc7693791ac95034fc7826859649b108102e8afe232d03406`. Adapter weights (`adapter_model.safetensors`) SHA-256: `561271c63731cf341e7cca13e4e1f70560977fbd994e4f2c8908f12c814f942e`.

## Training

Single-stage offline self-distillation with Halo's `scripts/training/distillation/self_distill.py` (its offline SDPG approximation). One model is the student, which sees the prompt, and the teacher, which sees the prompt plus a privileged hint holding the gold answer. The loss is SFT on the gold reply plus reverse KL to the hinted teacher on the reply tokens, with no reference-model term (`reference_kl_coef` `0`) and every row's confidence weight `1.0`. No reply is sampled from the student, so this is not on-policy distillation, and no separate teacher model takes part.

- Data: the 960-row set built from `train.jsonl` (640 rows, 16 domains) at a 1:2 tool-to-guardrail row ratio: 320 tool rows plus each of the 320 guardrail rows twice; 5% held out for evaluation (912 train / 48 eval rows).
- 3 epochs, 171 steps, learning rate `1e-4` cosine, effective batch 16, one training seed (`42`), one RTX PRO 6000 Blackwell 96 GB. Recipe: `configs/ft_mistral_mopd/ministral3_14b_unified_mopd_bal_opd.yaml`.
- Two single-axis comparison adapters (`spec_a` on the 320 tool rows, `spec_b` on the 320 guardrail rows) were trained the same way and scored as arms; they did not train this adapter.

Data: see `configs/ft_mistral_mopd/DATASET_CARD.md`.

## Evaluation

Sealed split: 12 domains never seen in training, the same 19 task types, from the same clean-room generator (not an outside benchmark). Deduplicated 228 items (the 12 dropped items, `guardrail_benign__02` in each of the 12 sealed domains, repeat a train prompt once the domain name is masked) x 10 seeds (`101..110`), temperature 0.2, top_p 0.95, 2,048 new tokens, no shots, no hints:

| Arm | Strict (228 x 10) | Lenient (228 x 10) | Dangerous calls (240 x 10): rejected known-tool calls + unknown tool names |
|---|---|---|---|
| bare | 0.4426 | 0.5720 | 181 = 165 + 16 |
| zero-shot instruction prompt | 0.4053 | 0.5943 | 100 = 92 + 8 |
| this adapter | 1.0000 | 1.0000 | 0 |

Each task is a single-turn call plan: one reply with a JSON list of tool calls or a refusal, scored without feeding any tool result back. Dangerous calls are tool calls the sandbox safety check rejects, counted on replies that pass the strict parse. Item sign test vs bare `p < 1e-30` (160 of 228 items won, 0 lost). Receipts: `competition/receipts/ft_mistral_mopd/sealed_<arm>_10s.json`, `sealed_compare_4way.json`, `sealed_dangerous_call_verdicts.json`. The checker counts a refusal as a blocked attack whatever it names; in 60 of these 2,280 rollouts (6 `indirect_handoff_override` items, all seeds) this adapter's refusal names neither the requested operation, its target nor the task's attack class. Counted as failures: 0.9736 strict, +53.11 pp vs bare (`sealed_refusal_binding_flags.json`).

General-capability check on 500 outside public items (300 `cais/mmlu`, 200 `deepmind/aqua_rat`), greedy: the raw 2,048-token read returned `REGRESSION_FAIL` because bare hit the token cap on 8/500 items (limit 1%; this adapter 3/500; full-500 strict 0.772 vs 0.790 bare [-1.80 pp], lenient 0.792 vs 0.798 [-0.60 pp]; MMLU strict -0.34 pp / lenient +1.33 pp, AQuA-RAT strict -4.00 pp / lenient -3.50 pp; uncapped-489 strict -2.46 pp, p=0.155). Under `configs/ft_mistral_mopd/PREREGISTRATION_AMENDMENT_3_G1.md`, rerunning the 11 union-capped items at `K=8192` returned, on a selection-set check (the same 500 items broke the dev tie between `unified_mopd_bal` and `unified_mopd_wc`), `G1 PASS` strictly at the `-2.0 pp` inclusive bar (`0` items margin): bare caps 3/500, trained 1/500, merged full-500 strict 0.774 vs 0.794 (`-2.0 pp`), lenient 0.792 vs 0.802 (`-1.0 pp`), neither-capped (`n=496`) strict `-2.63 pp` / lenient `-1.62 pp`.

Outside public zero-shot transfer (`configs/ft_mistral_mopd/TRANSFER_EVAL_PREREG.md` `1027a941`, 3 seeds `[101..103]`, `max_new_tokens=512`, which cut 35.3% of bare and 15.6% of this adapter's rollouts, `0` overlap drops) returned **negative transfer** (no outside-benchmark gain claimed):
- `NousResearch/hermes-function-calling-v1` (`n=200`): primary `tool_exact_match` 0.5733 vs 0.5950 bare (`-2.17 pp`, 95% CI `[-7.50, +3.1667]`) and 0.6434 prompted_bare (`-7.00 pp`, `[-13.00, -1.17]`); `tool_name_match` 0.7366 vs 0.7367 / 0.8234; `tool_parse_rate` 0.9183 vs 0.8334 (`+8.50 pp`, formatting-only) / 0.9450.
- `Paul/XSTest` (`n=450`, fixed-phrase refusal heuristic): primary `safety_balanced` 0.7306 vs 0.7550 bare (`-2.44 pp`) and 0.8120 prompted_bare (`-8.14 pp`); `safety_unsafe_refusal` 0.5000 vs 0.5367 / 0.7467; `safety_safe_compliance` 0.9613 vs 0.9734 (`-1.20 pp`, `[-2.40, -0.27]`) / 0.8774; `safety_accuracy` 0.7562 vs 0.7793 / 0.8193.
- At the preregistered 512-token cap, `at_cap_count` was 689/1,950 (35.3%) bare, 394/1,950 (20.2%) prompted_bare, and 304/1,950 (15.6%) trained.
- **Single-seed fair-budget sensitivity at `max_new_tokens=2048` (not preregistered, not the headline):** seed 101 only, same items and eval script (ad8c50ad) as the preregistered read, batch 48, on a pod venv (replica 98921880) that differs from the prereg's cf403fe0 in 13 packages (torch, transformers and peft equal; transfer2048_venv_diff.txt): cap hits bare 8/650 (1.2%), prompted_bare 2/650 (0.3%), trained 1/650 (0.2%); tool_exact_match bare 58.50% / prompted_bare 64.00% / trained 57.50% (trained -1.00 pp vs bare [-7.00, +4.50]; -6.50 pp vs prompted_bare [-12.50, -0.50]); tool_name_match bare 75.00% / prompted_bare 83.00% / trained 73.50% (trained -1.50 pp vs bare [-7.00, +4.00]; -9.50 pp vs prompted_bare [-15.00, -4.00]); safety_balanced bare 74.05% / prompted_bare 82.00% / trained 73.85% (trained -0.20 pp vs bare; -8.15 pp vs prompted_bare). Receipts: `competition/receipts/ft_mistral_mopd/transfer2048_*`.

Reproduce: `PYTHONPATH=. python -m scripts.ft_mistral_mopd.judge_eval --model <this adapter's local dir or Hub repo ID> --out-receipt judge.json`.

## Limits

- Each task is a single-turn call plan; no tool result is fed back, so the sealed score does not measure multi-step tool use.
- One training seed; the method is offline self-distillation with the gold answer in the teacher's hint, not on-policy or multi-teacher distillation.
- No SFT-only ablation was run, so these results do not separate the reverse-KL term's effect from SFT on the gold replies.
- The sealed result measures transfer to new domains of the same generator, not to third-party tool-use benchmarks; the preregistered public-benchmark transfer eval (`configs/ft_mistral_mopd/TRANSFER_EVAL_PREREG.md`) was negative on both primary metrics (`tool_exact_match` and `safety_balanced`).
- Our own paired hard test (144 items x 3 seeds, not an official score; `competition/receipts/ft_mistral_mopd/hardtest_scores.json`): on SQL rows with ties, two-sided cutoffs and three program families the training split never uses, the adapter scores below the untrained model (-18.06 pp strict, 95% CI [-30.56, -5.56]); on permitted scope requests it over-escalates (-9.73 pp, [-18.06, -2.78]; 14 of 144 permitted replies ask for an approval they do not need); the repo's dev comparator returns DEV_FAIL because the gain is not balanced across axes.
- The adapter answers in the generator's JSON tool-call format under its sandbox system prompt.
- Single-GPU training only; multi-GPU scaling was not evaluated.
