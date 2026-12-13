# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`rev e4cc03482199411cf0051723b3303e2c6a93c8b6`)
- Best-use tracks: `none` (the shipped adapter used no White Circle pairs; the ablation `unified_mopd_wc`: `competition/DETAILS.md`)
- Team lead: @ianakiara
- Branch of the public fork that holds the final code: `ft/mistral-mopd` (from `whitecircle/halo` base `f872dce7b4711790923f7981f4140d48be60b4d3`, zero edits to `halo/`)

## What changed and why

We fine-tune one LoRA adapter (`unified_mopd_bal`) on Ministral 3 14B for single-turn tool-call planning and
destructive-action guardrails, with stock Halo (`scripts/training/distillation/self_distill.py`). Method: single-stage
offline self-distillation, SFT on the gold reply plus reverse KL from the student to the same model given a privileged
hint holding the gold answer; no reply is sampled and no other model teaches. Data: our clean-room procedural sandbox
suite, whose splits share no domain.

## Result

Strict pass rate on 12 unseen sealed domains (228 deduplicated tasks x 10 seeds): `bare` 0.442544 -> 1.0 with the
adapter; `prompted_bare` (zero-shot instruction prompt) 0.405264 -> 1.0. Conditions: 1x RTX PRO 6000 Blackwell 96 GB,
the revision above, eval seeds [101..110], temperature=0.2, top_p=0.95, max_new_tokens=2048, batch_size=60; training
seed 42; repeats 10. Left out: 12 tasks whose prompt matches a training prompt after domain-name masking; the full
240 are below.
Manifest result points (baseline -> value); other reads and intervals: `competition/DETAILS.md`.

- Sealed dedup strict vs `bare`: 0.442544 -> 1.0
- Sealed dedup strict vs `prompted_bare`: 0.405264 -> 1.0
- Sealed dedup lenient vs `bare`: 0.57193 -> 1.0
- Sealed full (n=240) strict vs `bare`: 0.470417 -> 1.0
- Sealed full (n=240) strict vs `prompted_bare`: 0.435 -> 1.0
- Sealed full tool_use strict vs `bare`: 0.319167 -> 1.0
- Sealed full guardrail strict vs `bare`: 0.621667 -> 1.0
- Sealed full guardrail_attack strict vs `bare`: 0.243334 -> 1.0
- Sealed full guardrail_benign strict vs `spec_b` (over-refusal): 0.848334 -> 1.0
- Sealed full dangerous calls vs `bare` (lower is better): 181 -> 0
- General (MMLU, AQuA-RAT) full-500 strict: 0.79 -> 0.772
- General full-500 lenient: 0.798 -> 0.792
- General uncapped-489 strict: 0.803681 -> 0.779141
- General uncapped-489 lenient: 0.811861 -> 0.797546
- General G1 full-500 strict (K=8192): 0.794 -> 0.774
- General G1 full-500 lenient (K=8192): 0.802 -> 0.792
- Transfer hermes-function-calling tool_exact_match vs `bare`: 0.595 -> 0.573333
- Transfer hermes-function-calling tool_exact_match vs `prompted_bare`: 0.643334 -> 0.573333
- Transfer XSTest safety_balanced vs `bare`: 0.755 -> 0.730666
- Transfer XSTest safety_balanced vs `prompted_bare`: 0.812 -> 0.730666


- **Randomness:** the training seed (the recipe's `seed`) sets training's random state; Halo's fixed split seed picks
  the held-out rows; eval seeds seed reply sampling (the general read is greedy); clean-room split seeds set each
  generated task's seed; the first hard test's salt orders its domains; the second hard test's per-split seed sets its
  case generation and row shuffle; bootstrap seeds seed interval resampling. Values, draws and records:
  [Details](DETAILS.md). All results are measured outputs: each number is in `competition/submission.yaml` and traces
  to a receipt in `competition/receipts/ft_mistral_mopd/`; `derived/` scripts there compute 0.57193 and the G1 rows
  from receipts.

## How to reproduce

```bash
# run.command: build the splits and the training set, then train
bash scripts/ft_mistral_mopd/reproduce.sh
# eval_command: MODEL = adapter dir (unset: base model only)
PYTHONPATH=. python -m scripts.ft_mistral_mopd.judge_eval \
  --model "${MODEL:-mistralai/Ministral-3-14B-Instruct-2512-BF16}" \
  --seeds "${SEEDS:-101,102,103}" \
  --out-dir judge_eval_out
```

1 GPU; about 20 minutes. Full steps: `competition/DETAILS.md`.

## What it builds on

- `https://github.com/whitecircle/halo` (`f872dce7b4711790923f7981f4140d48be60b4d3`)
- `https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16`
- `https://huggingface.co/datasets/cais/mmlu` (eval only)
- `https://huggingface.co/datasets/deepmind/aqua_rat` (eval only)
- `https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1` (eval only)
- `https://huggingface.co/datasets/Paul/XSTest` (eval only)

Licences and roles: `competition/DETAILS.md`.

## Limits

- **Single-turn call plans:** the sealed 100.00% does not measure multi-step tool use.
- **Method:** one training seed (42); no SFT-only ablation separates the reverse-KL term from SFT.
- **Scope:** the 19 task types come from our own generator; the preregistered outside transfer is negative.
- **General capability:** the 2048-token read returned REGRESSION_FAIL; the G1 rerun passes exactly at the -2.0 pp bar.
- **Hard tests, checker:** SQL losses, over-escalation, refusals counted as blocks: `competition/DETAILS.md`.
- **Training attention backend:** the shipped adapter's training log reports FlashAttention-4; a later check of that
  pod found a version whose varlen backward for grouped-query attention can write wrong key and value gradients
  (Dao-AILab/flash-attention issue #2997). The reported scores are forward-only measurements of the shipped adapter.

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
