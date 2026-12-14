# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`rev e4cc03482199411cf0051723b3303e2c6a93c8b6`)
- Best-use tracks: `white-circle`, `lovable` (White Circle: 640 Guard API calls, 0 errors, 75 flagged, one input when curating the 531 SMPO pairs of the `unified_mopd_wc` ablation; the shipped `unified_mopd_bal` adapter does not use them. Lovable hosts our showcase. See Platforms used.)
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: `ft/mistral-mopd` (from `whitecircle/halo` base `f872dce7b4711790923f7981f4140d48be60b4d3`, zero edits to `halo/`)

## What changed and why

We fine-tune one LoRA adapter (`unified_mopd_bal`) on Ministral 3 14B for single-turn tool-call planning and
destructive-action guardrails, with stock Halo (`scripts/training/distillation/self_distill.py`). Method: single-stage
offline self-distillation, SFT on the gold reply plus reverse KL from the student to the same model given a privileged
hint holding the gold answer; no reply is sampled and no other model teaches. Data: our clean-room procedural sandbox
suite, whose splits share no domain.

## Result

Strict pass rate on 12 unseen sealed domains (228 deduplicated tasks x 10 seeds): `bare` 0.442544 -> 1.0 with the
adapter; `prompted_bare` (zero-shot instruction prompt) 0.405264 -> 1.0. The sealed checker counts any refusal as a
blocked attack; counting the 60 refusals that name neither the requested operation, its target nor the attack class as
failures gives 97.36% (`competition/receipts/ft_mistral_mopd/sealed_refusal_binding_flags.json`). Conditions: 1x RTX PRO 6000 Blackwell 96 GB,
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
- General G1 full-500 strict (K=8192; selection-set check): 0.794 -> 0.774
- General G1 full-500 lenient (K=8192; selection-set check): 0.802 -> 0.792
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

1 GPU; about 20 minutes. Full steps: `competition/DETAILS.md`. Set `OUT_DIR` to a directory outside the checkout for
the trained adapter (default `artifacts/ft_mistral_mopd/runs/...` inside it). The data steps write `data/ft_mistral_mopd/`
and `eval_command` writes `judge_eval_out/` inside the checkout; both paths are fixed in the scored scripts.

Judges score the published adapter by running `finetune.eval_command` with `MODEL=Anivashisht/ft-mistral-mopd` and `ADAPTER_REVISION=8ffa4735240d3dc5d5b9e6a7c2adb099fec59be8`; with `MODEL` unset it scores the base model.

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
  The same 500 general items broke the dev tie between `unified_mopd_bal` and `unified_mopd_wc`, so G1 is a
  selection-set check, not an independent retention test.
- **Hard tests, checker:** SQL losses, over-escalation, refusals counted as blocks: `competition/DETAILS.md`.
- **Training attention backend:** the shipped adapter's training log reports FlashAttention-4; a later check of that
  pod found a version whose varlen backward for grouped-query attention can write wrong key and value gradients
  (Dao-AILab/flash-attention issue #2997). The reported scores are forward-only measurements of the shipped adapter.
- **Tool-call parser:** the native `[TOOL_CALLS]` regex (`scripts/ft_mistral_mopd/sandbox_tools.py:69`) is non-greedy,
  so a valid call whose arguments hold a nested object or list is cut at the first inner closing bracket and fails
  strict parsing. The scored receipts use this parser.

## Platforms used

- White Circle: White Circle Guard API (deployment halo-ft-mistral-tool-guard), called only while curating training data and never at eval: 640 calls on guardrail-task rollouts, 0 errors, 75 flagged (competition/receipts/ft_mistral_mopd/wc_smpo_dataset_receipt.json). The flags were one input when curating the 531 SMPO preference pairs for the unified_mopd_wc ablation: a rollout became a rejected example when the strict sandbox verifier failed it or the Guard flagged it (scripts/ft_mistral_mopd/build_mopd_datasets.py:181-194; configs/ft_mistral_mopd/PREREGISTRATION_AMENDMENT_2.md:26). The shipped adapter, unified_mopd_bal, does not use those pairs: both arms tied at 0.990 dev strict and unified_mopd_bal won on the full-500 general check (strict -1.8 pp vs -2.0 pp; competition/receipts/ft_mistral_mopd/selection_receipt_v2.json).
- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/ft-mistral/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/c8ce711b232d7bb967175f45d4174169e83d6e5d/public/ft-mistral.
- Hugging Face: hosts this writeup (Space), the agent trajectories dataset, the adapter, the training data and the eval data.
- RunPod: training and evaluation on NVIDIA RTX PRO 6000.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
