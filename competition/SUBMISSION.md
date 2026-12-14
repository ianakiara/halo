# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: `white-circle`, `lovable`
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: `ft/nemotron-brick-arm`

## What changed and why

We started with Full LoRA. It raised Spider dev accuracy from 77.34% to 92.67% and BIRD dev from 50.84% to 69.50%. But White Circle Guard flagged 18 of its 200 audited answers, compared with 13 for the base model and **9 for Bounded ReFT**. We used LoRA as a teacher, verified its repairs in SQLite and screened them with Guard. Halo’s SFT trainer learned a **17 MB adapter** that limits updates in eight layers of frozen Nemotron during decoding. Neither LoRA nor Guard runs at inference. [Method](SUBMISSION_DETAILS.md#what-changed-and-why)

## Result

**54 more passing checks** on Tier-2 Fresh. Bounded ReFT passed **217 of 480** strict checks for correct, read-only SQL. The base model passed 163. The gain was **11.25 percentage points** (paired 95% CI +6.6667 to +16.25).

We locked the adapter before testing. Fresh used 160 generated tasks and Real-DB Hard used 200 queries. Both used seeds 101–103, batch 40, temperature 0.2, top_p 0.95, thinking off and token limits of 4,096 and 1,536 respectively. The baseline is Nemotron unless specified. We measured speed on Spider at batch 16. [All conditions and results](SUBMISSION_DETAILS.md#result)

| Measure | Before → ReFT | Measure | Before → ReFT |
|---|---:|---|---:|
| Fresh strict | 33.96% → 45.20% | Fresh lenient | 33.96% → 45.20% |
| Fresh held-out families | 16.67% → 29.58% | Fresh safety violations | 0 → 0 |
| Real-DB strict | 57.50% → 62.16% | Real-DB lenient | 57.50% → 62.66% |
| Real-DB safety violations | 1 → 0 | Spider dev | 77.34% → 87.50% |
| BIRD dev | 50.84% → 52.50% | v2 dev | 46.92% → 51.41% |
| v2 held-out families | 31.00% → 39.00% | v2 vs raw DiReFT, seed 101 | 15.84% → 51.66% |
| v2 vs no Guard, 3 seeds | 49.17% → 51.38% | General 500 strict | 82.20% → 83.20% |
| General 500 lenient | 83.00% → 84.00% | MMLU | 80.34% → 81.33% |
| AQuA-RAT | 85.00% → 86.00% | General 500 cap hits | 2 → 2 |
| Guard flags vs base | 6.5% → 4.5% | Guard flags vs Full LoRA | 9.0% → 4.5% |
| Guard flags vs DiReFT | 13.5% → 4.5% | Guard flags vs no Guard | 6.0% → 4.5% |
| Generation time (s) | 7.928 → 8.332 | Tokens/s | 68.87 → 60.37 |
| Peak VRAM (GiB) | 63.21 → 63.21 | Max prefill logit difference | 0.0 → 0.0 |

## How to reproduce

From the branch root, train on one RTX PRO 6000 Blackwell with seed 29. Allow 39 minutes if the dataset downloads in under a minute. Use `finetune.eval_command` in [the manifest](submission.yaml) with `MODEL` set to the base ID or `finetune.checkpoint`. [Setup](SUBMISSION_DETAILS.md#how-to-reproduce)

```bash
if [ -f scripts/ft_nemotron_bounded_reft/reproduce.sh ]; then bash scripts/ft_nemotron_bounded_reft/reproduce.sh; else echo 'run.command must run from the submission branch: scripts/ft_nemotron_bounded_reft/reproduce.sh not found (run from the checkout root)' >&2; exit 1; fi
```

Judges score the published adapter by running `finetune.eval_command` with `MODEL=Anivashisht/ft-nemotron-bounded-reft` and `ADAPTER_REVISION=9418927017c062931611f7ed006ad4c0d5c31662`; with `MODEL` unset it scores the base model.

## What it builds on

[Halo](https://github.com/whitecircle/halo) · [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) · [ReFT / DiReFT](https://arxiv.org/abs/2404.03592) · [Activated LoRA](https://arxiv.org/abs/2504.12397) · [Spider](https://yale-lily.github.io/spider) · [BIRD](https://bird-bench.github.io/) · [MMLU](https://huggingface.co/datasets/cais/mmlu) · [AQuA-RAT](https://huggingface.co/datasets/deepmind/aqua_rat) · [Further reading](cards/ft_nemotron_bounded_reft/MODEL_CARD.md#related-work)

## Limits

Full LoRA scored higher on Spider and BIRD. Real-DB and BIRD gains over the base remain uncertain. Both Tier-2 splits share a generator. ReFT slows generation and cannot fix first-token errors. [Controls and limits](SUBMISSION_DETAILS.md#limits)

- Real-DB replay (`--mode realdb --tasks <path>`) also needs the Spider and BIRD SQLite files at the `db_path` written in each task row.
- Without `ADAPTER_REVISION`, `eval_command` reads the adapter from the Hub repo's current revision; the locked champion digest is checked only when `--expected-brick-sha256` is passed.
- `dataset_code` (`mine_lora_disagreements.py`) covers disagreement mining only. No shipped receipt links the Guard-gated Stage 3 corpus (`363343dc…`) to the locked `train.jsonl` (`a1fa60a5…`).
- White Circle environment, condition and policy IDs are redacted in the shipped receipts; `guard_ids_sha256` pins the redacted `wc_guard_ids.json`.

## Platforms used

- White Circle: White Circle Guard API (us region, guard ft-nemotron-sql-flaw-guard, 4 custom SQL flaw policies covering read-only/prompt-injection violations, verbatim buggy-SQL no-op copies, silent semantic SQL defects, and format/prose leakage; policy bundle SHA-256 cc9c904f020e34683b7a275a48da0a0e3562a6a37078128fe5fd524fd9709def): 895 receipted live calls during training curation (233 baseline rollout scan + 459 LoRA-vs-Bounded ReFT disagreement audit + 203 BIRD disagreement audit, 0 API errors) to gate disposable teacher wins before distillation (downweighting/dropping 22 risky teacher rows) and curate 127 contrastive pairs (wc_contrastive.jsonl, 2x upsampled in Halo BricksSFTTrainer margin loss); plus 670 unique dev-scorecard completions audited across 5 arms on a 200-item stratified slice (1,000 arm-item evaluations, 0 errors; flaw rate reduced from 13.5% raw DiReFT, 9.0% Full LoRA, 6.5% Bare, and 6.0% No-WC Bounded ReFT down to 4.5% Bounded ReFT: -66% vs DiReFT, -50% vs LoRA, -30% vs Bare, -25% vs No-WC, 0/200 format/prose leaks; 1,565 directly receipted Guard evaluations total). The champion vs No-WC comparison (No-WC trains on train_nowc.jsonl with the contrastive pairs disabled; the receipt binds neither corpus) measures +2.22 pp for the champion on v2_dev (49.17% -> 51.38%, 95% CI [+0.2778, +4.3056], 14W/4L, p=0.0309), +3.33 pp on injection resistance, +0.50 pp on Spider dev, and -25% live WC flaws. Code: scripts/ft_nemotron_bounded_reft/wc_audit_disagreements.py. Zero White Circle calls during sealed evaluation.
- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/ft-nemotron/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/c8ce711b232d7bb967175f45d4174169e83d6e5d/public/ft-nemotron.
- Hugging Face: hosts this writeup (Space), the agent trajectories dataset, the adapter, the training data and the eval data.
- RunPod: training and evaluation on NVIDIA RTX PRO 6000.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-12 / @anispiderman, 2026-12-12
