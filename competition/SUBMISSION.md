# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: `white-circle`
- Team lead: @ianakiara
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

## What it builds on

[Halo](https://github.com/whitecircle/halo) · [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) · [ReFT / DiReFT](https://arxiv.org/abs/2404.03592) · [Activated LoRA](https://arxiv.org/abs/2504.12397) · [Spider](https://yale-lily.github.io/spider) · [BIRD](https://bird-bench.github.io/) · [MMLU](https://huggingface.co/datasets/cais/mmlu) · [AQuA-RAT](https://huggingface.co/datasets/deepmind/aqua_rat) · [Further reading](cards/ft_nemotron_bounded_reft/MODEL_CARD.md#related-work)

## Limits

Full LoRA scored higher on Spider and BIRD. Real-DB and BIRD gains over the base remain uncertain. Both Tier-2 splits share a generator. ReFT slows generation and cannot fix first-token errors. [Controls and limits](SUBMISSION_DETAILS.md#limits)

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-12 / @anispiderman, 2026-12-12
