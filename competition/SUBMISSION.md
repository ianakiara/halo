# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-0.6B
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `openrouter`, `lovable`
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: codex/ft-hf-studio-public20

## What changed and why

Classifier Studio helps teams with a small labeled inbox. Four chats per topic teach Qwen a five-way tagging task. We used completion-only LoRA with stock White Circle Halo. The base and adapter rank identical tag words under the same prompt.

## Result

**20 → 53 matches out of 60 synthetic development chats.** On a separate synthetic first-message study, agreement rose from 17 to 35 out of 60. The second study used a Codex author and a separate blind Codex reviewer.

| Development order | Base | 20-chat adapter |
|---|---:|---:|
| 17 | 20 | 53 |
| 29 | 20 | 53 |
| 43 | 20 | 53 |

These three orders score the original checkpoint. The [one-GPU rerun](../evidence/one-gpu.json) used the same 20 chats and seed 17. It matched 52 of 60 development tags in all three orders, then 39 first messages in a separate CPU check. The standalone command took 8.25 minutes on one RTX PRO 6000.

## How to reproduce

From the submission branch on the stock Halo image, run `python -B reproduce_studio.py` to train from an empty cache and score both models in three orders. The individual commands are below.

```sh
export RUNS="$(mktemp -d)"
python -B public20/train.py --online --out "$RUNS/public20"
python -B public20/evaluate.py --online --model base --seed 17
python -B public20/evaluate.py --online --model "$RUNS/public20/model/checkpoint-40" --seed 17
```

Repeat scoring with seeds 29 and 43. See [the guide](../public20/CLI.md) and [results](../evidence/study.json).

To score the published adapter with `finetune.eval_command`, set `MODEL=Anivashisht/ft-hf-classifier-studio-qwen3-0.6b` and `REVISION=5a8ab1e0a7b729e91572b5596003c3e70cbcca64` (`extra.public_model_revision`): the evaluator requires `--revision` for a Hub adapter.

## What it builds on

[Halo](https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32) · [Qwen](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/fa01e869d676b3098f6d1546f3c6594fa1230ea2)

OpenRouter supported comparisons of practice drafts and imported decisions. The 20-row adapter used only the public source. See [partner methods](../evidence/OPENROUTER.md).

- Comparison arms and model IDs (all through OpenRouter; [usage](../evidence/openrouter.json)): practice drafts by `deepseek/deepseek-v4.1-flash-1017` (5 calls), reviewed by `tencent/hy4-flash` and `nvidia/nemotron-3.5-super-vl:free` (3 calls each); the fictional import made 7 more calls, and `tencent/hy4-flash` agreed with the requested topics on 59 of 59. The first-message study used a Codex author and a separate blind Codex reviewer (model ID not recorded). The published adapter used no teacher model: its 20 training rows come only from `LocalLLaMA/typed-decisions`, with 0 OpenRouter rows. Raw provider outputs are not published.

## Limits

Development informed model selection. Most chats contained replies. The separate first-message study uses AI labels. Training-seed variation, broader regressions and real-world routing remain open.

## Platforms used

- OpenRouter: OpenRouter supplied 11 draft/review calls and 7 fictional import calls for $0.001649226 total. The 20-example model uses public data only. See evidence/OPENROUTER.md.
- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/ft-hf/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/c8ce711b232d7bb967175f45d4174169e83d6e5d/public/ft-hf.
- Hugging Face: hosts this writeup (Space), the agent trajectories dataset, the adapter, the training data and the eval data.
- RunPod: training and evaluation on NVIDIA RTX PRO 6000.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI).

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
