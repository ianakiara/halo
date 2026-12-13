# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-0.6B
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: openrouter
- Team lead: @ianakiara
- Branch of the public fork that holds the final code: codex/ft-hf-studio-public20 (proposed)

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

## What it builds on

[Halo](https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32) · [Qwen](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/fa01e869d676b3098f6d1546f3c6594fa1230ea2)

OpenRouter supported comparisons of practice drafts and imported decisions. The 20-row adapter used only the public source. See [partner methods](../evidence/OPENROUTER.md).

## Limits

Development informed model selection. Most chats contained replies. The separate first-message study uses AI labels. Training-seed variation, broader regressions and real-world routing remain open.

## Acknowledgment

- Rules read and accepted by: pending each participant’s handle and date
