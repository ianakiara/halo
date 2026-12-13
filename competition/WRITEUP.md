# Classifier Studio · A support classifier from 20 conversations

Project team · [@ianakiara](https://github.com/ianakiara) and [@anispiderman](https://github.com/anispiderman)  
Team lead: @ianakiara

**Four examples per topic took Qwen3-0.6B from 20 to 53 matching tags on 60 synthetic development conversations.** On a second study with just the first message, the same adapter went from 17 to 35 matches out of 60. Those two views answer different questions for a support lead. How much can you organize from an existing inbox, and how much context does your team still need?

## The workflow

Start with an existing set of decisions, keep separate cases for evaluation, then try the small model on the same inputs as the current one. The local Studio app also supports reviewing generated practice chats. We measured the value of that step separately. The static showcase contains six recorded replays and the interactive results. The downloadable code covers data preparation, training and inference.

## What we taught Qwen

We used [stock Halo](https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32) to train a rank-16 LoRA on [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). The model scores the next token among account, billing, delivery, refund and technical with thinking disabled. The prompt and choices are identical before and after training.

We reserved 60 support cases from the [public training split](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/fa01e869d676b3098f6d1546f3c6594fa1230ea2). Each reference is the highest-probability topic in the synthetic teacher distribution. Four per topic were sampled from the remaining pool using draw seed 0. The training and development rows share no normalized full conversations or opening lines. We used the development data to compare approaches, including the choice of this adapter.

## Two views of the inbox

| Model | Support conversations · 60 | First messages · 60 |
|---|---:|---:|
| Qwen, same prompt | 20 | 17 |
| Browser classifier with 20 examples | 39 | 19 |
| **Qwen with 20 examples** | **53** | **35** |
| Fresh fit with the same 20 examples | 52 | 39 |
| Qwen with 20 examples and two reviewed drafts | 52 | 33 |

The original adapter corrected 36 development answers and introduced three new errors. The plain model assigned “technical” 52 times. The browser classifier is a useful low-cost baseline for the same examples. Changing the order of scoring to 17, 29 or 43 preserved all predictions for each fixed checkpoint. The two 20-chat fits used the same training seed, 17. Variation across training seeds remains open.

In 51 of the 60 conversations, support had already replied. For a second test, a Codex agent wrote 60 new English requests. A separate Codex agent assigned tags without seeing the intended answers. Both agreed on all 60 before predictions. The trained model matched 23/30 direct requests and 12/30 requests with competing cues. Against plain Qwen it corrected 27 and lost nine. A five-example prompt matched 16. These are synthetic comparisons with no independent human outcomes. Use suggestions for staff review and evaluate with your own team before automating assignments.

## Can a smaller model learn the decisions a team already makes?

We tested the import workflow with 59 fictional support requests. We specified a topic for each request before DeepSeek wrote it. HY4 independently returned the same topic on all 59. We gave Qwen 44 examples and reserved three requests per topic, 15 in all.

Plain Qwen matched eight tags. The model trained on 44 decisions matched 14, one fewer than HY4. Adding two reviewed examples changed which request Qwen missed and kept the total at 14. With your own data, importing prior decisions measures agreement. Including independent labels lets you compare both models against those labels.

## Platforms used

- **White Circle Halo and RunPod.** We used Halo supervised fine-tuning on one RTX PRO 6000. The original 20-chat fit took 134.846 seconds in a 624-second four-model job. The [standalone rerun](../evidence/one-gpu.json) started with an empty cache. Its full command took 494.936 seconds, including 129.593 seconds of training. We used supervised fine-tuning. White Circle Guard and reinforcement learning are outside this study.
- **Hugging Face.** Qwen supplies the base weights and Typed Decisions supplies the exact training and development inputs. Both resources declare Apache-2.0. See the source pins above and the reconstruction manifest.
- **OpenRouter.** Five DeepSeek V4.1 Flash calls created practice chats. Local screening advanced three and HY4 Flash and Nemotron each judged those three. A simulated review retained two. On development, adding them fixed five answers and lost six. The 20-example adapter contains no OpenRouter additions. The separate import study used seven calls to write and tag 59 fictional requests. Combined provider receipts total 18 calls and $0.001649226, excluding GPU time. No private customer traces were used.

## Reproduce and extend

The recipe ZIP contains the individual training and evaluation scripts below. In the competition code package, run `python -B reproduce_studio.py` from the repository root to train and score both models in three orders. The script writes to fresh scratch space. For an existing local adapter, use `--adapter PATH --device cpu` to score without training.

The recipe uses seed 17, 40 updates, batch size four, completion-only SFT, a 1,024-token context and learning rate 0.0001. Run from the pinned Halo environment. Use the same evaluator for both checkpoints. The [guide](../public20/CLI.md) includes offline, CPU, single-prediction and custom JSONL modes.

```sh
export RUNS="$(mktemp -d)"
python -B public20/train.py --online --out "$RUNS/public20"
for seed in 17 29 43
do
  python -B public20/evaluate.py --online --model base --seed "$seed"
  python -B public20/evaluate.py --online --model "$RUNS/public20/model/checkpoint-40" --seed "$seed"
done
```

For the separate first-message check, add `--data evidence/first-contact.jsonl --device cpu` and use order 101. We ran that check separately from the timed GPU command.

The saved adapter reproduced all its GPU development predictions on CPU. Retraining with the same data, configuration and seed yielded different weights. Six of 60 development predictions changed, with two gains, three losses and one different wrong answer. The fresh fit scored 52 on development and 39 on first messages. We kept the original checkpoint, which scored 53 and 35.

## Roadmap

1. Use independent staff labels for new, consented first messages, with one group per related thread.
2. Test when to defer a suggestion to a person. Report errors by topic and the proportion handled.
3. Measure time and corrections saved against the team’s current workflow, including the effort to review generated examples.
