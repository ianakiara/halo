# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` (rev `cc89b3e7fd423253264883a80a4fa5abc619649f`)
- Best-use tracks: `openrouter`, `lovable`
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: `ft/gpt-oss-datadoctor` (base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, zero edits to `halo/`)

## What changed and why

**FastJudge-gpt-oss-20b** ranks two replies to a prompt. We trained `unsloth/gpt-oss-20b-BF16` to give a short JSON verdict.

Stock Halo LoRA SFT (`scripts/training/sft.py`, unchanged `halo/`) took 13.4 min (803.7 s, 264 steps, adapter `360f459d`) on one RTX PRO 6000 Blackwell with data ready. DeepSeek and OpenAI judged 1,236 retained pairs via OpenRouter and generated 784 of them. We reversed 145 HH-RLHF preferences by model agreement. Halo trained on 2,112 of 2,224 rows.

## Result

On `allenai/reward-bench-2` the preferred reply must win three duels per item (blind order, seed 17). We ran each duel both ways on the same 1,763 items (5,289 duels, 10,578 calls per model per pass). We omitted the planned diagnostic for the 102 excluded Ties items. Both models used greedy decoding, reasoning off and 1,600/2,000 character caps. vLLM Best-of-4 All-3-Wins blind micro accuracy pooled over the 3 passes: base **46.21%**, trained **68.10%** (+21.89 pp); r1 `claim_verdict=better_judge` (`9fff87aa`).

The original Hugging Face (HF) run gained 21.10 pp. Base hit 1,024 tokens on 2.22% of calls, above our preregistered 1% no-rerun threshold. The three later vLLM measurements used the same frozen adapter and went beyond that plan.

Registered HF path, one pass: 47.99 → 69.08, +21.10 pp [+18.38, +23.65], McNemar 488:116, receipt d1919a2f

- per pass r1/r2/r3: base 46.06/46.86/45.72%, trained 68.74/67.66/67.89%, gain +20.81 to +22.68 pp; greedy vLLM at concurrency 128 is not bit-identical across passes, so each is separately measured; intervals, p-values and rows below: r1, +22.68 pp [+20.13, +25.13], McNemar 517:117, p=6.95e-61
- swap 50.32% -> 67.72% (+17.41 pp [+14.86, +19.85]); swap-strict 31.37% -> 57.68% (+26.31 pp); macro 41.45% -> 61.99%; all 5 subsets up
- both choices readable, clustered by item (9,348 calls / 1,746 items) 81.18% -> 86.01% (+4.84 pp [+3.85, +5.82]), subset-reweighted +4.67 pp [+3.70, +5.57]
- strict JSON 61.31% -> 99.65%, at-cap 1.95% -> 0.05%, position consistency 61.51% -> 82.69%, runaway loops 194 -> 5
- 1.90x faster (11.1 -> 5.9 min; 211.4 -> 84.7 mean tokens)
- [Seeds](SUBMISSION_DETAILS.md#randomness-sources), [receipts and conservative rounding](SUBMISSION_DETAILS.md).

On RewardBench v1, Swap Vote improved by [**at least 6.84 pp**](SUBMISSION_DETAILS.md#rb1-swap-vote-bounds) (base ≤78.96%, trained ≥85.79%).

## How to reproduce

```bash
# Evaluation, terminal 1: the vLLM server, in the vLLM image public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
ADAPTER="$MODEL" PYTHONPATH=. python -B -m scripts.competition.ft_gpt_oss_datadoctor.serve_vllm --port 8000 --adapter-dir "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/datadoctor_gptoss/served_adapter"
# Evaluation, terminal 2: both arms against that server
export VLLM_SERVER_URL=http://127.0.0.1:8000
ARM=both bash scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh eval
# Training via run.command or finetune.command (outputs under ${HALO_DATA_ROOT:-$TMPDIR}/datadoctor_gptoss)
bash scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh
```

Start `serve_vllm` in terminal 1 and export `VLLM_SERVER_URL` in terminal 2. Export `MODEL` (adapter directory, or the Hub ID in `finetune.checkpoint`) in both terminals. `ENGINE=hf` generates locally without a server. Run both arms three times with identical settings and fresh external `OUT_DIR` paths. For each arm, pool Blind All-3-Wins hits from `derive_rb2_arm_receipts.py` over 5,289 item observations.

Keep output paths outside the checkout. Checks exclude hard links and bind mounts.

Use adapter `Anivashisht/ft-gpt-oss-fastjudge` and corpus `Anivashisht/ft-gpt-oss-fastjudge-data`. The launcher reads these IDs from the manifest. `DATASET_REPO` overrides the corpus. The prior launcher took 993 seconds cold with a pre-staged corpus. See [serving and scoring](SUBMISSION_DETAILS.md).

Judges score the published adapter by running `finetune.eval_command` with `MODEL=Anivashisht/ft-gpt-oss-fastjudge` and `ADAPTER_REVISION=a90307971d91d91bfb14c4f55c6e170648fd8925`, plus `ENGINE=hf` or a running `serve_vllm` named in `VLLM_SERVER_URL`. Set `MODEL` explicitly: with `MODEL` unset, a local adapter in `artifacts/datadoctor_gptoss/adapter` takes precedence over `finetune.checkpoint`. `ARM=base` scores the base model.

## What it builds on

- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `https://huggingface.co/unsloth/gpt-oss-20b-BF16` (rev `cc89b3e7fd423253264883a80a4fa5abc619649f`)
- `https://huggingface.co/datasets/Anthropic/hh-rlhf` (MIT)
- `https://huggingface.co/datasets/allenai/reward-bench` (ODC-BY, eval-only)
- `https://huggingface.co/datasets/allenai/reward-bench-2` (ODC-BY, unseen eval, one HF read and three vLLM passes, same frozen adapter)
- Platforms and agents used: OpenRouter (`deepseek/deepseek-v4.1-flash-1017`, `openai/gpt-6-luna`), Antigravity (Gemini), Claude Code (Claude), and Codex (GPT)
- Model-generated data (kept and disclosed): `openai/gpt-6-luna` wrote the critique in every training row; `openai/gpt-6-luna` (556) and `deepseek/deepseek-v4.1-flash-1017` (228) generated 784 of the 1,236 pairs, and both models voted on every label. Every call went through OpenRouter. This release states no reuse terms for the generated text ([notices](../configs/ft_gpt_oss_datadoctor/THIRD_PARTY_NOTICES.md)).

## Limits

- The 1,112 exported training pairs appear in both orders. A reconstructed validation split placed 104 of 112 held-out rows opposite their reversed copies in training. We used the fixed two-epoch checkpoint. The separate validation file held 124 other pairs.
- The historical parser accepted two capped base replies in pass 3. Rejecting them in a sensitivity check left all three headline scores unchanged. New runs reject capped replies.
- These scores cannot be compared directly with uncapped leaderboards. On jointly readable calls RB2 Math fell 0.64 pp and Precise IF 1.03 pp in r1. RB1 losses included math-prm (3.56 pp), alpacaeval-easy (2.21 pp) and mt-bench-med (1.70 pp).
- RewardBench v1 informed development. We excluded the 160 teacher-selection items and a duplicate. We did not establish general assistant performance on a formal benchmark.

## Platforms used

- OpenRouter: Via OpenRouter, deepseek/deepseek-v4.1-flash-1017 and openai/gpt-6-luna judged the 1,236 retained pairs. Both had to agree. These same models generated 784 of the pairs. We reversed 145 HH-RLHF labels by model agreement.
- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/ft-gpt-oss/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/c8ce711b232d7bb967175f45d4174169e83d6e5d/public/ft-gpt-oss.
- Hugging Face: hosts this writeup (Space), the agent trajectories dataset, the adapter, the training data and the eval data.
- RunPod: training and evaluation on NVIDIA RTX PRO 6000.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
