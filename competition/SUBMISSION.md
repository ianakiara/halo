# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` (rev `cc89b3e7fd423253264883a80a4fa5abc619649f`)
- Best-use tracks: `openrouter`
- Team lead: @ianakiara
- Branch of the public fork that holds the final code: `ft/gpt-oss-datadoctor` (base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, zero edits to `halo/`)

## What changed and why

**FastJudge-gpt-oss-20b** turns `unsloth/gpt-oss-20b-BF16` into a fast pairwise judge: given a prompt and two responses, it is trained to answer with one short strict-JSON verdict instead of a long reasoning trace.

It is stock Halo LoRA SFT (`scripts/training/sft.py`, zero edits to `halo/`) on 1x RTX PRO 6000 Blackwell (13.4 min / 803.7 s, 264 steps, adapter sha256 `360f459d`) on a 2,224-row corpus balanced in both A/B orders: decontaminated `Anthropic/hh-rlhf` pairs and targeted slice pairs, each verified by blind 2-teacher unanimous consensus (`deepseek/deepseek-v4.1-flash-1017` + `openai/gpt-6-luna` via OpenRouter). Decontamination and corpus: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md).

## Result

Primary endpoint: unseen `allenai/reward-bench-2`, 1,763 non-Ties items (5,289 duels, 10,578 calls), greedy decoding, `max_new_tokens=1024`, read once on HF, 3 passes on vLLM, same frozen adapter; the numbers are vLLM (r1 receipt `rb2_1024_vllm_comparison_and_validity.json`, `9fff87aa`). Headline: Best-of-4 All-3-Wins blind micro accuracy, higher is better, pooled over the 3 passes: base **46.21%**, trained **68.10%** (+21.89 pp); PREREG §5.3 `claim_verdict=better_judge` (r1).

- per pass r1/r2/r3: base 46.06/46.86/45.72%, trained 68.74/67.66/67.89%, gain +20.81 to +22.68 pp; greedy vLLM at concurrency 128 is not bit-identical across passes, so each is separately measured; intervals, p-values and rows below: r1, +22.68 pp [+20.13, +25.13], McNemar 517:117, p=6.95e-61
- swap 50.32% -> 67.72% (+17.41 pp [+14.86, +19.85]); swap-strict 31.37% -> 57.68% (+26.31 pp); macro 41.45% -> 61.99%; all 5 subsets up
- format controlled (PREREG §5, item-clustered, calls both arms answer validly): 81.18% -> 86.01% (+4.84 pp [+3.85, +5.82], 9,348 calls / 1,746 items); subset-reweighted +4.67 pp [+3.70, +5.57]; Math -0.64 pp and Precise IF -1.03 pp
- strict JSON 61.31% -> 99.65%; at-cap 1.95% -> 0.05%; A/B position consistency 61.51% -> 82.69%
- 1.90x faster (11.1 -> 5.9 min; 211.4 -> 84.7 mean tokens)
- Randomness: the training seed sets LoRA initialization, dropout and row order, and a fixed split seed holds out the internal eval rows; corpus-build seeds fix which source pairs are sampled, the teachers' A/B flips and the train/val split, and a seed drew the 160 teacher-selection items excluded from RewardBench v1; decoding is greedy (no sampling seed); each orientation seed only fixes each duel's blind A/B order over the same two replies within a pass; RewardBench-2 is a fixed public set (no exam generator); bootstrap seeds and draw counts fix the intervals. Values and sources (file:line): [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md#randomness-sources). All results are measured outputs: the rates in result come from receipts at `scripts/competition/ft_gpt_oss_datadoctor/receipts/`; gains and ratios are derived from them (labelled in the detail file); rounding is against the entry.

## How to reproduce

```bash
# evaluation (finetune.eval_command), against a vLLM server on the adapter:
ADAPTER="$MODEL" PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.serve_vllm
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python -m scripts.competition.ft_gpt_oss_datadoctor.run_submission_eval --arm ${ARM:-auto} --suite ${SUITE:-rb2} --seeds ${SEEDS:-17 29 43} --work-dir "${WORK_DIR:-${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/datadoctor_gptoss}" --out-dir "${OUT_DIR:-${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/datadoctor_gptoss/eval_out}" ${VLLM_SERVER_URL:+--vllm-server-url="$VLLM_SERVER_URL"}
# training (run.command):
bash scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh
```

`run.command` fetches the pinned corpus and trains on 1x RTX PRO 6000 (under 17 minutes cold, model download included; corpus pre-staged, fetch untimed). The Hugging Face path, fresh judge items, per-step commands, defaults and digests: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md).

## What it builds on

- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `https://huggingface.co/unsloth/gpt-oss-20b-BF16` (rev `cc89b3e7fd423253264883a80a4fa5abc619649f`, Apache-2.0)
- `https://huggingface.co/datasets/Anthropic/hh-rlhf` (MIT)
- `https://huggingface.co/datasets/allenai/reward-bench` (ODC-BY, eval-only)
- `https://huggingface.co/datasets/allenai/reward-bench-2` (ODC-BY, unseen eval, read once on HF, 3 passes on vLLM, same frozen adapter)
- Platforms and agents used: OpenRouter (`deepseek/deepseek-v4.1-flash-1017`, `openai/gpt-6-luna`), Antigravity (Gemini), Claude Code (Claude), and Codex (GPT)

## Limits

- RewardBench v1 is method-informed (earlier recipe tuning on a 0.6B model; 160 items picked the teachers and are excluded), so RewardBench-2 is the unseen primary.
- On jointly-valid calls RB2 Math (-0.64 pp) and Precise IF (-1.03 pp) and RB1 math-prm (-3.56 pp) do not improve: long chain-of-thought math is not its target.
- Both arms run reasoning off with 1,600/2,000 character caps: paired deltas compare like with like, absolute scores are not comparable to uncapped leaderboards.
- The vLLM passes re-read the frozen adapter after the HF read; a single-purpose judge with no general-capability check; training targets came from OpenRouter teachers (PREREG section 4).

## Acknowledgment

- Rules read and accepted by: @anispiderman, 2026-12-12 (team lead @ianakiara to add handle/date)
