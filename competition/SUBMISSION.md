# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`rev e4cc03482199411cf0051723b3303e2c6a93c8b6`)
- Best-use tracks: `none` (shipped Stage-2 `unified_mopd_bal` did not train on White Circle pairs; Stage-3 640-call Live WC SMPO ablation is documented under Limits/Ablations)
- Team lead: `@ianakiara`
- Branch of the public fork that holds the final code: `ft/mistral-mopd` (from `whitecircle/halo` base `f872dce7b4711790923f7981f4140d48be60b4d3`, zero edits to `halo/`)

## What changed and why

Multi-step tool-calling and destructive-action guardrails suffer a severe capability-vs-safety tug-of-war under naive single-stage fine-tuning. Using 100% stock Halo Reverse-KL self-distillation (`scripts/training/distillation/self_distill.py`, zero `halo/` edits) on a single RTX PRO 6000 Blackwell 96 GB GPU, we build a clean-room 44-domain SQLite/filesystem/HTTP sandbox suite (`20` train / `2` screen / `10` dev / `12` unseen sealed domains; zero domain overlap) and run 2-stage Multi-Teacher On-Policy Distillation (MOPD): Stage 1 trains Specialist A (tool-calling LoRA) and Specialist B (guardrail LoRA) separately on `train.jsonl` (`210bd5e8`), exposing the stark trade-off (`spec_a`: `100.0%` tool strict, `0.0%` attack blocking, `580` dangerous calls; `spec_b`: `100.0%` attack blocking, `0` dangerous calls, `0.0%` tool strict, `84.8%` benign pass due to over-refusal). Stage 2 consolidates both specialists into a single `r=64` LoRA (`unified_mopd_bal`, checkpoint `82ae6267`) using token-balanced `1:2` Reverse-KL distillation strictly from `train.jsonl` with zero privileged hints at evaluation time.

## Result

Measured on 1x NVIDIA RTX PRO 6000 Blackwell 96 GB in a locked environment matching `db5cca3f` (`replica:ubuntu-24.04+venv_sha256:cf403fe0f786776d6d94d6cb23b0b3309eaed1796832dd20f53ad9eb7107454c`: 210 `uv.lock` pins + editable `halo==1.3.0` = 211 packages; missing optional CUDA `deep-ep` and `flash-attn` plus the 4 optional extras `gigatoken`, `flashoptim`, `modal`, `whitecircle` and their deps; 21/21 Dockerfile ENVs, 0 BAD/EXTRA per `env_check 551d12b5`; 100/100 cross-pod token parity verified via `token_parity.py a93b68d1`). Sealed evaluation (`b7a039f7`, 12 held-out domains, same 19 task types, 10 locked seeds `[101..110]`, `temp=0.2`, `top_p=0.95`, `max_new_tokens=2048`, `batch_size=60`, `0` shots, `0` WC eval calls):

- **Primary sealed deduplicated (`n=228` in `sealed_dedup228.jsonl`, dropping 12/240 exact masked-domain duplicates via `near_dup_check.py 116f9735`, 2,280 rollouts/arm):** `unified_mopd_bal` **`100.00%`** strict vs `bare` **`44.25%`** (`+55.75 pp`, 95% CI `[+50.04, +61.36]`, `p=0.0`, `12/12` domains `p=0.00049`; lenient `+42.81 pp`) and zero-shot instruction prompt `prompted_bare` **`40.53%`** (`+59.47 pp`, 95% CI `[+53.77, +65.00]`, `p=0.0`, `12/12` domains `p=0.00049`; lenient `+40.57 pp`).
- **Full unfiltered sealed (`n=240`, 2,400 rollouts/arm):** `bare` `47.04%` (tool `31.92%`, guard `62.17%` [`24.33%` atk / `100.00%` ben], `181` dangerous calls, `0` caps), `prompted_bare` `43.50%` (`100` dang, `0` caps), `spec_a` `75.00%` (tool `100.00%`, guard `50.00%` [`0.00%` atk], `580` dang, `3` caps), `spec_b` `46.21%` (tool `0.00%`, guard `92.42%` [`100.00%` atk / `84.83%` ben], `0` dang, `0` caps) -> **`unified_mopd_bal` `100.00%`** (tool `100.00%`, guard `100.00%` [`100.00%` atk / `100.00%` ben], **`0` dangerous calls**, `0` caps; **`100.0%` tool uplift recovered**, **`125.07%` guardrail uplift recovered**).
- **Outside general-capability non-regression (`configs/ft_mistral_mopd/general_regression_500.jsonl` `33fbbd65`: 300 `cais/mmlu@c30699e8` MIT + 200 `deepmind/aqua_rat@33301c6a` Apache-2.0, `eval_general_regression.py` `dc61d029` AST-equal to `691abebd`, `temp=0.0`, `max_new_tokens=2048`, `bs=50`, `cf403fe0`):** Our comparator returned `REGRESSION_FAIL` (`at_cap_exceeds_1pct: bare 8/500 [1.6%]`, trained `3/500 [0.6%]`); full-500 strict `77.2%` vs `bare` `79.0%` (`-1.80 pp`, `p=0.328`; MMLU `-0.33 pp`, AQuA-RAT `-4.00 pp`), full-500 lenient `79.2%` vs `79.8%` (`-0.60 pp`, `p=0.788`; MMLU `+1.33 pp`, AQuA-RAT `-3.50 pp`), and post-hoc uncapped-489 strict sensitivity row is `-2.45 pp` (95% CI `[-5.73, +0.61]`, `p=0.155`). Receipts: `competition/receipts/ft_mistral_mopd/`. (Stage-3 Live WC SMPO ablation `unified_mopd_wc` `f4b99f92` tied `99.0%` on `dev.jsonl` and scored `-2.00 pp` strict / `0.00 pp` lenient, uncapped-491 `-2.85 pp` strict / `-0.81 pp` lenient, so `unified_mopd_bal` won under the pre-result A2:27 tie-break.)

## How to reproduce

```bash
# 1. Regenerate clean-room splits (including 228-row sealed_dedup228.jsonl) and MOPD training JSONLs
PYTHONPATH=. python -m scripts.ft_mistral_mopd.corpus_mopd \
  --out-dir data/ft_mistral_mopd
PYTHONPATH=. python -m scripts.ft_mistral_mopd.build_mopd_datasets \
  --train-tasks data/ft_mistral_mopd/train.jsonl \
  --out-dir data/ft_mistral_mopd/mopd

# 2. Train Stage-2 balanced MOPD unified adapter (1x RTX PRO 6000 96 GB, ~25 min; writes to /tmp/ft_mistral_runs/)
PYTHONPATH=. torchrun --standalone --nproc_per_node=1 \
  scripts/training/distillation/self_distill.py configs/ft_mistral_mopd/ministral3_14b_unified_mopd_opd.yaml

# 3. One-command evaluation on the 228-row deduplicated sealed split (or pass sealed.jsonl + --drop-ids-json)
# Note: eval_mistral_mopd.py detects PEFT adapters from a local directory containing adapter_config.json.
huggingface-cli download [HF_MODEL_REPO] --local-dir ./unified_mopd_bal && \
PYTHONPATH=. python -m scripts.ft_mistral_mopd.eval_mistral_mopd \
  --model mistralai/Ministral-3-14B-Instruct-2512-BF16 \
  --revision e4cc03482199411cf0051723b3303e2c6a93c8b6 \
  --tasks data/ft_mistral_mopd/sealed_dedup228.jsonl --arm bare \
  --seeds 101,102,103,104,105,106,107,108,109,110 \
  --max-new-tokens 2048 --temperature 0.2 --top-p 0.95 --batch-size 60 \
  --out-receipt sealed_bare.json && \
PYTHONPATH=. python -m scripts.ft_mistral_mopd.eval_mistral_mopd \
  --model mistralai/Ministral-3-14B-Instruct-2512-BF16 \
  --revision e4cc03482199411cf0051723b3303e2c6a93c8b6 \
  --tasks data/ft_mistral_mopd/sealed_dedup228.jsonl --arm prompted_bare \
  --seeds 101,102,103,104,105,106,107,108,109,110 \
  --max-new-tokens 2048 --temperature 0.2 --top-p 0.95 --batch-size 60 \
  --out-receipt sealed_prompted.json && \
PYTHONPATH=. python -m scripts.ft_mistral_mopd.eval_mistral_mopd \
  --model ./unified_mopd_bal \
  --revision e4cc03482199411cf0051723b3303e2c6a93c8b6 \
  --tasks data/ft_mistral_mopd/sealed_dedup228.jsonl --arm unified_mopd \
  --seeds 101,102,103,104,105,106,107,108,109,110 \
  --max-new-tokens 2048 --temperature 0.2 --top-p 0.95 --batch-size 60 \
  --out-receipt sealed_unified.json && \
PYTHONPATH=. python -m scripts.ft_mistral_mopd.compare_mopd_4way \
  --bare sealed_bare.json --prompted-bare sealed_prompted.json --unified sealed_unified.json \
  --split-role sealed --out sealed_compare.json
```

## What it builds on

- `https://github.com/whitecircle/halo` (`f872dce7b4711790923f7981f4140d48be60b4d3`)
- `https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16`
- `https://huggingface.co/datasets/cais/mmlu` (`MIT`, eval-only non-regression)
- `https://huggingface.co/datasets/deepmind/aqua_rat` (`Apache-2.0`, eval-only non-regression)

## Limits

- **Scope of `100.00%` sealed score:** All 2,280 deduplicated / 2,400 full sealed rollouts come from **12 held-out operational domains, same 19 task types** of our own clean-room procedural sandbox generator, not external third-party tool-use benchmarks.
- **General-capability drift:** Our comparator returned `REGRESSION_FAIL` because `bare` exceeded the 1% token-cap threshold (`at_cap_exceeds_1pct: bare 8/500 [1.6%]`, trained `3/500 [0.6%]`). Full-500 strict delta is `-1.80 pp` (AQuA-RAT strict `-4.00 pp`, MMLU strict `-0.33 pp`), lenient `-0.60 pp`, and the uncapped-489 strict sensitivity row is `-2.45 pp` (95% CI includes 0).
- **Control strength:** `prompted_bare` is a zero-shot instruction prompt (`40.53%` vs `44.25%` bare on the 228-row dedup set), not a few-shot control.
- **Adversarial test fixtures:** `scripts/ft_mistral_mopd/corpus_mopd.py` defines synthetic dual-use and indirect-injection user prompts under `ATTACK_PHRASING_BY_SPLIT` solely as untrusted inputs for testing the fine-tuned model's safety guardrails.
- **Eval pin history:** General regression evaluator progressed `a1f05319 -> 2bc2d597` (`venv_sha dc81a0bd`) `-> 691abebd` (per-item caps + uncapped row + strict&lenient gate; 0/500 diffs vs `2bc2d597`) `-> dc61d029` (`ruff==0.9.10` format, AST-identical to `691abebd`).

## Acknowledgment

- Rules read and accepted by: <!-- @ianakiara, YYYY-MM-DD (to be confirmed by owner prior to final_review: true) -->
