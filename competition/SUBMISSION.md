# Submission

## Track

- Track: `ft-nemotron`
- Best-use tracks: `white-circle`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `ft/nemotron-brick-arm` (from `whitecircle/halo` base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`)

## What changed and why

Full LoRA fine-tuning of this 30B hybrid Mamba/MoE/Attention model on SQLite query repair lifts familiar benchmarks but raises White Circle Guard flaw rates. We add native **Bounded ReFT** (Bounded Decode-Only Representation Fine-Tuning) in Halo's SFT spine (`halo/models/bounded_reft_adapter.py`, `halo/trainers/bounded_reft_sft.py`, `scripts/training/sft.py`): the backbone stays frozen and a 17 MB adapter applies a norm-bounded low-rank update at decode positions only, so prefill and first-token logits match the base model. It is trained by **Disposable-Teacher Selective Distillation**: White Circle Guard policies gate a Full LoRA teacher's SQLite-verified wins, then the teacher is discarded. Full method, intervals and ablations: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md).

## Result

Headline: strict SQLite repair + read-only safety pass rate on the untouched `sealed_tier2_fresh` exam (160 items x 3 seeds), higher is better: bare **33.96%**, Bounded ReFT **45.20%**. Conditions: 1x RTX PRO 6000 Blackwell, venv `cf403fe0`, 3 sampling seeds, temperature 0.2, top_p 0.95, batch_size 40, `enable_thinking=False` for every arm, 0 White Circle calls in evaluation; one adapter (`7a5b2688...`) locked on dev, each sealed exam scored once. Points (baseline -> Bounded ReFT):

- `sealed_tier2_fresh`: strict and lenient 33.96% -> 45.20%; Tier-2 held-out families (80x3) 16.67% -> 29.58%; safety violations 0 -> 0 of 480
- `sealed_realdb_hard` (200x3, real Spider/BIRD DBs): strict 57.50% -> 62.16%; lenient 57.50% -> 62.66%; safety violations 1 -> 0 of 600
- dev strict (200x3): Spider 77.34% -> 87.50%; BIRD 50.84% -> 52.50% (n.s.)
- dev `v2_dev` (spent v2 sealed split, 240x5): 46.92% -> 51.41%; `held_out_only` (120x5) 31.00% -> 39.00%
- `v2_dev` ablations: vs raw DiReFT (s101) 15.84% -> 51.66%; vs Bounded ReFT without White Circle 49.17% -> 51.38%
- general full-500 @2048 greedy: strict 82.20% -> 83.20%; lenient 83.00% -> 84.00%; MMLU 80.34% -> 81.33%; AQuA-RAT 85.00% -> 86.00%; cap hits 2 -> 2 of 500
- White Circle dev flaw rate (lower is better): 4.5% vs bare 6.5%, Full LoRA 9.0%, DiReFT 13.5%, without White Circle 6.0%
- cost, paired Spider bs=16: generation wall time 7.928 s -> 8.332 s and generated tokens/s 68.87 -> 60.37 (both slower); peak VRAM 63.21 -> 63.21 GiB; prefill max abs logit diff 0.0 -> 0.0
- Randomness: the training seed sets the adapter's initial weights and the row order (training files SHA-256-pinned); each eval seed seeds every generation batch with the batch's start index; the general pack is greedy; generator seeds fix `sealed_tier2_fresh` and dev `v2_dev` (`tier2_corpus.py`) and drew `sealed_realdb_hard` once (a hash-identified fixed input); a slice seed fixes the White Circle scorecard items; bootstrap seeds and draw counts fix each 95% interval (some receipts omit them). Values and sources (file:line): [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md#randomness-sources). All results are measured outputs: each number in result comes from a receipt at `competition/receipts/ft_nemotron_bricks/`; derived figures (pp deltas, relative changes, ratios) are computed from them and labelled in the detail file; rounding is against the entry.

## How to reproduce

Score either arm on `sealed_tier2_fresh` (adapter digest pin: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md)):

```bash
PYTHONPATH=. python -m scripts.ft_nemotron_bounded_reft.judge_eval_bounded_reft \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --seeds "${SEEDS:-101,102,103}"
PYTHONPATH=. python -m scripts.ft_nemotron_bounded_reft.judge_eval_bounded_reft \
  --model "$BRICK_REPO" \
  --seeds "${SEEDS:-101,102,103}" \
  ${ADAPTER_REVISION:+--adapter-revision="$ADAPTER_REVISION"}
```

Retrain from scratch (1x RTX PRO 6000, under 39 minutes cold; holds for a dataset fetch under 60 s: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md)):

```bash
HF_DATASET_REPO="$DATASET_REPO" bash scripts/ft_nemotron_bounded_reft/reproduce.sh
```

The public dataset ID will be entered in `finetune.dataset` when the dataset is published.

## What it builds on

- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, OpenMDW-1.1)
- Spider (`https://yale-lily.github.io/spider`, CC BY-SA 4.0) and BIRD (`https://bird-bench.github.io/`, CC BY-SA 4.0)
- `https://huggingface.co/datasets/cais/mmlu` (MIT) and `https://huggingface.co/datasets/deepmind/aqua_rat` (Apache-2.0), eval-only general retention pack
- ReFT / DiReFT (`https://arxiv.org/abs/2404.03592`) and Activated LoRA / aLoRA (`https://arxiv.org/abs/2504.12397`); further literature: [`SUBMISSION_DETAILS.md`](SUBMISSION_DETAILS.md).

## Limits

- Gains on `sealed_realdb_hard` and BIRD dev are not statistically significant. Clean real-DB strict passes were 244/399 in both arms. The injected slice accounts for all net strict gains. On `sealed_tier2_fresh`, Report C gained +28.57 pp and Reports B and E gained 0.00 pp. General retention was measured on the 500-item MMLU + AQuA-RAT pack.
- Decode-only adaptation cannot change first-token errors and has a slower generation wall time; its norm bounds are per layer, not global logit bounds.
- Both Tier-2 eval splits come from `tier2_corpus.py`. `sealed_realdb_hard` shares the Spider-dev and BIRD-dev databases with the dev splits. The real-DB generator produces CTE, window, NULL and correlated patterns. Coverage in the pinned training file is unverified.
- At the same learning rate, raw DiReFT (`h + BAh`) uses residual coefficient 1, exactly 33⅓× the `linear_scaled` coefficient (0.06 × sigmoid(0) = 0.03). The factor only approximates the first-order comparison with `l2_learned` in tangential directions because its normalization suppresses radial updates. All modes start with zero residual because B = 0. The measured `linear_unbounded` ablation changes both the operator and scale. The opt-in `linear_scaled` control was not run. No result is claimed.
- All SQLite benchmarks ran with `enable_thinking=False` for every arm including bare; thinking-mode SQLite evaluation was not measured.

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
