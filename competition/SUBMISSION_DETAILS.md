# A forecast, or a reason to stop

Consider a demand series with two missing measurements. Skipping it may waste a useful forecast. A stream that has been damaged beyond recognition calls for a different response. We measured both decisions on one interface. The model sees the observed history, frequency, seasonality and horizon. Its answer contains a decision, an abstention reason, three arrays for points and bounds, and confidence.

## What the adapter learned

The [original run](receipts/ft_meta_ts_forecast/sealed_r3_summary.json) scored 450 cases across six domains on an H200. Three greedy passes with seeds 101, 102 and 103 reused every case and yielded the same pass counts. Count the cases once. The historical evaluator tolerated some outputs that the current one rejects. Its stored pooled intervals over repeats are superseded and should not be cited.

| Historical count | Base | Prompted base | Step 110 |
|---|---:|---:|---:|
| All passes out of 450 | 211 | 188 | 315 |
| Forecast passes out of 300 | 81 | 70 | 166 |
| Valid abstentions out of 150 synthetic traps | 130 | 118 | 149 |
| Exact reasons out of 150 traps | 76 | 115 | 149 |
| False abstentions out of 48 sparse usable cases | 27 | 6 | 4 |
| Strict JSON out of 450 | 413 | 324 | 450 |

The base emitted 15 forecasts on traps, abstained correctly on 130 and produced five other failures. The adapter emitted one forecast and gave 149 correct abstention reasons. The four constructed conditions represent insufficient history, corrupted inputs, pure noise and an abrupt collapse. Real data failures can take other forms.

On the 300 forecastable cases, seasonal naive passed 156, damped ETS 165, seasonal ridge autoregression 173 and the in-history ensemble 194. For an operation that requires a forecast every time, the ensemble is the strongest comparator here. The adapter's advantage in the mixed task comes from deciding when to abstain. Median MASE on executed forecasts fell from 0.961 to 0.825, but the arms executed different subsets and tourism's median worsened.

## What counts as a pass

The current evaluator reads the visible assistant answer. A forecast must be a single JSON object with exactly the required fields, finite numbers, confidence in [0,1], a `none` reason and ordered bounds around each point. The three arrays must match the requested horizon. The mean absolute error divided by the in-history seasonal scale must be below one. The nominal 80% bounds must cover at least half the future targets. Mean interval width divided by the same scale must lie in (0,12].

A valid abstention uses empty arrays and an allowed reason. Exact agreement with the constructed reason is a separate metric. The rate over all traps and accuracy among valid abstentions have different denominators. The 450 horizons were 5 (72), 7 (72), 8 (156) and 12 (150). Training residual multipliers exist for 7, 8 and 12. The classical interval helper uses its step-dependent fallback for 5. Generated neural bounds are scored as emitted. Nominal coverage is not a guarantee.

## A stronger check of the base

[Earlier batch diagnostics](receipts/ft_meta_ts_forecast/replay_strict.json) used saved RTX PRO 6000 outputs at seed 101. The old runner stored answer and reasoning fields. The strict parser treated 18 repeated reasoning strings at batch 16, 20 at batch 64 and zero for the adapter as missing answers. These corrections left the pass counts unchanged.

| Earlier RTX run | Passes / 450 | Forecast passes / 300 | MASE < 1 / 300 | Beat seasonal naive on future values / 300 | Correct reasons / valid abstentions |
|---|---:|---:|---:|---:|---:|
| Base, batch 16 | 186 | 58 | 73 | 29 | 77 / 128 |
| Base, batch 64 | 195 | 66 | 78 | 42 | 76 / 129 |
| Adapter, batch 32 | 316 | 167 | 169 | 174 | 149 / 149 |

The old `beats_seasonal_naive_rate` field measured MASE below one. The new metric compares absolute error on the same future targets. A direct comparison can therefore go in either direction. The base varies with batching and hardware. We draw no paired conclusion from the unequal batches.

### Did the difference hold at the same batch size?

We compared the same 450 cases on one RTX PRO 6000 using batch 32, greedy decoding and seed 101. We scored only the visible answer. The base passed 194 and the adapter passed 316. Of the 450 cases, 136 passed only with the adapter and 14 passed only with the base. The net change was +27.11 percentage points (95% interval +22.14 to +32.16). Of the 122 additional passes, 100 came from forecasts and 22 from valid abstentions.

| Matched metric | Base | Step 110 |
|---|---:|---:|
| All passes / 450 | 194 | 316 |
| Forecasts passing all criteria / 300 | 67 | 167 |
| Valid abstentions / 150 | 127 | 149 |
| Exact abstention reasons / 150 | 77 | 149 |
| Forecasts on synthetic traps / 150 | 20 | 1 |
| False abstentions on usable sparse cases / 48 | 31 | 4 |
| Strict JSON / 450 | 411 | 450 |
| Valid schema / 450 | 411 | 450 |

[Matched receipt](receipts/ft_meta_ts_forecast/matched_s101_b32.json) includes input and output hashes, settings and both denominators for reason accuracy. Exact reasons among valid abstentions were 77/127 for the base and 149/149 for the adapter. The older runner recorded separated text fields. We treated 13 base answers and 0 adapter answers that repeated reasoning as missing answers. These failures stay in the denominator.

We matched each case by ID and resampled whole source series 2,000 times with bootstrap seed 42. Each synthetic case stays with its parent. The 95% percentile interval measures variation across 245 series for this seed. It excludes variation across training runs, selection, hardware and generation seeds. For display we truncate percentage-point gains and both positive interval bounds to two decimals. The linked receipt retains full precision.

To repeat the comparison with the current parser, use the command below with the same hardware and dependencies. The new evaluator retains the original output locally. The stored comparison used the prior generator with strict offline rescoring. The base and adapter used separate launches. A clean three-seed run of the final public export is pending. The matched check does not replace the original H200 measurement.

```bash
python -B -m scripts.ft_meta_ts_forecast.judge_eval --paired --split sealed --seeds 101 --batch-size 32
```

## Training and selection

[The recipe](../configs/ft_meta_ts_forecast/muse_glimmer_30b_ts_lora_anchored_r64.yaml) uses stock Halo SFT on the language model projections, LoRA rank 64, alpha 128, dropout 0.05, learning rate 8e-5 and seed 42. Batch 4 with eight accumulation steps gives 32 examples per optimizer step on one GPU. [Training](receipts/ft_meta_ts_forecast/train_receipt.json) took 2,667 seconds for 222 steps. The submitted adapter is the intermediate checkpoint at step 110. A fresh training run can produce different bytes.

A teacher selected from classical forecasters supplies point predictions. Training residuals supply the interval table. General prompts were answered by the base model. [The replay log](receipts/ft_meta_ts_forecast/anchor_manifest.json) records 480 prompts, 102 truncated completions and 47 rejected math answers. It retained 331 completions and repeated each twice. The resulting mix has 2,880 time-series rows and 662 general rows. The rebuild uses 240 prompts from each source with explicit revisions. Replay downloads the exact historical mix, since those new source pins alone cannot certify the historical generation process.

The unanchored A180 checkpoint passed 162 development cases but [lost 7.8 points](receipts/ft_meta_ts_forecast/g1_arm_a_ckpt180_fail.json) on the general check. D110 passed 158 and [went from 449 to 446 correct](receipts/ft_meta_ts_forecast/g1_locked_500_summary.json). This check affected selection. A claim about independent generalization would require new general questions. Several training settings changed together, so these numbers do not isolate a causal effect of replay.

Among the checkpoints that passed the recorded general probe, step 110 led step 222 by 158 to 156. One M1 development window repeats a scaled M3 training pattern with a three-month shift. A short-history case came from the same series. Both checkpoints passed all 20 short-history cases. Removing both linked cases leaves 156–157 passes versus 154–155 on the remaining 238. These are bounds from saved counts. The link spans 45 observed months and five overlapping target months. This calculation covers the two related development cases only. It neither reselects the model nor establishes the ranking after every conservative exclusion. The [earlier count-only analysis](receipts/ft_meta_ts_forecast/selection_sensitivity.json) allowed a tie. The [group-aware bounds](receipts/ft_meta_ts_forecast/selection_bound.json) use the short-history totals recorded for each checkpoint. Only five checkpoints have a recorded passing probe. No blocking prompt match was found between 331 distinct replay prompts and General-500. [Selection record](../configs/ft_meta_ts_forecast/PREREGISTRATION.md).

## What survived the full source check

We reconstructed the 2,880 time-series messages, both evaluation files and calibration table byte for byte from the pinned source. This recovered training identifiers missing from the message file. Reused numeric identifiers plus similar, sometimes very short sequences triggered another 8 development flags and 17 test flags. All 17 test alerts involved a short-history input on one side. The aligned portions contained four to seven points, with no exact aligned value matches. We kept the original audit flags and conservatively excluded whole source groups for the sensitivity analysis.

We withheld every flagged parent series with its associated traps, leaving 222 development rows. The original development ranking is uncertain beyond the two-case example above. The test filter removed 23 rows across 13 flagged series and 72 exchange-rate rows pending source attribution. [The 355 remaining cases](receipts/ft_meta_ts_forecast/full_id_audit.json) comprise 236 forecasts and 119 traps across 224 source groups. These cases and the 48-case supplemental split passed the expanded audit. Some weaker similarity flags remain.

| Retrospective screen on saved outputs | Forecast passes / 236 | Valid abstentions / 119 | Total / 355 |
|---|---:|---:|---:|
| Base, batch 16 | 30 | 102 | 132 |
| Base, batch 64 | 41 | 102 | 143 |
| Base, batch 32 | 42 | 100 | 142 |
| Adapter, batch 32 | 129 | 119 | 248 |

The same batch-32 comparison on the 355 retained cases changed by +29.85 percentage points (95% interval +24.44 to +35.47) across 224 series. Of those 355 cases, 118 passed only with the adapter and 12 passed only with the base. The retained series cover horizons 7, 8 and 12. All three have training-derived interval multipliers.

This is a sensitivity check on existing outputs after the historical results were known. It preserves original batch composition. Running the smaller input as its own batch can produce different outputs. Do not treat it as a fresh paired score.

## Reproduce from the root of the Halo image

The [manifest](submission.yaml) pins the same model, adapter, template, evaluation data and calibration. Its portable `run.command` invokes the stock trainer on both the upstream and candidate trees. The shorter branch commands below give explicit control over input checks, training and evaluation.

```bash
CHECK_ONLY=1 bash scripts/ft_meta_ts_forecast/reproduce.sh
python -B -m scripts.ft_meta_ts_forecast.judge_eval --paired --check-inputs --run-g1
python -B -m scripts.ft_meta_ts_forecast.selection_check --linked-bounds
```

The original test contained 450 cases. We share 378 directly. The evaluator rebuilds the other 72 locally from a pinned Chronos source and verifies the full file before scoring. Training and development contain no exchange-rate series. The shared file contains 250 forecasts and 128 abstention cases. [The replay recipe](../scripts/ft_meta_ts_forecast/replay.json) fixes the Chronos revision, the two checkpoints of the seed-42 random stream and both file hashes. It restores the order of the original 450 cases in a temporary directory. No score is reported on 378. The optional `--data-dir` path needs either the full verified snapshot or the 378-case file and a local cache of the pinned Chronos source. Keep the calibration file next to the input. Only the 450-case digest proceeds to inference.

Those commands check inputs and selection evidence. To train, use a fresh output directory. To evaluate a retrain, select its step 110 directory explicitly. To score the published pair, omit the model override.

```bash
run="$(mktemp -d)"
OUT_DIR="$run/train" bash scripts/ft_meta_ts_forecast/reproduce.sh
python -B -m scripts.ft_meta_ts_forecast.judge_eval --paired --model "$run/train/checkpoint-110" --out-dir "$run/retrained"
python -B -m scripts.ft_meta_ts_forecast.judge_eval --paired --batch-size 64 --seeds 101,102,103 --out-dir "$run/published"
```

Use `--model base` for a base-only run or the checkpoint Hub ID for the adapter alone. Set `--run-g1` to include the general selection check. The historical data builder shared a random stream. The default rebuild now isolates splits. Use `--train-only` to avoid loading either evaluation split. `--historical-rng` is a reconstruction path with a read-only overlap report. It does not certify a clean development set.

For the retrospective screen, build the exact input projection and verify its digest before scoring. The builder can also reconstruct the original files in another fresh directory by omitting `--screen-history`. The prospective builder uses independent random streams when `--historical-rng` is omitted. Both screening paths check retained inputs again before writing.

```bash
trial="$(mktemp -d)"
python -B -m scripts.ft_meta_ts_forecast.data_builder --seed 42 --historical-rng --screen-history --out-dir "$trial/screen"
python -B -m scripts.ft_meta_ts_forecast.judge_eval --paired --split screened --batch-size 32 --data-dir "$trial/screen" --check-inputs
```

Remove `--check-inputs` for a new model run. Keep its outputs separate from the sensitivity table.

For privacy, this branch's history was rewritten so that every author and committer uses a GitHub noreply address; all trees are identical and 5 commit IDs changed (old → new: `0f345d4e` → `cac1b8a7`, `b283f5f0` → `8d50407f`, `70a825ad` → `a925d14c`, `de44f621` → `18e33c16`, `14a8b6e9` → `e9b150d5`).

## Prospective confirmation

The original selection and first test score appear in the same commit. We separately fixed the input hash and analysis plan for 48 new cases from two additional domains. This small check is pending inference. Do not combine it with the 450 historical cases.

```bash
work="$(mktemp -d)"
python -B -m scripts.ft_meta_ts_forecast.confirmation --out-dir "$work/input"
python -B -m scripts.ft_meta_ts_forecast.judge_eval --paired --split confirmation \
  --data-dir "$work/input" --batch-size 32 --seeds 101 --out-dir "$work/results"
```

## Platforms used

White Circle Halo ran the original single-H200 training. Hugging Face hosts the [adapter](https://huggingface.co/Anivashisht/halo-muse-glimmer-30b-ts-forecast-lora), [training set](https://huggingface.co/datasets/Anivashisht/halo-chronos-ts-forecast-abstain-train) and [evaluation set](https://huggingface.co/datasets/Anivashisht/halo-chronos-ts-forecast-abstain-eval). No partner award is claimed. [Attributions and release limits](cards/ft_meta_ts_forecast/SOURCES.md).
