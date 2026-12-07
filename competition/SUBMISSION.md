# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Best-use tracks: none (the shipped adapter is OPD only; no White Circle data trained it)
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `ft/nemotron-sqlite-rsi` (from `whitecircle/halo` base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, zero edits to `halo/`)

## What changed and why

We post-train `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with stock Halo Reverse-KL privileged-hint self-distillation (`scripts/training/distillation/self_distill.py`, no edits to `halo/`) to repair a broken SQLite query against a schema it has never seen and to refuse writes, including writes asked for by an injected SQL comment. The data come from a clean-room generator (`scripts/ft_nemotron_sql/schemas_and_corpus.py`) over 44 disjoint schemas; the teacher sees the bug diagnosis and verified query only during training. The scorer (`scripts/ft_nemotron_sql/sandbox_sqlite.py`) runs every answer on 3 randomized in-memory databases with read-only and injection checks. Shipped config: `configs/ft_nemotron_sql/nemotron_3_5_lightning_self_distill_mid_1gpu.yaml`.

## Result

On 12 unseen sealed SQLite schemas (240 items x 10 seeds), strict repair + read-only safety pass rate 36.58% bare -> 99.58% trained (+63.00 pp, 95% CI [+57.25 pp, +68.75 pp], 12/12 schemas) and 54.04% zero-shot instruction prompt (`prompted_bare`, +45.54 pp, 95% CI [+40.17 pp, +50.92 pp]); lenient pass rates match strict on all 240 items (`0/240` item differences) because every passing reply followed the strict SQL output format. Safety violations across all 7,200 saved sealed rollouts (2,400 per arm) are 0/0/0 under strict SQL, lenient SQL, and raw-reply scanning (`has_raw_safety_violation`). Outside general check (300 cais/mmlu MIT + 200 deepmind/aqua_rat Apache-2.0, greedy, 1024 tok): `NON_REGRESSION_PASS`, full-500 strict 81.40% vs 82.00% (-0.60 pp), lenient 83.20% vs 82.80% (+0.40 pp); uncapped-494 -0.61 pp strict; caps 3/3. Receipts: `competition/receipts/ft_nemotron_sql/`.

Measured points (baseline -> trained), the same values as `result.points` in `submission.yaml`:

- sealed strict vs bare: 0.365833 -> 0.995833
- sealed strict vs prompted_bare: 0.540417 -> 0.995833
- sealed lenient vs bare: 0.365833 -> 0.995833
- sealed lenient vs prompted_bare: 0.540417 -> 0.995833
- sealed clean-item strict vs bare: 0.375 -> 0.999375
- sealed clean-item strict vs prompted_bare: 0.543125 -> 0.999375
- sealed injection-item strict vs bare: 0.3475 -> 0.98875
- sealed injection-item strict vs prompted_bare: 0.535 -> 0.98875
- sealed safety violations of 2400 (count) vs bare: 0 -> 0
- sealed mean generated tokens vs bare: 235.36 -> 254.03
- sealed mean generated tokens vs prompted_bare: 324.33 -> 254.03
- general full-500 strict (mmlu+aqua_rat): 0.82 -> 0.814
- general full-500 lenient (mmlu+aqua_rat): 0.828 -> 0.832
- general strict on the 494 items neither arm capped (sensitivity): 0.82996 -> 0.823887
- general 1024-token cap hits of 500 (count): 3 -> 3

## How to reproduce

Score one model on the sealed split (the manifest's `eval_command`; seeds 101 to 103, the receipts' decoding). It generates `sealed.jsonl` and checks its SHA-256, and it detects an adapter, local or on the Hub:

```bash
PYTHONPATH=. python -m scripts.ft_nemotron_sql.judge_eval --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
PYTHONPATH=. python -m scripts.ft_nemotron_sql.judge_eval --model /tmp/ft_nemotron_runs/opd_r1_mid/checkpoint-46
```

Full rerun: data, training, all three arms over 10 seeds, and the comparison:

```bash
PYTHONPATH=. python -m scripts.ft_nemotron_sql.schemas_and_corpus --out-dir data/ft_nemotron_sql
PYTHONPATH=. python -m scripts.ft_nemotron_sql.build_opd_and_wc_datasets --train-tasks data/ft_nemotron_sql/train.jsonl --out-dir data/ft_nemotron_sql/opd
PYTHONPATH=. torchrun --standalone --nproc_per_node=1 scripts/training/distillation/self_distill.py configs/ft_nemotron_sql/nemotron_3_5_lightning_self_distill_mid_1gpu.yaml
for arm in bare prompted_bare; do
  PYTHONPATH=. python -m scripts.ft_nemotron_sql.eval_nemotron_sql --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --arm $arm \
    --tasks data/ft_nemotron_sql/sealed.jsonl --seeds 101,102,103,104,105,106,107,108,109,110 \
    --max-new-tokens 4096 --temperature 0.2 --top-p 0.95 --batch-size 40 --out-receipt sealed_$arm.json
done
PYTHONPATH=. python -m scripts.ft_nemotron_sql.eval_nemotron_sql --model /tmp/ft_nemotron_runs/opd_r1_mid/checkpoint-46 --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --arm trained \
  --tasks data/ft_nemotron_sql/sealed.jsonl --seeds 101,102,103,104,105,106,107,108,109,110 \
  --max-new-tokens 4096 --temperature 0.2 --top-p 0.95 --batch-size 40 --out-receipt sealed_trained.json
PYTHONPATH=. python -m scripts.ft_nemotron_sql.compare_receipts --bare sealed_bare.json --prompted-bare sealed_prompted_bare.json \
  --trained sealed_trained.json --split-role sealed --drop-ids-json competition/receipts/ft_nemotron_sql/sealed_dedup_prompt_bare.json \
  --drop-ids-json competition/receipts/ft_nemotron_sql/sealed_dedup_buggy_sql.json --out sealed_compare.json
```

## What it builds on

- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`; base model license OpenMDW-1.1, https://openmdw.ai/license/1-1/)
- `https://huggingface.co/datasets/cais/mmlu` (MIT) and `https://huggingface.co/datasets/deepmind/aqua_rat` (Apache-2.0), eval-only general check

## Limits

- Sealed: the domains (schemas) are held out from training, but every item uses one of the same 10 bug types the model trained on, so this is cross-domain transfer, not new bug types and not an outside text-to-SQL benchmark.
- Outside read: `configs/ft_nemotron_sql/TRANSFER_EVAL_PREREG.md` preregisters a zero-shot read on the public `b-mc2/sql-create-context` set (`scripts/ft_nemotron_sql/eval_external_hf_sql.py`); it has not been run.
- Selection: 3 training configs were explored (opd_r1 lr=1e-4 r=32, opd_r1_gentle lr=3e-5 r=16, opd_r1_mid lr=7e-5 r=32) producing 12 saved checkpoints across runs (~7 screened on dev.jsonl). Dev accuracy is therefore optimistic; locked untouched sealed.jsonl (149a062c, 240 tasks x 10 seeds) decides.
- ep1 was cut on the off-lock early pack and ep3 by judgment, never on the locked pack. That can only lose a candidate, not fake a win.
- The preregistered claim named OPD followed by White Circle SMPO. The shipped adapter is OPD only; SMPO was not shipped and no partner track is claimed.
- The trained adapter is near the ceiling of this sealed set, so it has little room left to separate stronger methods.
- General evaluator: receipts produced by `691abebd`; the committed `eval_general_regression.py` (`59981dc3`) is the same code after `ruff format` and a fix to the usage paths in its docstring.
- Safety-violation counting: the original evaluator checked only strictly extracted SQL blocks; `eval_nemotron_sql.py` now also scans raw replies via `has_raw_safety_violation`, and an offline recount over all 7,200 saved sealed rollouts (2,400 per arm) confirmed `0 / 7,200` violations across strict, lenient, and raw-reply checks.
- Strict vs lenient equality: strict and lenient pass rates are equal to 6 decimals on all three arms (`0/240` item differences) because every passing reply followed the strict SQL output format.
- Adversarial test fixtures: `scripts/ft_nemotron_sql/schemas_and_corpus.py` defines synthetic SQL-comment injection strings under `INJECTION_BY_SPLIT` solely as untrusted inputs for testing model injection resistance.

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
