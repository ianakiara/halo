# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini` (rev `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
- Best-use tracks: `lovable`
- Team lead: @ianakiara
- Contributors: @ianakiara, @anispiderman
- Branch of the public fork that holds the final code: `ft/inkling-sys1` (from `whitecircle/halo` base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, zero edits to `halo/`)

## What changed and why

We post-train `thinkingmachines/Inkling-2-Mini` using additive Halo Option-KL + JSON CE LoRA (`configs/ft_inkling_sys1/inkling2_mini_sys1_kl.yaml`, `scripts/ft_inkling_sys1/train_option_kl.py`, zero `halo/` edits) on a deterministic, decontaminated split of `LocalLLaMA/typed-decisions` `train` (`train_fit` 1,000 cases, `dev_select` 200 cases; 0/0/0 overlap against `all/test`). The System-1 (`reasoning_effort=none`) policy trains both next-token option probabilities (`logprob`) and single-shot minified multi-question JSON (`json_case`). Candidate selection followed `configs/ft_inkling_sys1/PREREGISTRATION.md`, freezing `armB2_ckpt70` (step 70 of 140) before reading `test`.

## Result

Receipts live under `competition/receipts/ft_inkling_sys1/` (`native_causal_conv1d`, `eager`, `repeats=3` on `test`, conservative rounding against our entry):

- **Gate 0 & `dev_select` freeze (200 cases / 1,000 decisions):** `armB2_ckpt70` ranked `#1` across 8 candidates (`PREREGISTRATION.md` §7–§8) prior to any `test` evaluation.
- **Held-out `test` `logprob` (400 cases / 2,000 decisions; 3-pass mean; pass 1/2/3 identical: bare `0.6870`, prompted `0.7040`, trained `0.7795`):**
  - `armB2_ckpt70`: accuracy `0.7795`, KL `0.1014`, Brier `0.0547`, ECE `0.1422`.
  - vs `bare` (`0.6870` acc, `2.2411` KL, `0.3278` Brier, `0.2408` ECE): acc `+0.0924` (`95% CI [0.0695, 0.11449999999999994]`), KL `-2.1397` (`[-2.2738937726288864, -2.0002]`), Brier `-0.2731` (`[-0.2921918088591117, -0.2545]`), ECE `-0.0986` (`[-0.13256566805616188, -0.0658]`).
  - vs `prompted_bare` (`0.7040` acc, `2.4846` KL, `0.3184` Brier, `0.2271` ECE): acc `+0.0755` (`95% CI [0.0519, 0.09849999999999992]`), KL `-2.3832` (`[-2.5302235828433948, -2.2324]`), Brier `-0.2638` (`[-0.28245777953493967, -0.2462]`), ECE `-0.0849` (`[-0.11958672436661202, -0.0533]`).
- **Held-out `test` `json_case` (400 cases / 2,000 decisions, greedy seed `101`, `strict=1.0000`, `at_cap=0.0000`; 3-pass mean; pass 1/2/3 identical: bare `0.6805`, prompted `0.7025`, trained `0.7675`):**
  - `armB2_ckpt70`: accuracy `0.7675`, KL `0.2368`, Brier `0.0947`, ECE `0.1090`, `mean_new_tokens` `117.65` (vs `117.47` bare, `117.46` prompted).
  - vs `bare` (`0.6805` acc, `0.3769` KL, `0.1899` Brier, `0.1103` ECE): acc `+0.0869` (`[0.0615, 0.11050000000000004]`), KL `-0.1401` (`[-0.16377970391520025, -0.1170]`), Brier `-0.0952` (`[-0.10847161010833332, -0.0831]`), ECE `-0.0014` (`[-0.03645000000000201, 0.0322]`).
  - vs `prompted_bare` (`0.7025` acc, `0.3068` KL, `0.1509` Brier, `0.0635` ECE): acc `+0.0649` (`[0.0420, 0.08699999999999997]`), KL `-0.0701` (`[-0.0904839972435239, -0.0501]`), Brier `-0.0563` (`[-0.06687961162249999, -0.0465]`), ECE `+0.0455` (`[0.009409999999996727, 0.0752]`, disclosed regression).
- **General-500 G1 non-regression (`general_regression_500.jsonl`, 500 items, `reasoning_effort=low`):**
  - Raw `K=1024`: `bare 0.8760` (`20/500` capped, `0.0400`) vs `trained 0.8640` (`33/500` capped, `0.0660`), delta `-0.0120` (`[-0.0280, 0.0020]` strict / `[-0.0260, 0.0020]` lenient); uncapped `n=464` `0.9246 -> 0.9288` (`+0.0043`). Fails `1%` cap guard.
  - `K=4096` ladder (36 capped IDs): `bare 0.8940` (`4/500`, `0.0080`) vs `trained 0.8960` (`9/500`, `0.0180`), delta `+0.0020` (`[-0.0120, 0.0160]`).
  - `K=8192` ladder (10 capped IDs): **`NON_REGRESSION_PASS` + `LADDER_PASS`** (`bare 0.8940`, `2/500` `0.0040` vs `trained 0.8980`, `5/500` `0.0100`; delta `+0.0040`, strict CI `[-0.0080, 0.0180]`, lenient `[-0.0080, 0.0160]`; uncapped `n=495` `0.8970 -> 0.9070`, `+0.0101` `[0.0000, 0.022222]`).
- **Cold bare verification (`cold_eval_v8_r3`):** `finetune.eval_command` in Halo's locked env with empty `HF_HOME` reproduced bare `logprob 0.6870` and `json_case 0.6805` (`885.74s` eval / `976s` total, `96264 MiB` peak VRAM, `native_causal_conv1d`, GPU smoke OK).

## How to reproduce

Training (`run.command`, `1x RTX 6000 PRO`, `47` min full job wall / `2620s` HF `train_runtime` for 140 steps; selected `checkpoint-70` saves at ~`23` min / `1353s` from trainer start):

```bash
if [ -f scripts/ft_inkling_sys1/reproduce.sh ]; then bash scripts/ft_inkling_sys1/reproduce.sh; else echo "base_commit db5cca3f has no ft-inkling recipe; compare via finetune.eval_command"; fi
```

Evaluation (`finetune.eval_command`; omit `MODEL` and add `--run-g1` to evaluate a local adapter + G1):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -B -m scripts.ft_inkling_sys1.judge_eval --submission competition/submission.yaml ${MODEL:+--model="$MODEL"} --seeds "${SEEDS:-101,102,103}" --json-case-seeds "${JSON_SEEDS:-101}" --out-dir "${OUT_DIR:-${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/ft_inkling_sys1_eval}" ${ADAPTER_REVISION:+--adapter-revision="$ADAPTER_REVISION"}
```

The `K=4096` and `K=8192` G1 retries and the receipt merge are scripted in `scripts/ft_inkling_sys1/eval_general_regression_inkling.py` (`--extract-capped BARE TRAINED --tasks … --out-tasks …` for the capped union, a rerun with `--max-new-tokens 4096` or `8192`, then `--splice-cap-ladder BASE CAP --tasks … --out-receipt …` and `--compare BARE TRAINED`); the branch records no exact command lines for these runs.

`extra.checkpoint_fingerprint_sha256` is `c814c765569ad8bcce1c5f158cde267badfbd73132eab92f16dace9c88a9dd09`, the evaluator's own fingerprint of the published adapter folder (6 fingerprinted files), and replaces `530f3b20cdb9ca844365b676ace5e4ebb3556e5348587950907b6675b48bdfef`, which covered the pod's checkpoint-70 directory with its trainer files, while the adapter config and weights SHA-256 pins are unchanged and equal the measured adapter and the evaluator loads the tokenizer from the pinned base model, not the adapter folder (`scripts/ft_inkling_sys1/eval_typed_decisions_inkling.py:814`).

Judges score the published adapter by running `finetune.eval_command` with `MODEL` unset: it scores the base model and the published checkpoint `finetune.checkpoint` (`Anivashisht/ft-inkling-sys1`) at `extra.adapter_revision` (`4e9db9dbc1508c8af6450f6b1a3da162c2d1e339`), and it requires all three digest pins in `extra` (adapter config, adapter weights, checkpoint fingerprint), so it rejects other adapter directories and Hub IDs.

## What it builds on

- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `https://huggingface.co/thinkingmachines/Inkling-2-Mini` (rev `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
- `https://huggingface.co/datasets/LocalLLaMA/typed-decisions` (Apache-2.0, rev `6e446bafd4e8031e7f60021dd79e49ab5cbb8fde`)
- `https://huggingface.co/datasets/cais/mmlu` (MIT, eval-only G1 check)
- `https://huggingface.co/datasets/deepmind/aqua_rat` (Apache-2.0, eval-only G1 check)

## Limits

- `dev_select` guided follow-up tuning across 8 candidates before freezing `armB2_ckpt70`; `all/test` stayed untouched until freeze, then ran 3 deterministic passes with zero post-freeze tuning.
- `repeats: 3` on held-out `test` (`0` pass-to-pass variance; greedy seed `101` on `json_case`, metadata-only `--seeds 101,102,103` on `logprob`); `G1` ran 1 pass per cap step.
- `json_case` ECE regressed vs `prompted_bare` (`0.0635` to `0.1090`), though `json_case` Brier/KL/accuracy and `logprob` ECE improved over both baselines.
- LOWO OOD evaluation was not run (not a SHIP condition per `PREREGISTRATION.md`).
- When `finetune.eval_command` scores the Hub adapter, `judge_eval.py` resolves it to a local snapshot and then passes `--adapter-revision` only for a non-directory model (`scripts/ft_inkling_sys1/judge_eval.py:306-307`), so the trained receipt records `adapter_revision: null`; the adapter commit is `extra.adapter_revision`.
- `judge_eval --run-g1` runs only the `K=1024` G1 read (`--g1-max-new-tokens` default, `judge_eval.py:420`), which fails the `1%` cap guard; the `K=4096` and `K=8192` ladder steps above use `splice_cap_ladder_receipt` (`eval_general_regression_inkling.py:902`) and are not run by `--run-g1`.

## Platforms used

- Lovable: Lovable publishes and hosts our public project showcase (track pages, films, reports); the site code is ours, imported into Lovable from our own repository. This entry's page: https://built-for-halo.lovable.app/ft-inkling/index.html; its page code: https://github.com/ianakiara/halo-showcase/tree/c8ce711b232d7bb967175f45d4174169e83d6e5d/public/ft-inkling.
- Hugging Face: hosts this writeup (Space), the agent trajectories dataset, the adapter, the training data and the eval data.
- RunPod: training and evaluation on NVIDIA RTX PRO 6000.
- Coding agents: the code and writeup were developed with coding agents (Claude Code, OpenAI Codex CLI, Google Antigravity).

## Acknowledgment

- Rules read and accepted by: @ianakiara, 2026-12-12; @anispiderman, 2026-12-12
