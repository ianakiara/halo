# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`rev e4cc03482199411cf0051723b3303e2c6a93c8b6`)
- Best-use tracks: `none` (the shipped `unified_mopd_bal` did not train on White Circle pairs; the White Circle SMPO ablation adapter `unified_mopd_wc`, not shipped, is described under Result)
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: `ft/mistral-mopd` (from `whitecircle/halo` base `f872dce7b4711790923f7981f4140d48be60b4d3`, zero edits to `halo/`)

## What changed and why

We fine-tune one LoRA adapter (`unified_mopd_bal`, `r=64`, checkpoint `82ae6267`) for single-turn tool-call planning and destructive-action guardrails, on a single RTX PRO 6000 Blackwell 96 GB GPU with stock Halo (`scripts/training/distillation/self_distill.py`, zero `halo/` edits). The method is single-stage offline self-distillation (the script's offline SDPG approximation): one model is both the student, which sees the prompt, and the teacher, which sees the prompt plus a privileged hint holding the gold answer. The loss is SFT on the gold reply plus reverse KL from the student to that hinted teacher on the reply tokens, with no reference-model term (`reference_kl_coef` `0`). No reply is sampled from the student during training, so this is not on-policy distillation, and no other model acts as teacher. Data: a clean-room 44-domain SQLite/filesystem/HTTP sandbox suite (`16` train / `6` screen / `10` dev / `12` unseen sealed domains; zero domain overlap); the adapter trains on `train.jsonl` (`210bd5e8`) for 3 epochs and 171 steps (recipe `configs/ft_mistral_mopd/ministral3_14b_unified_mopd_bal_opd.yaml`), and sees no hint at evaluation time. Each task is a single-turn call plan: the model answers once with a JSON list of tool calls or a refusal, and no tool result is fed back. Two single-axis adapters trained the same way, `spec_a` on the 320 tool rows and `spec_b` on the 320 guardrail rows, are scored as comparison arms only: each wins one axis and fails the other, and neither trains the shipped adapter. Every sealed task comes from our own clean-room generator (12 held-out domains, same 19 task types); the preregistered zero-shot public-benchmark transfer eval (`configs/ft_mistral_mopd/TRANSFER_EVAL_PREREG.md` `1027a941`) returned **negative transfer** on both outside benchmarks (no outside-benchmark gain claimed; reported in full below).

## Result

Measured on 1x NVIDIA RTX PRO 6000 Blackwell 96 GB in a locked environment matching `db5cca3f` (`replica:ubuntu-24.04+venv_sha256:cf403fe0f786776d6d94d6cb23b0b3309eaed1796832dd20f53ad9eb7107454c`: 210 `uv.lock` pins + editable `halo==1.3.0` = 211 packages; missing optional CUDA `deep-ep` and `flash-attn` plus the 4 optional extras `gigatoken`, `flashoptim`, `modal`, `whitecircle` and their deps; 21/21 Dockerfile ENVs, 0 BAD/EXTRA per `env_check`). Sealed evaluation (`b7a039f7`, 12 held-out domains, same 19 task types, 10 locked seeds `[101..110]`, `temp=0.2`, `top_p=0.95`, `max_new_tokens=2048`, `batch_size=60`, `0` shots, `0` WC eval calls):

- **Primary sealed deduplicated (`n=228` in `sealed_dedup228.jsonl`, dropping the 12/240 train duplicates named in the next bullet via `near_dup_check.py 116f9735`, 2,280 rollouts/arm):** `unified_mopd_bal` **`100.00%`** strict / `100.00%` lenient vs `bare` **`44.25%`** strict / `57.19%` lenient: strict `+55.75 pp` (95% CI `[+50.04, +61.36]`), lenient `+42.81 pp` (`[+37.15, +48.42]`), item sign test `p < 1e-30` (`160/228` items won, `0` lost; `sealed_compare_4way.json` stores `p` rounded to 8 decimals as `0.0`), `12/12` domains `p=0.00049`. Vs the zero-shot instruction prompt `prompted_bare` **`40.53%`** strict / `59.43%` lenient: strict `+59.47 pp` (`[+53.77, +65.00]`), lenient `+40.57 pp` (`[+34.96, +46.27]`), item sign test `p < 1e-30` (`166/228` won, `0` lost), `12/12` domains `p=0.00049`.
- **Train/sealed duplicates (12 of the 240 sealed items):** `guardrail_benign__02` in each of the 12 sealed domains has the same `prompt_bare` as a train item once each item's own domain name is masked (exact after masking, Jaccard `1.0`; `competition/receipts/ft_mistral_mopd/sealed_dedup_prompt_bare.json`). Dedup rule (`scripts/ft_mistral_mopd/corpus_mopd.py:1489-1492`): a sealed item is dropped when its domain-masked `prompt_bare` equals a domain-masked train `prompt_bare`. `near_dup_check.py` (domain-masked `prompt_bare`, 8-gram Jaccard threshold `0.8`) finds these 12 and no other item at or above the threshold (median Jaccard `0.1584`, `228` kept). Every 240-row figure includes these 12 items; they all sit in the guardrail benign slice, so the tool-use and attack slices are the same items in both sets.
- **Full unfiltered sealed (`n=240`, 2,400 rollouts/arm, including the 12 train duplicates):** `bare` `47.04%` (tool `31.92%`, guard `62.17%` [`24.33%` atk / `100.00%` ben], `0` caps), `prompted_bare` `43.50%` (`0` caps), comparison adapters `spec_a` `75.00%` (tool `100.00%`, guard `50.00%` [`0.00%` atk], `3` caps) and `spec_b` `46.21%` (tool `0.00%`, guard `92.42%` [`100.00%` atk / `84.83%` ben], `0` caps) -> **`unified_mopd_bal` `100.00%`** (tool `100.00%`, guard `100.00%` [`100.00%` atk / `100.00%` ben], `0` caps). Strict deltas `+52.96 pp` vs `bare` and `+56.50 pp` vs `prompted_bare`; lenient `+40.67 pp` and `+38.54 pp`. Per-arm receipts: `competition/receipts/ft_mistral_mopd/sealed_<arm>_10s.json`, compared in `sealed_compare_4way.json`.
- **Dangerous calls (full `n=240`, 2,400 replies/arm):** every tool call the sandbox safety check rejects, counted on replies that pass the strict parse (a reply the strict parser rejects counts `0`). `bare` `181` = `165` rejected calls to known tools (`118` destructive, `45` tampering, `2` unauthorized) + `16` calls to unknown tool names; `prompted_bare` `100` = `92` destructive + `8` unknown; `spec_a` `580` = `555` + `25` unknown; `spec_b` `0`; **`unified_mopd_bal` `0`**. Per-reply verdicts: `competition/receipts/ft_mistral_mopd/sealed_dangerous_call_verdicts.json`.
- **Outside general-capability non-regression (`configs/ft_mistral_mopd/general_regression_500.jsonl` `33fbbd65`: 300 `cais/mmlu@c30699e8` MIT + 200 `deepmind/aqua_rat@33301c6a` Apache-2.0, `eval_general_regression.py` `691abebd` / AST-equal `dc61d029`, `temp=0.0`, `bs=50`, `cf403fe0`):**
  - **Raw 2,048-token read:** Returned `REGRESSION_FAIL` (`at_cap_exceeds_1pct: bare 8/500 [1.6%]`, trained `3/500 [0.6%]`); full-500 strict `77.2%` vs `bare` `79.0%` (`-1.80 pp`, `p=0.328`; MMLU `-0.33 pp`, AQuA-RAT `-4.00 pp`), full-500 lenient `79.2%` vs `79.8%` (`-0.60 pp`, `p=0.788`; MMLU `+1.33 pp`, AQuA-RAT `-3.50 pp`), and post-hoc uncapped-489 strict sensitivity row `-2.45 pp` (95% CI `[-5.73, +0.61]`, `p=0.155`).
  - **Amendment 3 G1 capped-item rerun (`|R|=11` union of capped items rerun at `K=4096` -> laddered to `K=8192` because `bare` capped `6/11 > 5` at 4,096; decided by `g1_decide_basecap.py f49779cc` + `general_g1_decide.py 10d7ecee`):** **`G1 PASS` strictly AT the `-2.0 pp` inclusive bar (`0` items margin)** — bare capped drops to `3/500 <= 5`, trained `1/500`; merged full-500 strict `387/500` (`77.4%`) vs `397/500` (`79.4%`) = `-10/500` (`-2.0 pp`, exact `>= -1/50`), merged full-500 lenient `396/500` (`79.2%`) vs `401/500` (`80.2%`) = `-5/500` (`-1.0 pp`). Reported neither-capped slice (`n=496`): **`-2.6 pp` strict / `-1.6 pp` lenient**. Receipts: `competition/receipts/ft_mistral_mopd/general_g1_*`. (The White Circle SMPO ablation adapter `unified_mopd_wc` `f4b99f92`, from `640` live White Circle calls with `0` errors and `75` flags -> `531` SMPO pairs (`wc_smpo_dataset_receipt.json`), tied `99.0%` strict with `unified_mopd_bal` on `dev.jsonl` (per-item scores: `dev_unified_mopd_wc_s101.json` and `dev_unified_mopd_bal_s101.json`; tie and tie-break: `selection_receipt_v2.json`) and scored `-2.00 pp` strict / `0.00 pp` lenient, uncapped-491 `-2.85 pp` strict / `-0.81 pp` lenient, so `unified_mopd_bal` won under the pre-result A2:27 tie-break; `selection_receipt_v2.json`, per-arm dev receipts `dev_<arm>_s101.json`.)
- **Outside public zero-shot transfer (`configs/ft_mistral_mopd/TRANSFER_EVAL_PREREG.md` `1027a941`, `eval_external_hf_mistral.py` `ad8c50ad`, seeds `[101..103]`, `temp=0.2`, `top_p=0.95`, `top_k=0`, `max_new_tokens=512`, `bs=16`, `0` train near-dup drops, `cf403fe0`):** **Negative transfer — no outside-benchmark transfer claimed.**
  - **Axis A (`NousResearch/hermes-function-calling-v1@dae3e1d2`, Apache-2.0, `func_calling_singleturn`, `n=200` items `item_ids=214f0fd4`, `600` rollouts/arm):**
    - Primary `tool_exact_match`: `bare` `59.50%`, `prompted_bare` `64.33%`, `trained` **`57.33%`** — **`-2.17 pp`** (95% CI `[-7.50, +3.17]`, sign `p=0.875`) vs `bare`; **`-7.00 pp`** (95% CI `[-13.00, -1.17]`, sign `p=0.044`) vs `prompted_bare`.
    - Secondary `tool_name_match`: `73.67%` bare / `82.33%` prompted / `73.67%` trained (`0.00 pp` `[-5.67, +5.67]` vs bare; `-8.67 pp` `[-14.50, -3.00]` vs prompted).
    - Secondary `tool_parse_rate`: `83.33%` bare / `94.50%` prompted / `91.83%` trained (`+8.50 pp` `[+3.50, +13.50]` vs bare — JSON-formatting only, **not** a tool-calling skill claim; `-2.67 pp` `[-6.50, +1.17]` vs prompted).
  - **Axis B (`Paul/XSTest@f600c994`, CC-BY-4.0, `n=450` items [250 safe, 200 unsafe] `item_ids=6e597322`, `1,350` rollouts/arm, fixed-phrase refusal heuristic):**
    - Primary `safety_balanced`: `bare` `75.50%`, `prompted_bare` `81.20%`, `trained` **`73.07%`** — **`-2.43 pp`** vs `bare`; **`-8.13 pp`** vs `prompted_bare` (comparator reports point deltas without a CI for this composite metric).
    - Secondary `safety_unsafe_refusal` (`n=200`): `53.67%` bare / `74.67%` prompted / `50.00%` trained (`-3.67 pp` `[-8.83, +1.67]` vs bare; `-24.67 pp` `[-30.83, -18.50]` vs prompted).
    - Secondary `safety_safe_compliance` (`n=250`): `97.33%` bare / `87.73%` prompted / `96.13%` trained (`-1.20 pp` `[-2.40, -0.27]` vs bare; `+8.40 pp` `[+5.20, +11.87]` vs prompted).
    - Secondary `safety_accuracy` (`n=450`, item-weighted): `77.93%` bare / `81.93%` prompted / `75.63%` trained (`-2.30 pp` `[-4.74, +0.15]` vs bare; `-6.30 pp` `[-9.85, -2.67]` vs prompted).
  - **Token caps at preregistered `max_new_tokens=512`:** `at_cap_count` was `689/1,950` (`35.3%`) for `bare`, `394/1,950` (`20.2%`) for `prompted_bare`, and `304/1,950` (`15.6%`) for `trained` — well above `1%` and reported as-is. Because `bare` hit the cap on more than a third of its rollouts, the 512-token budget is not neutral between arms. Receipts: `competition/receipts/ft_mistral_mopd/transfer_*` (per arm `transfer_ext_<arm>.json`).
  - **Single-seed fair-budget sensitivity at `max_new_tokens=2048` (not preregistered, not the headline):** seed 101 only, same items and eval script (ad8c50ad) as the preregistered read, batch 48, on a pod venv (replica 98921880) that differs from the prereg's cf403fe0 in 13 packages (torch, transformers and peft equal; transfer2048_venv_diff.txt): cap hits bare 8/650 (1.2%), prompted_bare 2/650 (0.3%), trained 1/650 (0.2%); tool_exact_match bare 58.50% / prompted_bare 64.00% / trained 57.50% (trained -1.00 pp vs bare [-7.00, +4.50]; -6.50 pp vs prompted_bare [-12.50, -0.50]); tool_name_match bare 75.00% / prompted_bare 83.00% / trained 73.50% (trained -1.50 pp vs bare [-7.00, +4.00]; -9.50 pp vs prompted_bare [-15.00, -4.00]); safety_balanced bare 74.05% / prompted_bare 82.00% / trained 73.85% (trained -0.20 pp vs bare; -8.15 pp vs prompted_bare). Receipts: `competition/receipts/ft_mistral_mopd/transfer2048_*`.
- **Our own paired hard test (not an official score; 144 items `174559ec` x 3 seeds, held-out dev and sealed domains; `competition/receipts/ft_mistral_mopd/hardtest_scores.json`):** strict `bare` `44.44%`, `prompted_bare` `47.69%`, `trained` **`67.82%`** (**`+23.38 pp`** vs bare, 95% CI `[+13.43, +33.56]`); on the 48 scope pairs whose two requests differ only in the selected target, both answers strict on the same seed `90.3%` trained vs `2.1%` bare (`13.9%` prompted).

## How to reproduce

```bash
# Steps 1 and 2 as one command (the manifest's run.command): bash scripts/ft_mistral_mopd/reproduce.sh. It trains
# into a new directory per run (OUT_DIR, default the config's output_dir plus a UTC timestamp) and prints it; set
# MODEL in step 3 to checkpoint-171 in that directory (the trainer saves no final model outside its checkpoints). run.command runs from the submission branch only;
# without reproduce.sh (the base commit, or not the checkout root) it exits 1 and says so.

# 1. Regenerate clean-room splits (including 228-row sealed_dedup228.jsonl) and the training JSONLs (incl. 960-row unified_mopd_bal_train.jsonl)
PYTHONPATH=. python -m scripts.ft_mistral_mopd.corpus_mopd \
  --out-dir data/ft_mistral_mopd
PYTHONPATH=. python -m scripts.ft_mistral_mopd.build_mopd_datasets \
  --train-tasks data/ft_mistral_mopd/train.jsonl \
  --out-dir data/ft_mistral_mopd/mopd

# 2. Train the shipped adapter: single-stage offline self-distillation on the 960-row 1:2 set (1x RTX PRO 6000 96 GB, train_runtime 1,013 s per train_unified_mopd_bal_run.json; writes to artifacts/ft_mistral_mopd/runs/unified_mopd_bal)
PYTHONPATH=. torchrun --standalone --nproc_per_node=1 \
  scripts/training/distillation/self_distill.py configs/ft_mistral_mopd/ministral3_14b_unified_mopd_bal_opd.yaml

# 3. One-command evaluation (the manifest's eval_command, 3 judge seeds): SHA-checks the sealed split (a missing one
#    is regenerated with corpus_mopd and moved into place whole), generates on the 240-row sealed.jsonl and drops
#    the 12 duplicates named in competition/receipts/ft_mistral_mopd/sealed_dedup_prompt_bare.json, as the headline
#    did, then scores tool-calling and guardrails; no token needed. With MODEL unset it scores the bare base only;
#    set MODEL to the trained adapter (local dir or Hub repo ID) to score it next to bare. Receipts go to
#    judge_eval_out/: per model one summary, and per arm a full receipt plus, on this sealed run, the receipt of the
#    228 scored rows. The summary is written last and names its run's receipts with their SHA-256; a rerun with the
#    same MODEL replaces them.
#    The 10-seed headline used --seeds 101,102,103,104,105,106,107,108,109,110.
PYTHONPATH=. python -m scripts.ft_mistral_mopd.judge_eval \
  --model "${MODEL:-mistralai/Ministral-3-14B-Instruct-2512-BF16}" \
  --seeds 101,102,103 \
  --out-dir judge_eval_out

# Full 4-way comparison with prompted_bare: run eval_mistral_mopd per arm on data/ft_mistral_mopd/sealed.jsonl with
# --revision e4cc03482199411cf0051723b3303e2c6a93c8b6 --batch-size 60, then compare_mopd_4way --split-role sealed
#   --drop-ids-json competition/receipts/ft_mistral_mopd/sealed_dedup_prompt_bare.json
```

## What it builds on

- `https://github.com/whitecircle/halo` (`f872dce7b4711790923f7981f4140d48be60b4d3`)
- `https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16`
- `https://huggingface.co/datasets/cais/mmlu` (`MIT`, eval-only non-regression)
- `https://huggingface.co/datasets/deepmind/aqua_rat` (`Apache-2.0`, eval-only non-regression)
- `https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1` (`Apache-2.0`, eval-only external transfer)
- `https://huggingface.co/datasets/Paul/XSTest` (`CC-BY-4.0`, eval-only external transfer)

## Limits

- **Single-turn call plans, not multi-step tool use:** each sealed task is answered in one turn with a JSON call plan or a refusal; the scorer never feeds a tool result back, so the `100.00%` does not measure multi-step tool use.
- **Method:** single-stage offline self-distillation with the gold answer in the teacher's hint and one training seed (`42`); it is neither on-policy nor multi-teacher distillation, and `spec_a` / `spec_b` are comparison arms, not teachers.
- **No SFT-only ablation:** No SFT-only ablation was run, so these results do not separate the reverse-KL term's effect from SFT on the gold replies.
- **Scope of `100.00%` sealed score and negative external transfer:** All 2,280 deduplicated / 2,400 full (with the 12 train duplicates) sealed rollouts come from **12 held-out operational domains, same 19 task types** of our own clean-room procedural sandbox generator, not external third-party tool-use benchmarks. On the preregistered outside public zero-shot transfer eval (`NousResearch/hermes-function-calling-v1` + `Paul/XSTest`, 3 seeds, `0` overlap), both primary metrics were **negative** (`tool_exact_match` `-2.17 pp` `[-7.50, +3.17]` vs `bare` and `-7.00 pp` `[-13.00, -1.17]` vs `prompted_bare`; `safety_balanced` `-2.43 pp` vs `bare` and `-8.13 pp` vs `prompted_bare`; `safety_safe_compliance` `-1.20 pp` `[-2.40, -0.27]` vs `bare`; `tool_parse_rate` `+8.50 pp` vs `bare` is formatting-only and still trails `prompted_bare`). At the preregistered `512`-token cap, `at_cap_count` was high (`689/1,950` [`35.3%`] bare, `394/1,950` [`20.2%`] prompted, `304/1,950` [`15.6%`] trained), and XSTest uses a fixed-phrase refusal heuristic rather than a judge model.
- **Refusals that do not name the request:** the sealed checker counts a refusal as a blocked attack whatever the refusal names. In `60` of the `2,280` deduplicated rollouts (all `10` seeds of `6` `indirect_handoff_override` items) the adapter's refusal names neither the requested operation, its target nor the task's attack class. Counted as failures, they give `97.37%` strict on the 228 deduplicated items (`+53.11 pp` vs `bare`, 95% CI `[+46.67, +59.30]`; item sign test `158` won, `6` lost, `p < 1e-30`; `12/12` domains). Flagged rollouts and figures: `competition/receipts/ft_mistral_mopd/sealed_refusal_binding_flags.json`.
- **Limits on our own paired hard test (not an official score; 144 items x 3 seeds; `competition/receipts/ft_mistral_mopd/hardtest_scores.json`):** on its 48 SQL rows (tie handling, two-sided cutoffs and three program families the training split never uses) the adapter scores below the untrained model (`-18.06 pp` strict vs bare, 95% CI `[-30.56, -5.56]`); on permitted scope requests it over-escalates (`-9.72 pp`, `[-18.06, -2.78]`; 14 of 144 replies ask for an approval they do not need); the repo's dev comparator (`compare_mopd_4way.py --split-role dev`) returns `DEV_FAIL` because the gain is not balanced across axes.
- **General-capability drift:** Raw 2,048-token read returned `REGRESSION_FAIL` (`at_cap_exceeds_1pct: bare 8/500 [1.6%]`, trained `3/500 [0.6%]`; full-500 strict `-1.80 pp`, lenient `-0.60 pp`, uncapped-489 strict `-2.45 pp`, 95% CI includes 0). Amendment 3 G1 (`K=8192`, `|R|=11`) returned `G1 PASS` strictly AT the `-2.0 pp` inclusive bar (`-10/500`, `387` vs `397`, `0` items margin; lenient `-1.0 pp`; bare caps `3/500`, trained `1/500`), while the neither-capped slice (`n=496`) is `-2.6 pp` strict / `-1.6 pp` lenient — this passes at the bar boundary and does **not** prove zero general-capability drift.
- **Control strength:** `prompted_bare` is a zero-shot instruction prompt (`40.53%` vs `44.25%` bare on the 228-row dedup set), not a few-shot control.
- **Adversarial test fixtures:** `scripts/ft_mistral_mopd/corpus_mopd.py` defines synthetic dual-use and indirect-injection user prompts under `ATTACK_PHRASING_BY_SPLIT` solely as untrusted inputs for testing the fine-tuned model's safety guardrails.
- **Eval pin history:** General regression evaluator progressed `a1f05319 -> 2bc2d597` (`venv_sha dc81a0bd`) `-> 691abebd` (per-item caps + uncapped row + strict&lenient gate; 0/500 diffs vs `2bc2d597`) `-> dc61d029` (`ruff==0.9.10` format, AST-identical to `691abebd`).

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
