# Preregistration: `ft-inkling` System-1 Calibrated Typed Decisions MVP

- **Status:** Pre-GPU preregistration (written prior to any GPU run or trained checkpoint read).
- **Track:** `ft-inkling`
- **Base Halo commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (100% additive; 0 edits to `halo/`, 0 edits to `scripts/benchmarks/reference/`).
- **Base model:** `thinkingmachines/Inkling-2-Mini` at pinned revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (`Inkling2LoopForConditionalGeneration`, `model_type: inkling2_loop`, NVFP4/MXFP8 experts loaded as bf16 on 1 GPU).

## 1. Objective & Scope

Evaluate whether lightweight LoRA post-training on `thinkingmachines/Inkling-2-Mini` improves System-1 (non-thinking) probability calibration and typed multi-decision JSON execution on `LocalLLaMA/typed-decisions` (`all` config) without degrading general reasoning on Halo's 500-item `general_regression_500` suite.

We start with a minimal naive-first Phase 1 MVP (`Arm A`: stock Halo SFT vs `Arm B`: thin additive option-KL SFT) trained strictly on the `train` split of `LocalLLaMA/typed-decisions`. Phase 2 external teacher panels and auxiliary permissive datasets are strictly decoupled and out of scope unless Phase 1 validates headroom and signal.

## 2. Pinned Inputs, Formatting & Runtime Parity

- **Dataset:** `LocalLLaMA/typed-decisions` (Apache-2.0), revision `6e446bafd4e8031e7f60021dd79e49ab5cbb8fde`.
  - **Train/dev source (ONLY):** `all/train-00000-of-00001.parquet` (1,200 cases, 6,000 decisions across 4 workflows: `agent_trace_observability`, `customer_service`, `invoice_processing`, `security_incidents`; types `choice`, `noul`, `score`).
  - **Deterministic case-disjoint split:** `train_fit` (1,000 cases; 250 per workflow) and `dev_select` (200 cases; 50 per workflow). Optional `--holdout-workflow <workflow>` builds Leave-One-Workflow-Out (LOWO) splits exclusively within `train`.
  - **Test set (READ ONCE after `dev_select` pick):** `all/test-00000-of-00001.parquet`, SHA-256 `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c` (400 cases, 2,000 decisions: 100 per workflow; 600 `choice`, 600 `noul`, 800 `score`).
  - **Decontamination gate:** `split_manifest.json` must verify `0` exact normalized case matches and `0` 8-gram Jaccard `>= 0.8` overlaps between `train_fit`/`dev_select` and `test`.
- **Prompt & System-1 token invariants:**
  - `pad_token: "<|endoftext|>"` (the release tokenizer defines neither `pad_token` nor `eos_token`), `padding_side = "left"` for batched eval, assistant turn marker `<|message_model|>`.
  - Release `chat_template.jinja` omits `add_generation_prompt` and defaults `reasoning_effort` to `0.9`. Both training (`reasoning_effort: "none"` via `reasoning_effort_field: reasoning_effort`, emitting `Thinking effort level: 0`) and evaluation (`--reasoning-effort none`, appending `<|message_model|><|content_text|>`) open the System-1 text channel identically so `train_str.startswith(gen_str)` holds bit-for-bit at token resolution.
  - Stop token IDs union `model.generation_config.eos_token_id`, `tokenizer.eos_token_id`, and `<|content_model_end_sampling|>` / `<|end_message|>` in System-1 eval; decoding slices at the first stop ID and extracts `<|message_model|><|content_text|>` (failing closed if only `<|content_thinking|>` ran).
  - Prompt text for `logprob` and `json_case` modes matches character-for-character between `scripts/ft_inkling_sys1/build_mvp_dataset.py` and `scripts/ft_inkling_sys1/eval_typed_decisions_inkling.py`.
- **Runtime parity & matched `json_case` budget:**
  - Default `attn_implementation: "eager"` across all eval arms (identical across `bare`, `prompted_bare`, and `trained`).
  - `json_case` uses the exact same generation budget across `bare`, `prompted_bare`, and `trained` (`max_new_tokens=384`, `temperature=0.0`, `batch_size=16`, `seeds=101` for deterministic greedy; `--seeds 101,102,103` when sampling `temperature > 0`; `attn_implementation=eager`, `reasoning_effort=none`) and reports `at_cap_rate` per arm.
  - Closure-based `detect_conv_path()` inspects `transformers.models.inkling2_loop.modeling_inkling2_loop` (`causal_conv1d_fn`, `causal_conv1d_update` -> `"native_causal_conv1d"`, `"torch_fallback"`, or fail-closed `"unknown"`). Every receipt stamps `conv_path` and `env_stamp.venv_label`; `--compare` refuses mismatched `conv_path` or `"unknown"`.
- **Pre-GPU scorer sanity invariant:** Gate 0 runs `--dry-run uniform` on `dev_select.parquet` (`n_cases=200`, `n_decisions=1000`); `--dry-run uniform` on pinned `test` parquet runs immediately before the single post-pick `test` read (never during Gate 0) and must match `bench/score_with_jobs.py` bit-exact to `1e-12` (`accuracy=0.2765`, `kl_from_gold=0.4445`, `brier=0.2382`, `ece=0.0450`).

## 3. Gate 0 — Bare Screen Kill Rule (Run BEFORE Training on `dev_select`)

Run `bare` and `prompted_bare` `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) first on **`dev_select` (200 case-disjoint train cases / 1,000 decisions, built by `build_mvp_dataset.py` with zero contact with `test`)** in `logprob` and `json_case` modes using the exact matched trained-arm `json_case` budget (`max_new_tokens=384`, `temperature=0.0`, `batch_size=16`, `--seeds 101`, `--attn-implementation eager`, `--reasoning-effort none`), reporting `at_cap_rate` per arm (`bare` and `prompted_bare`). `all/test-00000-of-00001.parquet` (`4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`) stays strictly untouched until the single post-pick read in §5; prompts, seeds, and thresholds cannot be altered after viewing Gate 0.

**Immediate Kill Rule (NO-GO):** Stop immediately without training if `bare` satisfies ALL THREE conditions simultaneously:
1. `logprob` `accuracy >= 0.88`
2. `AND` `logprob` `kl_from_gold <= 0.15`
3. `AND` `json_case` `strict_json >= 0.90`

If all three hold, bare Inkling-2-Mini has insufficient headroom for a meaningful post-training gain; halt and record the bare screen result.

## 4. Training Arms & Fixed Pick Rule (Strict `dev_select`, Zero Test Peeking)

Only if Gate 0 passes (headroom exists), train both Phase 1 arms on `train_fit` (1,000 cases, 0 `test` rows):
- **Arm A (`naive_sft`):** Stock Halo SFT (`scripts/training/sft.py` with `configs/ft_inkling_sys1/inkling2_mini_sys1_sft_naive.yaml`, 0 `halo/` edits), LoRA `r=16`, `alpha=32` on text-tower attention projections (`q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, `o_proj`), trained on both `logprob` and `json_case` rows.
- **Arm B (`option_kl`):** Minimal additive option-KL trainer (`scripts/ft_inkling_sys1/train_option_kl.py` with `configs/ft_inkling_sys1/inkling2_mini_sys1_kl.yaml`, 0 `halo/` edits): computes exact FP32 `KL(gold_probs || softmax(logits[option_token_ids]))` using `logsumexp([letter, " " + letter])` on `logprob` rows and standard masked cross-entropy on `json_case` rows.

**Pre-declared Fixed Pick Rule (applied strictly on `dev_select`, 200 cases):**
1. Evaluate saved checkpoints from Arm A and Arm B on `dev_select` in `logprob` and `json_case` modes under matched `attn_implementation` and `conv_path`.
2. Exclude any checkpoint with `json_case` `at_cap_rate > 0.01`.
3. Rank all remaining candidates on `dev_select` across three metrics (average rank on ties):
   - `r_kl`: rank of `logprob` `kl_from_gold` (ascending; lowest KL = rank 1)
   - `r_acc`: rank of `logprob` `accuracy` (descending; highest accuracy = rank 1)
   - `r_json`: rank of `json_case` `strict_json` (descending; highest strict compliance = rank 1)
4. Compute `composite_rank = r_kl + r_acc + r_json` and select the single candidate with the smallest `composite_rank`.
5. Tie-breakers (in order): (a) lower `dev_select` `logprob` `kl_from_gold`, (b) higher `dev_select` `json_case` `accuracy`, (c) Arm A over Arm B, (d) earlier training step.
6. Record all `dev_select` metrics for **both** Arm A and Arm B and freeze the chosen `(arm, checkpoint)` before any `test` run. Report both arms honestly if one loses or ties.

## 5. Primary Endpoints, LOWO Check & General-500 Gate (Zero Post-Freeze Tuning on `test`; 3-Pass Verification in §9)

Evaluate the single frozen pick against `bare` (and `prompted_bare`) with zero post-freeze tuning on `LocalLLaMA/typed-decisions` `test` (400 cases / 2,000 decisions, `--seeds 101,102,103`; originally planned as 1 pass, verified across 3 deterministic passes in §9):
- **Primary Endpoint 1 — `logprob` (2,000 decisions):** `kl_from_gold`, `brier`, `ece` (10-bin), and `accuracy`, reported with **paired case-level bootstrap 95% CIs** (`2,000` resamples over the 400 cases) and exact two-sided sign test (`trained - bare` and `trained - prompted_bare`).
- **Primary Endpoint 2 — `json_case` (400 cases):** `strict_json` (and lenient parse rate), `accuracy`, `kl_from_gold` (plus `brier`, `ece`), `mean_new_tokens`, and `at_cap_rate`, with **paired case-level bootstrap 95% CIs** over the 400 cases.
- **Disaggregated breakdowns:** Per-workflow (`agent_trace_observability`, `customer_service`, `invoice_processing`, `security_incidents`) and per-question-type (`choice`, `noul`, `score`) reported verbatim.
- **LOWO honesty check:** Using `--holdout-workflow <name>` on the training split, measure cross-workflow OOD performance on a held-out workflow schema and report verbatim (disclosing any within-workflow vs OOD gap).
- **General-500 non-regression gate (G1):** Run `bare` vs selected `trained` on Halo's 500-item `general_regression_500.jsonl` (`300` `cais/mmlu` MIT + `200` `deepmind/aqua_rat` Apache-2.0; see `configs/ft_inkling_sys1/g1_inkling_plan.md`). Requires `trained >= bare - 2.0 pp` (`--max-drop 0.02`) on both strict and lenient accuracy (full-500 and uncapped-both) with `at_cap_rate <= 0.01`, or G1 ladder rerun (`4096 -> 8192 -> 16384`) on capped union `R` (`bare` capped `<= 5/500`, merged `(trained - bare) / 500 >= -1/50`). Raw 1,024-token results are always reported beside any G1 rerun.

## 6. Final Ship vs Null Rule

- **SHIP** only if: (1) Gate 0 did not kill, (2) `trained` beats both `bare` and `prompted_bare` on primary endpoints (`logprob` `kl_from_gold` / `accuracy` and `json_case`) with paired case-level 95% bootstrap CIs excluding zero (not a format-only artifact), and (3) General-500 G1 passes.
- **NULL / HOLD** otherwise: report exact `bare`, `dev_select` (Arm A & Arm B), `test`, LOWO, and G1 receipts verbatim with no post-test re-tuning.

## 7. Dated Pre-Test Amendment (2026-12-11T09:05Z): Phase 1 Dev Results & Follow-Up Candidates

Executed strictly on `train_fit`/`dev_select` before any trained run touches `all/test-00000-of-00001.parquet` (`4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`), which remains 100% untouched.

- **Gate 0 (`dev_select`, 200 cases / 1,000 decisions, `native_causal_conv1d`):** `bare` `logprob` acc `0.726`, KL `2.02`, ECE `0.207`; `json_case` strict `1.000`, acc `0.742`, `at_cap 0`, `117.5` mean tokens -> **`PROCEED`**; `prompted_bare` `json_case` strict `1.000`, acc `0.738`.
- **Phase 1 (`dev_select`, `native_causal_conv1d`, `epoch = 0.435` at 80 steps):**
  - Arm A (`naive_sft`) `ckpt-40`: LP acc `0.7590`, KL `0.2426`, ECE `0.0321`; JC strict `1.0000`, acc `0.7290`, KL `0.2659`, cap `0.0000`.
  - Arm A (`naive_sft`) `ckpt-80`: LP acc `0.7920`, KL `0.2785`, ECE `0.0349`; JC strict `1.0000`, acc `0.7500`, KL `0.2513`, Brier `0.1137`, ECE `0.0905`, cap `0.0000`.
  - Arm B (`option_kl`) `ckpt-40`: LP acc `0.7680`, KL `0.1450`, ECE `0.2152`; JC strict `1.0000`, acc `0.7330`, KL `0.2639`, cap `0.0000`.
  - Arm B (`option_kl`) `ckpt-80`: LP acc `0.7930`, KL `0.1140`, Brier `0.0579`, ECE `0.1529`; JC strict `1.0000`, acc `0.7320` (`security_incidents` dropped to `0.6400`), KL `0.2589`, Brier `0.1187`, ECE `0.0937`, cap `0.0000`.
- **Diagnosed Causes of `logprob` (+6.7 pp) vs `json_case` (-1.0 pp / +0.8 pp) Gap:**
  1. Both arms stopped at `0.435` of an epoch (`eval_loss` still decreasing).
  2. Arm B's `group_by_length` segregated `json_case` (`2,448-4,553` chars) from `logprob` (`581-2,622` chars) into separate batches.
  3. Arm B's `5:1` row mix + unweighted JSON CE diluted `json_case` `label`/`confidence` tokens to `<1%` of gradient, with 6-decimal repeating confidence noise.
- **Pre-Test Follow-Up Adjustments (`2026-12-11T09:05Z`, `all/test` untouched):**
  - Round `json_case` confidences to `2` decimals (`oracle_jc` KL `0.1049` vs `0.1048`); Arm A2 (`naive_sft`) runs `160` steps (`save_steps=80`); Arm B2 (`option_kl`) sets `train_sampling_strategy: random`, repeats `train_fit` `json_case` `2x` (`dev_select` stays `1x`), applies value-token-weighted JSON CE (`json_loss_weight=2.5`, `json_value_weight=4.0`, `json_syntax_weight=0.25`) over `140` steps (`save_steps=70`).
- **Amended Candidate Set & Unchanged §4 Pick Rule (8 candidates total, pre-test):**
  - Candidates joining the pre-test `dev_select` pick (200 cases):
    1. Phase 1 Arm A (`naive_sft`): `ckpt-40`, `ckpt-80`
    2. Phase 1 Arm B (`option_kl`): `ckpt-40`, `ckpt-80`
    3. `2026-12-11T09:05Z` follow-up Arm A2 (`naive_sft`, `160` steps): `ckpt-80`, `ckpt-160`
    4. `2026-12-11T09:05Z` follow-up Arm B2 (`option_kl`, `140` steps): `ckpt-70`, `ckpt-140`
  - **Selection & Stop Rule:** Apply the **exact unchanged §4 fixed pick rule (`composite_rank = r_kl + r_acc + r_json`, excluding `at_cap_rate > 0.01`, with tie-breakers `(a) lower dev_select logprob kl_from_gold, (b) higher dev_select json_case accuracy, (c) Arm A over Arm B` [treating A2 in Arm A and B2 in Arm B], `(d) earlier training step`)** across all 8 candidates above, and enforce §6 stop rules unchanged, before any single `test` read in §5.
  - **Optimistic-Dev Disclosure:** Because `dev_select` errors guided the `2026-12-11T09:05Z` follow-up adjustments and expanded the selection pool from 4 to 8 checkpoints, `dev_select` metrics across these candidates are optimistic; only the frozen §4 pick is evaluated on the untouched 400-case `test` set with zero post-freeze tuning (originally planned as 1 pass, verified across 3 deterministic passes in §9).

## 8. Frozen Pre-Test Pick (2026-12-11T12:05Z)

Both follow-up training and dev evaluation runs exited clean (`rc 0`) with zero `test` contact (`all/test-00000-of-00001.parquet` `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c` remains 100% untouched):

- **Training & Split Integrity Receipts:**
  - `armA2_v4`: `train_runtime=2592s` (`160` steps, `epoch=0.8713`, `train_loss=0.4592`, `eval_loss 0.1219 -> 0.1192`), `split_manifest.json` `dev_sha=6e8c8b581b77`, `decontam_vs_test=0/0/0` (`train_fit`: `1,000` `json_case` / `5,000` `logprob`).
  - `armB2_v4`: `train_runtime=2620s` (`140` steps, `epoch=0.6531`, `train_loss=0.7492`, `eval_loss 0.4728 -> 0.4581`), `split_manifest.json` `dev_sha=6e8c8b581b77`, `decontam_vs_test=0/0/0` (`train_fit`: `2,000` `json_case` / `5,000` `logprob`), shared cache `COPY_OK`.
- **8-Candidate `dev_select` Composite Ranking (§4 Unchanged Rule: `200` cases / `1,000` decisions, `native_causal_conv1d`, `attn=eager`):**
  - `bare` baseline: LP acc `0.7260`, KL `2.0211`, Brier `0.3085`, ECE `0.2071`; JC strict `1.0000`, acc `0.7420`, KL `0.3448`, cap `0.0000`, `117.5` mean tokens (`prompted_bare`: LP acc `0.7290`, KL `2.0630`; JC strict `1.0000`, acc `0.7380`, KL `0.3547`).
  - #1 **`armB2_ckpt70`** (`armB2_v4`, step `70`, `comp=7.50` [`r_kl=2.0`, `r_acc=1.0`, `r_json=4.5`]): LP acc `0.7970` (`+0.0710` `[+0.0430, +0.0980]`), KL `0.1071`, Brier `0.0560`, ECE `0.1571`; JC strict `1.0000`, acc `0.7710` (`+0.0290` `[+0.0000, +0.0600]`; beats `prompted_bare`), KL `0.2265`, cap `0.0000`, `117.7` tok.
  - #2 `armB_ckpt80` (`armB_mvp`, step `80`, `comp=9.50`): LP acc `0.7930`, KL `0.1140`, Brier `0.0579`; JC strict `1.0000`, acc `0.7320`, KL `0.2589`, cap `0.0000`.
  - #3 `armB2_ckpt140` (`armB2_v4`, step `140`, `comp=10.00`): LP acc `0.7850`, KL `0.1001`, Brier `0.0535`; JC strict `1.0000`, acc `0.7760`, KL `0.2266`, cap `0.0000`, `117.6` tok.
  - #4 `armA_ckpt80` (`armA_mvp`, step `80`, `comp=13.50`): LP acc `0.7920`, KL `0.2785`, Brier `0.1095`; JC strict `1.0000`, acc `0.7500`, KL `0.2513`, cap `0.0000`.
  - #5 `armB_ckpt40` (`armB_mvp`, step `40`, `comp=15.50`): LP acc `0.7680`, KL `0.1450`, Brier `0.0741`; JC strict `1.0000`, acc `0.7330`, KL `0.2639`, cap `0.0000`.
  - #6 `armA2_ckpt160` (`armA2_v4`, step `160`, `comp=17.00`): LP acc `0.7850`, KL `0.3696`, Brier `0.1128`, ECE `0.0201`; JC strict `1.0000`, acc `0.7840`, KL `0.2460`, cap `0.0000`.
  - #7 `armA_ckpt40` (`armA_mvp`, step `40`, `comp=17.50`): LP acc `0.7590`, KL `0.2426`, Brier `0.1072`; JC strict `1.0000`, acc `0.7290`, KL `0.2659`, cap `0.0000`.
  - #8 `armA2_ckpt80` (`armA2_v4`, step `80`, `comp=17.50`): LP acc `0.7780`, KL `0.3086`, Brier `0.1097`, ECE `0.0164`; JC strict `1.0000`, acc `0.7560`, KL `0.2435`, cap `0.0000`.
- **Winner (`armB2_ckpt70`) `dev_select` Workflow Breakdown vs `bare`:**
  - `agent_trace_observability`: LP acc `0.7800` (`+0.0720`), KL `0.1198` (`-3.0312`); JC acc `0.7600` (`+0.0400`), KL `0.2208` (`-0.1640`).
  - `customer_service`: LP acc `0.7960` (`+0.0280`), KL `0.0945` (`-1.4894`); JC acc `0.7840` (`+0.0000`), KL `0.2359` (`-0.0865`).
  - `invoice_processing`: LP acc `0.8360` (`+0.0880`), KL `0.1072` (`-0.7802`); JC acc `0.7640` (`+0.0160`), KL `0.2770` (`-0.0755`).
  - `security_incidents`: LP acc `0.7760` (`+0.0960`), KL `0.1069` (`-2.3554`); JC acc `0.7760` (`+0.0600`), KL `0.1724` (`-0.1471`).
- **Frozen Pre-Test Pick & Next Execution:**
  - **Frozen pick:** `armB2_ckpt70` (`armB2_v4/train/checkpoint-70`, step `70` under `configs/ft_inkling_sys1/inkling2_mini_sys1_kl.yaml` `max_steps: 140`) is hereby frozen before any `test` evaluation.
  - **Post-pick §5 evaluation:** Execute `bare`, `prompted_bare`, and `armB2_ckpt70` on pinned `all/test-00000-of-00001.parquet` (`--seeds 101,102,103`, matched `attn_implementation=eager` and `native_causal_conv1d`; originally queued as 1 pass, verified across 3 deterministic passes in §9) plus General-500 G1 (`bare` vs `armB2_ckpt70`), with Leave-One-Workflow-Out (`security_incidents` holdout) optional and not run.

## 9. Held-Out Test, G1 Cap-Ladder & Cold Eval Receipts (2026-12-11)

All post-pick gates executed cleanly on 1x `RTX PRO 6000` (`native_causal_conv1d`, `attn_implementation=eager`, committed under `competition/receipts/ft_inkling_sys1/`):

- **Held-out `all/test` (`400` cases / `2,000` decisions; `0/0/0` overlap vs `train_fit.parquet` `2ac8ce20...` per §8 / `build_mvp_dataset.py`):**
  - `logprob`: `armB2_ckpt70` acc `0.7795`, KL `0.1014`, Brier `0.0547`, ECE `0.1422` vs `bare` (`0.6870` / `2.2411` / `0.3278` / `0.2408`, acc delta `+0.0924 [0.0695, 0.1144]`, `p = 1.143920213808137e-12`) and `prompted_bare` (`0.7040` / `2.4846` / `0.3184` / `0.2271`, acc delta `+0.0755 [0.0519, 0.0984]`, `p = 1.923243431992492e-08`).
  - `json_case` (greedy seed `101`, `strict=1.0000`, `at_cap=0.0000`, `117.65` mean tokens): `armB2_ckpt70` acc `0.7675`, KL `0.2368`, Brier `0.0947`, ECE `0.1090` vs `bare` (`0.6805` / `0.3769` / `0.1899` / `0.1103`, acc delta `+0.0869 [0.0615, 0.1105]`, `p = 7.638459201593305e-09`) and `prompted_bare` (`0.7025` / `0.3068` / `0.1509` / `0.0635`, acc delta `+0.0649 [0.0420, 0.0869]`, `p = 3.49068270233775e-08`; disclosed ECE regression `+0.0455 [0.0095, 0.0752]`).
- **3-Pass Deterministic Repeats (`repeats=3` on `test`; `repeats_r2_summary.json`, `repeats_r3_summary.json`, `repeats_r1_r2_r3_aggregate.json`):** Executed 3 independent deterministic passes across all 3 arms and both modes with zero post-freeze tuning: pass 1 (`post_pick`), pass 2 (`rep2`, full single-job pass), and pass 3 (`rep3` completed all 3 `logprob` arms plus `bare` `json_case` before hitting the 55-minute single-job wall limit due to ~6 min weight loading per arm; `rep3b` completed `prompted_bare` and `trained` `json_case` in a fresh `1526s` finishing pass with read-only comparison against pass 3 `bare_json_case.json`). All 3 passes were bit-identical (`max_abs_diff = 0.0`, `0` pass-to-pass variance: `logprob` `0.6870 / 0.7040 / 0.7795`, `json_case` `0.6805 / 0.7025 / 0.7675`); G1 ran 1 pass per cap step.
- **Halo `general_regression_500` G1 non-regression (`500` items, `reasoning_effort=low`):**
  - Raw `K=1024`: `bare 0.8760` (`20/500` capped) vs `trained 0.8640` (`33/500` capped), delta `-0.0120` (uncapped `n=464` `0.9246 -> 0.9288`, `+0.0043`).
  - `K=4096` (36 capped IDs): `bare 0.8940` (`4/500`) vs `trained 0.8960` (`9/500`), delta `+0.0020` (fails `1%` cap guard alone).
  - `K=8192` (10 capped IDs): **`NON_REGRESSION_PASS` + `LADDER_PASS`** (`bare 0.8940`, `2/500` `0.0040` vs `trained 0.8980`, `5/500` `0.0100`, delta `+0.0040` `[-0.0080, 0.0180]` strict / `[-0.0080, 0.0160]` lenient; uncapped `n=495` `0.8970 -> 0.9070`, `+0.0101 [0.0000, 0.0222]`).
- **Cold bare verification (`cold_eval_v8_r3`):** Verbatim `finetune.eval_command` in Halo's locked env with empty `HF_HOME` exited `0` in `976s` (`885.74s` eval, `96264 MiB` peak VRAM, `native_causal_conv1d`, GPU smoke OK), reproducing `logprob 0.6870` and `json_case 0.6805`.
- **§6 Decision:** `SHIP` (paired 95% bootstrap CIs exclude `0` in our favor vs both `bare` and `prompted_bare` on `logprob` `accuracy`/`kl_from_gold`/`brier`/`ece` and `json_case` `accuracy`/`kl_from_gold`/`brier` at `strict=1.0000`; `json_case` `ece` spans `0` vs `bare` `[-0.0364, 0.0322]` and regresses vs `prompted_bare` `[0.0095, 0.0752]`; G1 `NON_REGRESSION_PASS` at `K=8192`; LOWO not run and disclosed).
