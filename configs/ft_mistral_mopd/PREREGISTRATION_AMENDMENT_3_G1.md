# Pre-registration amendment 3: general-check cap reruns under Amendment G1

Date: 2026-12-07 (written before any cap rerun of this track)
Amends: `configs/ft_mistral_mopd/PREREGISTRATION_AMENDMENT_2.md` section 2 (general non-regression check)

## 1. State before this amendment

- Committed comparison `competition/receipts/ft_mistral_mopd/compare_unified_bal.json`: `REGRESSION_FAIL`, error `at_cap_exceeds_1pct:bare:8`. Full-500 strict `-1.80 pp`, lenient `-0.60 pp` (both inside the `-2.0 pp` margin); the neither-capped row (489 items) strict `-2.46 pp`.
- Both receipts were produced at `max_new_tokens=2048` (not 1,024) by the evaluator with `eval_script_sha256 691abebd5ddf1ad7f524e0cab0128ed0e5317bba544ccc94507f26697e493e29`, greedy (`temperature 0.0`, `top_p 1.0`), seed `101`, `batch_size 50`, system prompt `"You are a helpful, accurate assistant."` (`system_prompt_sha256 c4a9f4f3...`), locked pack `33fbbd65...`.
- Bare capped on 8 items, `unified_mopd_bal` (`82ae6267`) on 3; the two sets are disjoint.

## 2. Adopted rule

This track adopts the designated reviewers' G1 rule as implemented by `general_g1_decide.py` (`sha256 10d7eceea8761b4b463435f91feb4925c66dcaea3538458afcbcfc2033f9d65a`): `LADDER = (4096, 8192, 16384)`, margin `-1/50` on the full 500 rows for strict AND lenient, bare may cap on at most 5 merged items.

- **R** is the union of items capped in either arm: 11 items, stored as their locked lines in file order in `configs/ft_mistral_mopd/general_regression_g1_R11.jsonl` (`sha256 06cb8e9b9f97f5a5e22de76309c9d3640497d9687a9296e0e7375abb7c3289aa`).
- Rerun only R, on both bare and `unified_mopd_bal`, on one pod, with every setting of section 1 unchanged except `max_new_tokens`: first `K=4096`; if bare still caps on more than 5 merged items, bare's still-capped items go to `8192` (then `16384`), and the trained arm is rerun at the final K.
- The merge takes, per arm and item, the original result outside R, else the result at the smallest cap at which the item finished, else its result at K.
- Both results are reported: the raw 2,048-token comparison (`REGRESSION_FAIL`, unchanged) and the merged G1 outcome (`G1 PASS`, `G1 FAIL` or `G1 NO-DECISION`). The neither-capped row is reported and never decides.
- No re-pick: the shipped adapter stays `unified_mopd_bal` (`82ae6267`) whatever G1 returns. `configs/ft_mistral_mopd/ministral3_14b_unified_mopd_bal_gentle_opd.yaml`, if run, is an ablation reported beside it.

## 3. Conditions the decider imposes on this track

1. **Evaluator bytes.** The decider requires one `eval_script_sha256` across every receipt. The reruns must use the pod copy of the evaluator with sha256 `691abebd...`. The committed `scripts/ft_mistral_mopd/eval_general_regression.py` (`dc61d029...`) has the same AST but different bytes, so receipts from it would be refused. The committed file is not modified.
2. **Base cap.** `10d7ecee` checks that each arm's first receipt is the 1,024-token run; this track's originals are at 2,048. Per the review ruling of `2026-12-07T01:26:17Z`, this track decides via `g1_decide_basecap.py` (`sha256 f49779cc0796e575d70dde03279259727d20776d57aee70779986040eb40b809`), which maps the verified `2048`-token first reads cleanly onto the unchanged `10d7ecee` decider (refusing any other first cap and printing the mapping).

## 4. A full rerun at 2,048 tokens

A full-500 rerun at `max_new_tokens=2048` repeats the committed measurement (greedy decoding, same settings); it can show determinism, not lift caps. It is not part of G1 and decides nothing.
