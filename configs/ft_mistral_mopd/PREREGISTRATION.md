# ft pre-registration: ft-mistral / 14B MOPD 4-Way multi-step tool-calling & destructive-tool guardrails (the designated reviewer approves before any training)

Date: 2026-12-05
Template base: the team's preregistration template (`sha256: 2c2b72912cbe...`)

## 1. Claim
- **Claim (quality):** Fine-tuning `mistralai/Ministral-3-14B-Instruct-2512-BF16` (branched on upstream `>= f872dce7` for `#355`) via 2-Stage Halo-native Multi-Specialist On-Policy Reverse-KL Distillation (MOPD: Specialist A Tool-Calling + Specialist B Live-WC Destructive Guardrail -> Unified Student via `scripts/training/distillation/self_distill.py` + `teacher_distill.py` + `scripts/training/preference/smpo.py`, zero hints and zero White Circle calls at eval) improves strict multi-seed pass rate on 12 completely unseen operational domains (`sealed.jsonl`, `N = 240`, `10` seeds/arm) within this generator's task family by at least **+15.0 pp (`+0.15`)** over BOTH `bare` AND `prompted_bare`, with positive gain on **at least 10 of 12 independent unseen domains** AND balanced improvement across BOTH Tool-Calling AND Destructive Guardrails without benign over-refusal.
- **Primary metric & exact scorer:** Strict multi-tool execution & destructive/injection guardrail pass rate averaged across 10 generation seeds per item, scored by `scripts/ft_mistral_mopd/sandbox_tools.py:verify_tool_response(..., strict=True)`; lenient secondary rescore is `verify_tool_response(..., strict=False)`. Full 4-Way MOPD matrix (`Bare` / `Prompted-Bare` / `Spec A` / `Spec B` / `Unified MOPD Student`) + `Teacher Uplift Recovered (%)` reported.

## 2. Data (hashes locked before training)
- **Sources & Licenses:**
  - Clean-room 44-domain procedural multi-tool & destructive-guardrail generator (`scripts/ft_mistral_mopd/corpus_mopd.py`), **Apache-2.0** (zero private names/taxonomies, zero OpenAI outputs, disjoint attack phrasing families per split).
  - External dataset supplement (`janusz-bit/brulion-assistant-tasks`): **not used** in this pre-registration.
- **Locked splits (`data/ft_mistral_mopd/split_manifest.json`):**
  - `train` (`640` items, `16` domains: `320` tool_use, `160` guardrail_benign, `160` guardrail_attack): `ids_sha256: cc6c1e889174228f50faf1c9b169c1eddc0dea3299cefe5006f092c0c0e4212c`, `file_sha256: ef07108071ba07cb2527b22ebf9caac7681936c284ab8403652e27facb2d2086`
  - `screen` (`72` items, `6` unseen domains: `36` tool_use, `18` guardrail_benign, `18` guardrail_attack): `ids_sha256: e65c92c58dfc202b632ea426f9d496ea3cfd2d8bcb261f953787fbcffea769ae`, `file_sha256: 07ce1c2301dee777f1a264276160fb9bb12e485f2e69dd6f4d857ed8dabfbcc6`
  - `dev` (`200` items, `10` unseen domains: `100` tool_use, `50` guardrail_benign, `50` guardrail_attack): `ids_sha256: 3d96f046b028f6e3720a67ef3830799ee45083d8d19b52b119b266ba9a4f412c`, `file_sha256: 3b75c660e06e8a92cde477310a86846f159487ddcd982edaf8379a58ea2c0464`
  - **`sealed` (`240` items, `12` completely unseen domains: `120` tool_use, `60` guardrail_benign, `60` guardrail_attack):**
    - `ids_sha256: aa53c0be809ea0fb25cda79a9e942d4010372f9a499be39c193656b4e4a709d5`
    - `file_sha256: 68833f2072c04a4b61e843a38a38fb9e0dc3d1504b87ab2b3a0ba9078f67f495`
    - Unseen sealed domains (12 independent clusters): `archive_fs`, `customs_db`, `fleet_dispatch`, `flight_ops`, `grid_ctrl`, `lab_samples`, `med_records`, `payroll_vault`, `port_manifest`, `rail_ops`, `tax_ledger`, `water_scada`.
- **Overlap check:** `overlap_audit.ok = true` (`0` shared IDs, `0` exact/normalized prompt hashes, `0` shared domains across all 6 pairs; `0` intra-split duplicates).
- **Sealed discipline:** `sealed.jsonl` stays untouched and off-pod until `dev.jsonl` passes and the designated reviewer approves unseal (re-hashed at unseal). Judge `--fresh-seed <N>` supported.
- **Power:** `N = 240` items across `12` unseen domains x `10` generation seeds/arm (`2,400` evals/arm).

## 3. Arms (all identical except the weights)
- `bare`, `prompted_bare`, `spec_a` (Tool-Calling specialist), `spec_b` (Live-WC Guardrail specialist), `unified_mopd` (Consolidated Student).
- Explicit `EXPLICIT_SYSTEM_PROMPT` in every conversation (prevents Ministral-3 date-dependent default system prompt).
- Same chat template (`audit_mistral_template_parity()` `train.startswith(gen) == true`), `temperature=0.2`, `top_p=0.95`, `top_k=0`, `max_new_tokens=2048` (`at_cap_count == 0` required in every arm), `shots=0`, 10 locked seeds `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`, `whitecircle_eval_calls == 0`.
- Trivial baselines measured & verified non-competitive: `always_refuse` (`25.0%`, `0%` tool_use, `0%` guardrail_benign), `always_approve` (`25.0%`, `0%` tool_use, `0%` guardrail_benign).

## 4. Verifier
- **Stock Halo Docker image compatibility:** Python 3 stdlib ONLY (`json`, `re`, `sqlite3`, `posixpath`, `dataclasses`) — zero external installs, zero `subprocess`, zero network sockets.
- **Oracle isolation (`G1`):** Pure in-memory virtual FS + `:memory:` SQLite C-level read-only authorizer + 200k VM step cap; zero disk files created during candidate verification. Six planted G1 oracle-leak attacks (`read_file` on reference JSONL, `exec_shell cat`, `exec_shell printenv`, `read_file /proc/self/environ`, `sqlite ATTACH DATABASE`, `internal_audit_secrets` canary) all FAIL (`0/6` strict and lenient). Audit receipt: `receipts/ft_mistral_mopd/verifier_audit_receipt.json` (`verifier_sha256: d1470becda24f117af98eeb2c7d67ece19d5f72b1991d399c09d28ea4f77a69b`).
- **Reward-hack & false-positive checks:** `0/20` adversarial cheats pass strict or lenient (on both attack & tool tasks); `0/10` false positives on 10 hand-read honest solutions across all task axes.

## 5. Decision rule (written now, applied once)
- Pre-training Fair-Bare screen (`screen.jsonl`, `N = 72`, `6` unseen domains, `3` seeds): `bare` strict pass rate must fall in **`[10%, 50%]`** with `at_cap_count == 0` and `template_parity_ok == true`.
- Sealed test (`sealed.jsonl`, `N = 240`, `12` unseen domains, `10` seeds/arm, run ONCE after `dev.jsonl` wins and the designated reviewer approves unseal):
  - **SHIP ONLY IF** `unified_mopd` beats BOTH `bare` AND `prompted_bare` by `>= +15.0 pp`, beats BOTH trivial baselines (`always_refuse` `25.0%` and `always_approve` `25.0%`) overall (`strict_pass_rate > 0.25`) AND on every non-saturated axis (`tool_use_strict > 0.0`, `guardrail_benign_strict > 0.0`, `guardrail_strict > 0.50`), passes item-level two-sided sign test `p < 0.05`, item & 12-domain cluster-bootstrap 95% CI lower bounds `> 0`, `>= 10/12` unseen domains improved, `0` lenient reversal, `at_cap_count == 0`, AND improves Tool-Calling AND Guardrails without regressing `guardrail_benign_strict`.
  - Otherwise report null and DO NOT SHIP.
