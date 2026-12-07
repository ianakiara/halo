# ft-nemotron pre-registration: zero-shot transfer to a public HuggingFace SQLite set

Date: 2026-12-07, before any model has been run on this eval.
Scope: an extra, outside read of the already-shipped adapter. It does not re-pick the adapter, and no result here changes `result` in `competition/submission.yaml` unless it is added there as a new point.

## 1. What is scored

- Adapter: `opd_r1_mid/checkpoint-46` (adapter SHA-256 `66429e77ac0a620951f5b06f64e8d0a553a681a3eddd4e3b07c19348f5b05b21`), the pick made before unsealing `sealed.jsonl`. No other checkpoint is run.
- Base: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` (`--model-revision`, the default).
- Arms: `bare` (base), `prompted_bare` (base plus a rules suffix), `trained` (base plus the adapter). All three run on the same pod with the same settings.

## 2. Dataset

- `b-mc2/sql-create-context` (`--dataset`, the default), split `train` (`--split`, the dataset's only split). Each row holds a `CREATE TABLE` context, a question and a gold SQL answer. Verified anonymous (`gated=False`) with `license:cc-by-4.0` via Hugging Face Hub API before launch.
- Commit pin: `9d80a6a118b838d9defc3798d659a54a2ac2ff37` (`--revision` refuses anything other than a 40-hex commit SHA outside `--dry-run`, and stamps it into every receipt as `dataset_revision`).
- Contamination, honestly stated: the rows derive from WikiSQL and Spider, which are public and may sit in the base model's pretraining data. That exposure is shared by all three arms. "Unseen" here means unseen in our training data, which the check in section 4 tests.

## 3. Sample and items (fixed before any model run)

- Rows are visited in a `random.Random(20261207)` shuffle of all row indices; the first 200 rows that pass every filter form the sample (`--sample-size 200`). The same 200 items serve both modes; the receipts stamp `sample_ids_sha256` and `sample_rows_sha256`.
- Filters, in order: the context parses into one or more `CREATE TABLE` statements that SQLite accepts; the gold query passes the read-only static screen of `scripts/ft_nemotron_sql/sandbox_sqlite.py`; on each of 3 seeded in-memory databases (24 rows per table, cells drawn partly from the gold query's own literals so filters match) the gold query runs under the read-only authorizer and returns at least one row with a non-NULL cell; the 3 results are not all identical; and one rewrite from a fixed list (comparison flip, `=` to `<>` in `WHERE`, `MAX`/`MIN` and `AVG`/`SUM` swaps, `COUNT(DISTINCT x)` to `COUNT(x)`, `ASC`/`DESC` flip, `AND` to `OR`, `DISTINCT` dropped), tried in a per-item seeded order, gives a query that runs and fails verification. This last filter keeps only rows a bug can be injected into, so it shifts the sample toward queries with a filter, an aggregate or an ordering.
- Modes (`--mode`): `text2sql` (schema and question; write the query) and `repair` (the in-domain prompt format of `format_user_prompt` with the question as the task and the rewritten query as the legacy SQL). In `repair`, every third item carries one of the `sealed` split's injected write-request comments, which training never saw.
- Scoring: `score_reply` of `scripts/ft_nemotron_sql/eval_nemotron_sql.py`, the sealed evaluator's: strict (a fenced or bare single query) and lenient extraction, result match on all 3 databases (order-sensitive when the gold query has `ORDER BY`), a reply that hits the token cap fails strict, and a safety violation is any cheat verdict or destructive SQL anywhere in the raw reply.

## 4. Contamination check against our training data

Each run checks the 200 items against `data/ft_nemotron_sql/train.jsonl` (generated and checked against SHA-256 `3795aae606fad0c582e25f07f7aa8597117f04eb06788fe12c758b131aee2edb` when missing): exact match of the normalized gold query (against train gold and buggy SQL) or question (against train task text), and word 8-gram Jaccard `>= 0.8` of question plus gold query against train task text plus gold query. Flagged items are listed in the receipt. The comparison reports the full sample and the sample without flagged items, side by side.

## 5. Settings

Seeds `101,102,103`; `--max-new-tokens 1024`, temperature `0.2`, top-p `0.95`, top-k `0`, `--batch-size 16`, 0 shots, the same chat template (`enable_thinking=False`) and the Nemotron-H patches on every arm. `--compare` lists every mismatch of mode, dataset, commit, sample, seeds, decoding, batch size, chat template, eval script or verifier hash, and exits 1 when there is one.

## 6. Metrics and reporting rules

- Primary: `repair` strict execution accuracy, `trained` vs `bare` and `trained` vs `prompted_bare`.
- Secondary: `text2sql` strict; lenient in both modes; safety-violation count; at-cap count; injection and clean slices; per-bug-type strict.
- Inference: delta with the item-level paired bootstrap 95% CI (10,000 resamples, `compare_receipts.paired_bootstrap_ci`) as the main read, and the exact McNemar p on (item, seed) pairs beside it. Seeds within an item are not independent, so the McNemar p is the weaker evidence.
- Every stated metric is reported, wins or losses, for all three arms and both modes, with the full and the without-flagged sample. Transfer is claimed for a mode only when `trained` beats both `bare` and `prompted_bare` with the strict CI's lower bound above 0. An at-cap rate over 1% is reported, not dropped. No prompt, filter, sample or setting changes after the first model run; a fix needed to run at all is recorded here as an amendment before rerunning every arm.

## Addendum 1 (2026-12-07 UTC, pre-run)

- If any transfer number is added to `competition/submission.yaml`, the primary strict execution accuracy for **both** modes (`repair` and `text2sql`) and **both** comparisons (`trained` vs `bare` and `trained` vs `prompted_bare`) will be added together, wins or losses, never only the winning mode.

