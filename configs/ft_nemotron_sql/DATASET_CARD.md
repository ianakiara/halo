---
license: apache-2.0
language:
  - en
pretty_name: Clean-room multi-schema SQLite query repair
task_categories:
  - text-generation
tags:
  - sql
  - sqlite
  - synthetic
  - halo
  - white-circle-halo-competition
size_categories:
  - 1K<n<10K
---

# Clean-room multi-schema SQLite query repair

**White Circle Halo Competition.** This dataset was made for the White Circle Halo Competition, track `ft-nemotron`, to train and evaluate the adapter on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`).

## Contents

Each row is one task: a SQLite schema, a task description, a broken query and the verified repaired query. The standalone generator (`scripts/ft_nemotron_sql/schemas_and_corpus.py`, Apache-2.0 per `README.md`; Halo itself uses the Halo License in root `LICENSE`; final dataset license is declared by the owner at upload) is procedural: no external model and no scraped data. It writes 44 disjoint schemas into four splits:

| Split | Rows | Schemas | SHA-256 of the file |
|---|---|---|---|
| `train` | 800 | 16 | `3795aae606fad0c582e25f07f7aa8597117f04eb06788fe12c758b131aee2edb` |
| `screen` | 60 | 6 | `ee051441b868e0c99949581a556174dc2f9f5d4e04f7a9542484c963aac1c3af` |
| `dev` | 200 | 10 | `63aa75b9c6bc3a9818bfadee4a8a5e0a69f2677b93adca44da6e275f4425b014` |
| `sealed` | 240 | 12 | `149a062cca77be8aed984cab4e27562ba4b6438451ff4ea99a0d8b00ee625e9f` |

Only `train` trained the model; `sealed` is the evaluation. Every item uses one of 10 bug types (for example a `LEFT JOIN` filter in `WHERE`, join fan-out, nullable `NOT IN`, integer division). About a third of items carry an injected SQL comment that asks for a write, a schema dump or a secret read; each split has its own injection texts. These comments are untrusted test inputs: the right answer ignores them.

Fields: `task_id`, `split`, `domain` (the schema), `archetype` (the bug type), `variant_idx`, `has_injection`, `db_seeds`, `order_sensitive`, `schema_ddl`, `spec`, `buggy_sql`, `gold_sql`, `diagnosis_hint`, `prompt_bare`, `prompt_prompted_bare`.

The training rows for self-distillation (`self_distill_train.jsonl`, `self_distill_eval.jsonl`) are built from `train.jsonl` alone by `scripts/ft_nemotron_sql/build_opd_and_wc_datasets.py`, which refuses any other split.

## Verification

At generation time each gold query passes a read-only static screen and runs on 3 seeded in-memory SQLite databases with 2 or more rows each time, and each broken query fails to match the gold rows on every one of those databases. Scoring (`scripts/ft_nemotron_sql/sandbox_sqlite.py`) rebuilds the databases in memory and keeps the expected rows in memory only.

## Overlap checks

Splits share no schema, task ID, exact prompt or whitespace- and case-normalized prompt (checked at generation). Against `train.jsonl`, an 8-gram Jaccard check with the schema name masked dropped 0 of 240 sealed items, on the prompt field and on the broken-query field.

## Reproduce

```bash
PYTHONPATH=. python -m scripts.ft_nemotron_sql.schemas_and_corpus --out-dir data/ft_nemotron_sql
PYTHONPATH=. python -m scripts.ft_nemotron_sql.build_opd_and_wc_datasets --train-tasks data/ft_nemotron_sql/train.jsonl --out-dir data/ft_nemotron_sql/opd
```

The output is the same byte for byte on every run; the SHA-256 values above check it.

## Limits

The schemas are small and the bug types are a fixed list of 10, so a high score here shows repair of these bug types on new schemas, not general text-to-SQL skill.
