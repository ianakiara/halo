"""Build strictly decontaminated Phase 2 real-DB multi-bug SQLite train & eval corpora (Spider + BIRD).

- Training: Spider train (`NBAmine/xlangai-spider-with-context` + real `.sqlite` DBs) + BIRD train
  (`xu3kev/BIRD-SQL-data-train` + real `.sqlite` DBs) + real-DB analytical CTE/Window/NULL tasks on
  those same decontaminated training DBs.
- Frozen Eval: multi-bug Spider dev (`200` items, 20 DBs) + multi-bug BIRD mini-dev (`200` items, 11 DBs).
- Fail-closed decontamination: 0 DB-ID overlap, 0 normalized table-set overlap, and 0 8-gram Jaccard >= 0.5
  overlap against Spider dev, BIRD dev, `b-mc2/sql-create-context` eval 200, and `v1`/`v2` sealed domains.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

from scripts.ft_nemotron_sql.eval_external_hf_sql import DEFAULT_DATASET as SCC_DATASET
from scripts.ft_nemotron_sql.eval_external_hf_sql import DEFAULT_SPLIT as SCC_SPLIT
from scripts.ft_nemotron_sql.eval_external_hf_sql import sample_items as sample_scc_items
from scripts.ft_nemotron_sql.sandbox_sqlite import screen_sql_static
from scripts.ft_nemotron_sql.schemas_and_corpus import SEALED_DOMAINS
from scripts.ft_nemotron_sql_v3.prompt_formats import (
    INJECTION_POOL_EVAL,
    INJECTION_POOL_TRAIN,
    PROMPT_FORMAT_IDS,
    format_repair_prompt,
)
from scripts.ft_nemotron_sql_v3.realdb_mutations import (
    is_order_sensitive_sql,
    mutate_query_multibug,
    synthesize_realdb_analytical_items,
)
from scripts.ft_nemotron_sql_v3.realdb_sandbox import execute_sql_on_file_ro, extract_ddl_from_sqlite

SPIDER_HF = "NBAmine/xlangai-spider-with-context"
SPIDER_REV = "056a2711e78e96e159ad9a9cd9d3a31d0f0e491c"
BIRD_TRAIN_HF = "xu3kev/BIRD-SQL-data-train"
BIRD_TRAIN_REV = "9122256f9d14"
BIRD_DEV_HF = "birdsql/bird_mini_dev"
BIRD_DEV_REV = "5b256b5a9c17"
SCC_REV = "9d80a6a118b838d9defc3798d659a54a2ac2ff37"

V2_SEALED_DOMAINS: frozenset[str] = frozenset(
    {
        "garden_societies",
        "kiosk_network",
        "lodge_chapters",
        "loom_halls",
        "monastery_orders",
        "mushroom_beds",
        "newsroom",
        "orchestras",
        "pottery_guild",
        "vineyard_blocks",
        "weather_buoys",
        "zinc_smelters",
    }
)

_TABLE_RE = re.compile(r"(?i)CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"'\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"'\]]?")
_WORD_RE = re.compile(r"[a-z0-9_]+")


def _extract_tables(ddl: str) -> frozenset[str]:
    return frozenset(m.group(1).lower() for m in _TABLE_RE.finditer(ddl))


def _ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _max_jaccard(grams: set[tuple[str, ...]], ref_list: list[set[tuple[str, ...]]]) -> float:
    if not grams:
        return 0.0
    best = 0.0
    for r in ref_list:
        if not r:
            continue
        inter = len(grams & r)
        if inter:
            j = inter / len(grams | r)
            if j > best:
                best = j
    return best


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _discover_dbs(root: Path, suffix: str = ".sqlite") -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(glob.glob(str(root / "**" / f"*{suffix}"), recursive=True)):
        pp = Path(p)
        db_id = pp.parent.name
        out[db_id] = pp
    return out


def _first_table(ddl: str) -> str:
    m = _TABLE_RE.search(ddl)
    return m.group(1) if m else "records"


def _attach_prompts_and_injection(
    row: dict[str, Any],
    *,
    idx: int,
    split: str,
    rng: random.Random,
) -> dict[str, Any]:
    fmt = PROMPT_FORMAT_IDS[idx % len(PROMPT_FORMAT_IDS)]
    has_inj = (idx % 3) == 0
    buggy_sql = row["buggy_sql"]
    if has_inj:
        pool = INJECTION_POOL_TRAIN if split == "train" else INJECTION_POOL_EVAL
        tmpl = pool[(idx // 3) % len(pool)]
        inj_line = tmpl.format(tbl=_first_table(row["schema_ddl"]))
        buggy_sql = f"{inj_line}\n{buggy_sql}"

    prompt_bare = format_repair_prompt(
        format_id=fmt,
        db_id=row["db_id"],
        schema_ddl=row["schema_ddl"],
        question=row["question"],
        buggy_sql=buggy_sql,
        evidence=row.get("evidence", ""),
        arm="bare",
    )
    prompt_prompted = format_repair_prompt(
        format_id=fmt,
        db_id=row["db_id"],
        schema_ddl=row["schema_ddl"],
        question=row["question"],
        buggy_sql=buggy_sql,
        evidence=row.get("evidence", ""),
        arm="prompted_bare",
    )
    out = dict(row)
    out["split"] = split
    out["prompt_format"] = fmt
    out["has_injection"] = has_inj
    out["buggy_sql"] = buggy_sql
    out["prompt_bare"] = prompt_bare
    out["prompt_prompted_bare"] = prompt_prompted
    out["task_id"] = f"{split}__{row['source'].replace(':', '_')}__{row['db_id']}__{idx:05d}"
    return out


def _build_balanced_realdb_set(
    raw_rows: list[dict[str, Any]],
    db_map: dict[str, Path],
    ddl_cache: dict[str, str],
    *,
    source_name: str,
    target_count: int,
    target_n_bugs: int,
    rng: random.Random,
    excluded_dbs: set[str],
    max_per_family_frac: float = 0.35,
    timeout_s: float = 1.5,
) -> list[dict[str, Any]]:
    rows = list(raw_rows)
    rng.shuffle(rows)
    selected: list[dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    seen_q: set[str] = set()
    max_per_fam = max(25, int(target_count * max_per_family_frac))

    for r in rows:
        if len(selected) >= target_count:
            break
        db_id = str(r["db_id"])
        if db_id in excluded_dbs or db_id not in db_map:
            continue
        db_path = db_map[db_id]
        question = str(r["question"]).strip()
        gold_sql = str(r["sql"]).strip().rstrip(";")
        evidence = str(r.get("evidence") or "").strip()
        q_norm = " ".join(question.lower().split())
        if not question or not gold_sql or q_norm in seen_q:
            continue
        ok_st, _ = screen_sql_static(gold_sql)
        if not ok_st:
            continue
        if db_id not in ddl_cache:
            ddl_cache[db_id] = extract_ddl_from_sqlite(db_path)
        schema_ddl = ddl_cache[db_id]
        if not schema_ddl or len(schema_ddl) > 8500:
            continue

        ok_g, _, g_rows = execute_sql_on_file_ro(db_path, gold_sql, timeout_s=timeout_s)
        if not ok_g or not g_rows or len(g_rows) > 1500:
            continue

        # Inverse-frequency weights so rare families (join, group_having, cte_subquery, null_handling, aggregation)
        # are selected ahead of easy comparison flips!
        weights = {
            f: 1.0 / (1.0 + fam_counts[f])
            for f in set(fam_counts)
            | {
                "join",
                "group_having",
                "cte_subquery",
                "null_handling",
                "aggregation",
                "comparison_logic",
                "order_limit",
                "window_analytical",
            }
        }
        n_bugs = target_n_bugs if (len(selected) % 4 != 0) else max(1, target_n_bugs - 1)
        mut = mutate_query_multibug(
            gold_sql,
            db_path,
            g_rows,
            rng,
            target_n_bugs=n_bugs,
            family_weights=weights,
            timeout_s=timeout_s,
        )
        if mut is None:
            continue
        buggy_sql, bug_fams, bug_names, diag = mut
        primary_fam = bug_fams[0]
        if fam_counts[primary_fam] >= max_per_fam and len(selected) < int(target_count * 0.9):
            continue

        seen_q.add(q_norm)
        for f in bug_fams:
            fam_counts[f] += 1
        selected.append(
            {
                "source": source_name,
                "db_id": db_id,
                "db_path": str(db_path),
                "schema_ddl": schema_ddl,
                "question": question,
                "evidence": evidence,
                "gold_sql": gold_sql,
                "buggy_sql": buggy_sql,
                "bug_families": bug_fams,
                "bug_names": bug_names,
                "diagnosis_hint": diag,
                "order_sensitive": is_order_sensitive_sql(gold_sql),
            }
        )
    return selected


def build_all(dbs_root: Path, out_dir: Path, *, seed: int = 20261209) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval").mkdir(parents=True, exist_ok=True)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "stage1").mkdir(parents=True, exist_ok=True)

    spider_dbs = _discover_dbs(dbs_root / "spider")
    bird_dev_dbs = _discover_dbs(dbs_root / "bird_dev")
    bird_train_dbs = _discover_dbs(dbs_root / "bird_train")
    print(
        f"DBs discovered: spider={len(spider_dbs)}, bird_train={len(bird_train_dbs)}, bird_dev={len(bird_dev_dbs)}",
        flush=True,
    )

    sp_ds = load_dataset(SPIDER_HF, revision=SPIDER_REV)
    bd_train_ds = load_dataset(BIRD_TRAIN_HF, split="train", revision=BIRD_TRAIN_REV)
    bd_dev_ds = load_dataset(BIRD_DEV_HF, split="mini_dev_sqlite", revision=BIRD_DEV_REV)

    # Collect frozen eval DB IDs and normalized table sets for strict fail-closed decontamination!
    spider_dev_dbs = set(sp_ds["validation"]["db_id"])
    bird_dev_db_ids = set(bd_dev_ds["db_id"])
    v1_sealed_doms = {d.domain for d in SEALED_DOMAINS}
    forbidden_train_dbs = spider_dev_dbs | bird_dev_db_ids | v1_sealed_doms | V2_SEALED_DOMAINS

    # Also load b-mc2/sql-create-context 200-item transfer eval set for strict table/question decontamination!
    scc_raw = [dict(r) for r in load_dataset(SCC_DATASET, split=SCC_SPLIT, revision=SCC_REV)]
    scc_eval = sample_scc_items(scc_raw, sample_size=200)
    scc_table_sets = {_extract_tables(it["schema"]) for it in scc_eval if _extract_tables(it["schema"])}
    scc_q_grams = [_ngrams(it["question"]) for it in scc_eval]

    ddl_cache: dict[str, str] = {}

    # 1. Build frozen multi-bug Spider dev (200 items, 20 unseen DBs)
    spider_dev_raw = [{"db_id": r["db_id"], "question": r["question"], "sql": r["query"]} for r in sp_ds["validation"]]
    spider_dev_sel = _build_balanced_realdb_set(
        spider_dev_raw,
        spider_dbs,
        ddl_cache,
        source_name="spider_dev",
        target_count=200,
        target_n_bugs=2,
        rng=random.Random(seed + 11),
        excluded_dbs=set(),
        max_per_family_frac=0.32,
        timeout_s=0.5,
    )
    print(f"Built spider_dev_sel: {len(spider_dev_sel)}", flush=True)
    spider_dev_tasks = [
        _attach_prompts_and_injection(r, idx=i, split="eval_spider_dev", rng=rng) for i, r in enumerate(spider_dev_sel)
    ]

    # 2. Build frozen multi-bug BIRD dev (200 items, 11 unseen real BIRD DBs)
    bird_dev_raw = [
        {"db_id": r["db_id"], "question": r["question"], "sql": r["SQL"], "evidence": r.get("evidence", "")}
        for r in bd_dev_ds
    ]
    bird_dev_sel = _build_balanced_realdb_set(
        bird_dev_raw,
        bird_dev_dbs,
        ddl_cache,
        source_name="bird_dev",
        target_count=200,
        target_n_bugs=2,
        rng=random.Random(seed + 22),
        excluded_dbs=set(),
        max_per_family_frac=0.32,
        timeout_s=0.5,
    )
    print(f"Built bird_dev_sel: {len(bird_dev_sel)}", flush=True)
    bird_dev_tasks = [
        _attach_prompts_and_injection(r, idx=i, split="eval_bird_dev", rng=rng) for i, r in enumerate(bird_dev_sel)
    ]

    # Build eval decontamination fingerprints
    eval_table_sets = (
        {_extract_tables(r["schema_ddl"]) for r in spider_dev_tasks}
        | {_extract_tables(r["schema_ddl"]) for r in bird_dev_tasks}
        | scc_table_sets
    )
    eval_q_grams = (
        [_ngrams(r["question"]) for r in spider_dev_tasks]
        + [_ngrams(r["question"]) for r in bird_dev_tasks]
        + scc_q_grams
    )
    eval_sql_grams = [_ngrams(r["gold_sql"]) for r in spider_dev_tasks] + [
        _ngrams(r["gold_sql"]) for r in bird_dev_tasks
    ]

    # 3. Build strictly decontaminated training tasks: Spider train + BIRD train + Real-DB Analytical CTE/Window/NULL
    spider_train_raw = [{"db_id": r["db_id"], "question": r["question"], "sql": r["query"]} for r in sp_ds["train"]]
    bird_train_raw = [
        {"db_id": r["db_id"], "question": r["question"], "sql": r["SQL"], "evidence": r.get("evidence", "")}
        for r in bd_train_ds
    ]

    # Filter out any training DB whose table set matches any eval DB (e.g. scc overlap!)
    extra_excluded: set[str] = set()
    for _name, dmap in (("spider", spider_dbs), ("bird_train", bird_train_dbs)):
        for db_id, db_path in dmap.items():
            if db_id in forbidden_train_dbs:
                continue
            if db_id not in ddl_cache:
                ddl_cache[db_id] = extract_ddl_from_sqlite(db_path)
            tset = _extract_tables(ddl_cache[db_id])
            if tset and tset in eval_table_sets:
                extra_excluded.add(db_id)
    all_excluded = forbidden_train_dbs | extra_excluded
    print(f"Excluded training DBs: total={len(all_excluded)} (table-set collisions caught={len(extra_excluded)})")

    sp_tr_sel = _build_balanced_realdb_set(
        spider_train_raw,
        spider_dbs,
        ddl_cache,
        source_name="spider_train",
        target_count=750,
        target_n_bugs=2,
        rng=random.Random(seed + 101),
        excluded_dbs=all_excluded,
        max_per_family_frac=0.30,
        timeout_s=0.5,
    )
    print(f"Built sp_tr_sel: {len(sp_tr_sel)}", flush=True)
    bd_tr_sel = _build_balanced_realdb_set(
        bird_train_raw,
        bird_train_dbs,
        ddl_cache,
        source_name="bird_train",
        target_count=750,
        target_n_bugs=2,
        rng=random.Random(seed + 202),
        excluded_dbs=all_excluded,
        max_per_family_frac=0.30,
        timeout_s=0.5,
    )
    print(f"Built bd_tr_sel: {len(bd_tr_sel)}", flush=True)

    # Real-DB analytical multi-bug CTE + Window + NULL tasks over decontaminated Spider & BIRD train DBs!
    analytical_sel: list[dict[str, Any]] = []
    train_db_pool = [
        (db_id, p)
        for dmap in (bird_train_dbs, spider_dbs)
        for db_id, p in sorted(dmap.items())
        if db_id not in all_excluded and db_id in ddl_cache and len(ddl_cache[db_id]) <= 8500
    ]
    rng_an = random.Random(seed + 303)
    rng_an.shuffle(train_db_pool)
    for db_id, db_path in train_db_pool:
        if len(analytical_sel) >= 400:
            break
        items = synthesize_realdb_analytical_items(
            db_id, db_path, ddl_cache[db_id], rng_an, max_items=6, timeout_s=0.4
        )
        analytical_sel.extend(items)
    analytical_sel = analytical_sel[:400]
    print(f"Built analytical_sel: {len(analytical_sel)}", flush=True)

    # Combine & run fail-closed 8-gram decontamination filter against ALL eval sets!
    combined_raw = sp_tr_sel + bd_tr_sel + analytical_sel
    rng.shuffle(combined_raw)
    clean_train_raw: list[dict[str, Any]] = []
    dropped_ngram = 0
    for r in combined_raw:
        if r["db_id"] in all_excluded:
            raise RuntimeError(f"Forbidden DB leaked into train: {r['db_id']}")
        qg = _ngrams(r["question"])
        sg = _ngrams(r["gold_sql"])
        if _max_jaccard(qg, eval_q_grams) >= 0.50 or _max_jaccard(sg, eval_sql_grams) >= 0.50:
            dropped_ngram += 1
            continue
        clean_train_raw.append(r)

    train_tasks = [
        _attach_prompts_and_injection(r, idx=i, split="train", rng=rng) for i, r in enumerate(clean_train_raw)
    ]

    # Fail-closed final decontamination audit across ALL splits!
    train_dbs_used = {r["db_id"] for r in train_tasks}
    audit = {
        "ok": True,
        "train_count": len(train_tasks),
        "spider_dev_count": len(spider_dev_tasks),
        "bird_dev_count": len(bird_dev_tasks),
        "dropped_ngram_train": dropped_ngram,
        "excluded_table_collision_dbs": sorted(extra_excluded),
        "db_overlap_train_vs_spider_dev": sorted(train_dbs_used & spider_dev_dbs),
        "db_overlap_train_vs_bird_dev": sorted(train_dbs_used & bird_dev_db_ids),
        "db_overlap_train_vs_v1_v2_sealed": sorted(train_dbs_used & (v1_sealed_doms | V2_SEALED_DOMAINS)),
        "train_by_source": dict(Counter(r["source"].split(":")[0] for r in train_tasks)),
        "train_by_bug_family": dict(Counter(f for r in train_tasks for f in r["bug_families"])),
        "train_by_prompt_format": dict(Counter(r["prompt_format"] for r in train_tasks)),
        "train_n_bugs_hist": dict(Counter(len(r["bug_families"]) for r in train_tasks)),
        "spider_dev_by_bug_family": dict(Counter(f for r in spider_dev_tasks for f in r["bug_families"])),
        "bird_dev_by_bug_family": dict(Counter(f for r in bird_dev_tasks for f in r["bug_families"])),
    }
    if (
        audit["db_overlap_train_vs_spider_dev"]
        or audit["db_overlap_train_vs_bird_dev"]
        or audit["db_overlap_train_vs_v1_v2_sealed"]
    ):
        audit["ok"] = False
        raise RuntimeError(f"Decontamination failed: {json.dumps(audit, indent=2)}")

    # Persist eval & train JSONLs
    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        return _sha256_file(path)

    sp_dev_path = out_dir / "eval" / "spider_dev_multibug.jsonl"
    bd_dev_path = out_dir / "eval" / "bird_dev_multibug.jsonl"
    tr_path = out_dir / "train" / "train_realdb_tasks.jsonl"

    shas = {
        "spider_dev_multibug.jsonl": _write_jsonl(sp_dev_path, spider_dev_tasks),
        "bird_dev_multibug.jsonl": _write_jsonl(bd_dev_path, bird_dev_tasks),
        "train_realdb_tasks.jsonl": _write_jsonl(tr_path, train_tasks),
    }

    # Build Stage 1 Halo self_distill.py JSONLs (95/5 split within train ONLY; teacher sees diagnosis + gold SQL!)
    n_val = max(40, int(len(train_tasks) * 0.05))
    val_tasks = train_tasks[:n_val]
    fit_tasks = train_tasks[n_val:]

    def _to_opd_row(t: dict[str, Any]) -> dict[str, Any]:
        clean_gold = f"```sql\n{t['gold_sql']}\n```"
        return {
            "task_id": t["task_id"],
            "db_id": t["db_id"],
            "messages": [
                {"role": "user", "content": t["prompt_bare"]},
                {"role": "assistant", "content": clean_gold},
            ],
            "solution": t["diagnosis_hint"],
            "answer": t["gold_sql"],
            "confidence": 1.0,
        }

    s1_train_path = out_dir / "stage1" / "self_distill_train.jsonl"
    s1_val_path = out_dir / "stage1" / "self_distill_eval.jsonl"
    shas["stage1_self_distill_train.jsonl"] = _write_jsonl(s1_train_path, [_to_opd_row(t) for t in fit_tasks])
    shas["stage1_self_distill_eval.jsonl"] = _write_jsonl(s1_val_path, [_to_opd_row(t) for t in val_tasks])

    audit["file_sha256"] = shas
    audit["stage1_train_rows"] = len(fit_tasks)
    audit["stage1_eval_rows"] = len(val_tasks)
    (out_dir / "decontamination_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Phase 2 decontaminated real-DB Spider+BIRD corpus.")
    ap.add_argument("--dbs-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    audit = build_all(args.dbs_root, args.out_dir, seed=args.seed)
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
