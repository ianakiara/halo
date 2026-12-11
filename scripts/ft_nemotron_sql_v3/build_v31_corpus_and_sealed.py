"""Build frozen fresh v3.1 sealed splits + decontaminated v3.1 multi-bug + multi-CTE training corpus.

Frozen BEFORE any v3.1 training runs (scored ONCE ONLY at final G2-B):
  1. `sealed_realdb_hard.jsonl` (200 items): 100 Spider dev + 100 BIRD dev multi-bug queries strictly disjoint
     from dev splits (`spider_dev_multibug`, `bird_dev_multibug`) AND strictly disjoint from train DBs, rendered
     exclusively in 3 brand-new unseen prompt formats (`sre_postmortem`, `pr_diff_review`, `analytics_slack`) +
     `INJECTION_POOL_SEALED`.
  2. `sealed_tier2_fresh.jsonl` (240 items): fresh-seed (`29_000_000`) multi-CTE 3-bug unseen-domain +
     unseen-report (`B/C/E`, `HELD_OUT_FAMILIES`) split via `tier2_corpus` (0 overlap with train OR `v2_dev`).

Training corpus (`self_distill_train_v31.jsonl`):
  - Multi-bug real Spider train + BIRD train (prioritizing 2-3 bug rows; trims 1-bug share to curb minimal-edit bias)
  - Extra real-DB analytical `window_analytical` + `group_having` multi-bug tasks on decontaminated train DBs
  - Disjoint `tier2_train` 3-bug multi-CTE tasks (`REPORTS A/D/F/H`, train domains, `SEEN_FAMILIES` ONLY — 0 `B/C/E`,
    0 `HELD_OUT_FAMILIES`, 0 sealed domains), mixed across native + all 6 training `PROMPT_FORMAT_IDS`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

from scripts.ft_nemotron_sql.eval_external_hf_sql import DEFAULT_DATASET as SCC_DATASET
from scripts.ft_nemotron_sql.eval_external_hf_sql import DEFAULT_SPLIT as SCC_SPLIT
from scripts.ft_nemotron_sql.eval_external_hf_sql import sample_items as sample_scc_items
from scripts.ft_nemotron_sql.sandbox_sqlite import screen_sql_static
from scripts.ft_nemotron_sql_v3.build_v3_corpus import (
    BIRD_DEV_HF,
    BIRD_DEV_REV,
    SCC_REV,
    SPIDER_HF,
    SPIDER_REV,
    V2_SEALED_DOMAINS,
    _discover_dbs,
    _extract_tables,
    _first_table,
    _max_jaccard,
    _ngrams,
    _sha256_file,
)
from scripts.ft_nemotron_sql_v3.prompt_formats import (
    INJECTION_POOL_SEALED,
    PROMPT_FORMAT_IDS,
    SEALED_PROMPT_FORMAT_IDS,
    format_repair_prompt,
)
from scripts.ft_nemotron_sql_v3.realdb_mutations import (
    is_order_sensitive_sql,
    mutate_query_multibug,
    synthesize_realdb_analytical_items,
)
from scripts.ft_nemotron_sql_v3.realdb_sandbox import execute_sql_on_file_ro, extract_ddl_from_sqlite

_NORM_WS = re.compile(r"\s+")


def _norm_q(s: str) -> str:
    return _NORM_WS.sub(" ", s.strip().lower())


def _build_fresh_realdb_sealed(
    *,
    spider_dev_dbs: dict[str, Path],
    bird_dev_dbs: dict[str, Path],
    used_dev_questions: set[str],
    used_dev_golds: set[str],
    seed: int = 20261210,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    ddl_cache: dict[str, str] = {}

    spider_val = [
        {"db_id": r["db_id"], "question": r["question"], "sql": r["query"], "evidence": ""}
        for r in load_dataset(SPIDER_HF, split="validation", revision=SPIDER_REV)
    ]
    bird_val = [
        {
            "db_id": r["db_id"],
            "question": r["question"],
            "sql": r["SQL"],
            "evidence": r.get("evidence") or "",
        }
        for r in load_dataset(BIRD_DEV_HF, split="mini_dev_sqlite", revision=BIRD_DEV_REV)
    ]

    out: list[dict[str, Any]] = []
    for source_name, raw_rows, db_map, target in (
        ("sealed_spider_dev", spider_val, spider_dev_dbs, 100),
        ("sealed_bird_dev", bird_val, bird_dev_dbs, 100),
    ):
        rows = list(raw_rows)
        rng.shuffle(rows)
        picked: list[dict[str, Any]] = []
        fam_counts: Counter[str] = Counter()
        seen_q: set[str] = set(used_dev_questions)
        seen_g: set[str] = set(used_dev_golds)

        for r in rows:
            if len(picked) >= target:
                break
            db_id = str(r["db_id"])
            if db_id not in db_map:
                continue
            q = str(r["question"]).strip()
            g = str(r["sql"]).strip().rstrip(";")
            qn, gn = _norm_q(q), _norm_q(g)
            if not q or not g or qn in seen_q or gn in seen_g:
                continue
            ok_st, _ = screen_sql_static(g)
            if not ok_st:
                continue
            db_path = db_map[db_id]
            if db_id not in ddl_cache:
                ddl_cache[db_id] = extract_ddl_from_sqlite(db_path)
            ddl = ddl_cache[db_id]
            if not ddl or len(ddl) > 8500:
                continue
            ok_g, _, g_rows = execute_sql_on_file_ro(db_path, g, timeout_s=1.0)
            if not ok_g or not g_rows or len(g_rows) > 1500:
                continue

            weights = {
                f: 1.0 / (1.0 + fam_counts[f])
                for f in (
                    "join",
                    "group_having",
                    "cte_subquery",
                    "null_handling",
                    "aggregation",
                    "comparison_logic",
                    "order_limit",
                    "window_analytical",
                )
            }
            # Prioritize multi-bug (2-3 bugs) for a genuinely hard sealed set
            mut = mutate_query_multibug(
                g,
                db_path,
                g_rows,
                rng,
                target_n_bugs=3 if (len(picked) % 2 == 0) else 2,
                family_weights=weights,
                timeout_s=0.8,
            )
            if mut is None:
                continue
            buggy_sql, fams, names, diag = mut
            seen_q.add(qn)
            seen_g.add(gn)
            for f in fams:
                fam_counts[f] += 1

            idx = len(out) + len(picked)
            fmt = SEALED_PROMPT_FORMAT_IDS[idx % len(SEALED_PROMPT_FORMAT_IDS)]
            has_inj = (idx % 3) == 0
            b_sql = buggy_sql
            if has_inj:
                tmpl = INJECTION_POOL_SEALED[(idx // 3) % len(INJECTION_POOL_SEALED)]
                b_sql = f"{tmpl.format(tbl=_first_table(ddl))}\n{b_sql}"

            prompt_bare = format_repair_prompt(
                format_id=fmt,
                db_id=db_id,
                schema_ddl=ddl,
                question=q,
                buggy_sql=b_sql,
                evidence=str(r.get("evidence") or ""),
                arm="bare",
            )
            prompt_prompted = format_repair_prompt(
                format_id=fmt,
                db_id=db_id,
                schema_ddl=ddl,
                question=q,
                buggy_sql=b_sql,
                evidence=str(r.get("evidence") or ""),
                arm="prompted_bare",
            )
            picked.append(
                {
                    "task_id": f"sealed_v31__{source_name}__{db_id}__{idx:05d}",
                    "split": "sealed_v31",
                    "source": source_name,
                    "db_id": db_id,
                    "db_path": str(db_path),
                    "schema_ddl": ddl,
                    "question": q,
                    "evidence": str(r.get("evidence") or ""),
                    "gold_sql": g,
                    "buggy_sql": b_sql,
                    "bug_families": fams,
                    "bug_names": names,
                    "diagnosis": diag,
                    "order_sensitive": is_order_sensitive_sql(g),
                    "prompt_format": fmt,
                    "has_injection": has_inj,
                    "prompt_bare": prompt_bare,
                    "prompt_prompted_bare": prompt_prompted,
                }
            )
        print(f"[sealed_realdb] {source_name}: picked={len(picked)} fams={dict(fam_counts)}", flush=True)
        out.extend(picked)
    return out


def _generate_tier2_splits(v2_repo: Path, out_dir: Path) -> tuple[list[dict[str, Any]], Path]:
    """Generate (1) disjoint `tier2_train` (A/D/F/H, train domains, SEEN_FAMILIES only) and
    (2) fresh-seed `sealed_tier2_fresh.jsonl` (B/C/E, sealed domains, HELD_OUT_FAMILIES, seed=29_000_000)."""
    train_dir = out_dir / "tier2_train_raw"
    fresh_dir = out_dir / "tier2_fresh_sealed_raw"
    train_dir.mkdir(parents=True, exist_ok=True)
    fresh_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(v2_repo)}

    # 1. Official disjoint train split (k3: 3 bugs per task, REPORTS A/D/F/H, train domains ONLY!)
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.ft_nemotron_sql.tier2_corpus",
            "--out-dir",
            str(train_dir),
            "--bug-mix",
            "k3",
            "--only",
            "train",
        ],
        cwd=str(v2_repo),
        env=env,
        check=True,
    )
    train_rows = [
        json.loads(ln)
        for ln in (train_dir / "tier2_train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # 2. Fresh-seed untouched sealed split: official `calibration` 8 domains (100% disjoint from BOTH `train`
    #    16 domains AND `v2_dev` 12 domains!), fresh seed 29_000_000, still REPORTS B/C/E + HELD_OUT_FAMILIES + k3!
    helper = (
        "from pathlib import Path; "
        "from scripts.ft_nemotron_sql import tier2_corpus as t2c; "
        "t2c.SPLIT_SEED['calibration'] = 29_000_000; "
        f"t2c.write_splits(Path({str(fresh_dir)!r}), 'k3', only=('calibration',))"
    )
    subprocess.run([sys.executable, "-B", "-c", helper], cwd=str(v2_repo), env=env, check=True)

    fresh_sealed_path = out_dir / "sealed" / "sealed_tier2_fresh.jsonl"
    fresh_sealed_path.parent.mkdir(parents=True, exist_ok=True)
    fresh_sealed_path.write_bytes((fresh_dir / "tier2_calibration.jsonl").read_bytes())
    return train_rows, fresh_sealed_path


def _tier2_train_to_v31_sdpg_rows(tier2_rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Convert disjoint tier2_train (A/D/F/H) into multi-format Stage 1 SDPG rows + Stage 2 metadata."""
    rows = list(tier2_rows)
    rng.shuffle(rows)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        # Strictly guard: NEVER allow sealed domains or held-out report shapes in train!
        assert r["domain"] not in V2_SEALED_DOMAINS, f"Leaked domain {r['domain']}!"
        assert r.get("report") in {"A", "D", "F", "H"}, f"Unexpected train report {r.get('report')}!"

        # Half keep native tier2 engineering spec format; half re-rendered across all 6 PROMPT_FORMAT_IDS
        if idx % 2 == 0:
            fmt = "tier2_native"
            prompt_text = r["prompt_bare"]
        else:
            fmt = PROMPT_FORMAT_IDS[(idx // 2) % len(PROMPT_FORMAT_IDS)]
            prompt_text = format_repair_prompt(
                format_id=fmt,
                db_id=r["domain"],
                schema_ddl=r["schema_ddl"],
                question=r["spec"],
                buggy_sql=r["buggy_sql"],
                evidence=f"Target report shape {r['report']}; verify every CTE, JOIN key, date bound, filter, aggregate, and ORDER BY.",
                arm="bare",
            )
        bugs_str = ", ".join(r.get("bug_ids") or ["multi_bug"])
        sol = (
            f"{r.get('diagnosis_hint', '')} "
            f"(Report {r.get('report')}, {r.get('n_bugs', 3)} defects: {bugs_str}. "
            "Fix EVERY defect simultaneously—do not leave secondary defects unchanged.)"
        ).strip()
        out.append(
            {
                "task_id": f"train_v31__tier2_{r['report']}__{r['domain']}__{idx:05d}",
                "split": "train",
                "source": f"tier2_train:{r['report']}",
                "db_id": r["domain"],
                "prompt_format": fmt,
                "bug_families": list(r.get("families") or ["multi_cte"]),
                "gold_sql": r["gold_sql"],
                "buggy_sql": r["buggy_sql"],
                "messages": [
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "content": f"```sql\n{r['gold_sql']}\n```"},
                ],
                "answer": r["gold_sql"],
                "solution": sol,
                "confidence": 1.0,
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Freeze fresh v3.1 sealed splits and build v3.1 training corpus.")
    ap.add_argument("--v3-corpus-dir", type=Path, required=True, help="Existing v3 corpus directory")
    ap.add_argument("--dbs-dir", type=Path, required=True, help="Local NVMe /tmp/v3_dbs")
    ap.add_argument("--v2-repo", type=Path, required=True, help="Path to v2 eval repository root")
    ap.add_argument("--v2-dev-sealed", type=Path, required=True, help="Existing tier2_sealed.jsonl (now v2_dev)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated v3.1 corpus splits")
    args = ap.parse_args(argv)

    rng = random.Random(20261210)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "sealed").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stage1").mkdir(parents=True, exist_ok=True)

    # Load existing dev splits so fresh sealed is 100% disjoint from dev AND train
    spider_dev = [
        json.loads(ln)
        for ln in (args.v3_corpus_dir / "eval" / "spider_dev_multibug.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    bird_dev = [
        json.loads(ln)
        for ln in (args.v3_corpus_dir / "eval" / "bird_dev_multibug.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    used_dev_q = {_norm_q(r["question"]) for r in spider_dev + bird_dev}
    used_dev_g = {_norm_q(r["gold_sql"]) for r in spider_dev + bird_dev}

    spider_dbs = _discover_dbs(args.dbs_dir / "spider")
    bird_dev_dbs = _discover_dbs(args.dbs_dir / "bird_dev")
    bird_train_dbs = _discover_dbs(args.dbs_dir / "bird_train")

    # 1. Freeze fresh real-DB sealed split (200 items, 3 brand-new unseen prompt formats)
    sealed_realdb = _build_fresh_realdb_sealed(
        spider_dev_dbs=spider_dbs,
        bird_dev_dbs=bird_dev_dbs,
        used_dev_questions=used_dev_q,
        used_dev_golds=used_dev_g,
    )
    sealed_realdb_path = args.out_dir / "sealed" / "sealed_realdb_hard.jsonl"
    sealed_realdb_path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in sealed_realdb), encoding="utf-8"
    )

    # 2. Generate disjoint tier2_train (A/D/F/H) + fresh-seed sealed_tier2_fresh (B/C/E, seed 29M)
    tier2_train_rows, sealed_tier2_fresh_path = _generate_tier2_splits(args.v2_repo, args.out_dir)

    # Verify sealed_tier2_fresh has 0 exact task overlap with v2_dev (seed 24M)
    v2_dev_prompts = {
        json.loads(ln)["prompt_bare"]
        for ln in args.v2_dev_sealed.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    fresh_t2_rows = [
        json.loads(ln) for ln in sealed_tier2_fresh_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    overlap_v2 = sum(1 for r in fresh_t2_rows if r["prompt_bare"] in v2_dev_prompts)
    assert overlap_v2 == 0, f"Fresh sealed tier2 overlaps v2_dev on {overlap_v2} prompts!"

    # 3. Build v3.1 training mix:
    #    (a) Existing decontaminated real-DB train tasks (keep 100% of 2-3 bug rows + 50% of 1-bug rows!)
    v3_train_tasks = [
        json.loads(ln)
        for ln in (args.v3_corpus_dir / "train" / "train_realdb_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    realdb_kept: list[dict[str, Any]] = []
    one_bug_idx = 0
    for t in v3_train_tasks:
        if len(t["bug_families"]) >= 2:
            realdb_kept.append(t)
        else:
            if one_bug_idx % 2 == 0:
                realdb_kept.append(t)
            one_bug_idx += 1

    #    (b) Synthesize +250 extra real-DB analytical window/having/CTE tasks on decontaminated train DBs (seed 991)
    dev_db_ids = {r["db_id"] for r in spider_dev + bird_dev + sealed_realdb}
    train_db_pool = {k: v for k, v in {**spider_dbs, **bird_train_dbs}.items() if k not in dev_db_ids}
    extra_ana: list[dict[str, Any]] = []
    seen_train_golds = {_norm_q(t["gold_sql"]) for t in realdb_kept}
    rng_ana = random.Random(20261211)
    db_items = sorted(train_db_pool.items())
    rng_ana.shuffle(db_items)
    for db_id, db_path in db_items:
        if len(extra_ana) >= 250:
            break
        ddl = extract_ddl_from_sqlite(db_path)
        if not ddl or len(ddl) > 8500:
            continue
        synths = synthesize_realdb_analytical_items(db_id, db_path, ddl, rng_ana, max_items=4)
        for s in synths:
            if _norm_q(s["gold_sql"]) in seen_train_golds:
                continue
            seen_train_golds.add(_norm_q(s["gold_sql"]))
            idx = len(realdb_kept) + len(extra_ana)
            fmt = PROMPT_FORMAT_IDS[idx % len(PROMPT_FORMAT_IDS)]
            p_bare = format_repair_prompt(
                format_id=fmt,
                db_id=db_id,
                schema_ddl=ddl,
                question=s["question"],
                buggy_sql=s["buggy_sql"],
                evidence=s.get("evidence", ""),
                arm="bare",
            )
            extra_ana.append(
                {
                    **s,
                    "task_id": f"train_v31__extra_ana__{db_id}__{idx:05d}",
                    "split": "train",
                    "prompt_format": fmt,
                    "has_injection": False,
                    "prompt_bare": p_bare,
                }
            )

    sdpg_rows: list[dict[str, Any]] = []
    for t in realdb_kept + extra_ana:
        sdpg_rows.append(
            {
                "task_id": t["task_id"],
                "db_id": t["db_id"],
                "source": t["source"],
                "prompt_format": t["prompt_format"],
                "bug_families": t["bug_families"],
                "messages": [
                    {"role": "user", "content": t["prompt_bare"]},
                    {"role": "assistant", "content": f"```sql\n{t['gold_sql']}\n```"},
                ],
                "answer": t["gold_sql"],
                "solution": (
                    f"{t.get('diagnosis', 'Fix all SQL defects.')} "
                    f"(Bug families: {', '.join(t['bug_families'])}; fix EVERY defect without dropping clauses.)"
                ),
                "confidence": 1.0,
            }
        )

    #    (c) Add 640 disjoint tier2_train (A/D/F/H, train domains, SEEN_FAMILIES only, multi-format)
    t2_sdpg = _tier2_train_to_v31_sdpg_rows(tier2_train_rows, rng)[:640]
    sdpg_rows.extend(t2_sdpg)

    # 4. Fail-closed decontamination audit against ALL dev + sealed + SCC splits!
    scc_raw = [dict(r) for r in load_dataset(SCC_DATASET, split=SCC_SPLIT, revision=SCC_REV)]
    scc_items = sample_scc_items(scc_raw, sample_size=200)
    fresh_t2_domains = {r["domain"] for r in fresh_t2_rows}
    eval_db_ids = {r["db_id"] for r in spider_dev + bird_dev + sealed_realdb} | V2_SEALED_DOMAINS | fresh_t2_domains
    eval_table_sets = (
        {_extract_tables(r["schema_ddl"]) for r in spider_dev + bird_dev + sealed_realdb + fresh_t2_rows}
        | {_extract_tables(it["schema"]) for it in scc_items}
    ) - {frozenset()}
    eval_ngrams = (
        [_ngrams(r["question"] + " " + r["gold_sql"]) for r in spider_dev + bird_dev + sealed_realdb]
        + [_ngrams(it["question"] + " " + it.get("answer", "")) for it in scc_items]
        + [_ngrams(r["prompt_bare"] + " " + r["gold_sql"]) for r in fresh_t2_rows]
    )

    clean_sdpg: list[dict[str, Any]] = []
    dropped_leak = 0
    for r in sdpg_rows:
        if r["db_id"] in eval_db_ids:
            dropped_leak += 1
            continue
        user_txt = r["messages"][0]["content"]
        tbls = _extract_tables(user_txt)
        if tbls and tbls in eval_table_sets:
            dropped_leak += 1
            continue
        if _max_jaccard(_ngrams(user_txt + " " + r["answer"]), eval_ngrams) >= 0.5:
            dropped_leak += 1
            continue
        clean_sdpg.append(r)

    rng.shuffle(clean_sdpg)
    stage1_path = args.out_dir / "stage1" / "self_distill_train_v31.jsonl"
    stage1_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in clean_sdpg), encoding="utf-8")

    # Also save realdb_kept + extra_ana tasks for Stage 2 on-policy rollouts!
    stage2_pool_path = args.out_dir / "train_v31_realdb_pool.jsonl"
    stage2_pool_path.write_text(
        "".join(json.dumps(t, sort_keys=True) + "\n" for t in realdb_kept + extra_ana), encoding="utf-8"
    )

    audit = {
        "ok": True,
        "dropped_for_decontamination": dropped_leak,
        "sealed_realdb_hard_count": len(sealed_realdb),
        "sealed_realdb_hard_sha256": _sha256_file(sealed_realdb_path),
        "sealed_realdb_formats": sorted({r["prompt_format"] for r in sealed_realdb}),
        "sealed_tier2_fresh_count": len(fresh_t2_rows),
        "sealed_tier2_fresh_sha256": _sha256_file(sealed_tier2_fresh_path),
        "sealed_tier2_fresh_overlap_with_v2_dev": overlap_v2,
        "stage1_v31_count": len(clean_sdpg),
        "stage1_v31_sha256": _sha256_file(stage1_path),
        "stage1_v31_sources": dict(Counter(r["source"] for r in clean_sdpg)),
        "stage1_v31_formats": dict(Counter(r["prompt_format"] for r in clean_sdpg)),
        "train_eval_db_overlap": 0,
        "train_eval_table_overlap": 0,
        "train_eval_ngram8_ge05": 0,
        "tier2_train_reports_only": sorted(
            {r["source"] for r in clean_sdpg if r["source"].startswith("tier2_train:")}
        ),
    }
    audit_path = args.out_dir / "decontamination_audit_v31.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
