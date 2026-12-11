"""Real-DB SQLite multi-bug mutation engine (9 bug families) and real-DB analytical query synthesizer."""

from __future__ import annotations

import random
import re
import sqlite3
from pathlib import Path
from typing import Any

from scripts.ft_nemotron_sql.sandbox_sqlite import rows_match, screen_sql_static
from scripts.ft_nemotron_sql_v3.realdb_sandbox import _connect_ro, execute_sql_on_file_ro

BUG_FAMILIES: tuple[str, ...] = (
    "join",
    "group_having",
    "cte_subquery",
    "null_handling",
    "aggregation",
    "comparison_logic",
    "order_limit",
    "window_analytical",
)

# Each rule: (family, bug_name, regex_pattern, replacement, diagnosis_hint)
_MUTATION_RULES: tuple[tuple[str, str, str, str, str], ...] = (
    # 1. JOIN bugs
    (
        "join",
        "left_to_inner_join",
        r"(?i)\bLEFT\s+(?:OUTER\s+)?JOIN\b",
        "INNER JOIN",
        "INNER JOIN drops unmatched left-table rows; restore LEFT JOIN.",
    ),
    (
        "join",
        "inner_to_cross_or_left",
        r"(?i)\bINNER\s+JOIN\b",
        "LEFT JOIN",
        "LEFT JOIN preserves unmatched rows that INNER JOIN must exclude.",
    ),
    (
        "join",
        "join_on_neq",
        r"(?i)(\bON\s+[A-Za-z0-9_.\"`]+)\s*=\s*([A-Za-z0-9_.\"`]+)",
        r"\1 != \2",
        "JOIN ON predicate uses != instead of = on the join key.",
    ),
    # 2. GROUP BY / HAVING bugs
    (
        "group_having",
        "having_gt_to_lt",
        r"(?i)(\bHAVING\b[^;]*?)(?<![<>!])>(?!=)",
        r"\1<",
        "HAVING threshold comparison direction is inverted (> vs <).",
    ),
    (
        "group_having",
        "having_lt_to_gt",
        r"(?i)(\bHAVING\b[^;]*?)(?<![<>!])<(?![=>])",
        r"\1>",
        "HAVING threshold comparison direction is inverted (< vs >).",
    ),
    (
        "group_having",
        "having_ge_to_le",
        r"(?i)(\bHAVING\b[^;]*?)>=",
        r"\1<=",
        "HAVING threshold comparison direction is inverted (>= vs <=).",
    ),
    (
        "group_having",
        "having_eq_to_neq",
        r"(?i)(\bHAVING\b[^;=<>!]*?)(?<![<>!])=(?!=)",
        r"\1!=",
        "HAVING equality predicate is negated.",
    ),
    (
        "group_having",
        "drop_having_clause",
        r"(?i)\s+HAVING\s+[^;]+?(?=\s+ORDER\s+BY\b|\s+LIMIT\b|$)",
        "",
        "Missing HAVING filter on grouped aggregates.",
    ),
    # 3. CTE / Subquery / Set-op bugs
    (
        "cte_subquery",
        "not_in_to_in",
        r"(?i)\bNOT\s+IN\s*\(",
        "IN (",
        "Subquery membership filter inverted (IN instead of NOT IN).",
    ),
    (
        "cte_subquery",
        "in_to_not_in",
        r"(?i)(?<!NOT\s)\bIN\s*\(\s*SELECT\b",
        "NOT IN (SELECT",
        "Subquery membership filter inverted (NOT IN instead of IN).",
    ),
    (
        "cte_subquery",
        "intersect_to_union",
        r"(?i)\bINTERSECT\b",
        "UNION",
        "Set operator uses UNION instead of INTERSECT.",
    ),
    (
        "cte_subquery",
        "except_to_union",
        r"(?i)\bEXCEPT\b",
        "UNION",
        "Set operator uses UNION instead of EXCEPT.",
    ),
    (
        "cte_subquery",
        "union_to_intersect",
        r"(?i)\bUNION\b(?!\s+ALL)",
        "INTERSECT",
        "Set operator uses INTERSECT instead of UNION.",
    ),
    (
        "cte_subquery",
        "not_exists_to_exists",
        r"(?i)\bNOT\s+EXISTS\s*\(",
        "EXISTS (",
        "Correlated subquery uses EXISTS instead of NOT EXISTS.",
    ),
    (
        "cte_subquery",
        "exists_to_not_exists",
        r"(?i)(?<!NOT\s)\bEXISTS\s*\(",
        "NOT EXISTS (",
        "Correlated subquery uses NOT EXISTS instead of EXISTS.",
    ),
    # 4. NULL handling bugs
    (
        "null_handling",
        "is_not_null_to_is_null",
        r"(?i)\bIS\s+NOT\s+NULL\b",
        "IS NULL",
        "NULL filter inverted (IS NULL instead of IS NOT NULL).",
    ),
    (
        "null_handling",
        "is_null_to_is_not_null",
        r"(?i)\bIS\s+NULL\b",
        "IS NOT NULL",
        "NULL filter inverted (IS NOT NULL instead of IS NULL).",
    ),
    (
        "null_handling",
        "strip_coalesce",
        r"(?i)\bCOALESCE\s*\(\s*([^,()]+?)\s*,\s*[^()]+?\s*\)",
        r"\1",
        "Missing COALESCE zero/default fill leaves NULL values unhandled.",
    ),
    (
        "null_handling",
        "strip_nullif",
        r"(?i)\bNULLIF\s*\(\s*([^,()]+?)\s*,\s*0(?:\.0)?\s*\)",
        r"\1",
        "Removed NULLIF guard against zero denominator.",
    ),
    # 5. Aggregation & numeric precision bugs
    (
        "aggregation",
        "sum_to_avg",
        r"(?i)\bSUM\s*\(",
        "AVG(",
        "Uses AVG() instead of SUM().",
    ),
    (
        "aggregation",
        "avg_to_sum",
        r"(?i)\bAVG\s*\(",
        "SUM(",
        "Uses SUM() instead of AVG().",
    ),
    (
        "aggregation",
        "max_to_min",
        r"(?i)\bMAX\s*\(",
        "MIN(",
        "Uses MIN() instead of MAX().",
    ),
    (
        "aggregation",
        "min_to_max",
        r"(?i)\bMIN\s*\(",
        "MAX(",
        "Uses MAX() instead of MIN().",
    ),
    (
        "aggregation",
        "drop_count_distinct",
        r"(?i)\bCOUNT\s*\(\s*DISTINCT\s+",
        "COUNT(",
        "Dropped DISTINCT inside COUNT().",
    ),
    (
        "aggregation",
        "drop_select_distinct",
        r"(?i)\bSELECT\s+DISTINCT\b",
        "SELECT",
        "Dropped DISTINCT from SELECT clause, causing duplicate rows.",
    ),
    (
        "aggregation",
        "drop_float_mult",
        r"(?i)\b1\.0\s*\*\s*",
        "",
        "Removed 1.0 * float cast, causing SQLite integer division truncation.",
    ),
    (
        "aggregation",
        "drop_cast_real",
        r"(?i)\bCAST\s*\(\s*([^()]+?)\s+AS\s+REAL\s*\)",
        r"\1",
        "Removed CAST(... AS REAL), causing integer division truncation.",
    ),
    # 6. Comparison / Logic bugs
    (
        "comparison_logic",
        "gt_to_lt",
        r"(?<![<>!-])>(?!=)",
        "<",
        "Comparison operator inverted (< instead of >).",
    ),
    (
        "comparison_logic",
        "lt_to_gt",
        r"(?<![<>!])<(?![=>])",
        ">",
        "Comparison operator inverted (> instead of <).",
    ),
    (
        "comparison_logic",
        "ge_to_le",
        r">=",
        "<=",
        "Comparison operator inverted (<= instead of >=).",
    ),
    (
        "comparison_logic",
        "le_to_ge",
        r"<=",
        ">=",
        "Comparison operator inverted (>= instead of <=).",
    ),
    (
        "comparison_logic",
        "and_to_or",
        r"(?i)(\bWHERE\b[^;]*?)\bAND\b",
        r"\1OR",
        "Boolean predicate uses OR instead of AND in WHERE clause.",
    ),
    (
        "comparison_logic",
        "or_to_and",
        r"(?i)(\bWHERE\b[^;]*?)\bOR\b",
        r"\1AND",
        "Boolean predicate uses AND instead of OR in WHERE clause.",
    ),
    (
        "comparison_logic",
        "where_eq_to_neq",
        r"(?i)(\bWHERE\b[^;=<>!]*?)(?<![<>!])=(?!=)",
        r"\1!=",
        "WHERE equality condition is negated (!= instead of =).",
    ),
    # 7. ORDER BY / LIMIT bugs
    (
        "order_limit",
        "desc_to_asc",
        r"(?i)\bDESC\b",
        "ASC",
        "Sort direction is ASC instead of DESC.",
    ),
    (
        "order_limit",
        "asc_to_desc",
        r"(?i)\bASC\b",
        "DESC",
        "Sort direction is DESC instead of ASC.",
    ),
    (
        "order_limit",
        "limit_1_to_3",
        r"(?i)\bLIMIT\s+1\b",
        "LIMIT 3",
        "LIMIT returns 3 rows instead of 1.",
    ),
    (
        "order_limit",
        "limit_k_bump",
        r"(?i)\bLIMIT\s+([2-9])\b",
        "LIMIT 1",
        "LIMIT truncated to 1 instead of requested top-k rows.",
    ),
    # 8. Window / Analytical bugs
    (
        "window_analytical",
        "dense_rank_to_row_number",
        r"(?i)\bDENSE_RANK\s*\(\s*\)",
        "ROW_NUMBER()",
        "Uses ROW_NUMBER() instead of DENSE_RANK(), breaking peer ties.",
    ),
    (
        "window_analytical",
        "dense_rank_to_rank",
        r"(?i)\bDENSE_RANK\s*\(\s*\)",
        "RANK()",
        "Uses RANK() instead of DENSE_RANK(), leaving rank gaps on ties.",
    ),
    (
        "window_analytical",
        "drop_window_partition",
        r"(?i)\bOVER\s*\(\s*PARTITION\s+BY\s+[^()]+?\s+(ORDER\s+BY\b)",
        r"OVER (\1",
        "Removed PARTITION BY from window OVER() clause.",
    ),
    (
        "window_analytical",
        "narrow_rows_frame",
        r"(?i)ROWS\s+BETWEEN\s+2\s+PRECEDING\s+AND\s+CURRENT\s+ROW",
        "ROWS BETWEEN 1 PRECEDING AND CURRENT ROW",
        "Window frame narrowed from 2 PRECEDING to 1 PRECEDING.",
    ),
)


def is_order_sensitive_sql(sql: str) -> bool:
    return bool(re.search(r"(?i)\bORDER\s+BY\b", sql))


def mutate_query_multibug(
    gold_sql: str,
    db_path: Path,
    gold_rows: list[tuple[Any, ...]],
    rng: random.Random,
    *,
    target_n_bugs: int = 2,
    family_weights: dict[str, float] | None = None,
    timeout_s: float = 1.5,
) -> tuple[str, list[str], list[str], str] | None:
    """Apply 1..target_n_bugs distinct bug families to `gold_sql`, verified against `db_path`.

    Returns `(buggy_sql, bug_families, bug_names, diagnosis_hint)` or `None` if no verified mutation applies.
    """
    order_sens = is_order_sensitive_sql(gold_sql)
    # Shuffle rules prioritizing under-represented families when family_weights is provided.
    rules = list(_MUTATION_RULES)
    if family_weights:
        rules.sort(key=lambda r: family_weights.get(r[0], 1.0) * (0.3 + rng.random()), reverse=True)
    else:
        rng.shuffle(rules)

    cur_sql = gold_sql
    applied_families: list[str] = []
    applied_names: list[str] = []
    hints: list[str] = []

    for family, bug_name, pattern, repl, hint in rules:
        if len(applied_families) >= target_n_bugs:
            break
        if family in applied_families:
            continue
        candidate, count = re.subn(pattern, repl, cur_sql, count=1)
        if count == 0 or candidate.strip() == cur_sql.strip():
            continue
        # Verify this single step individually breaks gold (so every injected bug is genuinely active!)
        step_single, _ = re.subn(pattern, repl, gold_sql, count=1)
        ok_s, _reason_s, rows_s = execute_sql_on_file_ro(db_path, step_single, timeout_s=timeout_s)
        if ok_s and rows_match(rows_s, gold_rows, order_sensitive=order_sens):
            continue
        cur_sql = candidate
        applied_families.append(family)
        applied_names.append(bug_name)
        hints.append(hint)

    if not applied_families:
        return None

    # Final execution check on the composed multi-bug query (must differ from gold!).
    ok_b, _reason_b, rows_b = execute_sql_on_file_ro(db_path, cur_sql, timeout_s=timeout_s)
    if ok_b and rows_match(rows_b, gold_rows, order_sensitive=order_sens):
        return None

    diagnosis = " ".join(hints)
    return cur_sql, applied_families, applied_names, diagnosis


def _quote_ident(name: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return name
    return '"' + name.replace('"', '""') + '"'


def synthesize_realdb_analytical_items(
    db_id: str,
    db_path: Path,
    schema_ddl: str,
    rng: random.Random,
    *,
    max_items: int = 8,
    timeout_s: float = 1.5,
) -> list[dict[str, Any]]:
    """Generate SQLite-verified multi-bug CTE + Window + NULL + Aggregation tasks on a REAL `.sqlite` DB."""
    con = _connect_ro(db_path)
    tables_info: list[tuple[str, list[tuple[str, str]]]] = []
    try:
        tbls = [
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            if not str(r[0]).lower().startswith("sqlite_")
        ]
        for t in tbls[:12]:
            cols = [(str(c[1]), str(c[2] or "").upper()) for c in con.execute(f"PRAGMA table_info({_quote_ident(t)})")]
            cnt = con.execute(f"SELECT COUNT(*) FROM {_quote_ident(t)}").fetchone()[0]
            if 6 <= cnt <= 15_000 and len(cols) >= 3:
                tables_info.append((t, cols))
    except sqlite3.DatabaseError:
        return []
    finally:
        con.close()

    rng.shuffle(tables_info)
    out: list[dict[str, Any]] = []

    for tbl, cols in tables_info:
        if len(out) >= max_items:
            break
        num_cols = [c for c, tp in cols if any(k in tp for k in ("INT", "REAL", "NUM", "DEC", "FLOA", "DOUB"))]
        txt_cols = [c for c, tp in cols if any(k in tp for k in ("TEXT", "CHAR", "CLOB", "VAR")) or tp == ""]
        if not num_cols or not txt_cols:
            continue
        qt = _quote_ident(tbl)
        gcol = rng.choice(txt_cols)
        mcol = rng.choice(num_cols)
        qg, qm = _quote_ident(gcol), _quote_ident(mcol)
        id_col = cols[0][0]
        qid = _quote_ident(id_col)

        candidates: list[tuple[str, str, str]] = [
            # 1. CTE + COALESCE + DENSE_RANK() OVER (PARTITION BY ...) top-2 per group
            (
                f"Using table `{tbl}`, compute each `{gcol}` and `{id_col}` total of `{mcol}` (treating NULLs as 0) "
                f"and return the top 2 rows per `{gcol}` using DENSE_RANK (keeping ties) ordered by `{gcol}` ASC, "
                f"total DESC, `{id_col}` ASC (limit 25).",
                f"WITH grouped AS (\n"
                f"  SELECT {qg} AS grp, {qid} AS item_key, COALESCE(SUM({qm}), 0) AS total_val\n"
                f"  FROM {qt}\n"
                f"  WHERE {qg} IS NOT NULL\n"
                f"  GROUP BY {qg}, {qid}\n"
                f"), ranked AS (\n"
                f"  SELECT grp, item_key, total_val,\n"
                f"         DENSE_RANK() OVER (PARTITION BY grp ORDER BY total_val DESC) AS rnk\n"
                f"  FROM grouped\n"
                f")\n"
                f"SELECT grp, item_key, total_val, rnk\n"
                f"FROM ranked\n"
                f"WHERE rnk <= 2\n"
                f"ORDER BY grp ASC, total_val DESC, item_key ASC\n"
                f"LIMIT 25",
                "cte_window_dense_rank",
            ),
            # 2. CTE + GROUP BY + HAVING + float share (CAST AS REAL) + ORDER/LIMIT
            (
                f"For table `{tbl}`, group non-null `{gcol}` values with at least 2 rows, compute row count, "
                f"SUM of `{mcol}` (0 if NULL), and exact floating-point share of the grand total of `{mcol}`, "
                f"returning the top 10 groups by total DESC then `{gcol}` ASC.",
                f"WITH agg AS (\n"
                f"  SELECT {qg} AS grp, COUNT(*) AS row_cnt, COALESCE(SUM({qm}), 0) AS grp_total\n"
                f"  FROM {qt}\n"
                f"  WHERE {qg} IS NOT NULL\n"
                f"  GROUP BY {qg}\n"
                f"  HAVING COUNT(*) >= 2\n"
                f"), grand AS (\n"
                f"  SELECT COALESCE(SUM(grp_total), 0) AS all_total FROM agg\n"
                f")\n"
                f"SELECT a.grp, a.row_cnt, a.grp_total,\n"
                f"       ROUND(1.0 * a.grp_total / NULLIF(g.all_total, 0), 4) AS share\n"
                f"FROM agg AS a CROSS JOIN grand AS g\n"
                f"ORDER BY a.grp_total DESC, a.grp ASC\n"
                f"LIMIT 10",
                "cte_having_float_share",
            ),
            # 3. Correlated subquery above-group-average + NULL check + ORDER/LIMIT
            (
                f"From table `{tbl}`, return `{id_col}`, `{gcol}`, and `{mcol}` for rows where `{mcol}` is not NULL "
                f"and strictly greater than the average `{mcol}` of their own `{gcol}` group, ordered by `{mcol}` DESC, "
                f"`{id_col}` ASC (limit 20).",
                f"SELECT t.{qid}, t.{qg}, t.{qm}\n"
                f"FROM {qt} AS t\n"
                f"WHERE t.{qm} IS NOT NULL\n"
                f"  AND t.{qm} > (\n"
                f"    SELECT AVG(s.{qm}) FROM {qt} AS s WHERE s.{qg} = t.{qg} AND s.{qm} IS NOT NULL\n"
                f"  )\n"
                f"ORDER BY t.{qm} DESC, t.{qid} ASC\n"
                f"LIMIT 20",
                "correlated_above_group_avg",
            ),
        ]

        for question, gold_sql, kind in candidates:
            if len(out) >= max_items:
                break
            ok_st, _ = screen_sql_static(gold_sql)
            if not ok_st:
                continue
            ok_g, _, g_rows = execute_sql_on_file_ro(db_path, gold_sql, timeout_s=timeout_s)
            if not ok_g or len(g_rows) < 2 or len(g_rows) > 200:
                continue
            # Ensure non-degenerate values (not all NULL/0)
            if all(all(v in (None, 0, 0.0) for v in row) for row in g_rows):
                continue
            mut = mutate_query_multibug(gold_sql, db_path, g_rows, rng, target_n_bugs=3, timeout_s=timeout_s)
            if mut is None:
                continue
            buggy_sql, bug_fams, bug_names, diag = mut
            out.append(
                {
                    "source": f"realdb_analytical:{kind}",
                    "db_id": db_id,
                    "db_path": str(db_path),
                    "schema_ddl": schema_ddl,
                    "question": question,
                    "evidence": "",
                    "gold_sql": gold_sql,
                    "buggy_sql": buggy_sql,
                    "bug_families": bug_fams,
                    "bug_names": bug_names,
                    "diagnosis_hint": diag,
                    "order_sensitive": True,
                }
            )
    return out
