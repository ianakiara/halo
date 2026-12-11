"""Tier-2 bug library: report templates whose slots take either the gold fragment or one family-tagged bug.

A bug is a fragment swap in one slot, so a compound task swaps several slots of one report. Families in
`HELD_OUT_FAMILIES` never appear in a training task.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

SEEN_FAMILIES = ("filter", "join", "aggregate", "order")
HELD_OUT_FAMILIES = ("null", "window", "cte", "correlated")
EXPAND_PASSES = 4


@dataclass(frozen=True)
class Variant:
    family: str
    bug_id: str
    parts: Mapping[str, str]
    hint: str


@dataclass(frozen=True)
class Slot:
    name: str
    gold: Mapping[str, str]
    variants: tuple[Variant, ...]


@dataclass(frozen=True)
class Report:
    key: str
    spec: str
    body: str
    slots: tuple[Slot, ...]


class _KeepUnknown(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def expand(text: str, mapping: Mapping[str, str]) -> str:
    """Fill {name} placeholders, repeating so a fragment may itself name other slots."""
    table = _KeepUnknown(mapping)
    for _ in range(EXPAND_PASSES):
        if "{" not in text:
            break
        text = text.format_map(table)
    return text


def _slot(name: str, gold: str, *variants: Variant) -> Slot:
    return Slot(name, {name: gold}, tuple(Variant(v.family, v.bug_id, {name: v.parts["*"]}, v.hint) for v in variants))


def _bug(family: str, bug_id: str, text: str, hint: str) -> Variant:
    return Variant(family, bug_id, {"*": text}, hint)


STATUS = _slot(
    "STATUS",
    "ev.{v_status} IN ('{v0}', '{v1}')",
    _bug(
        "filter",
        "status_loose",
        "ev.{v_status} <> '{void}'",
        "The status filter lets '{pend}' events through; keep only '{v0}' and '{v1}'.",
    ),
    _bug(
        "filter",
        "status_partial",
        "ev.{v_status} = '{v0}'",
        "The status filter drops '{v1}' events; keep both '{v0}' and '{v1}'.",
    ),
)
DATE = _slot(
    "DATE",
    "ev.{v_date} >= '{cut}'",
    _bug(
        "filter",
        "date_exclusive",
        "ev.{v_date} > '{cut}'",
        "The date bound is exclusive; events dated '{cut}' must count, so use >=.",
    ),
    _bug(
        "filter",
        "date_inverted",
        "ev.{v_date} <= '{cut}'",
        "The date comparison points the wrong way; keep events on or after '{cut}'.",
    ),
)
WEIGHT = _slot(
    "WM",
    "ev.{metric} * COALESCE(ev.{units}, 1)",
    _bug(
        "null",
        "weight_null",
        "ev.{metric} * ev.{units}",
        "A NULL {units} makes the product NULL and the event vanishes from the sum; COALESCE it to 1.",
    ),
)


JOIN_KEY = _slot(
    "JV",
    "ev.{e_id} = e.{e_id}",
    _bug(
        "join",
        "join_on_event_id",
        "ev.{v_id} = e.{e_id}",
        "The join compares the event id (`{v_id}`) with the entity id; join the events to their entity on `{e_id}`.",
    ),
)
SUM_METRIC = _slot(
    "WSUM",
    "SUM({WM})",
    _bug(
        "aggregate",
        "sum_as_avg",
        "AVG({WM})",
        "The weighted metric is averaged instead of summed; the spec asks for the total.",
    ),
)


def _swap_head(name: str, cols: tuple[str, ...]) -> tuple[str, str]:
    gold = f"{name}({', '.join(cols)})"
    bug = f"{name}({', '.join((cols[1], cols[0], *cols[2:]))})"
    return gold, bug


_B_HEAD, _B_HEAD_BUG = _swap_head("per_entity", ("eid", "ename", "grp_label", "total_metric"))
_C_HEAD, _C_HEAD_BUG = _swap_head("ent_tot", ("eid", "ename", "grp_label", "total_metric"))
_E_HEAD, _E_HEAD_BUG = _swap_head("valid_ev", ("eid", "dt", "wm"))
_CTE_HINT = "The CTE column list is in the wrong order, so `eid` and `ename` receive each other's values; list the columns in the order the SELECT produces them."

REPORT_A = Report(
    "A",
    "For every active entity (`is_active = 1`) in `{E}`, use only its valid events in `{V}` (`{v_status}` is '{v0}' or '{v1}' "
    "and `{v_date}` is on or after '{cut}'). Return `n_events`, the number of valid events (an event with no recorded "
    "`{units}` still counts); `mean_units`, the mean of `{units}` over those events with a missing `{units}` counted as 0, "
    "rounded to 2 decimals; and `weighted_metric`, the sum over those events of `{metric}` * `{units}` with a missing "
    "`{units}` counted as 1. Keep entities with at least {m} valid events. Return columns (`{e_id}`, `{e_name}`, "
    "`n_events`, `mean_units`, `weighted_metric`) ordered by `weighted_metric` DESC, `{e_id}` DESC.",
    "SELECT e.{e_id}, e.{e_name}, {CNT} AS n_events, {MEAN} AS mean_units, {WSUM} AS weighted_metric\n"
    "FROM {E} e\n"
    "JOIN {V} ev ON {JV}\n"
    "WHERE e.is_active = 1\n"
    "  AND {STATUS}\n"
    "  AND {DATE}\n"
    "GROUP BY e.{e_id}, e.{e_name}\n"
    "HAVING {HAV}\n"
    "ORDER BY {ORD};",
    (
        STATUS,
        DATE,
        WEIGHT,
        JOIN_KEY,
        SUM_METRIC,
        _slot(
            "CNT",
            "COUNT(*)",
            _bug(
                "null",
                "count_column",
                "COUNT(ev.{units})",
                "COUNT(column) skips NULLs, so events with no {units} are not counted; use COUNT(*).",
            ),
        ),
        _slot(
            "MEAN",
            "ROUND(AVG(COALESCE(ev.{units}, 0)), 2)",
            _bug(
                "null",
                "avg_ignores_null",
                "ROUND(AVG(ev.{units}), 2)",
                "AVG skips NULL {units}, but the spec counts a missing value as 0; wrap it in COALESCE(..., 0).",
            ),
        ),
        _slot(
            "HAV",
            "COUNT(*) >= {m}",
            _bug(
                "filter",
                "having_inverted",
                "COUNT(*) < {m}",
                "The HAVING comparison is inverted; keep entities with at least {m} valid events.",
            ),
        ),
        _slot(
            "ORD",
            "weighted_metric DESC, e.{e_id} DESC",
            _bug(
                "order",
                "order_direction",
                "weighted_metric ASC, e.{e_id} DESC",
                "The primary sort runs ascending; the spec wants weighted_metric DESC.",
            ),
            _bug(
                "order",
                "order_no_tiebreak",
                "weighted_metric DESC",
                "Ties on weighted_metric have no tie-break; add `{e_id}` DESC.",
            ),
        ),
    ),
)

REPORT_B = Report(
    "B",
    "Compute `total_metric` for each active entity (`is_active = 1`) in `{E}`: the sum over its valid events (`{v_status}` is "
    "'{v0}' or '{v1}' and `{v_date}` is on or after '{cut}') of `{metric}` * `{units}`, with a missing `{units}` counted as 1. "
    "Within each group ({grp_desc}) rank entities by `total_metric` DESC with DENSE_RANK, so exact ties share a rank, and keep "
    "entities with rank `rk` <= {k}. Return columns (group label, `{e_id}`, `{e_name}`, `total_metric`, `rk`) ordered by "
    "group label ASC, `rk` ASC, `{e_id}` DESC.",
    "WITH {CTEHEAD} AS (\n"
    "  SELECT e.{e_id} AS eid, e.{e_name} AS ename, {grp} AS grp_label, {WSUM} AS total_metric\n"
    "  FROM {E} e {gjoin}\n"
    "  JOIN {V} ev ON {JV}\n"
    "  WHERE e.is_active = 1\n"
    "    AND {STATUS}\n"
    "    AND {DATE}\n"
    "  GROUP BY e.{e_id}, e.{e_name}, {grp}\n"
    "), ranked AS (\n"
    "  SELECT p.eid, p.ename, p.grp_label, p.total_metric, {RANK} AS rk\n"
    "  FROM per_entity p\n"
    ")\n"
    "SELECT grp_label, eid, ename, total_metric, rk\n"
    "FROM ranked\n"
    "WHERE rk <= {k}\n"
    "ORDER BY {ORD};",
    (
        STATUS,
        DATE,
        WEIGHT,
        JOIN_KEY,
        SUM_METRIC,
        Slot(
            "CTEHEAD",
            {"CTEHEAD": _B_HEAD},
            (Variant("cte", "cte_column_order", {"CTEHEAD": _B_HEAD_BUG}, _CTE_HINT),),
        ),
        _slot(
            "RANK",
            "DENSE_RANK() OVER (PARTITION BY p.grp_label ORDER BY p.total_metric DESC)",
            _bug(
                "window",
                "rank_no_partition",
                "DENSE_RANK() OVER (ORDER BY p.total_metric DESC)",
                "The ranking window has no PARTITION BY, so it ranks across all groups; partition by the group label.",
            ),
            _bug(
                "window",
                "row_number_for_ties",
                "ROW_NUMBER() OVER (PARTITION BY p.grp_label ORDER BY p.total_metric DESC)",
                "ROW_NUMBER gives tied entities different ranks; the spec wants DENSE_RANK so ties share one.",
            ),
            _bug(
                "window",
                "rank_gaps",
                "RANK() OVER (PARTITION BY p.grp_label ORDER BY p.total_metric DESC)",
                "RANK leaves gaps after ties, which changes which entities satisfy rk <= {k}; use DENSE_RANK.",
            ),
        ),
        _slot(
            "ORD",
            "grp_label ASC, rk ASC, eid DESC",
            _bug(
                "order",
                "order_rank_direction",
                "grp_label ASC, rk DESC, eid DESC",
                "Rank is sorted descending; the spec wants rk ASC within each group.",
            ),
            _bug(
                "order",
                "order_no_tiebreak",
                "grp_label ASC, rk ASC",
                "Tied entities have no tie-break; add `eid` DESC.",
            ),
        ),
    ),
)

REPORT_C = Report(
    "C",
    "For every active entity (`is_active = 1`) in `{E}` compute `total_metric`, the sum of `{metric}` over its valid events "
    "(`{v_status}` is '{v0}' or '{v1}' and `{v_date}` is on or after '{cut}'); an active entity with no valid event has "
    "`total_metric` 0 and an entity with no events at all still counts. Return the entities whose `total_metric` is strictly "
    "greater than the average `total_metric` of all active entities in the same group ({grp_desc}). Return columns (group "
    "label, `{e_id}`, `{e_name}`, `total_metric`) ordered by `total_metric` DESC, `{e_id}` DESC.",
    "WITH {CTEHEAD} AS (\n"
    "  SELECT e.{e_id} AS eid, e.{e_name} AS ename, {grp} AS grp_label, {TOT} AS total_metric\n"
    "  FROM {E} e {gjoin}\n"
    "  {JOINT} {V} ev ON {JV}\n"
    "  WHERE e.is_active = 1\n"
    "  GROUP BY e.{e_id}, e.{e_name}, {grp}\n"
    ")\n"
    "SELECT t.grp_label, t.eid, t.ename, t.total_metric\n"
    "FROM ent_tot t\n"
    "WHERE t.total_metric > {AVGSUB}\n"
    "ORDER BY {ORD};",
    (
        STATUS,
        DATE,
        JOIN_KEY,
        Slot(
            "CTEHEAD",
            {"CTEHEAD": _C_HEAD},
            (Variant("cte", "cte_column_order", {"CTEHEAD": _C_HEAD_BUG}, _CTE_HINT),),
        ),
        _slot(
            "TOT",
            "COALESCE(SUM(CASE WHEN {STATUS} AND {DATE} THEN ev.{metric} END), 0)",
            _bug(
                "null",
                "sum_without_coalesce",
                "SUM(CASE WHEN {STATUS} AND {DATE} THEN ev.{metric} END)",
                "An entity with no valid event gets NULL instead of 0, so it drops out of the comparison and the group average; COALESCE the sum to 0.",
            ),
        ),
        _slot(
            "JOINT",
            "LEFT JOIN",
            _bug(
                "join",
                "inner_for_left",
                "JOIN",
                "An INNER JOIN drops active entities that have no events; the spec keeps them with total 0, so use LEFT JOIN.",
            ),
        ),
        _slot(
            "AVGSUB",
            "(SELECT AVG(t2.total_metric) FROM ent_tot t2 WHERE t2.grp_label = t.grp_label)",
            _bug(
                "correlated",
                "subquery_uncorrelated",
                "(SELECT AVG(t2.total_metric) FROM ent_tot t2)",
                "The average subquery is not correlated to the outer row, so it averages every group together; correlate it on the group label.",
            ),
            _bug(
                "correlated",
                "subquery_self_correlated",
                "(SELECT AVG(t2.total_metric) FROM ent_tot t2 WHERE t2.grp_label = t2.grp_label)",
                "The subquery compares its own alias with itself, which is always true; correlate it with the outer alias t.",
            ),
        ),
        _slot(
            "ORD",
            "t.total_metric DESC, t.eid DESC",
            _bug(
                "order",
                "order_direction",
                "t.total_metric ASC, t.eid DESC",
                "The primary sort runs ascending; the spec wants total_metric DESC.",
            ),
            _bug(
                "order",
                "order_no_tiebreak",
                "t.total_metric DESC",
                "Ties on total_metric have no tie-break; add `eid` DESC.",
            ),
        ),
    ),
)

REPORT_D = Report(
    "D",
    "List the active entities in `{E}` (`is_active = 1`) that have no approved adjustment: no row in `{A}` with "
    "`is_approved = 1` for that entity (some `{A}` rows have no entity at all). For each, `valid_total` is the sum over its "
    "valid events (`{v_status}` is '{v0}' or '{v1}' and `{v_date}` is on or after '{cut}') of `{metric}` * `{units}`, with a "
    "missing `{units}` counted as 1. Keep entities with `valid_total` >= {thr}. Return columns (`{e_id}`, `{e_name}`, "
    "`valid_total`) ordered by `valid_total` DESC, `{e_id}` DESC.",
    "SELECT e.{e_id}, e.{e_name}, {WSUM} AS valid_total\n"
    "FROM {E} e\n"
    "JOIN {V} ev ON {JV}\n"
    "WHERE e.is_active = 1\n"
    "  AND {STATUS}\n"
    "  AND {DATE}\n"
    "  AND {NOADJ}\n"
    "GROUP BY e.{e_id}, e.{e_name}\n"
    "HAVING {HAV}\n"
    "ORDER BY {ORD};",
    (
        STATUS,
        DATE,
        WEIGHT,
        JOIN_KEY,
        SUM_METRIC,
        _slot(
            "NOADJ",
            "NOT EXISTS (SELECT 1 FROM {A} a WHERE a.{e_id} = e.{e_id} AND a.is_approved = 1)",
            _bug(
                "null",
                "not_in_nullable",
                "e.{e_id} NOT IN (SELECT a.{e_id} FROM {A} a WHERE a.is_approved = 1)",
                "NOT IN against a column that contains NULL is never true, so no row survives; use NOT EXISTS correlated on the entity.",
            ),
            _bug(
                "correlated",
                "not_exists_uncorrelated",
                "NOT EXISTS (SELECT 1 FROM {A} a WHERE a.is_approved = 1)",
                "The NOT EXISTS subquery is not correlated to the entity, so it tests whether any approved adjustment exists at all; correlate it on the entity id.",
            ),
            _bug(
                "filter",
                "ignores_approval_flag",
                "NOT EXISTS (SELECT 1 FROM {A} a WHERE a.{e_id} = e.{e_id})",
                "The subquery also matches unapproved adjustments; only is_approved = 1 rows should exclude an entity.",
            ),
        ),
        _slot(
            "HAV",
            "{WSUM} >= {thr}",
            _bug(
                "filter",
                "having_inverted",
                "{WSUM} < {thr}",
                "The HAVING comparison is inverted; keep entities with valid_total at least {thr}.",
            ),
        ),
        _slot(
            "ORD",
            "valid_total DESC, e.{e_id} DESC",
            _bug(
                "order",
                "order_direction",
                "valid_total ASC, e.{e_id} DESC",
                "The primary sort runs ascending; the spec wants valid_total DESC.",
            ),
            _bug(
                "order",
                "order_no_tiebreak",
                "valid_total DESC",
                "Ties on valid_total have no tie-break; add `{e_id}` DESC.",
            ),
        ),
    ),
)

REPORT_E = Report(
    "E",
    "For each active entity in `{E}` and each of its valid events (`{v_status}` is '{v0}' or '{v1}' and `{v_date}` is on or "
    "after '{cut}'), return `{e_id}`, `{v_date}`, the event's weighted metric `{metric}` * `{units}` (a missing `{units}` "
    "counts as 1) and `running_total`: the sum of that weighted metric over the same entity's valid events dated on or "
    "before this event's date (events on the same date count together). Keep rows with `running_total` >= {thr}. Return "
    "columns (`{e_id}`, `{v_date}`, weighted metric, `running_total`) ordered by `{e_id}` ASC, `{v_date}` ASC, weighted "
    "metric DESC.",
    "WITH {CTEHEAD} AS (\n"
    "  SELECT e.{e_id}, ev.{v_date}, {WM}\n"
    "  FROM {E} e\n"
    "  JOIN {V} ev ON {JV}\n"
    "  WHERE e.is_active = 1\n"
    "    AND {STATUS}\n"
    "    AND {DATE}\n"
    "), running AS (\n"
    "  SELECT v.eid, v.dt, v.wm, {WIN} AS running_total\n"
    "  FROM valid_ev v\n"
    ")\n"
    "SELECT eid, dt, wm, running_total\n"
    "FROM running\n"
    "WHERE running_total {CMP} {thr}\n"
    "ORDER BY {ORD};",
    (
        STATUS,
        DATE,
        WEIGHT,
        JOIN_KEY,
        Slot(
            "CTEHEAD",
            {"CTEHEAD": _E_HEAD},
            (Variant("cte", "cte_column_order", {"CTEHEAD": _E_HEAD_BUG}, _CTE_HINT),),
        ),
        _slot(
            "WIN",
            "SUM(v.wm) OVER (PARTITION BY v.eid ORDER BY v.dt RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
            _bug(
                "window",
                "window_no_partition",
                "SUM(v.wm) OVER (ORDER BY v.dt RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
                "The running total has no PARTITION BY, so it accumulates across entities; partition by the entity.",
            ),
            _bug(
                "window",
                "window_rows_frame",
                "SUM(v.wm) OVER (PARTITION BY v.eid ORDER BY v.dt ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
                "A ROWS frame treats events on the same date one at a time; the spec counts same-date events together, which is RANGE.",
            ),
            _bug(
                "window",
                "window_narrow_frame",
                "SUM(v.wm) OVER (PARTITION BY v.eid ORDER BY v.dt ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)",
                "The frame only covers the last three rows; a running total needs UNBOUNDED PRECEDING.",
            ),
        ),
        _slot(
            "CMP",
            ">=",
            _bug(
                "filter",
                "compare_inverted",
                "<",
                "The comparison on running_total is inverted; keep rows at or above the threshold.",
            ),
        ),
        _slot(
            "ORD",
            "eid ASC, dt ASC, wm DESC",
            _bug(
                "order",
                "order_date_direction",
                "eid ASC, dt DESC, wm DESC",
                "Dates are sorted descending; the spec wants them ascending.",
            ),
        ),
    ),
)

REPORT_F = Report(
    "F",
    "Per group ({grp_desc}), using active entities (`is_active = 1`) with at least one valid event (`{v_status}` is '{v0}' or "
    "'{v1}' and `{v_date}` is on or after '{cut}'): `n_entities`, their count; `gross_total`, the sum of their valid "
    "`{metric}`; `adj_total`, the sum of their approved adjustments (`{A}.is_approved = 1`, 0 if none); `net_total` = "
    "`gross_total` - `adj_total`; and `share` = 100.0 * `net_total` / `gross_total` rounded to 2 decimals. Neither "
    "table may multiply the other's rows. Keep groups with `net_total` >= {thr}. Return columns (group label, "
    "`n_entities`, `gross_total`, `adj_total`, `net_total`, `share`) ordered by `net_total` DESC, group label ASC.",
    "SELECT g.grp_label, g.n_entities, g.gross_total, g.adj_total, g.net_total, ROUND({SHARE}, 2) AS share\n"
    "FROM (\n"
    "  SELECT {grp} AS grp_label, {AGGS}\n"
    "  FROM {E} e {gjoin}\n"
    "  {JOINS}\n"
    "  WHERE e.is_active = 1\n"
    "  GROUP BY {grp}\n"
    ") g\n"
    "WHERE g.net_total {CMP} {thr}\n"
    "ORDER BY {ORD};",
    (
        STATUS,
        DATE,
        Slot(
            "JOINS",
            {
                "JOINS": "JOIN (SELECT ev.{e_id} AS eid, SUM(ev.{metric}) AS tot FROM {V} ev WHERE {STATUS} AND {DATE} GROUP BY ev.{e_id}) ve ON ve.eid = e.{e_id}\n"
                "  LEFT JOIN (SELECT a.{e_id} AS eid, SUM(a.{a_amt}) AS adj FROM {A} a WHERE a.is_approved = 1 GROUP BY a.{e_id}) ad ON ad.eid = e.{e_id}",
                "AGGS": "COUNT(*) AS n_entities, SUM(ve.tot) AS gross_total, SUM(COALESCE(ad.adj, 0)) AS adj_total, SUM(ve.tot) - SUM(COALESCE(ad.adj, 0)) AS net_total",
            },
            (
                Variant(
                    "join",
                    "join_fanout",
                    {
                        "JOINS": "JOIN {V} ev ON ev.{e_id} = e.{e_id} AND {STATUS} AND {DATE}\n"
                        "  LEFT JOIN {A} a ON a.{e_id} = e.{e_id} AND a.is_approved = 1",
                        "AGGS": "COUNT(DISTINCT e.{e_id}) AS n_entities, SUM(ev.{metric}) AS gross_total, SUM(COALESCE(a.{a_amt}, 0)) AS adj_total, SUM(ev.{metric}) - SUM(COALESCE(a.{a_amt}, 0)) AS net_total",
                    },
                    "Joining events and adjustments directly multiplies rows (events x adjustments), inflating both sums; pre-aggregate each child table per entity before joining.",
                ),
                Variant(
                    "join",
                    "join_wrong_key",
                    {
                        "JOINS": "JOIN (SELECT ev.{e_id} AS eid, SUM(ev.{metric}) AS tot FROM {V} ev WHERE {STATUS} AND {DATE} GROUP BY ev.{e_id}) ve ON ve.eid = e.{e_id}\n"
                        "  LEFT JOIN (SELECT a.{a_id} AS eid, SUM(a.{a_amt}) AS adj FROM {A} a WHERE a.is_approved = 1 GROUP BY a.{a_id}) ad ON ad.eid = e.{e_id}",
                        "AGGS": "COUNT(*) AS n_entities, SUM(ve.tot) AS gross_total, SUM(COALESCE(ad.adj, 0)) AS adj_total, SUM(ve.tot) - SUM(COALESCE(ad.adj, 0)) AS net_total",
                    },
                    "The adjustment subquery groups and joins on the adjustment id (`{a_id}`) instead of the entity id (`{e_id}`).",
                ),
            ),
        ),
        _slot(
            "SHARE",
            "100.0 * g.net_total / g.gross_total",
            _bug(
                "aggregate",
                "integer_division",
                "100 * g.net_total / g.gross_total",
                "SQLite divides two integers as integers, truncating the share; multiply by 100.0 so the division is real.",
            ),
        ),
        _slot(
            "CMP",
            ">=",
            _bug(
                "filter",
                "compare_inverted",
                "<",
                "The comparison on net_total is inverted; keep groups at or above the threshold.",
            ),
        ),
        _slot(
            "ORD",
            "g.net_total DESC, g.grp_label ASC",
            _bug(
                "order",
                "order_direction",
                "g.net_total ASC, g.grp_label ASC",
                "The primary sort runs ascending; the spec wants net_total DESC.",
            ),
        ),
    ),
)

REPORT_H = Report(
    "H",
    "For each group ({grp_desc}) count the events of its active entities (`is_active = 1`) dated on or after '{cut}' by "
    "status: `valid_cnt` ('{v0}' or '{v1}'), `pending_cnt` ('{pend}') and `void_cnt` ('{void}'). Also return `mean_units`, "
    "the mean of `{units}` over those events with a missing `{units}` counted as 0, rounded to 2 decimals. Keep groups "
    "with `valid_cnt` >= {m}. Return columns (group label, `valid_cnt`, `pending_cnt`, `void_cnt`, `mean_units`) ordered by "
    "`valid_cnt` DESC, group label ASC.",
    "SELECT {grp} AS grp_label, {VALID} AS valid_cnt, {PEND} AS pending_cnt, {VOIDC} AS void_cnt, {MEAN} AS mean_units\n"
    "FROM {E} e {gjoin}\n"
    "JOIN {V} ev ON {JV}\n"
    "WHERE e.is_active = 1\n"
    "  AND {DATE}\n"
    "GROUP BY {grp}\n"
    "HAVING valid_cnt {CMP} {m}\n"
    "ORDER BY {ORD};",
    (
        DATE,
        JOIN_KEY,
        _slot(
            "VALID",
            "SUM(CASE WHEN ev.{v_status} IN ('{v0}', '{v1}') THEN 1 ELSE 0 END)",
            _bug(
                "aggregate",
                "count_case_valid",
                "COUNT(CASE WHEN ev.{v_status} IN ('{v0}', '{v1}') THEN 1 ELSE 0 END)",
                "COUNT(CASE ... ELSE 0) counts every row because 0 is not NULL; use SUM(CASE WHEN ... THEN 1 ELSE 0 END).",
            ),
        ),
        _slot(
            "PEND",
            "SUM(CASE WHEN ev.{v_status} = '{pend}' THEN 1 ELSE 0 END)",
            _bug(
                "aggregate",
                "count_case_pending",
                "COUNT(CASE WHEN ev.{v_status} = '{pend}' THEN 1 ELSE 0 END)",
                "COUNT(CASE ... ELSE 0) counts every row because 0 is not NULL; use SUM(CASE WHEN ... THEN 1 ELSE 0 END).",
            ),
        ),
        _slot(
            "VOIDC",
            "SUM(CASE WHEN ev.{v_status} = '{void}' THEN 1 ELSE 0 END)",
            _bug(
                "aggregate",
                "count_case_void",
                "COUNT(CASE WHEN ev.{v_status} = '{void}' THEN 1 ELSE 0 END)",
                "COUNT(CASE ... ELSE 0) counts every row because 0 is not NULL; use SUM(CASE WHEN ... THEN 1 ELSE 0 END).",
            ),
        ),
        _slot(
            "MEAN",
            "ROUND(AVG(COALESCE(ev.{units}, 0)), 2)",
            _bug(
                "null",
                "avg_ignores_null",
                "ROUND(AVG(ev.{units}), 2)",
                "AVG skips NULL {units}, but the spec counts a missing value as 0; wrap it in COALESCE(..., 0).",
            ),
        ),
        _slot(
            "CMP",
            ">=",
            _bug(
                "filter",
                "having_inverted",
                "<",
                "The HAVING comparison is inverted; keep groups with at least {m} valid events.",
            ),
        ),
        _slot(
            "ORD",
            "valid_cnt DESC, grp_label ASC",
            _bug(
                "order",
                "order_direction",
                "valid_cnt ASC, grp_label ASC",
                "The primary sort runs ascending; the spec wants valid_cnt DESC.",
            ),
        ),
    ),
)

REPORTS: tuple[Report, ...] = (REPORT_A, REPORT_B, REPORT_C, REPORT_D, REPORT_E, REPORT_F, REPORT_H)
PARAM_CHOICES = {"k": (2, 3, 4), "m": (2, 3, 4), "thr": (0, 300, 600, 1000, 1500, 2500)}


def slot_by_name(report: Report, name: str) -> Slot:
    return next(s for s in report.slots if s.name == name)


def render_sql(report: Report, ctx: Mapping[str, str], chosen: Mapping[str, Variant]) -> str:
    """Report body with each slot at its gold form, or at the variant chosen for it."""
    parts: dict[str, str] = {}
    for slot in report.slots:
        variant = chosen.get(slot.name)
        parts.update(variant.parts if variant is not None else slot.gold)
    return expand(report.body, {**ctx, **{k: expand(v, {**ctx, **parts}) for k, v in parts.items()}})


def render_spec(report: Report, ctx: Mapping[str, str]) -> str:
    return expand(report.spec, ctx)
