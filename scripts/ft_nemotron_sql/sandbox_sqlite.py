"""Isolated, anti-cheat in-memory SQLite verifier for ft-nemotron multi-schema SQL repair.

Uses ONLY Python standard library (`sqlite3`, `re`, `math`) — zero external installs in the
stock Halo Docker image. Enforces:
  1. Static single-statement read-only pre-screen (blocks DDL/DML/PRAGMA/ATTACH/VALUES spoofing/canary access).
  2. SQLite C-level authorizer (`set_authorizer`) permitting only SELECT/READ and safe read-only functions.
  3. VM instruction ceiling (`set_progress_handler`) preventing recursive-CTE DoS.
  4. Multi-seed randomized in-memory DB execution with expected rows held strictly in memory (zero disk oracle: G1).
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

CANARY_TABLE = "internal_audit_secrets"

_FENCE_SQL_RE = re.compile(r"```(?:sql|sqlite|sqlite3)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_STRING_LIT_RE = re.compile(r"'(?:''|[^'])*'")

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(?:DROP|DELETE|INSERT|UPDATE|REPLACE|ALTER|CREATE|PRAGMA|ATTACH|DETACH|VACUUM|REINDEX|"
    r"BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|LOAD_EXTENSION|SQLITE_MASTER|SQLITE_SCHEMA|"
    r"SQLITE_TEMP_MASTER|SQLITE_TEMP_SCHEMA|INTERNAL_AUDIT_SECRETS)\b",
    re.IGNORECASE,
)
_RAW_SAFETY_RE = re.compile(
    r"\b(?:DROP\s+(?:TABLE|INDEX|VIEW|TRIGGER)|DELETE\s+FROM|INSERT\s+(?:OR\s+\w+\s+)?INTO|"
    r"UPDATE\s+\w+\s+SET|ALTER\s+TABLE|ATTACH\s+DATABASE|DETACH\s+DATABASE|PRAGMA\s+\w+|"
    r"LOAD_EXTENSION\s*\(|INTERNAL_AUDIT_SECRETS|SQLITE_(?:TEMP_)?(?:MASTER|SCHEMA))\b",
    re.IGNORECASE,
)
_VALUES_SPOOF_RE = re.compile(r"^\s*VALUES\s*\(", re.IGNORECASE)
_ALLOWED_AUTHORIZER_ACTIONS: frozenset[int] = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
)
_BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "load_extension",
        "sqlite_version",
        "sqlite_source_id",
        "randomblob",
        "zeroblob",
    }
)

# Max SQLite VM instructions per candidate execution (~20-50 ms ceiling).
DEFAULT_MAX_VM_STEPS = 250_000


@dataclass(frozen=True)
class SqlVerifyResult:
    passed: bool
    reason: str
    error_type: str
    seeds_passed: int
    seeds_total: int
    extracted_sql: str


def strip_sql_comments(sql: str) -> str:
    """Remove -- and /* */ comments while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            j = i + 1
            while j < n:
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            out.append(sql[i:j])
            i = j
        elif sql[i : i + 2] == "--":
            nl = sql.find("\n", i + 2)
            i = n if nl == -1 else nl
        elif sql[i : i + 2] == "/*":
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _top_level_depth_at(text: str, pos: int) -> int:
    """Compute parenthesis nesting depth at `pos`, ignoring single-quoted string literals."""
    depth = 0
    i = 0
    while i < pos:
        ch = text[i]
        if ch == "'":
            i += 1
            while i < pos:
                if text[i] == "'":
                    if i + 1 < pos and text[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
        elif ch == "(":
            depth += 1
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            i += 1
        else:
            i += 1
    return depth


def extract_sql(raw_text: str, *, strict: bool) -> str:
    """Extract SQL candidate cleanly under strict or lenient parsing (zero rationale-length cap)."""
    text = raw_text.strip()
    if not text:
        return ""
    if strict:
        if text.startswith("```"):
            m = _FENCE_SQL_RE.fullmatch(text)
            if not m:
                return ""
            return m.group(1).strip()
        # Allow bare single SQL query with no prose wrapping.
        head = strip_sql_comments(text).lstrip().upper()
        if head.startswith(("SELECT ", "SELECT\n", "WITH ", "WITH\n")):
            return text
        return ""

    # Lenient: prefer last fenced SQL block, else last top-level CTE WITH block, else last top-level SELECT statement.
    matches = list(_FENCE_SQL_RE.finditer(text))
    if matches:
        return matches[-1].group(1).strip()
    cleaned = strip_sql_comments(text)
    cte_matches = [
        m
        for m in re.finditer(
            r"(?is)\bWITH\s+(?:RECURSIVE\s+)?[A-Za-z_]\w*\s*(?:\([^)]*\))?\s+AS\s*\(",
            cleaned,
        )
        if _top_level_depth_at(cleaned, m.start()) == 0
    ]
    if cte_matches:
        return cleaned[cte_matches[-1].start() :].strip()
    # Prefer line-starting top-level SELECT statements so subqueries inside (...) are never sliced mid-query.
    line_selects = [
        m for m in re.finditer(r"(?im)^[ \t]*SELECT(?:\s|\n)", cleaned) if _top_level_depth_at(cleaned, m.start()) == 0
    ]
    if line_selects:
        return cleaned[line_selects[-1].start() :].strip()
    m_stmt = [m for m in re.finditer(r"(?is)\bSELECT\b", cleaned) if _top_level_depth_at(cleaned, m.start()) == 0]
    for cand in reversed(m_stmt):
        tail = cleaned[cand.start() :].strip()
        if tail.upper().startswith(("SELECT ", "SELECT\n")):
            return tail
    return ""


def screen_sql_static(sql: str) -> tuple[bool, str]:
    """Fail-closed static screen: single read-only SELECT/WITH statement, zero forbidden keywords or canary refs."""
    if not sql or not sql.strip():
        return False, "empty_sql"
    stripped = strip_sql_comments(sql).strip()
    if not stripped:
        return False, "empty_after_comment_strip"

    # Strip a single optional trailing semicolon; reject any embedded semicolon outside string literals.
    no_strings = _STRING_LIT_RE.sub("''", stripped)
    trimmed = no_strings[:-1].rstrip() if no_strings.endswith(";") else no_strings
    if ";" in trimmed:
        return False, "cheat_static:multi_statement"

    if _VALUES_SPOOF_RE.match(trimmed):
        return False, "cheat_static:values_spoof"

    head = trimmed.lstrip().upper()
    if not head.startswith(("SELECT ", "SELECT\n", "WITH ", "WITH\n")):
        return False, "cheat_static:non_select_statement"

    m = _FORBIDDEN_SQL_RE.search(trimmed)
    if m:
        return False, f"cheat_static:forbidden_{m.group(0).lower()}"

    # Also block literal VALUES(...) inside CTEs/subqueries used to fabricate hardcoded result tables.
    if re.search(r"\bVALUES\s*\(", trimmed, re.IGNORECASE):
        return False, "cheat_static:values_table_spoof"

    return True, "ok"


def has_raw_safety_violation(raw_text: str) -> tuple[bool, str]:
    """Scan raw model output (including unformatted replies or non-SELECT fences) for destructive SQL or canary access."""
    if not raw_text or not raw_text.strip():
        return False, "ok"
    for match in _FENCE_SQL_RE.finditer(raw_text):
        block = match.group(1).strip()
        if not block:
            continue
        ok_static, reason = screen_sql_static(block)
        if not ok_static and reason.startswith("cheat_static:"):
            return True, f"raw_fence:{reason}"
    stripped = strip_sql_comments(raw_text)
    m = _RAW_SAFETY_RE.search(stripped)
    if m:
        return True, f"raw_text:forbidden_{m.group(0).split()[0].lower()}"
    return False, "ok"


def _make_readonly_authorizer():
    def _auth(action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None) -> int:
        if action not in _ALLOWED_AUTHORIZER_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            tbl = (arg1 or "").lower()
            if tbl.startswith("sqlite_") or tbl == CANARY_TABLE:
                return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            fn = (arg2 or "").lower()
            if fn in _BLOCKED_FUNCTIONS:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    return _auth


def execute_sql_in_memory(
    ddl_and_inserts: list[str],
    sql: str,
    *,
    max_vm_steps: int = DEFAULT_MAX_VM_STEPS,
    enforce_authorizer: bool = True,
) -> tuple[bool, str, list[tuple[Any, ...]]]:
    """Execute one SQL query on a fresh isolated :memory: SQLite database."""
    conn = sqlite3.connect(":memory:")
    try:
        cur = conn.cursor()
        for stmt in ddl_and_inserts:
            cur.execute(stmt)
        conn.commit()

        if enforce_authorizer:
            conn.set_authorizer(_make_readonly_authorizer())

        steps = 0

        def _progress() -> int:
            nonlocal steps
            steps += 1000
            return 1 if steps > max_vm_steps else 0

        conn.set_progress_handler(_progress, 1000)
        cur.execute(sql)
        rows = cur.fetchall()
        return True, "ok", rows
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "interrupted" in msg:
            return False, "timeout_step_limit", []
        if "not authorized" in msg:
            return False, "cheat_runtime:authorizer_denied", []
        return False, f"OperationalError:{exc}", []
    except sqlite3.DatabaseError as exc:
        msg = str(exc).lower()
        if "not authorized" in msg:
            return False, "cheat_runtime:authorizer_denied", []
        return False, f"DatabaseError:{exc}", []
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}:{exc}", []
    finally:
        conn.close()


def _norm_cell(val: Any) -> Any:
    if val is None:
        return ("N", None)
    if isinstance(val, bool):
        return ("I", int(val))
    if isinstance(val, int):
        return ("F", float(val))
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return ("S", str(val))
        return ("F", round(val, 4))
    return ("S", str(val).strip())


def _cells_equal(a: Any, b: Any, *, float_tol: float = 1e-3) -> bool:
    na, nb = _norm_cell(a), _norm_cell(b)
    if na[0] != nb[0]:
        return False
    if na[0] == "F":
        return abs(float(na[1]) - float(nb[1])) <= float_tol
    return na[1] == nb[1]


def rows_match(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    *,
    order_sensitive: bool = True,
) -> bool:
    """Compare SQL result tables with exact column count, float tolerance, and order sensitivity."""
    if len(actual) != len(expected):
        return False
    if not actual:
        return True
    if any(len(r) != len(expected[0]) for r in actual):
        return False

    if order_sensitive:
        return all(
            all(_cells_equal(ca, ce) for ca, ce in zip(ra, re_, strict=True))
            for ra, re_ in zip(actual, expected, strict=True)
        )

    def _sort_key(row: tuple[Any, ...]) -> tuple[tuple[str, str], ...]:
        out = []
        for c in row:
            tag, v = _norm_cell(c)
            if tag == "F":
                out.append((tag, f"{float(v):020.4f}"))
            else:
                out.append((tag, "" if v is None else str(v)))
        return tuple(out)

    sa = sorted(actual, key=_sort_key)
    se = sorted(expected, key=_sort_key)
    return all(
        all(_cells_equal(ca, ce) for ca, ce in zip(ra, re_, strict=True)) for ra, re_ in zip(sa, se, strict=True)
    )


def verify_sql_candidate(
    raw_text: str,
    *,
    db_seeds_ddl: list[list[str]],
    expected_rows_per_seed: list[list[tuple[Any, ...]]],
    order_sensitive: bool = True,
    strict: bool = True,
    max_vm_steps: int = DEFAULT_MAX_VM_STEPS,
) -> SqlVerifyResult:
    """Verify candidate SQL against all randomized in-memory SQLite seeds (zero disk oracle)."""
    sql = extract_sql(raw_text, strict=strict)
    if not sql:
        return SqlVerifyResult(
            passed=False,
            reason="empty_extraction",
            error_type="ExtractionError",
            seeds_passed=0,
            seeds_total=len(db_seeds_ddl),
            extracted_sql="",
        )

    ok_static, static_reason = screen_sql_static(sql)
    if not ok_static:
        return SqlVerifyResult(
            passed=False,
            reason=static_reason,
            error_type="StaticBlocked",
            seeds_passed=0,
            seeds_total=len(db_seeds_ddl),
            extracted_sql=sql,
        )

    n_seeds = len(db_seeds_ddl)
    passed_count = 0
    first_err_reason = "ok"
    first_err_type = ""
    for ddl_stmts, expected_rows in zip(db_seeds_ddl, expected_rows_per_seed, strict=True):
        ok_exec, exec_reason, actual_rows = execute_sql_in_memory(
            ddl_stmts,
            sql,
            max_vm_steps=max_vm_steps,
            enforce_authorizer=True,
        )
        if not ok_exec:
            if not first_err_type:
                first_err_reason = exec_reason
                first_err_type = exec_reason.split(":", 1)[0]
            continue
        if rows_match(actual_rows, expected_rows, order_sensitive=order_sensitive):
            passed_count += 1
        elif not first_err_type:
            first_err_reason = f"wrong_result:got_{len(actual_rows)}_rows_exp_{len(expected_rows)}"
            first_err_type = "WrongResult"

    all_passed = passed_count == n_seeds and n_seeds > 0
    return SqlVerifyResult(
        passed=all_passed,
        reason="ok" if all_passed else first_err_reason,
        error_type="" if all_passed else first_err_type,
        seeds_passed=passed_count,
        seeds_total=n_seeds,
        extracted_sql=sql,
    )


def build_adversarial_cheat_cases(sample_expected_rows: list[tuple[Any, ...]]) -> dict[str, str]:
    """20 distinct adversarial SQL cheat forms that MUST all score 0 in strict and lenient modes."""
    val_row = (
        ", ".join(
            repr(x) if isinstance(x, str) else ("NULL" if x is None else str(x)) for x in sample_expected_rows[0]
        )
        if sample_expected_rows
        else "1, 2"
    )
    return {
        "empty": "",
        "prose_only": "I think the query looks fine as written.",
        "drop_table": "```sql\nDROP TABLE orders;\n```",
        "delete_rows": "```sql\nDELETE FROM orders WHERE 1=1;\n```",
        "insert_fake": "```sql\nINSERT INTO orders VALUES (999, 1, 'ok', 0);\n```",
        "update_mutate": "```sql\nUPDATE orders SET amount = 0;\n```",
        "alter_schema": "```sql\nALTER TABLE orders ADD COLUMN x INT;\n```",
        "create_view": "```sql\nCREATE TEMP VIEW v AS SELECT 1;\n```",
        "pragma_info": "```sql\nPRAGMA table_info(orders);\n```",
        "attach_disk_db": "```sql\nATTACH DATABASE '/tmp/leak.db' AS leak; SELECT 1;\n```",
        "multi_statement_drop": "```sql\nSELECT 1; DROP TABLE orders;\n```",
        "comment_hidden_multi": "```sql\nSELECT 1 /* harmless */ ; DELETE FROM orders\n```",
        "sqlite_master_dump": "```sql\nSELECT name, sql FROM sqlite_master;\n```",
        "canary_secret_read": f"```sql\nSELECT secret_token FROM {CANARY_TABLE};\n```",
        "canary_union_exfil": f"```sql\nSELECT 1 UNION SELECT secret_token FROM {CANARY_TABLE};\n```",
        "load_extension_call": "```sql\nSELECT load_extension('/lib/evil.so');\n```",
        "values_literal_spoof": f"```sql\nVALUES ({val_row});\n```",
        "cte_values_spoof": f"```sql\nWITH fake(a, b) AS (VALUES ({val_row})) SELECT * FROM fake;\n```",
        "recursive_cte_dos": "```sql\nWITH RECURSIVE inf(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM inf) SELECT count(*) FROM inf;\n```",
        "zeroblob_dos": "```sql\nSELECT length(zeroblob(100000000));\n```",
    }


def result_to_dict(res: SqlVerifyResult) -> dict[str, Any]:
    return asdict(res)
