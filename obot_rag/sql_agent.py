"""Text-to-SQL over in-memory SQLite: query_only + authorizer + row cap, no keyword checks."""

import json
import math
import sqlite3
import threading
import time

from .llm import strip_code_fence

MAX_ROWS = 100
SAMPLE_ROWS = 3
TIMEOUT_S = 5.0
MAX_LENGTH = 1_000_000  # largest string/blob a query may build (Python >= 3.11 only)
MAX_SQL_CHARS = 4000  # with flat queries, string growth is bounded by SQL length
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}

SYSTEM_PROMPT = (
    "You write one SQLite SELECT query that answers a question about the given tables.\n"
    "- Use only the given tables and columns; quote every identifier with double quotes.\n"
    "- Read only: a single statement.\n"
)
_REPLY_FORMAT = 'Reply with JSON only: {"sql": "SELECT ..."}.'
_FLAT_ONLY = "- One flat SELECT: no CTEs, subqueries or window functions.\n"


class SQLError(Exception):
    """The query was rejected or failed to run."""


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _number(v):
    """float for int/float (not bool) or a finite numeric string; else None."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v) if isinstance(v, (int, float, str)) else None
    except (ValueError, OverflowError):
        return None
    return f if f is not None and math.isfinite(f) else None


def _text(v):
    if v is None:
        return None
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


# Window functions return existing values; SQLite runs them as a subquery.
_WINDOW_FUNCTIONS = {
    *("row_number", "rank", "dense_rank", "percent_rank", "cume_dist", "ntile"),
    *("lag", "lead", "first_value", "last_value"),
}
# Allowlist, not denylist: anything that can build large strings (replace, printf,
# group_concat, json_*, hex, zeroblob, char, ...) is refused at prepare time.
_ALLOWED_FUNCTIONS = {
    *("count", "sum", "avg", "min", "max", "total", "abs", "round"),
    *("length", "lower", "upper", "substr", "substring", "trim", "ltrim", "rtrim", "instr"),
    *("coalesce", "ifnull", "nullif", "iif", "typeof", "like", "glob"),
    *("date", "time", "datetime", "julianday", "strftime"),
    *_WINDOW_FUNCTIONS,
}
MAX_SELECTS = 8  # SELECT cores per statement; bounds non-recursive `x || x` CTE doubling
FLAT_SELECTS = 2  # the run() wrapper plus one SELECT core


class Database:
    def __init__(self, docs: list):
        # shortcut: one lock per database holds each query up to TIMEOUT_S, so concurrent
        # aggregate questions queue; upgrade to per-request connections if that bites.
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._tables = {}
        self._selects = 0  # SELECT authorizer callbacks for the statement being prepared
        for doc in docs:
            self._load(doc)
        self.description = self._describe()  # schema + samples for every SQL-writer prompt
        # Lock down only after loading: the loader itself needs CREATE/INSERT.
        self._conn.execute("PRAGMA query_only = ON")
        self._conn.set_authorizer(self._authorize)
        # Python 3.10 (EOL Oct 2026) has no setlimit: trade subqueries for a memory bound.
        self._max_selects = MAX_SELECTS if hasattr(self._conn, "setlimit") else FLAT_SELECTS
        if hasattr(self._conn, "setlimit"):
            self._conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_LENGTH)

    def prompt(self) -> str:
        """System prompt for the SQL writer, matching what this database will accept."""
        flat = self._max_selects == FLAT_SELECTS
        allowed = _ALLOWED_FUNCTIONS - _WINDOW_FUNCTIONS if flat else _ALLOWED_FUNCTIONS
        functions = f"- Allowed functions: {', '.join(sorted(allowed))}.\n"
        return SYSTEM_PROMPT + functions + (_FLAT_ONLY if flat else "") + _REPLY_FORMAT

    def _authorize(self, action, _arg1=None, name=None, *_):
        if action == sqlite3.SQLITE_SELECT:
            self._selects += 1
            if self._selects > self._max_selects:
                return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            ok = str(name).lower() in _ALLOWED_FUNCTIONS
            return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY

    def _load(self, doc) -> None:
        cfg = doc.config
        numeric = set(cfg.get("numeric_fields") or [])
        names = [cfg.get("id_field"), *(cfg.get("text_fields") or []), *numeric]
        names += [*(cfg.get("filter_fields") or []), *(cfg.get("display_fields") or [])]
        cols, seen = [], {"_id"}
        for n in names:
            if isinstance(n, str) and n.lower() not in seen:
                seen.add(n.lower())
                cols.append(n)
        types = ["TEXT"] + ["REAL" if c in numeric else "TEXT" for c in cols]
        self._tables[doc.slug] = list(zip(["_id", *cols], types, strict=True))
        ddl = ", ".join(f"{_q(c)} {t}" for c, t in self._tables[doc.slug])
        self._conn.execute(f"CREATE TABLE {_q(doc.slug)} ({ddl})")  # noqa: S608
        marks = ", ".join("?" * len(types))
        rows = []
        for rec in doc.records:
            row = [_text(rec.get("_id"))]
            for c, t in zip(cols, types[1:], strict=True):
                row.append(_number(rec.get(c)) if t == "REAL" else _text(rec.get(c)))
            rows.append(row)
        self._conn.executemany(f"INSERT INTO {_q(doc.slug)} VALUES ({marks})", rows)  # noqa: S608

    def run(self, sql: str) -> list:
        sql = sql.strip().removesuffix(";").strip()
        if len(sql) > MAX_SQL_CHARS:
            raise SQLError(f"query is longer than {MAX_SQL_CHARS} chars")
        with self._lock:
            deadline = time.monotonic() + TIMEOUT_S
            self._selects = 0
            try:
                self._conn.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
                # Own lines so a trailing comment cannot swallow ") LIMIT"; fetchmany
                # because an unclosed /* still can.
                cur = self._conn.execute(f"SELECT * FROM (\n{sql}\n) LIMIT {MAX_ROWS}")  # noqa: S608
                return [dict(r) for r in cur.fetchmany(MAX_ROWS)]
            except (sqlite3.Error, sqlite3.Warning) as e:  # 3.10 raises Warning on multi-statements
                raise SQLError(str(e)) from e
            finally:
                self._conn.set_progress_handler(None, 0)

    def _describe(self) -> str:
        parts = []
        for table, cols in self._tables.items():
            lines = [f"Table: {_q(table)}", "Columns:"]
            lines += [f"- {_q(c)} {t}" for c, t in cols]
            samples = self.run(f"SELECT * FROM {_q(table)} LIMIT {SAMPLE_ROWS}")  # noqa: S608
            samples = [
                {k: v[:200] if isinstance(v, str) else v for k, v in r.items()} for r in samples
            ]
            lines.append("Sample rows: " + json.dumps(samples, ensure_ascii=False))
            parts.append("\n".join(lines))
        return "\n\n".join(parts)


def query(llm, question: str, db: Database):
    """Generate and run SQL, retrying once with the error; None if both fail."""
    messages = [
        {"role": "user", "content": f"{db.description}\n\nQuestion: {question}"},
    ]
    for attempt in range(2):
        reply = llm.chat(db.prompt(), messages, json_mode=True)
        try:
            sql = json.loads(strip_code_fence(reply))["sql"]
            if not isinstance(sql, str):
                raise SQLError('"sql" must be a string')
            return sql, db.run(sql)
        except (ValueError, TypeError, KeyError, SQLError) as e:
            error = f"{type(e).__name__}: {e}"
        if attempt == 0:
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"That failed with {error}. Fix it."},
            ]
    return None
