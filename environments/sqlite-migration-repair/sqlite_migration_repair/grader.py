"""Runs a submitted migration on fresh in-memory SQLite databases, twice, and checks the destination table.

The SQL runs in-process on the host, so it is confined by SQLite itself: an authorizer allows reads, and inserts,
updates and deletes on the task's destination table only, so the schema, the source tables, `ATTACH` and
`load_extension` are all denied. A progress handler stops each run after about 100,000 virtual-machine steps, and
no value or row may exceed 1,000 bytes. Together they bound what one run can allocate; without the size limit,
one `randomblob()` call per row allocates gigabytes in a handful of steps. Neither is an operating-system memory
cap: parsing the script is not counted as steps, and the process itself has no memory limit.
"""

import re
import sqlite3
from collections import Counter
from contextlib import closing

from .fixtures import FIXTURES, make_fixture

READ = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_TRANSACTION,
    sqlite3.SQLITE_SAVEPOINT,
    sqlite3.SQLITE_RECURSIVE,
}
WRITE = {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE, sqlite3.SQLITE_UPDATE}
STEP_BUDGET = 100
"""Progress-handler calls per run, each after 1,000 virtual-machine instructions. The reference scripts need under
400 instructions for both runs together."""
MAX_VALUE_BYTES = 1000
"""Largest string, blob or row; the tasks' values are short identifiers and integers."""


def extract_sql(reply: str) -> str:
    """The reply as SQL, with one enclosing code fence removed. Nothing else is stripped or repaired."""
    fenced = re.fullmatch(r"```(?:sql|sqlite)?\s*\n(.*?)\n```", reply.strip(), re.I | re.S)
    return fenced.group(1) if fenced else reply.strip()


def apply_sql(db: sqlite3.Connection, target: str, sql: str) -> None:
    def authorize(action, name, field, database, trigger):
        if action in READ and not (action == sqlite3.SQLITE_FUNCTION and field == "load_extension"):
            return sqlite3.SQLITE_OK
        if action in WRITE and database == "main" and name == target:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    budget = iter(range(STEP_BUDGET))
    db.set_authorizer(authorize)
    db.set_progress_handler(lambda: int(next(budget, None) is None), 1000)
    try:
        db.executescript(sql)
        if db.in_transaction:
            raise sqlite3.OperationalError("Transaction left open")
    finally:
        db.set_progress_handler(None, 0)
        db.set_authorizer(None)


def check_state(db: sqlite3.Connection, target: str, expected: list[tuple]) -> dict:
    """The destination must hold exactly the expected rows, as a multiset, with no foreign-key violation."""
    actual = Counter(db.execute(f'SELECT * FROM "{target}"'))
    wanted = Counter(expected)
    missing, extra = wanted - actual, actual - wanted
    fk_errors = list(db.execute("PRAGMA foreign_key_check"))
    return {
        "ok": not (missing or extra or fk_errors),
        "missing": list(missing.elements()),
        "extra": list(extra.elements()),
        "fk_errors": fk_errors,
    }


def trial(task: str, spec: dict, fixture: str, sql: str) -> dict:
    """Apply `sql` to one fixture, then once more to the same database if the first run was correct."""
    initial, expected = make_fixture(task, fixture)
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(spec["schema"])
        for table, rows in initial.items():
            if rows:
                placeholders = ",".join("?" for _ in rows[0])
                db.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', rows)
        runs = []
        for _ in range(2):
            try:
                apply_sql(db, spec["target"], sql)
                result = check_state(db, spec["target"], expected)
            except sqlite3.Error as error:
                result = {"ok": False, "error": str(error)}
            runs.append(result)
            if not result["ok"]:
                break
    return {
        "fixture": fixture,
        "first_run": runs[0]["ok"],
        "both_runs": len(runs) == 2 and runs[1]["ok"],
        "runs": runs,
    }


def grade(task: str, spec: dict, sql: str) -> list[dict]:
    return [trial(task, spec, fixture, sql) for fixture in FIXTURES]
