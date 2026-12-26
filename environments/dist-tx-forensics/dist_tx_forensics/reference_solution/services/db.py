"""SQLite WAL connection helper, atomic BEGIN IMMEDIATE context, and schema bootstrap."""

from __future__ import annotations

import contextlib
import sqlite3
import time
from typing import Iterator


def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(
        db_path,
        timeout=15.0,
        isolation_level=None,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=10000;")
    return conn


@contextlib.contextmanager
def begin_immediate(conn: sqlite3.Connection, max_retries: int = 40) -> Iterator[sqlite3.Connection]:
    """Acquire an atomic SQLite write transaction with bounded lock-retry backoff."""
    acquired = False
    for attempt in range(max_retries):
        try:
            conn.execute("BEGIN IMMEDIATE;")
            acquired = True
            break
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt + 1 < max_retries:
                time.sleep(min(0.02, 0.001 * (attempt + 1)))
                continue
            raise
    if not acquired:
        raise sqlite3.OperationalError("failed to acquire BEGIN IMMEDIATE lock")
    try:
        yield conn
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    else:
        if conn.in_transaction:
            conn.execute("COMMIT;")


def init_db(db_path: str) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        with begin_immediate(conn):
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    idempotency_key TEXT,
                    customer_id TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'USD',
                    status TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_idempotency_key
                ON orders(idempotency_key)
                WHERE idempotency_key IS NOT NULL
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outbox_events (
                    event_id TEXT PRIMARY KEY,
                    aggregate_id TEXT NOT NULL,
                    sequence_no INTEGER NOT NULL DEFAULT 1,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    lease_owner TEXT,
                    lease_expires_at REAL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 5,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_error TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_outbox_agg_seq
                ON outbox_events(aggregate_id, sequence_no)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_outbox_status_lease
                ON outbox_events(status, lease_expires_at, sequence_no, created_at)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ledger_accounts (
                    account_id TEXT PRIMARY KEY,
                    balance_cents INTEGER NOT NULL,
                    version INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ledger_entries (
                    entry_id TEXT PRIMARY KEY,
                    idempotency_key TEXT,
                    order_id TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    entry_type TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_ledger_entries_idempotency_key
                ON ledger_entries(idempotency_key)
                WHERE idempotency_key IS NOT NULL
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ledger_entries_order_type
                ON ledger_entries(order_id, entry_type)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processed_events (
                    event_id TEXT PRIMARY KEY,
                    consumer TEXT NOT NULL,
                    applied_at REAL NOT NULL,
                    result_json TEXT NOT NULL
                )
                """
            )
    finally:
        conn.close()
