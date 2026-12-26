"""Ledger Service handling account balances, debits, and refunds."""

from __future__ import annotations

import time
import uuid
from typing import Any

from .db import get_connection
from .fault_bus import checkpoint


class AccountNotFoundError(LookupError):
    """Raised when a ledger account does not exist."""


class InvalidAmountError(ValueError):
    """Raised when an amount is invalid."""


class LedgerService:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def create_account(
        self,
        account_id: str,
        initial_balance_cents: int,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        if (
            not isinstance(initial_balance_cents, int)
            or isinstance(initial_balance_cents, bool)
            or initial_balance_cents < 0
        ):
            raise InvalidAmountError("initial_balance_cents must be a non-negative integer")
        ts = time.time() if now_ts is None else float(now_ts)
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO ledger_accounts (account_id, balance_cents, version, updated_at)
                VALUES (?, ?, 0, ?)
                """,
                (account_id, initial_balance_cents, ts),
            )
            conn.commit()
            return {
                "account_id": account_id,
                "balance_cents": initial_balance_cents,
                "version": 0,
            }
        finally:
            conn.close()

    def get_balance(self, account_id: str) -> int:
        acct = self.get_account(account_id)
        if acct is None:
            raise AccountNotFoundError(f"account not found: {account_id}")
        return int(acct["balance_cents"])

    def get_account(self, account_id: str) -> dict[str, Any] | None:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(
                "SELECT * FROM ledger_accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def apply_event(
        self,
        event_id: str,
        order_id: str,
        account_id: str,
        event_type: str,
        amount_cents: int,
        idempotency_key: str,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(amount_cents, int) or isinstance(amount_cents, bool) or amount_cents <= 0:
            raise InvalidAmountError("amount_cents must be a positive integer")
        ts = time.time() if now_ts is None else float(now_ts)
        conn = get_connection(self.db_path)
        try:
            acct = conn.execute(
                "SELECT * FROM ledger_accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            if acct is None:
                raise AccountNotFoundError(f"account not found: {account_id}")

            current_balance = int(acct["balance_cents"])

            if event_type == "ORDER_CHARGE_REQUESTED":
                if current_balance < amount_cents:
                    result = {
                        "event_id": event_id,
                        "order_id": order_id,
                        "account_id": account_id,
                        "status": "REJECTED_INSUFFICIENT_FUNDS",
                        "duplicate": False,
                        "balance_cents": current_balance,
                        "entry_id": None,
                    }
                    return result

                checkpoint(
                    "ledger.after_balance_check_before_debit",
                    event_id=event_id,
                    order_id=order_id,
                    account_id=account_id,
                    amount_cents=amount_cents,
                )

                new_balance = current_balance - amount_cents
                entry_id = f"led-{uuid.uuid4().hex[:12]}"
                conn.execute(
                    "UPDATE ledger_accounts SET balance_cents = ?, version = version + 1, updated_at = ? WHERE account_id = ?",
                    (new_balance, ts, account_id),
                )
                conn.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, idempotency_key, order_id, account_id,
                        event_id, entry_type, amount_cents, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'DEBIT', ?, ?)
                    """,
                    (entry_id, idempotency_key, order_id, account_id, event_id, amount_cents, ts),
                )
                conn.commit()
                return {
                    "event_id": event_id,
                    "order_id": order_id,
                    "account_id": account_id,
                    "status": "APPLIED_DEBIT",
                    "duplicate": False,
                    "balance_cents": new_balance,
                    "entry_id": entry_id,
                }

            if event_type == "ORDER_REFUND_REQUESTED":
                new_balance = current_balance + amount_cents
                entry_id = f"led-{uuid.uuid4().hex[:12]}"
                conn.execute(
                    "UPDATE ledger_accounts SET balance_cents = ?, version = version + 1, updated_at = ? WHERE account_id = ?",
                    (new_balance, ts, account_id),
                )
                conn.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, idempotency_key, order_id, account_id,
                        event_id, entry_type, amount_cents, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'CREDIT', ?, ?)
                    """,
                    (entry_id, idempotency_key, order_id, account_id, event_id, amount_cents, ts),
                )
                conn.commit()
                return {
                    "event_id": event_id,
                    "order_id": order_id,
                    "account_id": account_id,
                    "status": "APPLIED_CREDIT",
                    "duplicate": False,
                    "balance_cents": new_balance,
                    "entry_id": entry_id,
                }

            raise ValueError(f"unsupported event_type: {event_type}")
        finally:
            conn.close()

    def list_entries(self, order_id: str | None = None) -> list[dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            if order_id is None:
                rows = conn.execute("SELECT * FROM ledger_entries ORDER BY created_at ASC, entry_id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ledger_entries WHERE order_id = ? ORDER BY created_at ASC, entry_id ASC",
                    (order_id,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
