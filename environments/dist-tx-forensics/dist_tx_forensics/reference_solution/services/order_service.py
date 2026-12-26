"""Order Service with atomic transactional outbox, strict idempotency, and monotonic state machine."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from typing import Any

from .db import begin_immediate, get_connection
from .fault_bus import checkpoint


class OrderNotFoundError(LookupError):
    """Raised when an order_id does not exist."""


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency_key is reused with mismatched parameters."""


class InvalidOrderError(ValueError):
    """Raised on invalid order parameters."""


class OrderService:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    @staticmethod
    def _validate_existing_idempotency(
        existing: sqlite3.Row,
        customer_id: str,
        amount_cents: int,
        currency: str,
    ) -> dict[str, Any]:
        if (
            existing["customer_id"] != customer_id
            or int(existing["amount_cents"]) != amount_cents
            or existing["currency"] != currency
        ):
            raise IdempotencyConflictError(
                f"idempotency_key '{existing['idempotency_key']}' already bound to different parameters"
            )
        return {
            "order_id": existing["order_id"],
            "idempotency_key": existing["idempotency_key"],
            "customer_id": existing["customer_id"],
            "amount_cents": int(existing["amount_cents"]),
            "currency": existing["currency"],
            "status": existing["status"],
            "version": int(existing["version"]),
            "deduplicated": True,
            "outbox_event_id": None,
        }

    def create_order(
        self,
        customer_id: str,
        amount_cents: int,
        idempotency_key: str,
        currency: str = "USD",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        if not customer_id or not isinstance(customer_id, str):
            raise InvalidOrderError("customer_id must be a non-empty string")
        if not idempotency_key or not isinstance(idempotency_key, str):
            raise InvalidOrderError("idempotency_key must be a non-empty string")
        if not isinstance(amount_cents, int) or isinstance(amount_cents, bool) or amount_cents <= 0:
            raise InvalidOrderError("amount_cents must be a positive integer")

        ts = time.time() if now_ts is None else float(now_ts)
        conn = get_connection(self.db_path)
        try:
            try:
                with begin_immediate(conn):
                    existing = conn.execute(
                        "SELECT * FROM orders WHERE idempotency_key = ? LIMIT 1",
                        (idempotency_key,),
                    ).fetchone()
                    if existing is not None:
                        return self._validate_existing_idempotency(existing, customer_id, amount_cents, currency)

                    checkpoint(
                        "order.after_idem_check_before_insert",
                        idempotency_key=idempotency_key,
                        customer_id=customer_id,
                        amount_cents=amount_cents,
                    )

                    order_id = f"ord-{uuid.uuid4().hex[:12]}"
                    conn.execute(
                        """
                        INSERT INTO orders (
                            order_id, idempotency_key, customer_id, amount_cents,
                            currency, status, version, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, 'PENDING', 1, ?, ?)
                        """,
                        (order_id, idempotency_key, customer_id, amount_cents, currency, ts, ts),
                    )

                    checkpoint(
                        "order.before_outbox_insert",
                        order_id=order_id,
                        customer_id=customer_id,
                        amount_cents=amount_cents,
                    )

                    event_id = f"evt-{uuid.uuid4().hex[:12]}"
                    payload = {
                        "order_id": order_id,
                        "customer_id": customer_id,
                        "amount_cents": amount_cents,
                        "currency": currency,
                        "idempotency_key": f"charge:{order_id}",
                    }
                    conn.execute(
                        """
                        INSERT INTO outbox_events (
                            event_id, aggregate_id, sequence_no, event_type, payload_json,
                            status, attempts, max_attempts, created_at, updated_at
                        ) VALUES (?, ?, 1, 'ORDER_CHARGE_REQUESTED', ?, 'PENDING', 0, 5, ?, ?)
                        """,
                        (event_id, order_id, json.dumps(payload, sort_keys=True), ts, ts),
                    )

                    return {
                        "order_id": order_id,
                        "idempotency_key": idempotency_key,
                        "customer_id": customer_id,
                        "amount_cents": amount_cents,
                        "currency": currency,
                        "status": "PENDING",
                        "version": 1,
                        "deduplicated": False,
                        "outbox_event_id": event_id,
                    }
            except sqlite3.IntegrityError:
                existing = conn.execute(
                    "SELECT * FROM orders WHERE idempotency_key = ? LIMIT 1",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    return self._validate_existing_idempotency(existing, customer_id, amount_cents, currency)
                raise
        finally:
            conn.close()

    def cancel_order(
        self,
        order_id: str,
        reason: str = "customer_request",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now_ts is None else float(now_ts)
        conn = get_connection(self.db_path)
        try:
            with begin_immediate(conn):
                row = conn.execute(
                    "SELECT * FROM orders WHERE order_id = ?",
                    (order_id,),
                ).fetchone()
                if row is None:
                    raise OrderNotFoundError(f"order not found: {order_id}")

                if row["status"] in ("CANCELLED", "REFUNDED"):
                    return {
                        "order_id": order_id,
                        "status": row["status"],
                        "version": int(row["version"]),
                        "deduplicated": True,
                        "outbox_event_id": None,
                    }

                new_version = int(row["version"]) + 1
                conn.execute(
                    "UPDATE orders SET status = 'CANCELLED', version = ?, updated_at = ? WHERE order_id = ?",
                    (new_version, ts, order_id),
                )

                checkpoint(
                    "order.before_cancel_outbox_insert",
                    order_id=order_id,
                    reason=reason,
                )

                max_seq_row = conn.execute(
                    "SELECT COALESCE(MAX(sequence_no), 0) AS max_seq FROM outbox_events WHERE aggregate_id = ?",
                    (order_id,),
                ).fetchone()
                next_seq = int(max_seq_row["max_seq"]) + 1

                event_id = f"evt-{uuid.uuid4().hex[:12]}"
                payload = {
                    "order_id": order_id,
                    "customer_id": row["customer_id"],
                    "amount_cents": int(row["amount_cents"]),
                    "currency": row["currency"],
                    "reason": reason,
                    "idempotency_key": f"refund:{order_id}",
                }
                conn.execute(
                    """
                    INSERT INTO outbox_events (
                        event_id, aggregate_id, sequence_no, event_type, payload_json,
                        status, attempts, max_attempts, created_at, updated_at
                    ) VALUES (?, ?, ?, 'ORDER_REFUND_REQUESTED', ?, 'PENDING', 0, 5, ?, ?)
                    """,
                    (event_id, order_id, next_seq, json.dumps(payload, sort_keys=True), ts, ts),
                )

                return {
                    "order_id": order_id,
                    "status": "CANCELLED",
                    "version": new_version,
                    "deduplicated": False,
                    "outbox_event_id": event_id,
                }
        finally:
            conn.close()

    def apply_ledger_outcome(
        self,
        order_id: str,
        event_type: str,
        ledger_result: dict[str, Any],
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now_ts is None else float(now_ts)
        outcome = str(ledger_result.get("status", ""))
        conn = get_connection(self.db_path)
        try:
            with begin_immediate(conn):
                row = conn.execute(
                    "SELECT * FROM orders WHERE order_id = ?",
                    (order_id,),
                ).fetchone()
                if row is None:
                    raise OrderNotFoundError(f"order not found: {order_id}")

                current = row["status"]
                target_status = current

                if event_type == "ORDER_CHARGE_REQUESTED":
                    if current == "PENDING":
                        if outcome == "APPLIED_DEBIT":
                            target_status = "CHARGED"
                        elif outcome == "REJECTED_INSUFFICIENT_FUNDS":
                            target_status = "CHARGE_FAILED"
                elif event_type == "ORDER_REFUND_REQUESTED":
                    if current == "CANCELLED" and outcome == "APPLIED_CREDIT":
                        target_status = "REFUNDED"

                changed = target_status != current
                new_version = int(row["version"]) + (1 if changed else 0)
                if changed:
                    conn.execute(
                        "UPDATE orders SET status = ?, version = ?, updated_at = ? WHERE order_id = ?",
                        (target_status, new_version, ts, order_id),
                    )

                return {
                    "order_id": order_id,
                    "status": target_status,
                    "version": new_version,
                    "changed": changed,
                }
        finally:
            conn.close()

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def list_orders(self) -> list[dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute("SELECT * FROM orders ORDER BY created_at ASC, order_id ASC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
