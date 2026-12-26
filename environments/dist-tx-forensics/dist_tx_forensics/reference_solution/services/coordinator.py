"""End-to-end Transaction Coordinator with crash-safe order reconciliation."""

from __future__ import annotations

import json
import time
from typing import Any

from .db import begin_immediate, get_connection, init_db
from .fault_bus import checkpoint
from .ledger_service import LedgerService
from .order_service import OrderService
from .outbox_relay import OutboxRelay


class TransactionCoordinator:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        init_db(db_path)
        self.orders = OrderService(db_path)
        self.ledger = LedgerService(db_path)
        self.relay = OutboxRelay(db_path, self.ledger)

    def create_account(
        self,
        account_id: str,
        initial_balance_cents: int,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        return self.ledger.create_account(account_id, initial_balance_cents, now_ts=now_ts)

    def checkout(
        self,
        customer_id: str,
        amount_cents: int,
        idempotency_key: str,
        currency: str = "USD",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        return self.orders.create_order(
            customer_id=customer_id,
            amount_cents=amount_cents,
            idempotency_key=idempotency_key,
            currency=currency,
            now_ts=now_ts,
        )

    def cancel(
        self,
        order_id: str,
        reason: str = "customer_request",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        return self.orders.cancel_order(order_id=order_id, reason=reason, now_ts=now_ts)

    def run_relay_cycle(
        self,
        worker_id: str = "relay-1",
        limit: int = 10,
        now_ts: float | None = None,
        lease_ttl_sec: float = 30.0,
    ) -> list[dict[str, Any]]:
        ts = time.time() if now_ts is None else float(now_ts)
        processed = self.relay.process_batch(
            worker_id=worker_id,
            limit=limit,
            now_ts=ts,
            lease_ttl_sec=lease_ttl_sec,
        )
        for item in processed:
            if item.get("ledger_result") is not None:
                checkpoint(
                    "coordinator.after_relay_before_order_sync",
                    worker_id=worker_id,
                    event_id=item["event_id"],
                    order_id=item["aggregate_id"],
                )
                sync_res = self.orders.apply_ledger_outcome(
                    order_id=item["aggregate_id"],
                    event_type=item["event_type"],
                    ledger_result=item["ledger_result"],
                    now_ts=ts,
                )
                item["order_sync"] = sync_res
        return processed

    def reconcile(self, now_ts: float | None = None) -> dict[str, Any]:
        ts = time.time() if now_ts is None else float(now_ts)
        conn = get_connection(self.db_path)
        try:
            with begin_immediate(conn):
                repaired_orders: list[str] = []

                order_rows = conn.execute(
                    "SELECT order_id, status, version FROM orders ORDER BY order_id ASC"
                ).fetchall()

                # Index ledger entries by order_id
                debit_counts: dict[str, int] = {}
                credit_counts: dict[str, int] = {}
                for row in conn.execute(
                    "SELECT order_id, entry_type, COUNT(*) AS cnt FROM ledger_entries GROUP BY order_id, entry_type"
                ).fetchall():
                    oid = str(row["order_id"])
                    if row["entry_type"] == "DEBIT":
                        debit_counts[oid] = int(row["cnt"])
                    elif row["entry_type"] == "CREDIT":
                        credit_counts[oid] = int(row["cnt"])

                # Index processed charge rejections by order_id
                rejected_orders: set[str] = set()
                for row in conn.execute(
                    """
                    SELECT e.aggregate_id, p.result_json
                    FROM outbox_events e
                    JOIN processed_events p ON p.event_id = e.event_id
                    WHERE e.event_type = 'ORDER_CHARGE_REQUESTED'
                    """
                ).fetchall():
                    parsed = json.loads(row["result_json"])
                    if parsed.get("status") == "REJECTED_INSUFFICIENT_FUNDS":
                        rejected_orders.add(str(row["aggregate_id"]))

                # Repair drifted order statuses monotonically from authoritative ledger/processed state
                for o in order_rows:
                    oid = str(o["order_id"])
                    cur_status = str(o["status"])
                    has_debit = debit_counts.get(oid, 0) > 0
                    has_credit = credit_counts.get(oid, 0) > 0
                    new_status = cur_status

                    if cur_status == "PENDING":
                        if has_debit and has_credit:
                            new_status = "REFUNDED"
                        elif has_debit:
                            new_status = "CHARGED"
                        elif oid in rejected_orders:
                            new_status = "CHARGE_FAILED"
                    elif cur_status == "CANCELLED":
                        if has_debit and has_credit:
                            new_status = "REFUNDED"
                    elif cur_status == "CHARGED":
                        if has_debit and has_credit:
                            new_status = "REFUNDED"

                    if new_status != cur_status:
                        conn.execute(
                            "UPDATE orders SET status = ?, version = version + 1, updated_at = ? WHERE order_id = ?",
                            (new_status, ts, oid),
                        )
                        repaired_orders.append(oid)

                orphaned_orders = sorted(
                    str(r["order_id"])
                    for r in conn.execute(
                        """
                        SELECT o.order_id
                        FROM orders o
                        LEFT JOIN outbox_events e ON e.aggregate_id = o.order_id
                        WHERE e.event_id IS NULL
                        """
                    ).fetchall()
                )
                double_debits = sorted(oid for oid, cnt in debit_counts.items() if cnt > 1)
                double_credits = sorted(oid for oid, cnt in credit_counts.items() if cnt > 1)
                negative_accounts = sorted(
                    str(r["account_id"])
                    for r in conn.execute("SELECT account_id FROM ledger_accounts WHERE balance_cents < 0").fetchall()
                )
                stuck_outbox_events = sorted(
                    str(r["event_id"])
                    for r in conn.execute(
                        """
                        SELECT event_id
                        FROM outbox_events
                        WHERE status = 'IN_FLIGHT' AND lease_expires_at <= ?
                        """,
                        (ts,),
                    ).fetchall()
                )
                pending_outbox_count = int(
                    conn.execute("SELECT COUNT(*) FROM outbox_events WHERE status = 'PENDING'").fetchone()[0]
                )
                dead_letter_count = int(
                    conn.execute("SELECT COUNT(*) FROM outbox_events WHERE status = 'DEAD_LETTER'").fetchone()[0]
                )

                healthy = not (
                    orphaned_orders or double_debits or double_credits or negative_accounts or stuck_outbox_events
                )

                return {
                    "repaired_orders": sorted(repaired_orders),
                    "orphaned_orders": orphaned_orders,
                    "double_debits": double_debits,
                    "double_credits": double_credits,
                    "negative_accounts": negative_accounts,
                    "stuck_outbox_events": stuck_outbox_events,
                    "pending_outbox_count": pending_outbox_count,
                    "dead_letter_count": dead_letter_count,
                    "healthy": healthy,
                }
        finally:
            conn.close()
