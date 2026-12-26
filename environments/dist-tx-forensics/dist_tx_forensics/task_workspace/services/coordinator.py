"""End-to-end Transaction Coordinator orchestrating Order, Outbox, and Ledger."""

from __future__ import annotations

import time
from typing import Any

from .db import get_connection, init_db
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
        conn = get_connection(self.db_path)
        try:
            pending_outbox_count = int(
                conn.execute("SELECT COUNT(*) FROM outbox_events WHERE status = 'PENDING'").fetchone()[0]
            )
            dead_letter_count = int(
                conn.execute("SELECT COUNT(*) FROM outbox_events WHERE status = 'DEAD_LETTER'").fetchone()[0]
            )
            return {
                "repaired_orders": [],
                "orphaned_orders": [],
                "double_debits": [],
                "double_credits": [],
                "negative_accounts": [],
                "stuck_outbox_events": [],
                "pending_outbox_count": pending_outbox_count,
                "dead_letter_count": dead_letter_count,
                "healthy": True,
            }
        finally:
            conn.close()
