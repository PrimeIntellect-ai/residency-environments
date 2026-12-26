"""Outbox Relay polling outbox_events and delivering them to Ledger Service."""

from __future__ import annotations

import json
import time
from typing import Any

from .db import get_connection
from .fault_bus import TransientDeliveryError, checkpoint
from .ledger_service import LedgerService


class OutboxRelay:
    def __init__(self, db_path: str, ledger_service: LedgerService) -> None:
        self.db_path = db_path
        self.ledger_service = ledger_service

    def claim_batch(
        self,
        worker_id: str,
        limit: int = 10,
        now_ts: float | None = None,
        lease_ttl_sec: float = 30.0,
    ) -> list[dict[str, Any]]:
        ts = time.time() if now_ts is None else float(now_ts)
        lease_until = ts + float(lease_ttl_sec)
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT * FROM outbox_events
                WHERE status = 'PENDING'
                ORDER BY created_at DESC, event_id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            checkpoint(
                "outbox.after_select_before_claim",
                worker_id=worker_id,
                candidate_count=len(rows),
            )

            claimed: list[dict[str, Any]] = []
            for row in rows:
                attempts = int(row["attempts"]) + 1
                conn.execute(
                    """
                    UPDATE outbox_events
                    SET status = 'IN_FLIGHT',
                        lease_owner = ?,
                        lease_expires_at = ?,
                        attempts = ?,
                        updated_at = ?
                    WHERE event_id = ?
                    """,
                    (worker_id, lease_until, attempts, ts, row["event_id"]),
                )
                item = dict(row)
                item["status"] = "IN_FLIGHT"
                item["lease_owner"] = worker_id
                item["lease_expires_at"] = lease_until
                item["attempts"] = attempts
                claimed.append(item)
            conn.commit()
            return claimed
        finally:
            conn.close()

    def ack_event(
        self,
        event_id: str,
        worker_id: str,
        now_ts: float | None = None,
    ) -> bool:
        ts = time.time() if now_ts is None else float(now_ts)
        conn = get_connection(self.db_path)
        try:
            cur = conn.execute(
                """
                UPDATE outbox_events
                SET status = 'COMPLETED',
                    lease_owner = NULL,
                    lease_expires_at = NULL,
                    updated_at = ?
                WHERE event_id = ?
                """,
                (ts, event_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def nack_event(
        self,
        event_id: str,
        worker_id: str,
        error_msg: str,
        now_ts: float | None = None,
    ) -> str:
        ts = time.time() if now_ts is None else float(now_ts)
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                UPDATE outbox_events
                SET status = 'PENDING',
                    lease_owner = NULL,
                    lease_expires_at = NULL,
                    last_error = ?,
                    updated_at = ?
                WHERE event_id = ?
                """,
                (error_msg, ts, event_id),
            )
            conn.commit()
            return "REQUEUED"
        finally:
            conn.close()

    def process_batch(
        self,
        worker_id: str,
        limit: int = 10,
        now_ts: float | None = None,
        lease_ttl_sec: float = 30.0,
    ) -> list[dict[str, Any]]:
        ts = time.time() if now_ts is None else float(now_ts)
        claimed = self.claim_batch(
            worker_id=worker_id,
            limit=limit,
            now_ts=ts,
            lease_ttl_sec=lease_ttl_sec,
        )
        checkpoint("outbox.after_claim", worker_id=worker_id, count=len(claimed))

        results: list[dict[str, Any]] = []
        for ev in claimed:
            payload = json.loads(ev["payload_json"])
            try:
                checkpoint(
                    "outbox.before_ledger_dispatch",
                    worker_id=worker_id,
                    event_id=ev["event_id"],
                    event_type=ev["event_type"],
                    aggregate_id=ev["aggregate_id"],
                    sequence_no=int(ev["sequence_no"]),
                )
                ledger_result = self.ledger_service.apply_event(
                    event_id=ev["event_id"],
                    order_id=payload["order_id"],
                    account_id=payload["customer_id"],
                    event_type=ev["event_type"],
                    amount_cents=int(payload["amount_cents"]),
                    idempotency_key=payload["idempotency_key"],
                    now_ts=ts,
                )
            except TransientDeliveryError as exc:
                state = self.nack_event(ev["event_id"], worker_id, str(exc), now_ts=ts)
                results.append(
                    {
                        "event_id": ev["event_id"],
                        "aggregate_id": ev["aggregate_id"],
                        "event_type": ev["event_type"],
                        "sequence_no": int(ev["sequence_no"]),
                        "acked": False,
                        "nack_state": state,
                        "error": str(exc),
                        "ledger_result": None,
                    }
                )
                continue

            checkpoint(
                "outbox.after_ledger_apply_before_ack",
                worker_id=worker_id,
                event_id=ev["event_id"],
                aggregate_id=ev["aggregate_id"],
            )
            acked = self.ack_event(ev["event_id"], worker_id, now_ts=ts)
            results.append(
                {
                    "event_id": ev["event_id"],
                    "aggregate_id": ev["aggregate_id"],
                    "event_type": ev["event_type"],
                    "sequence_no": int(ev["sequence_no"]),
                    "acked": acked,
                    "ledger_result": ledger_result,
                }
            )
        return results

    def list_events(self, aggregate_id: str | None = None) -> list[dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            if aggregate_id is None:
                rows = conn.execute(
                    "SELECT * FROM outbox_events ORDER BY created_at ASC, sequence_no ASC, event_id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM outbox_events WHERE aggregate_id = ? ORDER BY sequence_no ASC, event_id ASC",
                    (aggregate_id,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
