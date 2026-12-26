"""Outbox Relay with atomic lease claim, expiry recovery, fencing, DLQ, and per-aggregate FIFO."""

from __future__ import annotations

import json
import time
from typing import Any

from .db import begin_immediate, get_connection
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
            with begin_immediate(conn):
                # Move expired IN_FLIGHT poison pills that already hit max_attempts to DEAD_LETTER
                conn.execute(
                    """
                    UPDATE outbox_events
                    SET status = 'DEAD_LETTER',
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        last_error = COALESCE(last_error, 'max_attempts_exceeded_on_lease_expiry'),
                        updated_at = ?
                    WHERE status = 'IN_FLIGHT'
                      AND lease_expires_at <= ?
                      AND attempts >= max_attempts
                    """,
                    (ts, ts),
                )

                # Strict per-aggregate FIFO head-of-line selection:
                # Only claim an event if no earlier sequence_no for the same aggregate_id
                # is still non-COMPLETED (PENDING, IN_FLIGHT, or DEAD_LETTER).
                rows = conn.execute(
                    """
                    SELECT e.*
                    FROM outbox_events e
                    WHERE (
                        (e.status = 'PENDING' AND e.attempts < e.max_attempts)
                        OR (e.status = 'IN_FLIGHT' AND e.lease_expires_at <= ? AND e.attempts < e.max_attempts)
                    )
                    AND NOT EXISTS (
                        SELECT 1
                        FROM outbox_events prev
                        WHERE prev.aggregate_id = e.aggregate_id
                          AND prev.sequence_no < e.sequence_no
                          AND prev.status != 'COMPLETED'
                    )
                    ORDER BY e.sequence_no ASC, e.created_at ASC, e.event_id ASC
                    """,
                    (ts,),
                ).fetchall()

                # At most one event per aggregate_id per batch
                selected: list[dict[str, Any]] = []
                seen_aggregates: set[str] = set()
                for row in rows:
                    agg = str(row["aggregate_id"])
                    if agg in seen_aggregates:
                        continue
                    seen_aggregates.add(agg)
                    selected.append(dict(row))
                    if len(selected) >= limit:
                        break

                checkpoint(
                    "outbox.after_select_before_claim",
                    worker_id=worker_id,
                    candidate_count=len(selected),
                )

                claimed: list[dict[str, Any]] = []
                for item in selected:
                    attempts = int(item["attempts"]) + 1
                    cur = conn.execute(
                        """
                        UPDATE outbox_events
                        SET status = 'IN_FLIGHT',
                            lease_owner = ?,
                            lease_expires_at = ?,
                            attempts = ?,
                            updated_at = ?
                        WHERE event_id = ?
                          AND (
                              status = 'PENDING'
                              OR (status = 'IN_FLIGHT' AND lease_expires_at <= ?)
                          )
                        """,
                        (worker_id, lease_until, attempts, ts, item["event_id"], ts),
                    )
                    if cur.rowcount == 1:
                        item["status"] = "IN_FLIGHT"
                        item["lease_owner"] = worker_id
                        item["lease_expires_at"] = lease_until
                        item["attempts"] = attempts
                        claimed.append(item)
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
            with begin_immediate(conn):
                cur = conn.execute(
                    """
                    UPDATE outbox_events
                    SET status = 'COMPLETED',
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        updated_at = ?
                    WHERE event_id = ?
                      AND status = 'IN_FLIGHT'
                      AND lease_owner = ?
                    """,
                    (ts, event_id, worker_id),
                )
                return cur.rowcount == 1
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
            with begin_immediate(conn):
                row = conn.execute(
                    "SELECT status, lease_owner, attempts, max_attempts FROM outbox_events WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
                if row is None or row["status"] != "IN_FLIGHT" or row["lease_owner"] != worker_id:
                    return "STALE_LEASE"

                if int(row["attempts"]) >= int(row["max_attempts"]):
                    conn.execute(
                        """
                        UPDATE outbox_events
                        SET status = 'DEAD_LETTER',
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            last_error = ?,
                            updated_at = ?
                        WHERE event_id = ?
                          AND status = 'IN_FLIGHT'
                          AND lease_owner = ?
                        """,
                        (error_msg, ts, event_id, worker_id),
                    )
                    return "DEAD_LETTER"

                conn.execute(
                    """
                    UPDATE outbox_events
                    SET status = 'PENDING',
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        last_error = ?,
                        updated_at = ?
                    WHERE event_id = ?
                      AND status = 'IN_FLIGHT'
                      AND lease_owner = ?
                    """,
                    (error_msg, ts, event_id, worker_id),
                )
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
