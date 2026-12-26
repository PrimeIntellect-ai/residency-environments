"""Minimal public happy-path smoke tests for `dist-tx-forensics`.

Note: Passing these smoke tests only confirms basic non-fault API behavior.
Hidden grading exercises concurrency races, crash injection, lease recovery,
per-aggregate outbox ordering, state reconciliation, and randomized chaos.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from services.coordinator import TransactionCoordinator
from services.fault_bus import FAULT_BUS


def _fast_temp_dir() -> tempfile.TemporaryDirectory[str]:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return tempfile.TemporaryDirectory(prefix="dist_tx_smoke_", dir=str(shm))
    return tempfile.TemporaryDirectory(prefix="dist_tx_smoke_")


class SmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        FAULT_BUS.reset()
        self.tmp = _fast_temp_dir()
        self.db_path = str(Path(self.tmp.name) / "smoke.db")
        self.coord = TransactionCoordinator(self.db_path)

    def tearDown(self) -> None:
        FAULT_BUS.reset()
        self.tmp.cleanup()

    def test_happy_path_checkout_and_relay(self) -> None:
        self.coord.create_account("acct-smoke-1", 10_000, now_ts=1000.0)
        order = self.coord.checkout(
            customer_id="acct-smoke-1",
            amount_cents=2_500,
            idempotency_key="idem-smoke-1",
            now_ts=1001.0,
        )
        self.assertEqual(order["status"], "PENDING")
        self.assertFalse(order["deduplicated"])

        processed = self.coord.run_relay_cycle(worker_id="smoke-w1", now_ts=1002.0)
        self.assertEqual(len(processed), 1)
        self.assertEqual(processed[0]["ledger_result"]["status"], "APPLIED_DEBIT")
        self.assertEqual(self.coord.ledger.get_balance("acct-smoke-1"), 7_500)

        saved = self.coord.orders.get_order(order["order_id"])
        self.assertIsNotNone(saved)
        self.assertEqual(saved["status"], "CHARGED")

    def test_happy_path_sequential_cancel_and_refund(self) -> None:
        self.coord.create_account("acct-smoke-2", 5_000, now_ts=2000.0)
        order = self.coord.checkout(
            customer_id="acct-smoke-2",
            amount_cents=1_500,
            idempotency_key="idem-smoke-2",
            now_ts=2001.0,
        )
        self.coord.run_relay_cycle(worker_id="smoke-w1", now_ts=2002.0)
        self.assertEqual(self.coord.ledger.get_balance("acct-smoke-2"), 3_500)

        self.coord.cancel(order["order_id"], reason="buyer_changed_mind", now_ts=2003.0)
        processed = self.coord.run_relay_cycle(worker_id="smoke-w1", now_ts=2004.0)
        self.assertEqual(len(processed), 1)
        self.assertEqual(processed[0]["ledger_result"]["status"], "APPLIED_CREDIT")
        self.assertEqual(self.coord.ledger.get_balance("acct-smoke-2"), 5_000)

        saved = self.coord.orders.get_order(order["order_id"])
        self.assertEqual(saved["status"], "REFUNDED")


if __name__ == "__main__":
    unittest.main()
