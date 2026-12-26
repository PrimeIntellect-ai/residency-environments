"""Hidden Chaos Fault-Injection Scenarios & Parent-Side SQLite Invariant Oracle.

Evaluates candidate microservices purely from:
1. Pure-JSON scenario outputs returned over the isolated IPC pipe FD, AND
2. Direct read-only SQLite database inspection from the trusted parent process.
"""

from __future__ import annotations

import hashlib
import random
import sqlite3
from pathlib import Path
from typing import Any

REQUIRED_CHECKPOINTS = (
    "order.after_idem_check_before_insert",
    "order.before_outbox_insert",
    "order.before_cancel_outbox_insert",
    "ledger.after_balance_check_before_debit",
    "outbox.after_select_before_claim",
    "outbox.after_claim",
    "outbox.before_ledger_dispatch",
    "outbox.after_ledger_apply_before_ack",
    "coordinator.after_relay_before_order_sync",
)


def _derive_seed(run_nonce: str, tag: str) -> int:
    digest = hashlib.sha256(f"{run_nonce}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_scenario_specs(run_nonce: str) -> list[dict[str, Any]]:
    """Build deterministic + per-run randomized chaos test specifications."""
    specs: list[dict[str, Any]] = [
        {"scenario_id": "S01_split_tx_crash_rollback", "kind": "S01"},
        {"scenario_id": "S02_concurrent_idempotency_and_conflict", "kind": "S02"},
        {"scenario_id": "S03_concurrent_overdraft_and_conservation", "kind": "S03"},
        {"scenario_id": "S04_crash_after_ledger_before_ack_idempotency", "kind": "S04"},
        {"scenario_id": "S05_stuck_lease_recovery_and_concurrent_claim", "kind": "S05"},
        {"scenario_id": "S06_poison_pill_dlq_and_nack_fencing", "kind": "S06"},
        {"scenario_id": "S07_per_aggregate_fifo_cancel_before_charge", "kind": "S07"},
        {"scenario_id": "S08_stale_callback_and_crash_reconciliation", "kind": "S08"},
        {"scenario_id": "S09_cancel_crash_atomicity", "kind": "S09"},
    ]

    # S10: Randomized multi-account chaos storm
    rng1 = random.Random(_derive_seed(run_nonce, "storm1"))
    accts1 = {f"acct-r1-{i}": rng1.randint(6000, 18000) for i in range(4)}
    orders1 = []
    for i in range(10):
        cust = rng1.choice(list(accts1.keys()))
        amt = rng1.choice([1500, 2500, 4000, 5500, 7500])
        orders1.append(
            {
                "idem_key": f"idem-r1-{i}-{run_nonce[:6]}",
                "customer_id": cust,
                "amount_cents": amt,
                "duplicate_threads": rng1.choice([1, 2, 3]),
                "cancel_early": rng1.random() < 0.4,
            }
        )
    specs.append(
        {
            "scenario_id": "S10_randomized_chaos_storm_1",
            "kind": "S10_CHAOS",
            "seed": _derive_seed(run_nonce, "storm1"),
            "accounts": accts1,
            "orders": orders1,
            "inject_crashes": True,
            "inject_transients": 2,
            "poison_count": 0,
        }
    )

    # S11: High-contention single hot account overdraft + cancel storm
    rng2 = random.Random(_derive_seed(run_nonce, "storm2"))
    hot_bal = rng2.randint(7000, 11000)
    accts2 = {"acct-hot": hot_bal, "acct-side": rng2.randint(5000, 9000)}
    orders2 = []
    for i in range(8):
        cust = "acct-hot" if i < 6 else "acct-side"
        amt = rng2.choice([3000, 4500, 5000, 6000])
        orders2.append(
            {
                "idem_key": f"idem-r2-{i}-{run_nonce[:6]}",
                "customer_id": cust,
                "amount_cents": amt,
                "duplicate_threads": 2 if i % 2 == 0 else 1,
                "cancel_early": i in (1, 4, 6),
            }
        )
    specs.append(
        {
            "scenario_id": "S11_randomized_hot_account_contention",
            "kind": "S10_CHAOS",
            "seed": _derive_seed(run_nonce, "storm2"),
            "accounts": accts2,
            "orders": orders2,
            "inject_crashes": True,
            "inject_transients": 1,
            "poison_count": 0,
        }
    )

    # S12: Randomized ordering + poison-pill DLQ head-of-line isolation
    rng3 = random.Random(_derive_seed(run_nonce, "storm3"))
    accts3 = {f"acct-r3-{i}": rng3.randint(9000, 15000) for i in range(3)}
    orders3 = []
    for i in range(6):
        cust = list(accts3.keys())[i % 3]
        amt = rng3.choice([2000, 3500, 4000])
        orders3.append(
            {
                "idem_key": f"idem-r3-{i}-{run_nonce[:6]}",
                "customer_id": cust,
                "amount_cents": amt,
                "duplicate_threads": 1,
                "cancel_early": True if i in (0, 2, 4) else False,
            }
        )
    specs.append(
        {
            "scenario_id": "S12_randomized_dlq_head_of_line_isolation",
            "kind": "S12_DLQ_HOL",
            "seed": _derive_seed(run_nonce, "storm3"),
            "accounts": accts3,
            "orders": orders3,
            "poison_index": 0,
        }
    )

    return specs


def _open_ro_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _check_financial_invariants(
    conn: sqlite3.Connection,
    initial_balances: dict[str, int],
    allow_dead_letter: bool = False,
) -> list[str]:
    """Verify strict financial conservation & outbox/order invariants directly from SQLite."""
    errors: list[str] = []

    # 1. Account non-negativity & exact balance conservation
    accts = {
        r["account_id"]: int(r["balance_cents"])
        for r in conn.execute("SELECT account_id, balance_cents FROM ledger_accounts").fetchall()
    }
    for acct_id, init_bal in initial_balances.items():
        if acct_id not in accts:
            errors.append(f"missing account {acct_id}")
            continue
        cur_bal = accts[acct_id]
        if cur_bal < 0:
            errors.append(f"negative balance on {acct_id}: {cur_bal}")
        debit_sum = int(
            conn.execute(
                "SELECT COALESCE(SUM(amount_cents), 0) FROM ledger_entries WHERE account_id = ? AND entry_type = 'DEBIT'",
                (acct_id,),
            ).fetchone()[0]
        )
        credit_sum = int(
            conn.execute(
                "SELECT COALESCE(SUM(amount_cents), 0) FROM ledger_entries WHERE account_id = ? AND entry_type = 'CREDIT'",
                (acct_id,),
            ).fetchone()[0]
        )
        expected_bal = init_bal - debit_sum + credit_sum
        if cur_bal != expected_bal:
            errors.append(
                f"conservation violation on {acct_id}: balance={cur_bal} != init({init_bal})-debit({debit_sum})+credit({credit_sum})={expected_bal}"
            )

    # 2. Per-order debit/credit multiplicity and no credit-without-debit
    orders = {r["order_id"]: dict(r) for r in conn.execute("SELECT * FROM orders").fetchall()}
    for oid, o in orders.items():
        debits = conn.execute(
            "SELECT * FROM ledger_entries WHERE order_id = ? AND entry_type = 'DEBIT'",
            (oid,),
        ).fetchall()
        credits = conn.execute(
            "SELECT * FROM ledger_entries WHERE order_id = ? AND entry_type = 'CREDIT'",
            (oid,),
        ).fetchall()
        if len(debits) > 1:
            errors.append(f"double debit on {oid}: count={len(debits)}")
        if len(credits) > 1:
            errors.append(f"double credit on {oid}: count={len(credits)}")
        if len(credits) > 0 and len(debits) == 0:
            errors.append(f"credit without prior debit on {oid}")

        # Outbox presence & monotonic sequence_no
        evs = conn.execute(
            "SELECT * FROM outbox_events WHERE aggregate_id = ? ORDER BY sequence_no ASC",
            (oid,),
        ).fetchall()
        if len(evs) == 0:
            errors.append(f"orphaned order with zero outbox events: {oid}")
        seqs = [int(e["sequence_no"]) for e in evs]
        if seqs != list(range(1, len(seqs) + 1)):
            errors.append(f"non-contiguous sequence_no on {oid}: {seqs}")

        # Authoritative status alignment (for completed aggregates)
        all_completed = all(e["status"] == "COMPLETED" for e in evs)
        if all_completed:
            if len(debits) == 1 and len(credits) == 1:
                if o["status"] != "REFUNDED":
                    errors.append(f"order {oid} debited+credited but status={o['status']} != REFUNDED")
            elif len(debits) == 1 and len(credits) == 0:
                if o["status"] != "CHARGED":
                    errors.append(f"order {oid} debited-only (all outbox done) but status={o['status']} != CHARGED")
            elif len(debits) == 0 and len(credits) == 0:
                if o["status"] not in ("CHARGE_FAILED", "CANCELLED"):
                    errors.append(f"order {oid} uncharged (all outbox done) has invalid status={o['status']}")

    # 3. No stuck non-terminal outbox events when dead letters aren't expected
    if not allow_dead_letter:
        bad_evs = conn.execute("SELECT event_id, status FROM outbox_events WHERE status != 'COMPLETED'").fetchall()
        if bad_evs:
            errors.append(f"non-completed outbox events remain: {[dict(r) for r in bad_evs[:5]]}")

    return errors


def evaluate_scenario(
    spec: dict[str, Any],
    worker_output: dict[str, Any],
    db_path: Path,
) -> tuple[bool, str]:
    """Evaluate a single scenario in the trusted parent process."""
    sid = spec["scenario_id"]
    kind = spec["kind"]

    if not db_path.exists():
        return False, f"missing sqlite db for {sid}"

    conn = _open_ro_db(db_path)
    try:
        if kind == "S01":
            if worker_output.get("crash_raised") is not True:
                return False, "SimulatedCrashError did not propagate on order.before_outbox_insert"
            if worker_output.get("orders_after_crash") != 0 or worker_output.get("outbox_after_crash") != 0:
                return False, (
                    f"split-tx rollback failed: orders_after_crash={worker_output.get('orders_after_crash')}, "
                    f"outbox_after_crash={worker_output.get('outbox_after_crash')}"
                )
            orders = conn.execute("SELECT * FROM orders").fetchall()
            outbox = conn.execute("SELECT * FROM outbox_events").fetchall()
            if len(orders) != 1 or len(outbox) != 1:
                return False, f"retry after crash expected 1 order & 1 outbox, got {len(orders)} / {len(outbox)}"
            inv = _check_financial_invariants(conn, {"acct-s01": 10000})
            if inv:
                return False, "; ".join(inv)
            return True, "PASS"

        if kind == "S02":
            if worker_output.get("conflict_raised") is not True:
                return False, "IdempotencyConflictError not raised on mismatched parameters"
            if worker_output.get("customer_conflict_raised") is not True:
                return False, "IdempotencyConflictError not raised on mismatched customer_id"
            unique_ids = worker_output.get("unique_order_ids", [])
            if len(unique_ids) != 1:
                return False, f"concurrent idempotency race created {len(unique_ids)} orders"
            if worker_output.get("fresh_count") != 1 or worker_output.get("dedup_count") != 5:
                return False, (
                    f"expected 1 fresh + 5 dedup, got fresh={worker_output.get('fresh_count')} "
                    f"dedup={worker_output.get('dedup_count')}"
                )
            db_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            if db_orders != 1:
                return False, f"SQLite contains {db_orders} orders instead of 1"
            inv = _check_financial_invariants(conn, {"acct-s02": 10000})
            if inv:
                return False, "; ".join(inv)
            return True, "PASS"

        if kind == "S03":
            applied = worker_output.get("applied_count")
            rejected = worker_output.get("rejected_count")
            if applied != 1 or rejected != 4:
                return False, f"concurrent overdraft race: applied={applied}, rejected={rejected} (expected 1 / 4)"
            bal = int(
                conn.execute("SELECT balance_cents FROM ledger_accounts WHERE account_id = 'acct-s03'").fetchone()[0]
            )
            debit_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM ledger_entries WHERE account_id = 'acct-s03' AND entry_type = 'DEBIT'"
                ).fetchone()[0]
            )
            if bal != 4000 or debit_cnt != 1:
                return False, f"SQLite conservation failed: balance={bal}, debit_cnt={debit_cnt} (expected 4000 / 1)"
            return True, "PASS"

        if kind == "S04":
            if worker_output.get("crash_raised") is not True:
                return False, "crash before ACK did not fire"
            if worker_output.get("pre_expiry_claimed") != 0:
                return False, f"reclaimed active lease before expiry: {worker_output.get('pre_expiry_claimed')}"
            if worker_output.get("reclaimed_count") != 1:
                return False, f"failed to reclaim expired lease: {worker_output.get('reclaimed_count')}"
            if worker_output.get("retry_duplicate") is not True:
                return False, "ledger replay after crash-before-ack did not return duplicate=True"
            if worker_output.get("stale_ack_result") is not False:
                return False, "stale worker ack_event succeeded (missing lease-owner fencing!)"
            bal = int(
                conn.execute("SELECT balance_cents FROM ledger_accounts WHERE account_id = 'acct-s04'").fetchone()[0]
            )
            if bal != 5500:
                return False, f"double-charge detected: balance={bal} != 5500"
            inv = _check_financial_invariants(conn, {"acct-s04": 10000})
            if inv:
                return False, "; ".join(inv)
            return True, "PASS"

        if kind == "S05":
            if worker_output.get("crash_raised") is not True:
                return False, "crash after claim did not fire"
            if worker_output.get("duplicate_concurrent_claims") != 0:
                return (
                    False,
                    f"concurrent relay workers double-claimed {worker_output.get('duplicate_concurrent_claims')} events",
                )
            if worker_output.get("total_unique_claimed") != 3:
                return False, f"expected 3 unique claimed events, got {worker_output.get('total_unique_claimed')}"
            inv = _check_financial_invariants(conn, {"acct-s05": 20000})
            if inv:
                return False, "; ".join(inv)
            return True, "PASS"

        if kind == "S06":
            nack_states = worker_output.get("nack_states", [])
            if nack_states != ["REQUEUED", "REQUEUED", "REQUEUED", "REQUEUED", "DEAD_LETTER"]:
                return False, f"unexpected nack_states progression: {nack_states}"
            if worker_output.get("post_dlq_claimed") != 0:
                return False, f"DEAD_LETTER event was re-claimed: {worker_output.get('post_dlq_claimed')}"
            if worker_output.get("stale_nack_state") != "STALE_LEASE":
                return False, f"stale worker nack did not return STALE_LEASE: {worker_output.get('stale_nack_state')}"
            ev = conn.execute("SELECT status, attempts FROM outbox_events").fetchone()
            if ev["status"] != "DEAD_LETTER" or int(ev["attempts"]) != 5:
                return False, f"SQLite DLQ mismatch: status={ev['status']}, attempts={ev['attempts']}"
            return True, "PASS"

        if kind == "S07":
            if worker_output.get("dup_cancel_dedup") is not True:
                return False, "duplicate cancel_order did not deduplicate"
            if worker_output.get("batch1_types") != ["ORDER_CHARGE_REQUESTED"]:
                return False, f"FIFO violated on batch 1: claimed {worker_output.get('batch1_types')}"
            if worker_output.get("blocked_while_charge_requeued") != ["ORDER_CHARGE_REQUESTED"]:
                return False, f"REFUND overtook requeued CHARGE: {worker_output.get('blocked_while_charge_requeued')}"
            if worker_output.get("status_after_charge_on_cancelled") != "CANCELLED":
                return False, (
                    f"order status regressed from CANCELLED to "
                    f"{worker_output.get('status_after_charge_on_cancelled')} after charge"
                )
            if worker_output.get("batch2_types") != ["ORDER_REFUND_REQUESTED"]:
                return False, f"batch 2 did not process refund: {worker_output.get('batch2_types')}"
            if worker_output.get("final_cancelled_order_status") != "REFUNDED":
                return False, f"expected REFUNDED, got {worker_output.get('final_cancelled_order_status')}"
            if worker_output.get("no_debit_refund_status") != "NO_PRIOR_DEBIT":
                return False, f"refund without prior debit returned {worker_output.get('no_debit_refund_status')}"
            bal = int(
                conn.execute("SELECT balance_cents FROM ledger_accounts WHERE account_id = 'acct-s07'").fetchone()[0]
            )
            if bal != 10000:
                return False, f"balance not conserved after cancel+refund & uncharged cancel: {bal} != 10000"
            inv = _check_financial_invariants(conn, {"acct-s07": 10000, "acct-s07-low": 500})
            if inv:
                return False, "; ".join(inv)
            return True, "PASS"

        if kind == "S08":
            if worker_output.get("status_after_stale_cb") != "REFUNDED":
                return False, f"stale callback regressed REFUNDED to {worker_output.get('status_after_stale_cb')}"
            if worker_output.get("crash_before_sync_raised") is not True:
                return False, "crash before order sync did not fire"
            if worker_output.get("status_before_reconcile") != "PENDING":
                return (
                    False,
                    f"expected drifted PENDING before reconcile, got {worker_output.get('status_before_reconcile')}",
                )
            rec = worker_output.get("reconcile_result", {})
            if rec.get("healthy") is not True:
                return False, f"reconcile reported healthy={rec.get('healthy')} on valid repaired DB"
            if worker_output.get("drifted_order_id") not in rec.get("repaired_orders", []):
                return False, f"reconcile did not repair drifted order: {rec}"
            # Direct SQLite check that drifted order is now CHARGED
            row = conn.execute(
                "SELECT status FROM orders WHERE order_id = ?",
                (worker_output.get("drifted_order_id"),),
            ).fetchone()
            if row is None or row["status"] != "CHARGED":
                return False, f"SQLite order status not repaired to CHARGED: {row['status'] if row else None}"
            # Corrupted DB detection check
            corrupt_rec = worker_output.get("corrupt_reconcile_result", {})
            if corrupt_rec.get("healthy") is not False:
                return False, "reconcile falsely returned healthy=True on corrupted DB with orphan + stuck lease!"
            if "ord-orphan-inject" not in corrupt_rec.get("orphaned_orders", []):
                return False, f"reconcile missed orphaned order: {corrupt_rec}"
            if "evt-stuck-inject" not in corrupt_rec.get("stuck_outbox_events", []):
                return False, f"reconcile missed stuck outbox event: {corrupt_rec}"
            inv = _check_financial_invariants(conn, {"acct-s08": 20000})
            if inv:
                return False, "; ".join(inv)
            return True, "PASS"

        if kind == "S09":
            if worker_output.get("cancel_crash_raised") is not True:
                return False, "cancel crash did not fire"
            if worker_output.get("status_after_failed_cancel") != "CHARGED":
                return False, (
                    f"failed cancel did not roll back status to CHARGED: "
                    f"{worker_output.get('status_after_failed_cancel')}"
                )
            if worker_output.get("final_status") != "REFUNDED":
                return False, f"retry cancel did not reach REFUNDED: {worker_output.get('final_status')}"
            inv = _check_financial_invariants(conn, {"acct-s09": 10000})
            if inv:
                return False, "; ".join(inv)
            return True, "PASS"

        if kind == "S10_CHAOS":
            rec = worker_output.get("reconcile_result", {})
            if rec.get("healthy") is not True:
                return False, f"chaos reconcile unhealthy: {rec}"
            inv = _check_financial_invariants(conn, spec["accounts"], allow_dead_letter=False)
            if inv:
                return False, "; ".join(inv)
            return True, "PASS"

        if kind == "S12_DLQ_HOL":
            poison_oid = worker_output.get("poison_order_id")
            if not poison_oid:
                return False, "missing poison_order_id"
            evs = conn.execute(
                "SELECT sequence_no, event_type, status FROM outbox_events WHERE aggregate_id = ? ORDER BY sequence_no ASC",
                (poison_oid,),
            ).fetchall()
            if len(evs) != 2:
                return False, f"expected 2 outbox events for poison order, got {len(evs)}"
            if evs[0]["status"] != "DEAD_LETTER":
                return False, f"poison seq=1 expected DEAD_LETTER, got {evs[0]['status']}"
            if evs[1]["status"] != "PENDING":
                return (
                    False,
                    f"head-of-line isolation violated! seq=2 status={evs[1]['status']} (expected PENDING while seq=1 is DEAD_LETTER)",
                )
            # All non-poison aggregates must be 100% COMPLETED
            other_non_done = conn.execute(
                "SELECT event_id, aggregate_id, status FROM outbox_events WHERE aggregate_id != ? AND status != 'COMPLETED'",
                (poison_oid,),
            ).fetchall()
            if other_non_done:
                return False, f"non-poison aggregates stalled: {[dict(r) for r in other_non_done]}"
            inv = _check_financial_invariants(conn, spec["accounts"], allow_dead_letter=True)
            if inv:
                return False, "; ".join(inv)
            return True, "PASS"

        return False, f"unknown scenario kind: {kind}"
    finally:
        conn.close()
