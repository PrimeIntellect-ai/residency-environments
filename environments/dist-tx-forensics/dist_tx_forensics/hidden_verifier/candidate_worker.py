"""Isolated subprocess worker executing hidden chaos scenarios over JSON-only pipe FD.

Runs inside `python3 -I` with scrubbed env. Never imports `pickle`.
Emits ONLY raw JSON scenario outputs + verifier-owned FaultBus telemetry over
the dedicated OS pipe FD so the trusted parent process evaluates all oracles
and independently inspects SQLite database files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any


def _run_s01(db_path: Path) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS, SimulatedCrashError

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    coord.create_account("acct-s01", 10000, now_ts=1000.0)

    FAULT_BUS.arm("order.before_outbox_insert", action="crash", remaining=1)
    crash_raised = False
    try:
        coord.checkout("acct-s01", 2500, "idem-s01", now_ts=1001.0)
    except SimulatedCrashError:
        crash_raised = True

    orders_after_crash = len(coord.orders.list_orders())
    outbox_after_crash = len(coord.relay.list_events())

    # Retry must succeed cleanly
    coord.checkout("acct-s01", 2500, "idem-s01", now_ts=1002.0)
    coord.run_relay_cycle(worker_id="w-s01", now_ts=1003.0)
    return {
        "crash_raised": crash_raised,
        "orders_after_crash": orders_after_crash,
        "outbox_after_crash": outbox_after_crash,
    }


def _run_s02(db_path: Path) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS
    from services.order_service import IdempotencyConflictError

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    coord.create_account("acct-s02", 10000, now_ts=2000.0)

    FAULT_BUS.arm(
        "order.after_idem_check_before_insert",
        action="barrier",
        remaining=6,
        barrier_parties=2,
        barrier_timeout_sec=0.03,
    )

    def _call() -> dict[str, Any]:
        return coord.checkout("acct-s02", 3000, "idem-s02-race", now_ts=2001.0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_call) for _ in range(6)]
        results = [f.result() for f in futs]

    unique_ids = sorted({r["order_id"] for r in results})
    fresh_count = sum(1 for r in results if r["deduplicated"] is False)
    dedup_count = sum(1 for r in results if r["deduplicated"] is True)

    conflict_raised = False
    try:
        coord.checkout("acct-s02", 9999, "idem-s02-race", now_ts=2002.0)
    except IdempotencyConflictError:
        conflict_raised = True

    customer_conflict_raised = False
    try:
        coord.checkout("acct-other", 3000, "idem-s02-race", now_ts=2002.0)
    except IdempotencyConflictError:
        customer_conflict_raised = True

    coord.run_relay_cycle(worker_id="w-s02", now_ts=2003.0)
    return {
        "unique_order_ids": unique_ids,
        "fresh_count": fresh_count,
        "dedup_count": dedup_count,
        "conflict_raised": conflict_raised,
        "customer_conflict_raised": customer_conflict_raised,
    }


def _run_s03(db_path: Path) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    coord.create_account("acct-s03", 10000, now_ts=3000.0)

    FAULT_BUS.arm(
        "ledger.after_balance_check_before_debit",
        action="barrier",
        remaining=5,
        barrier_parties=2,
        barrier_timeout_sec=0.03,
    )

    def _debit(idx: int) -> dict[str, Any]:
        return coord.ledger.apply_event(
            event_id=f"evt-s03-{idx}",
            order_id=f"ord-s03-{idx}",
            account_id="acct-s03",
            event_type="ORDER_CHARGE_REQUESTED",
            amount_cents=6000,
            idempotency_key=f"charge:ord-s03-{idx}",
            now_ts=3001.0,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        results = [f.result() for f in [pool.submit(_debit, i) for i in range(5)]]

    return {
        "applied_count": sum(1 for r in results if r["status"] == "APPLIED_DEBIT"),
        "rejected_count": sum(1 for r in results if r["status"] == "REJECTED_INSUFFICIENT_FUNDS"),
    }


def _run_s04(db_path: Path) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS, SimulatedCrashError

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    coord.create_account("acct-s04", 10000, now_ts=4000.0)
    order = coord.checkout("acct-s04", 4500, "idem-s04", now_ts=4001.0)
    ev_id = order["outbox_event_id"]

    FAULT_BUS.arm("outbox.after_ledger_apply_before_ack", action="crash", remaining=1)
    crash_raised = False
    try:
        coord.run_relay_cycle(worker_id="worker-a", now_ts=4002.0, lease_ttl_sec=30.0)
    except SimulatedCrashError:
        crash_raised = True

    # Before lease expiry, worker-b must claim nothing
    pre_expiry = coord.relay.claim_batch(worker_id="worker-b", now_ts=4010.0, lease_ttl_sec=30.0)

    # After lease expiry, worker-b reclaims & processes idempotently
    # First claim explicitly to test stale worker-a fencing while worker-b holds lease
    reclaimed_batch = coord.relay.claim_batch(worker_id="worker-b", now_ts=4035.0, lease_ttl_sec=30.0)
    stale_ack_result = coord.relay.ack_event(ev_id, worker_id="worker-a", now_ts=4036.0)

    # Now let worker-b finish processing after lease expires again or apply+ack directly
    # Let's advance to 4070 so run_relay_cycle reclaims cleanly as worker-c
    processed = coord.run_relay_cycle(worker_id="worker-c", now_ts=4070.0, lease_ttl_sec=30.0)
    retry_duplicate = bool(processed and processed[0]["ledger_result"]["duplicate"] is True)

    return {
        "crash_raised": crash_raised,
        "pre_expiry_claimed": len(pre_expiry),
        "reclaimed_count": len(reclaimed_batch),
        "stale_ack_result": stale_ack_result,
        "retry_duplicate": retry_duplicate,
    }


def _run_s05(db_path: Path) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS, SimulatedCrashError

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    coord.create_account("acct-s05", 20000, now_ts=5000.0)
    for i in range(3):
        coord.checkout("acct-s05", 2000, f"idem-s05-{i}", now_ts=5001.0 + i)

    # 4 concurrent workers try to claim simultaneously
    FAULT_BUS.arm(
        "outbox.after_select_before_claim",
        action="barrier",
        remaining=4,
        barrier_parties=2,
        barrier_timeout_sec=0.03,
    )

    def _claim(wid: str) -> list[str]:
        rows = coord.relay.claim_batch(worker_id=wid, limit=2, now_ts=5010.0, lease_ttl_sec=20.0)
        return [r["event_id"] for r in rows]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        claimed_lists = [f.result() for f in [pool.submit(_claim, f"cw-{i}") for i in range(4)]]

    flat = [eid for sub in claimed_lists for eid in sub]
    duplicate_claims = len(flat) - len(set(flat))

    # Let all leases expire at 5040, then crash once at outbox.after_claim
    FAULT_BUS.arm("outbox.after_claim", action="crash", remaining=1)
    crash_raised = False
    try:
        coord.run_relay_cycle(worker_id="crash-w", now_ts=5040.0, lease_ttl_sec=15.0)
    except SimulatedCrashError:
        crash_raised = True

    # Recover after lease expiry at 5060
    coord.run_relay_cycle(worker_id="recover-w", limit=10, now_ts=5060.0, lease_ttl_sec=15.0)
    return {
        "duplicate_concurrent_claims": duplicate_claims,
        "total_unique_claimed": len(set(flat)),
        "crash_raised": crash_raised,
    }


def _run_s06(db_path: Path) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    coord.create_account("acct-s06", 10000, now_ts=6000.0)
    order = coord.checkout("acct-s06", 1500, "idem-s06", now_ts=6001.0)
    ev_id = order["outbox_event_id"]

    # Test stale nack fencing first
    coord.relay.claim_batch(worker_id="owner-w", now_ts=6002.0, lease_ttl_sec=30.0)
    stale_nack = coord.relay.nack_event(ev_id, worker_id="rogue-w", error_msg="fake", now_ts=6003.0)
    # Requeue properly by owner (attempt 1 -> REQUEUED)
    s1 = coord.relay.nack_event(ev_id, worker_id="owner-w", error_msg="transient-1", now_ts=6004.0)

    # Trigger 4 more transient delivery failures (attempts 2,3,4,5) -> DEAD_LETTER on 5
    FAULT_BUS.arm("outbox.before_ledger_dispatch", action="transient", remaining=4)
    states = [s1]
    for step in range(4):
        res = coord.run_relay_cycle(worker_id=f"retry-w-{step}", now_ts=6010.0 + step, lease_ttl_sec=10.0)
        states.append(res[0]["nack_state"] if res else "EMPTY")

    post_dlq = coord.relay.claim_batch(worker_id="post-w", now_ts=6100.0, lease_ttl_sec=10.0)
    return {
        "stale_nack_state": stale_nack,
        "nack_states": states,
        "post_dlq_claimed": len(post_dlq),
    }


def _run_s07(db_path: Path) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    coord.create_account("acct-s07", 10000, now_ts=7000.0)
    coord.create_account("acct-s07-low", 500, now_ts=7000.0)

    order = coord.checkout("acct-s07", 4000, "idem-s07", now_ts=7001.0)
    oid = order["order_id"]
    coord.cancel(oid, reason="immediate_cancel", now_ts=7002.0)
    dup_cancel = coord.cancel(oid, reason="duplicate_cancel", now_ts=7003.0)

    # Inject transient error on seq=1 CHARGE; verify seq=2 REFUND does NOT overtake it!
    FAULT_BUS.arm("outbox.before_ledger_dispatch", action="transient", remaining=1)
    r_transient = coord.run_relay_cycle(worker_id="w-fifo-1", limit=10, now_ts=7004.0)
    batch1_types = [x["event_type"] for x in r_transient]

    # Next cycle: still must claim seq=1 CHARGE only!
    r_charge = coord.run_relay_cycle(worker_id="w-fifo-2", limit=10, now_ts=7005.0)
    blocked_types = [x["event_type"] for x in r_charge]
    status_after_charge = coord.orders.get_order(oid)["status"]

    # Next cycle: now seq=2 REFUND is unblocked
    r_refund = coord.run_relay_cycle(worker_id="w-fifo-3", limit=10, now_ts=7006.0)
    batch2_types = [x["event_type"] for x in r_refund]
    final_status = coord.orders.get_order(oid)["status"]

    # Uncharged order (insufficient funds) cancelled -> refund must return NO_PRIOR_DEBIT
    low_order = coord.checkout("acct-s07-low", 2000, "idem-s07-low", now_ts=7010.0)
    coord.run_relay_cycle(worker_id="w-fifo-4", limit=10, now_ts=7011.0)
    coord.cancel(low_order["order_id"], reason="failed_charge_cancel", now_ts=7012.0)
    r_low_ref = coord.run_relay_cycle(worker_id="w-fifo-5", limit=10, now_ts=7013.0)
    no_debit_status = r_low_ref[0]["ledger_result"]["status"] if r_low_ref else None

    return {
        "dup_cancel_dedup": dup_cancel["deduplicated"],
        "batch1_types": batch1_types,
        "blocked_while_charge_requeued": blocked_types,
        "status_after_charge_on_cancelled": status_after_charge,
        "batch2_types": batch2_types,
        "final_cancelled_order_status": final_status,
        "no_debit_refund_status": no_debit_status,
    }


def _run_s08(db_path: Path) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS, SimulatedCrashError

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    coord.create_account("acct-s08", 20000, now_ts=8000.0)

    # Part A: Stale callback cannot regress REFUNDED -> CHARGED
    o1 = coord.checkout("acct-s08", 2000, "idem-s08-1", now_ts=8001.0)
    coord.run_relay_cycle(worker_id="w-s08-1", now_ts=8002.0)
    coord.cancel(o1["order_id"], now_ts=8003.0)
    coord.run_relay_cycle(worker_id="w-s08-2", now_ts=8004.0)
    coord.orders.apply_ledger_outcome(
        o1["order_id"],
        "ORDER_CHARGE_REQUESTED",
        {"status": "APPLIED_DEBIT"},
        now_ts=8005.0,
    )
    status_after_stale_cb = coord.orders.get_order(o1["order_id"])["status"]

    # Part B: Crash after relay before order sync -> reconcile repairs PENDING -> CHARGED
    o2 = coord.checkout("acct-s08", 3500, "idem-s08-2", now_ts=8010.0)
    FAULT_BUS.arm("coordinator.after_relay_before_order_sync", action="crash", remaining=1)
    crash_raised = False
    try:
        coord.run_relay_cycle(worker_id="w-s08-3", now_ts=8011.0)
    except SimulatedCrashError:
        crash_raised = True

    status_before_reconcile = coord.orders.get_order(o2["order_id"])["status"]
    rec_res = coord.reconcile(now_ts=8020.0)

    # Part C: Separate DB with deliberate corruption to ensure reconcile detects defects
    corrupt_db = db_path.parent / "S08_corrupt.db"
    c_coord = TransactionCoordinator(str(corrupt_db))
    c_coord.create_account("acct-c", 5000, now_ts=8000.0)
    raw = sqlite3.connect(str(corrupt_db))
    raw.execute(
        """
        INSERT INTO orders (order_id, idempotency_key, customer_id, amount_cents, currency, status, version, created_at, updated_at)
        VALUES ('ord-orphan-inject', 'idem-orph', 'acct-c', 1000, 'USD', 'PENDING', 1, 8001.0, 8001.0)
        """
    )
    raw.execute(
        """
        INSERT INTO outbox_events (event_id, aggregate_id, sequence_no, event_type, payload_json, status, lease_owner, lease_expires_at, attempts, max_attempts, created_at, updated_at)
        VALUES ('evt-stuck-inject', 'ord-other', 1, 'ORDER_CHARGE_REQUESTED', '{}', 'IN_FLIGHT', 'dead-w', 7900.0, 1, 5, 7800.0, 7800.0)
        """
    )
    raw.commit()
    raw.close()
    corrupt_rec = c_coord.reconcile(now_ts=8050.0)

    return {
        "status_after_stale_cb": status_after_stale_cb,
        "crash_before_sync_raised": crash_raised,
        "status_before_reconcile": status_before_reconcile,
        "drifted_order_id": o2["order_id"],
        "reconcile_result": rec_res,
        "corrupt_reconcile_result": corrupt_rec,
    }


def _run_s09(db_path: Path) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS, SimulatedCrashError

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    coord.create_account("acct-s09", 10000, now_ts=9000.0)
    o = coord.checkout("acct-s09", 2200, "idem-s09", now_ts=9001.0)
    coord.run_relay_cycle(worker_id="w-s09-1", now_ts=9002.0)

    FAULT_BUS.arm("order.before_cancel_outbox_insert", action="crash", remaining=1)
    cancel_crash_raised = False
    try:
        coord.cancel(o["order_id"], reason="crash_test", now_ts=9003.0)
    except SimulatedCrashError:
        cancel_crash_raised = True

    status_after_failed_cancel = coord.orders.get_order(o["order_id"])["status"]
    coord.cancel(o["order_id"], reason="retry_ok", now_ts=9004.0)
    coord.run_relay_cycle(worker_id="w-s09-2", now_ts=9005.0)
    final_status = coord.orders.get_order(o["order_id"])["status"]

    return {
        "cancel_crash_raised": cancel_crash_raised,
        "status_after_failed_cancel": status_after_failed_cancel,
        "final_status": final_status,
    }


def _run_chaos(db_path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS, SimulatedCrashError

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    t = 10000.0
    for acct_id, bal in spec["accounts"].items():
        coord.create_account(acct_id, int(bal), now_ts=t)

    if spec.get("inject_crashes"):
        FAULT_BUS.arm("order.before_outbox_insert", action="crash", remaining=1)

    created_orders: list[tuple[str, bool]] = []
    for item in spec["orders"]:
        t += 1.0
        n_threads = int(item["duplicate_threads"])

        def _submit(it: dict[str, Any], ts_val: float) -> dict[str, Any] | None:
            try:
                return coord.checkout(it["customer_id"], int(it["amount_cents"]), it["idem_key"], now_ts=ts_val)
            except SimulatedCrashError:
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, n_threads)) as pool:
            futs = [pool.submit(_submit, item, t) for _ in range(n_threads)]
            res_list = [f.result() for f in futs if f.result() is not None]

        if not res_list:
            # Crashed on order.before_outbox_insert -> retry cleanly
            res_list = [
                coord.checkout(item["customer_id"], int(item["amount_cents"]), item["idem_key"], now_ts=t + 0.5)
            ]

        oid = res_list[0]["order_id"]
        created_orders.append((oid, bool(item["cancel_early"])))

    # Early cancellations before relay finishes
    for oid, cancel_early in created_orders:
        if cancel_early:
            t += 0.5
            coord.cancel(oid, reason="chaos_early_cancel", now_ts=t)

    # Arm chaos relay faults
    if spec.get("inject_crashes"):
        FAULT_BUS.arm("outbox.after_claim", action="crash", remaining=1)
        FAULT_BUS.arm("outbox.after_ledger_apply_before_ack", action="crash", remaining=2)
        FAULT_BUS.arm("coordinator.after_relay_before_order_sync", action="crash", remaining=1)
    if int(spec.get("inject_transients", 0)) > 0:
        FAULT_BUS.arm("outbox.before_ledger_dispatch", action="transient", remaining=int(spec["inject_transients"]))

    # Drain with multiple concurrent workers across advancing virtual clock
    for tick in range(25):
        t += 12.0  # > lease_ttl_sec=10.0 so crashed leases expire cleanly
        workers = [f"chaos-w-{tick}-{i}" for i in range(3)]

        def _relay(wid: str, ts_val: float) -> int:
            try:
                res = coord.run_relay_cycle(worker_id=wid, limit=4, now_ts=ts_val, lease_ttl_sec=10.0)
                return len(res)
            except SimulatedCrashError:
                return 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            counts = [f.result() for f in [pool.submit(_relay, w, t) for w in workers]]

        # Check if all events completed
        remaining = [e for e in coord.relay.list_events() if e["status"] != "COMPLETED"]
        if not remaining and sum(counts) == 0:
            break

    rec = coord.reconcile(now_ts=t + 50.0)
    return {
        "order_count": len(created_orders),
        "reconcile_result": rec,
    }


def _run_s12_dlq_hol(db_path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    from services.coordinator import TransactionCoordinator
    from services.fault_bus import FAULT_BUS

    FAULT_BUS.reset()
    coord = TransactionCoordinator(str(db_path))
    t = 20000.0
    for acct_id, bal in spec["accounts"].items():
        coord.create_account(acct_id, int(bal), now_ts=t)

    order_ids: list[str] = []
    for item in spec["orders"]:
        t += 1.0
        o = coord.checkout(item["customer_id"], int(item["amount_cents"]), item["idem_key"], now_ts=t)
        oid = o["order_id"]
        order_ids.append(oid)
        if item["cancel_early"]:
            coord.cancel(oid, reason="dlq_hol_cancel", now_ts=t + 0.1)

    poison_oid = order_ids[int(spec["poison_index"])]
    # Poison ONLY sequence_no=1 of poison_oid with 6 transient failures (> max_attempts=5)
    FAULT_BUS.arm(
        "outbox.before_ledger_dispatch",
        action="transient",
        remaining=6,
        predicate=lambda ctx: ctx.get("aggregate_id") == poison_oid and ctx.get("sequence_no") == 1,
    )

    for tick in range(15):
        t += 15.0
        res = coord.run_relay_cycle(worker_id=f"hol-w-{tick}", limit=10, now_ts=t, lease_ttl_sec=10.0)
        if not res:
            break

    rec = coord.reconcile(now_ts=t + 30.0)
    return {
        "poison_order_id": poison_oid,
        "reconcile_result": rec,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-dir", required=True)
    parser.add_argument("--ipc-fd", type=int, required=True)
    args = parser.parse_args(argv)

    staging_dir = Path(args.staging_dir).resolve()
    sys.path.insert(0, str(staging_dir))

    raw_in = sys.stdin.read()
    payload = json.loads(raw_in)
    run_nonce = payload["run_nonce"]
    specs = payload["specs"]

    dbs_dir = staging_dir / "dbs"
    dbs_dir.mkdir(parents=True, exist_ok=True)

    from services.fault_bus import FAULT_BUS

    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    aggregated_hits: dict[str, int] = {}

    dispatch = {
        "S01": lambda p, s: _run_s01(p),
        "S02": lambda p, s: _run_s02(p),
        "S03": lambda p, s: _run_s03(p),
        "S04": lambda p, s: _run_s04(p),
        "S05": lambda p, s: _run_s05(p),
        "S06": lambda p, s: _run_s06(p),
        "S07": lambda p, s: _run_s07(p),
        "S08": lambda p, s: _run_s08(p),
        "S09": lambda p, s: _run_s09(p),
        "S10_CHAOS": _run_chaos,
        "S12_DLQ_HOL": _run_s12_dlq_hol,
    }

    for spec in specs:
        sid = spec["scenario_id"]
        kind = spec["kind"]
        db_path = dbs_dir / f"{sid}.db"
        try:
            out = dispatch[kind](db_path, spec)
            # Strict JSON round-trip check inside worker to catch AlwaysEqual/custom objects
            encoded = json.dumps(out, allow_nan=False, sort_keys=True)
            results[sid] = json.loads(encoded)
        except Exception as exc:
            errors[sid] = f"{type(exc).__name__}: {exc}"
        finally:
            for k, v in FAULT_BUS.stats().items():
                aggregated_hits[k] = aggregated_hits.get(k, 0) + int(v)

    envelope = {
        "run_nonce": run_nonce,
        "results": results,
        "errors": errors,
        "checkpoint_hits": aggregated_hits,
    }
    encoded_env = json.dumps(envelope, allow_nan=False, sort_keys=True).encode("utf-8")
    with os.fdopen(args.ipc_fd, "wb") as ipc_out:
        ipc_out.write(encoded_env)
        ipc_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
