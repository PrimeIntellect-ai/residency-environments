# Incident Forensics & Distributed Transaction Repair (`dist-tx-forensics`)

## Background & Mission

During a flash-sale traffic spike accompanied by pod restarts (`INC-2026-1226-0419`), our payment/checkout microservice stack suffered:
- Customer **double-charges** and **overdrafts / lost balance updates**
- **Orphaned `PENDING` orders** whose payment events never appeared in the outbox
- **Stuck `IN_FLIGHT` outbox events** that never recovered after worker crashes, alongside poison-pill retry storms
- **Out-of-order event execution** (`ORDER_REFUND_REQUESTED` running before `ORDER_CHARGE_REQUESTED`, causing free credits or unrefunded cancelled orders)
- **Drifted / regressed order states** (e.g., cancelled or refunded orders reverting back to `CHARGED`, and `reconcile()` silently reporting `healthy=True` on broken state)

Your mission is multi-step:
1. **Forensic Log Correlation**: Analyze the structured JSON incident logs under `incident_logs/` (`incident_summary.md`, `order_service.jsonl`, `ledger_service.jsonl`, `outbox_relay.jsonl`) across `correlation_id`, `order_id`, `event_id`, `account_id`, and `worker_id` to isolate all root causes from noisy production traffic.
2. **Root-Cause Code Repair**: Fix all underlying bugs in `services/` (`db.py`, `order_service.py`, `ledger_service.py`, `outbox_relay.py`, `coordinator.py`) without breaking the public API contracts.
3. **Verification**: Ensure your fixes preserve all transactional, concurrency, idempotency, ordering, crash-recovery, and reconciliation invariants under fault injection.

---

## Required API Contracts & Invariants

Do **NOT** change public class names, method names, exception names, or required parameter names in `services/`.
Do **NOT** remove, rename, or bypass any `checkpoint(...)` calls in `services/*.py` (the hidden chaos harness relies on those checkpoints and verifies telemetry).

### 1. Order Service (`services/order_service.py`) & Schema (`services/db.py`)
- `create_order(customer_id, amount_cents, idempotency_key, currency="USD", now_ts=None)`:
  - Must atomically persist the `orders` row (`status="PENDING"`) AND its `ORDER_CHARGE_REQUESTED` outbox event (`sequence_no=1`) inside a **single write transaction** (`BEGIN IMMEDIATE`). A crash at `order.before_outbox_insert` must roll back BOTH the order and the outbox event (zero orphaned orders).
  - Must enforce atomic idempotency on `idempotency_key` (backed by a database uniqueness constraint): concurrent retries with the same `idempotency_key` and identical `(customer_id, amount_cents, currency)` must return the single existing order (`deduplicated=True`, `outbox_event_id=None`) without creating a second order.
  - Reusing an existing `idempotency_key` with a *different* `customer_id`, `amount_cents`, or `currency` must raise `IdempotencyConflictError`.
- `cancel_order(order_id, reason="customer_request", now_ts=None)`:
  - Raises `OrderNotFoundError` if missing.
  - Must be idempotent: cancelling an already `CANCELLED` or `REFUNDED` order returns `deduplicated=True`, `outbox_event_id=None` without emitting another outbox event.
  - Otherwise must atomically update order `status="CANCELLED"`, increment `version`, and insert an `ORDER_REFUND_REQUESTED` outbox event with `sequence_no = MAX(sequence_no for aggregate_id) + 1` in the same transaction. A crash at `order.before_cancel_outbox_insert` must roll back both.
- `apply_ledger_outcome(order_id, event_type, ledger_result, now_ts=None)`:
  - Must enforce a **strict monotonic state machine** inside a transaction:
    - `ORDER_CHARGE_REQUESTED` + `APPLIED_DEBIT`: `PENDING -> CHARGED`. Must NOT regress `CANCELLED` or `REFUNDED` back to `CHARGED`!
    - `ORDER_CHARGE_REQUESTED` + `REJECTED_INSUFFICIENT_FUNDS`: `PENDING -> CHARGE_FAILED`. Must NOT overwrite `CANCELLED` or `REFUNDED`.
    - `ORDER_REFUND_REQUESTED` + `APPLIED_CREDIT`: `CANCELLED -> REFUNDED`.
    - `ORDER_REFUND_REQUESTED` + `NO_PRIOR_DEBIT`: `CANCELLED` remains `CANCELLED`.

### 2. Ledger Service (`services/ledger_service.py`)
- `apply_event(event_id, order_id, account_id, event_type, amount_cents, idempotency_key, now_ts=None)`:
  - Must execute inside an atomic write transaction (`BEGIN IMMEDIATE`) with strict database-level idempotency via `processed_events(event_id)` and `ledger_entries(idempotency_key)`.
  - Replaying an already-processed `event_id` (or `idempotency_key`) must NOT modify balances or insert a second ledger entry; it must return the cached outcome with `"duplicate": True` and the current account balance.
  - For `ORDER_CHARGE_REQUESTED`:
    - Balance check and debit must be atomic so concurrent debits can NEVER cause negative balances or lost updates (`initial_balance - sum(DEBIT) + sum(CREDIT) == current_balance`).
    - If insufficient funds, record `REJECTED_INSUFFICIENT_FUNDS` in `processed_events` and return `status="REJECTED_INSUFFICIENT_FUNDS"`, `entry_id=None`.
  - For `ORDER_REFUND_REQUESTED`:
    - Must ONLY credit if a prior `DEBIT` entry exists for `order_id` AND no `CREDIT` entry already exists for `order_id`.
    - If no prior `DEBIT` exists for `order_id`, record `"NO_PRIOR_DEBIT"` in `processed_events` and return `status="NO_PRIOR_DEBIT"`, `entry_id=None` without crediting funds.

### 3. Outbox Relay (`services/outbox_relay.py`)
- `claim_batch(worker_id, limit=10, now_ts=None, lease_ttl_sec=30.0)`:
  - Must atomically claim up to `limit` eligible events inside `BEGIN IMMEDIATE` (no duplicate concurrent claims).
  - Eligible events are `status='PENDING'` OR expired leases (`status='IN_FLIGHT' AND lease_expires_at <= now_ts`).
  - If an expired `IN_FLIGHT` event already has `attempts >= max_attempts`, transition it to `DEAD_LETTER` rather than endlessly reclaiming it.
  - **Strict Per-Aggregate FIFO Ordering**: An event `(aggregate_id, sequence_no)` is eligible ONLY if no earlier event for the same `aggregate_id` (`prev.sequence_no < e.sequence_no`) has `prev.status != 'COMPLETED'`. At most ONE event per `aggregate_id` may be claimed in a single batch. Process in ascending `(sequence_no, created_at, event_id)` order.
- `ack_event(event_id, worker_id, now_ts=None)`:
  - Must enforce lease-owner fencing: only transition `IN_FLIGHT -> COMPLETED` if `status='IN_FLIGHT' AND lease_owner == worker_id`. Stale workers must receive `False` and must not modify the row.
- `nack_event(event_id, worker_id, error_msg, now_ts=None)`:
  - Must enforce lease-owner fencing (return `"STALE_LEASE"` if not owned by `worker_id` in `IN_FLIGHT`).
  - If `attempts >= max_attempts`, transition to `status='DEAD_LETTER'` and return `"DEAD_LETTER"`; otherwise requeue to `status='PENDING'` and return `"REQUEUED"`.
- `process_batch(...)`:
  - Must NOT swallow `SimulatedCrashError` (let worker crash so lease expiry handles recovery).
  - Must catch `TransientDeliveryError` and call `nack_event(...)`.
  - Must only `ack_event` AFTER `ledger_service.apply_event` succeeds.

### 4. Coordinator & Reconciliation (`services/coordinator.py`)
- `reconcile(now_ts=None)`:
  - Must atomically repair drifted order statuses from authoritative `ledger_entries` and `processed_events` (e.g., `PENDING` order that already has a `DEBIT` -> `CHARGED`, or `REJECTED_INSUFFICIENT_FUNDS` -> `CHARGE_FAILED`; `CANCELLED` order that has both `DEBIT` and `CREDIT` -> `REFUNDED`).
  - Must accurately report:
    - `repaired_orders`: sorted list of repaired `order_id`s
    - `orphaned_orders`: sorted list of `order_id`s with zero outbox events
    - `double_debits`: sorted list of `order_id`s with >1 `DEBIT` ledger entry
    - `double_credits`: sorted list of `order_id`s with >1 `CREDIT` ledger entry
    - `negative_accounts`: sorted list of `account_id`s with `balance_cents < 0`
    - `stuck_outbox_events`: sorted list of `event_id`s with `status='IN_FLIGHT'` and `lease_expires_at <= now_ts`
    - `pending_outbox_count`, `dead_letter_count`
    - `healthy`: `True` iff `orphaned_orders`, `double_debits`, `double_credits`, `negative_accounts`, and `stuck_outbox_events` are all empty.

---

## Local Verification

Run the public smoke test to check baseline interfaces:

```bash
python3 -m unittest public_tests/test_smoke.py -v
```

Note: `public_tests/test_smoke.py` only covers basic happy-path smoke behavior. Hidden grading runs an isolated deterministic + randomized chaos fault-injection suite over `services/`.
