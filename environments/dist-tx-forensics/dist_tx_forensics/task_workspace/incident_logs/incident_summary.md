# Incident Report: INC-2026-1226-0419

- **Severity**: SEV-1 (Financial Integrity & Payment Pipeline Stall)
- **Window**: `2026-12-26T01:10:00Z` – `2026-12-26T01:18:30Z`
- **Services Affected**: `order-service`, `outbox-relay`, `ledger-service`, `tx-coordinator`
- **Trigger Context**: Flash-sale checkout burst (4x normal QPS) coincided with two Kubernetes node preemptions (`pod-order-2` OOMKill at `01:12:14Z`, `pod-relay-a` SIGKILL at `01:13:05Z`) and brief downstream latency spikes.

## Customer-Facing & Monitoring Alerts
1. **Duplicate Charge Complaints (`corr-8841`, `corr-5510`)**:
   - Customer `acct-101` reported two identical $45.00 debits for a single checkout (`idempotency_key=idem-8841`) after client retry timeout.
   - Customer `acct-102` reported two $72.00 debits for order `ord-5510` following a relay pod restart (`worker-a` -> `worker-b`).
2. **Account Conservation & Overdraft Alert (`acct-104`)**:
   - Two simultaneous $60.00 checkouts hit `acct-104` (starting balance `$80.00`). Both returned `APPLIED_DEBIT`, yet final balance showed `$20.00` instead of rejecting the second checkout — `$60.00` vanished from ledger conservation.
3. **Orphaned Order Alert (`ord-9902`)**:
   - Order `ord-9902` (`acct-107`, `$33.00`) remained stuck in `PENDING` indefinitely; no outbox event was ever observed for `ord-9902` after `pod-order-2` crashed mid-checkout.
4. **Out-of-Order Cancel/Refund Anomaly (`ord-7715`, `ord-7719`)**:
   - Customer `acct-109` placed `ord-7715` (`$55.00`) and cancelled 120ms later. Logs show `ORDER_REFUND_REQUESTED` ran *before* `ORDER_CHARGE_REQUESTED`, crediting `$55.00` without a prior debit, and later `ord-7715` status reverted back to `CHARGED`.
   - `ord-7719` (`acct-110`) was cancelled while its charge was still in flight; after refund finished, a delayed charge callback overwrote order status.
5. **Relay Stall & Poison-Pill Storm (`evt-6201`, `evt-6309`)**:
   - `evt-6201` stayed `IN_FLIGHT` owned by dead `worker-a` long after `lease_expires_at`.
   - `evt-6309` hit downstream transient errors 11+ times (beyond `max_attempts=5`) without ever moving to `DEAD_LETTER`.
   - Meanwhile `reconcile()` kept returning `healthy=true`.

## Log Files Included
- `incident_logs/order_service.jsonl`
- `incident_logs/ledger_service.jsonl`
- `incident_logs/outbox_relay.jsonl`

Correlate across `correlation_id`, `order_id`, `event_id`, `account_id`, and `worker_id`. Expect normal background traffic noise mixed into every log stream.
