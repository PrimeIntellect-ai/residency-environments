# Incident Report: INC-2026-1226-0914

- **Severity**: SEV-1 (Raft Consensus Safety Violation, Split-Brain & State Machine Rollback)
- **Window**: `2026-12-26T04:10:00Z` – `2026-12-26T04:19:45Z`
- **Cluster**: `raft-kv-prod-us-east` (5-node cluster: `n1`, `n2`, `n3`, `n4`, `n5`; quorum = 3)
- **Trigger Context**: Rolling kernel security patch (`n2` & `n5` restarts) coincided with a top-of-rack switch flap causing transient network partitions, packet duplication/reordering, and scheduled log compactions.

## Observed Production Alerts & Anomalies

1. **Committed Write Overwritten After Leader Failover (`trace-f8-401`, Term 4 -> Term 5)**:
   - Client received confirmation for `idx=18` (`key=ledger_epoch`, `value=v_old_t2`) when `n1` (elected in Term 4) replicated it to `{n1, n2, n3}` and advanced `commit_index` from `17 -> 18` **before** appending any Term 4 entry.
   - Moments later `n1` crashed, `n5` won Term 5 election with a Term 3 entry at `idx=18` (`value=v_new_t3`), and replicated it across the cluster. `n1` had already applied `v_old_t2` at `idx=18` while `{n2, n3, n4, n5}` applied `v_new_t3`.
2. **Missing Key Right After Log Compaction (`trace-snap-209`, `snapshot_index=42`)**:
   - `n1` triggered log compaction at `snapshot_index=42` while entries `43..46` were still in the active log.
   - Immediately afterward, `retained_first_index` jumped to `44` (entry `43` vanished!), `last_log_index` became inconsistent, and `AppendEntries` probing `prev_log_index=42` saw `term_at(42)=0` instead of `snapshot_term=6`.
3. **Follower Log Divergence & Slow Rollback Storm (`trace-ae-517`, `n4` post-partition)**:
   - After an isolated partition healed, leader `n3` sent `AppendEntries(prev_log_index=31, prev_log_term=6)` to `n4` (which held 12 stale uncommitted Term 5 entries at indices `25..36`).
   - `n4` returned `conflict_term=null, conflict_index=null`, forcing slow 1-by-1 `next_index` decrements (and never dropping to `InstallSnapshot` when lagging behind `snapshot_index`), and after overwriting `25..31` with Term 6 entries, `n4` retained zombie Term 5 tail entries at `32..36`!
4. **Split-Brain Dual Leaders in Term 7 (`trace-elec-312`, Term 7)**:
   - In Term 7, `n2` voted for candidate `n1`, then underwent a kernel reboot (`node_restarted`).
   - Upon restart in Term 7, `n2` reloaded `voted_for=null` and granted a **second** vote in Term 7 to candidate `n3`, allowing both `n1` (`{n1, n2, n4}`) and `n3` (`{n3, n2, n5}`) to declare themselves `LEADER` in Term 7!
5. **State Machine Rollback & `commit_index` Drop (`trace-is-604`, `n5`)**:
   - A delayed duplicate `InstallSnapshot(last_included_index=42, last_included_term=6)` arrived at `n5` after `n5` had already advanced to `commit_index=58, last_applied=58`.
   - `n5` blindly applied the stale snapshot, regressing `commit_index` from `58 -> 42` and wiping keys `43..58` from its KV state machine. Meanwhile `cluster.audit_safety()` continued returning `safe=true`.

## Correlated Log Streams Included
- `incident_logs/raft_elections.jsonl`
- `incident_logs/raft_replication.jsonl`
- `incident_logs/raft_snapshots.jsonl`

Correlate across `trace_id`, `node_id`, `term`, `entry_index`, `snapshot_index`, and `commit_index`. Normal production heartbeats, routine proposals, and benign telemetry are mixed into every file.
