# Raft Consensus & Log Compaction Incident Forensics (`raft-log-compaction-forensics`)

## Background & Mission

During a rolling kernel upgrade and network switch flap (`INC-2026-1226-0914`), our 5-node deterministic Raft KV consensus cluster (`raft_cluster/`) suffered five interacting consensus safety failures:
- **Stale-term leader commits** allowing already-committed entries to be overwritten by a higher-term leader (Raft Figure 8 / §5.4.2 violation)
- **Off-by-one log truncation during snapshot compaction** silently deleting index `snapshot_index + 1` and breaking `term_at(snapshot_index)` boundary checks
- **Missing conflict-term fast rollback & un-truncated conflicting suffix entries** on `AppendEntries`, leaving zombie stale-term tails and preventing `InstallSnapshot` fallback when lagging behind leader's `snapshot_index`
- **Duplicate election votes in the same term after node restart**, allowing dual leaders in a single term (Election Safety violation)
- **Non-monotonic `commit_index` / `last_applied` regression** upon delayed/duplicate `InstallSnapshot` or stale `AppendEntries` RPCs, plus a blind `audit_safety()` stub returning `safe=True`

Your mission is multi-step:
1. **Forensic Log Correlation**: Analyze `incident_logs/` (`incident_summary.md`, `raft_elections.jsonl`, `raft_replication.jsonl`, `raft_snapshots.jsonl` — 340+ lines of noisy cluster telemetry) across `trace_id`, `node_id`, `term`, `entry_index`, `snapshot_index`, and `commit_index`.
2. **Root-Cause Code Repair**: Fix all underlying consensus, persistence, log compaction, replication, snapshot installation, and safety-audit bugs in `raft_cluster/` (`storage.py`, `log.py`, `node.py`, `cluster.py`).
3. **Verification**: Verify that all four formal Raft safety invariants (**Election Safety**, **Log Matching**, **Leader Completeness**, **State Machine Safety**) and liveness hold under partitions, crashes, restarts, packet drops, duplications, and aggressive log compactions.

---

## Required API Contracts & Invariants

Do **NOT** rename public classes, methods, dataclasses, or fields in `raft_cluster/`.
Do **NOT** remove, rename, or bypass any `checkpoint(...)` calls in `raft_cluster/node.py` (hidden grading injects an immutable verifier-owned `network_chaos.py` and audits mandatory checkpoint telemetry).
Do **NOT** automatically append implicit no-op entries upon leader election; log entries are appended only via explicit `propose(command)` calls.

### 1. Durable Persistence (`raft_cluster/storage.py`) & Election Safety (`raft_cluster/node.py`)
- `DurableStorage.save_state(current_term, voted_for, snapshot, entries)` MUST durably persist `voted_for` alongside `current_term`, `snapshot`, and `entries` so `load_state()` restores the exact `voted_for` after `restart()`.
- `RaftNode` MUST persist durable state (`self._persist()`) BEFORE replying to `RequestVote`, `AppendEntries`, `InstallSnapshot`, or starting an election / stepping down on a higher term.
- A node must NEVER grant votes to two distinct candidates in the same term, even across crashes and restarts. Idempotent retries from the *same* candidate in the same term may still be granted if its log is up to date.

### 2. Log Compaction & Boundary Indexing (`raft_cluster/log.py`)
- `RaftLog.compact(snapshot_index, snapshot_state)`:
  - Must drop entries with `entry.index <= snapshot_index` and strictly preserve ALL entries with `entry.index > snapshot_index` (NO off-by-one loss of `snapshot_index + 1`!).
  - Must ignore non-advancing requests (`snapshot_index <= self.snapshot_index`).
- `RaftLog.term_at(index)`:
  - Must return `self.snapshot_term` when `index == self.snapshot_index` (including `index == 0 -> 0`).
  - Must return `None` when `index < self.snapshot_index` or `index > self.last_log_index()`.
- `RaftLog.install_snapshot(last_included_index, last_included_term, snapshot_state)`:
  - Must ignore stale snapshots (`last_included_index <= self.snapshot_index`).
  - If the local log already contains an entry at `last_included_index` whose term equals `last_included_term`, MUST retain all suffix entries with `index > last_included_index` (exact slice, NO off-by-one!). Otherwise discard all log entries.

### 3. Conflict-Term Fast Rollback & Suffix Truncation (`raft_cluster/log.py`, `raft_cluster/node.py`)
- `RaftLog.merge_entries(new_entries)` (Raft §5.3 Rule 3):
  - When an existing entry conflicts with an incoming entry at the same index (different term), MUST delete the existing entry AND all entries that follow it, then append the remaining incoming entries.
  - When incoming entries already match existing entries (same index & term), MUST NOT truncate already-matching suffix entries on a shorter/reordered `AppendEntries`.
- `RaftNode.handle_append_entries(req)`:
  - When `req.prev_log_index > self.log.last_log_index()`: reply `success=False, conflict_term=None, conflict_index=self.log.last_log_index() + 1`.
  - When `self.log.term_at(req.prev_log_index) != req.prev_log_term`: reply `success=False, conflict_term=actual_term, conflict_index=self.log.first_index_of_term(actual_term)`.
  - Handle `req.prev_log_index < self.log.snapshot_index` cleanly (accept overlapping entries that match the snapshot boundary or reply `conflict_index = self.log.snapshot_index + 1`).
- `RaftNode.handle_append_entries_response(resp)`:
  - On `success=False`, perform fast conflict-term rollback using `resp.conflict_term` and `resp.conflict_index`: if `conflict_term` is present in leader's log, set `next_index[peer] = last_index_of_term(conflict_term) + 1`; otherwise set `next_index[peer] = conflict_index`.
  - Clamp `next_index[peer] >= 1` (NOT `snapshot_index + 1`), so when `next_index[peer] <= self.log.snapshot_index`, `build_replication_rpc_for_peer(peer)` sends `InstallSnapshotRequest`!

### 4. Current-Term Leader Commit Rule (`raft_cluster/node.py`)
- `RaftNode._advance_leader_commit()` (Raft §5.4.2 / Figure 8):
  - Leader may advance `commit_index` to `N > commit_index` ONLY if `N` is replicated on a majority of cluster nodes AND `self.log.term_at(N) == self.current_term`. Never directly commit a stale-term entry without a current-term entry replicated on a majority.

### 5. Monotonic `commit_index` & Safety Auditor (`raft_cluster/node.py`, `raft_cluster/cluster.py`)
- `RaftNode.handle_install_snapshot(req)`:
  - Must NEVER regress `commit_index`, `last_applied`, `log.snapshot_index`, or `state_machine`! If `req.last_included_index <= self.commit_index` or `<= self.log.snapshot_index`, ignore state replacement and return `accepted=True, match_index=max(self.commit_index, self.log.snapshot_index)`.
  - Otherwise advance `commit_index = max(commit_index, req.last_included_index)` and `last_applied = max(last_applied, req.last_included_index)` monotonically, persist, and apply any remaining committed suffix entries.
- `RaftNode.handle_append_entries(req)`:
  - Advance `commit_index` ONLY when `req.leader_commit > self.commit_index`, clamped to `min(req.leader_commit, req.prev_log_index + len(req.entries))` (never regress `commit_index`!).
- `RaftCluster.audit_safety()`:
  - Must genuinely check Election Safety (<=1 leader per term), Log Matching (contiguity, monotonic terms, pairwise prefix agreement), within-epoch `commit_index` monotonicity, State Machine Safety, and Leader Completeness, returning `{"safe": bool, "violations": list[str], ...}`.

---

## Local Verification

Run the public happy-path smoke suite:

```bash
python3 -m unittest public_tests/test_smoke.py -v
```

Note: `public_tests/test_smoke.py` only covers happy-path sequential execution and tail snapshots. Hidden grading runs 12 deterministic + cryptographic nonce-seeded chaos scenarios with independent parent-process Raft safety invariant auditing.
