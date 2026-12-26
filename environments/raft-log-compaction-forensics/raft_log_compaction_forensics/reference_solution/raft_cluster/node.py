"""Deterministic Raft consensus node implementation (Gold Reference)."""

from __future__ import annotations

import random
from typing import Any

from .log import RaftLog
from .network_chaos import checkpoint
from .state_machine import KVStateMachine
from .storage import DurableStorage
from .types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    InstallSnapshotRequest,
    InstallSnapshotResponse,
    LogEntry,
    RequestVoteRequest,
    RequestVoteResponse,
    Role,
    Snapshot,
)


class RaftNode:
    """Single Raft node with durable storage, log compaction, and snapshot installation."""

    def __init__(
        self,
        node_id: str,
        peer_ids: list[str],
        seed: int = 0,
        election_timeout_min: int = 6,
        election_timeout_max: int = 12,
        heartbeat_interval: int = 2,
    ) -> None:
        self.node_id: str = node_id
        self.peers: list[str] = [p for p in peer_ids if p != node_id]
        self.cluster_size: int = len(self.peers) + 1
        self.quorum_size: int = (self.cluster_size // 2) + 1

        self._rng = random.Random(seed)
        self.election_timeout_min = int(election_timeout_min)
        self.election_timeout_max = int(election_timeout_max)
        self.heartbeat_interval = int(heartbeat_interval)

        # Durable state
        self.storage = DurableStorage(node_id)
        self.current_term: int = 0
        self.voted_for: str | None = None
        self.log = RaftLog()

        # Volatile state
        self.role: Role = Role.FOLLOWER
        self.leader_id: str | None = None
        self.commit_index: int = 0
        self.last_applied: int = 0
        self.state_machine = KVStateMachine()
        self.alive: bool = True
        self.boot_epoch: int = 0

        self.votes_received: set[str] = set()
        self.next_index: dict[str, int] = {}
        self.match_index: dict[str, int] = {}

        self.ticks_since_heard: int = 0
        self.heartbeat_elapsed: int = 0
        self.election_timeout: int = self._next_election_timeout()

        # Audit metadata
        self.leader_terms: list[int] = []
        self.commit_epoch_history: list[tuple[int, int]] = [(0, 0)]

        self._persist()

    def _next_election_timeout(self) -> int:
        return self._rng.randint(self.election_timeout_min, self.election_timeout_max)

    def _reset_election_timer(self) -> None:
        self.ticks_since_heard = 0
        self.election_timeout = self._next_election_timeout()

    def _persist(self) -> None:
        self.storage.save_state(
            current_term=self.current_term,
            voted_for=self.voted_for,
            snapshot=self.log.snapshot,
            entries=self.log.entries,
        )

    def _become_follower(self, new_term: int, leader_id: str | None = None) -> None:
        term_changed = False
        if new_term > self.current_term:
            self.current_term = int(new_term)
            self.voted_for = None
            term_changed = True
        self.role = Role.FOLLOWER
        self.votes_received.clear()
        if leader_id is not None:
            self.leader_id = leader_id
        self._reset_election_timer()
        if term_changed:
            self._persist()

    def _become_leader(self) -> list[tuple[str, Any]]:
        self.role = Role.LEADER
        self.leader_id = self.node_id
        self.leader_terms.append(self.current_term)
        self.heartbeat_elapsed = 0
        next_idx = self.log.last_log_index() + 1
        self.next_index = {p: next_idx for p in self.peers}
        self.match_index = {p: 0 for p in self.peers}
        checkpoint(
            "raft.leader_elected",
            node_id=self.node_id,
            term=self.current_term,
            last_log_index=self.log.last_log_index(),
            last_log_term=self.log.last_log_term(),
        )
        return self.build_replication_rpcs()

    def tick(self) -> list[tuple[str, Any]]:
        """Advance node clock by 1 logical tick; return outgoing (dst, rpc) pairs."""
        if not self.alive:
            return []
        if self.role == Role.LEADER:
            self.heartbeat_elapsed += 1
            if self.heartbeat_elapsed >= self.heartbeat_interval:
                self.heartbeat_elapsed = 0
                return self.build_replication_rpcs()
            return []

        self.ticks_since_heard += 1
        if self.ticks_since_heard >= self.election_timeout:
            return self.start_election()
        return []

    def start_election(self) -> list[tuple[str, Any]]:
        if not self.alive:
            return []
        self.current_term += 1
        self.role = Role.CANDIDATE
        self.voted_for = self.node_id
        self.leader_id = None
        self.votes_received = {self.node_id}
        self._reset_election_timer()
        self._persist()

        checkpoint(
            "raft.election_started",
            node_id=self.node_id,
            term=self.current_term,
            last_log_index=self.log.last_log_index(),
            last_log_term=self.log.last_log_term(),
        )
        checkpoint(
            "raft.vote_granted",
            node_id=self.node_id,
            term=self.current_term,
            candidate_id=self.node_id,
        )

        if len(self.votes_received) >= self.quorum_size:
            return self._become_leader()

        req = RequestVoteRequest(
            term=self.current_term,
            candidate_id=self.node_id,
            last_log_index=self.log.last_log_index(),
            last_log_term=self.log.last_log_term(),
        )
        return [(p, req) for p in self.peers]

    def _is_log_up_to_date(self, cand_last_term: int, cand_last_index: int) -> bool:
        my_last_term = self.log.last_log_term()
        my_last_index = self.log.last_log_index()
        if cand_last_term != my_last_term:
            return cand_last_term > my_last_term
        return cand_last_index >= my_last_index

    def handle_request_vote(self, req: RequestVoteRequest) -> RequestVoteResponse:
        if req.term < self.current_term:
            return RequestVoteResponse(
                term=self.current_term,
                voter_id=self.node_id,
                vote_granted=False,
            )

        if req.term > self.current_term:
            self._become_follower(req.term)

        can_vote = self.voted_for is None or self.voted_for == req.candidate_id
        if can_vote and self._is_log_up_to_date(req.last_log_term, req.last_log_index):
            self.voted_for = req.candidate_id
            self._reset_election_timer()
            self._persist()
            checkpoint(
                "raft.vote_granted",
                node_id=self.node_id,
                term=self.current_term,
                candidate_id=req.candidate_id,
            )
            return RequestVoteResponse(
                term=self.current_term,
                voter_id=self.node_id,
                vote_granted=True,
            )

        return RequestVoteResponse(
            term=self.current_term,
            voter_id=self.node_id,
            vote_granted=False,
        )

    def handle_request_vote_response(self, resp: RequestVoteResponse) -> list[tuple[str, Any]]:
        if resp.term > self.current_term:
            self._become_follower(resp.term)
            return []
        if self.role != Role.CANDIDATE or resp.term != self.current_term:
            return []
        if resp.vote_granted:
            self.votes_received.add(resp.voter_id)
            if len(self.votes_received) >= self.quorum_size:
                return self._become_leader()
        return []

    def propose(self, command: dict[str, Any]) -> LogEntry | None:
        """Append a client command on the leader (does not auto-commit without quorum)."""
        if not self.alive or self.role != Role.LEADER:
            return None
        entry = self.log.append(self.current_term, command)
        self._persist()
        self._advance_leader_commit()
        return entry

    def build_replication_rpc_for_peer(self, peer: str) -> Any:
        ni = self.next_index.get(peer, self.log.last_log_index() + 1)
        if ni <= self.log.snapshot_index:
            return InstallSnapshotRequest(
                term=self.current_term,
                leader_id=self.node_id,
                last_included_index=self.log.snapshot_index,
                last_included_term=self.log.snapshot_term,
                data=dict(self.log.snapshot.state),
            )

        prev_idx = ni - 1
        prev_term = self.log.term_at(prev_idx)
        if prev_term is None:
            return InstallSnapshotRequest(
                term=self.current_term,
                leader_id=self.node_id,
                last_included_index=self.log.snapshot_index,
                last_included_term=self.log.snapshot_term,
                data=dict(self.log.snapshot.state),
            )

        entries = self.log.entries_from(ni)
        return AppendEntriesRequest(
            term=self.current_term,
            leader_id=self.node_id,
            prev_log_index=prev_idx,
            prev_log_term=prev_term,
            entries=entries,
            leader_commit=self.commit_index,
        )

    def build_replication_rpcs(self) -> list[tuple[str, Any]]:
        if not self.alive or self.role != Role.LEADER:
            return []
        return [(p, self.build_replication_rpc_for_peer(p)) for p in self.peers]

    def handle_append_entries(self, req: AppendEntriesRequest) -> AppendEntriesResponse:
        checkpoint(
            "raft.append_entries_received",
            node_id=self.node_id,
            leader_id=req.leader_id,
            term=req.term,
            prev_log_index=req.prev_log_index,
            leader_commit=req.leader_commit,
        )

        if req.term < self.current_term:
            return AppendEntriesResponse(
                term=self.current_term,
                follower_id=self.node_id,
                success=False,
            )

        if req.term > self.current_term or self.role != Role.FOLLOWER:
            self._become_follower(req.term, leader_id=req.leader_id)
        else:
            self.leader_id = req.leader_id
            self._reset_election_timer()

        # Handle AppendEntries whose prev_log_index falls behind our compacted snapshot
        if req.prev_log_index < self.log.snapshot_index:
            last_req_index = req.prev_log_index + len(req.entries)
            if last_req_index <= self.log.snapshot_index:
                return AppendEntriesResponse(
                    term=self.current_term,
                    follower_id=self.node_id,
                    success=True,
                    match_index=self.log.snapshot_index,
                )
            # Check consistency at snapshot boundary if present in req.entries
            boundary_offset = self.log.snapshot_index - req.prev_log_index - 1
            boundary_entry = req.entries[boundary_offset]
            if boundary_entry.term != self.log.snapshot_term:
                checkpoint(
                    "raft.append_entries_conflict",
                    node_id=self.node_id,
                    term=self.current_term,
                    prev_log_index=req.prev_log_index,
                    conflict_index=self.log.snapshot_index + 1,
                )
                return AppendEntriesResponse(
                    term=self.current_term,
                    follower_id=self.node_id,
                    success=False,
                    conflict_index=self.log.snapshot_index + 1,
                    conflict_term=None,
                )
            suffix = req.entries[boundary_offset + 1 :]
            if self.log.merge_entries(suffix):
                self._persist()
            if req.leader_commit > self.commit_index:
                new_commit = min(req.leader_commit, last_req_index)
                if new_commit > self.commit_index:
                    old_commit = self.commit_index
                    self.commit_index = new_commit
                    self.commit_epoch_history.append((self.boot_epoch, self.commit_index))
                    checkpoint(
                        "raft.commit_advanced",
                        node_id=self.node_id,
                        term=self.current_term,
                        old_commit=old_commit,
                        new_commit=self.commit_index,
                    )
                    self._apply_committed()
            return AppendEntriesResponse(
                term=self.current_term,
                follower_id=self.node_id,
                success=True,
                match_index=last_req_index,
            )

        # Log too short
        if req.prev_log_index > self.log.last_log_index():
            c_idx = self.log.last_log_index() + 1
            checkpoint(
                "raft.append_entries_conflict",
                node_id=self.node_id,
                term=self.current_term,
                prev_log_index=req.prev_log_index,
                conflict_index=c_idx,
            )
            return AppendEntriesResponse(
                term=self.current_term,
                follower_id=self.node_id,
                success=False,
                conflict_term=None,
                conflict_index=c_idx,
            )

        # Term mismatch at prev_log_index -> report conflict_term & first conflict_index
        actual_term = self.log.term_at(req.prev_log_index)
        if actual_term != req.prev_log_term:
            c_term = actual_term
            c_idx = self.log.first_index_of_term(c_term) if c_term is not None else self.log.snapshot_index + 1
            checkpoint(
                "raft.append_entries_conflict",
                node_id=self.node_id,
                term=self.current_term,
                prev_log_index=req.prev_log_index,
                conflict_term=c_term,
                conflict_index=c_idx,
            )
            return AppendEntriesResponse(
                term=self.current_term,
                follower_id=self.node_id,
                success=False,
                conflict_term=c_term,
                conflict_index=c_idx,
            )

        # Prev matches: merge entries safely (truncating conflicting suffix only)
        if self.log.merge_entries(req.entries):
            self._persist()

        last_new_index = req.prev_log_index + len(req.entries)
        if req.leader_commit > self.commit_index:
            new_commit = min(req.leader_commit, last_new_index)
            if new_commit > self.commit_index:
                old_commit = self.commit_index
                self.commit_index = new_commit
                self.commit_epoch_history.append((self.boot_epoch, self.commit_index))
                checkpoint(
                    "raft.commit_advanced",
                    node_id=self.node_id,
                    term=self.current_term,
                    old_commit=old_commit,
                    new_commit=self.commit_index,
                )
                self._apply_committed()

        return AppendEntriesResponse(
            term=self.current_term,
            follower_id=self.node_id,
            success=True,
            match_index=last_new_index,
        )

    def handle_append_entries_response(self, resp: AppendEntriesResponse) -> list[tuple[str, Any]]:
        if resp.term > self.current_term:
            self._become_follower(resp.term)
            return []
        if self.role != Role.LEADER or resp.term != self.current_term:
            return []

        peer = resp.follower_id
        if resp.success:
            self.match_index[peer] = max(self.match_index.get(peer, 0), resp.match_index)
            self.next_index[peer] = max(
                self.next_index.get(peer, 1),
                self.match_index[peer] + 1,
            )
            self._advance_leader_commit()
            return []

        # Fast conflict-term rollback (Raft Section 5.3)
        if resp.conflict_term is not None:
            last_with_term = self.log.last_index_of_term(resp.conflict_term)
            if last_with_term is not None:
                new_next = last_with_term + 1
            elif resp.conflict_index is not None:
                new_next = resp.conflict_index
            else:
                new_next = max(1, self.next_index.get(peer, 1) - 1)
        elif resp.conflict_index is not None:
            new_next = resp.conflict_index
        else:
            new_next = max(1, self.next_index.get(peer, 1) - 1)

        self.next_index[peer] = max(1, min(new_next, self.log.last_log_index() + 1))
        return [(peer, self.build_replication_rpc_for_peer(peer))]

    def _advance_leader_commit(self) -> None:
        """Raft Section 5.4.2 (Figure 8): ONLY commit entries from current_term."""
        if self.role != Role.LEADER:
            return
        last_idx = self.log.last_log_index()
        new_commit = self.commit_index
        for n in range(last_idx, self.commit_index, -1):
            if self.log.term_at(n) != self.current_term:
                continue
            replicated = 1 + sum(1 for p in self.peers if self.match_index.get(p, 0) >= n)
            if replicated >= self.quorum_size:
                new_commit = n
                break

        if new_commit > self.commit_index:
            old_commit = self.commit_index
            self.commit_index = new_commit
            self.commit_epoch_history.append((self.boot_epoch, self.commit_index))
            checkpoint(
                "raft.commit_advanced",
                node_id=self.node_id,
                term=self.current_term,
                old_commit=old_commit,
                new_commit=self.commit_index,
            )
            self._apply_committed()

    def _apply_committed(self) -> None:
        while self.last_applied < self.commit_index:
            next_idx = self.last_applied + 1
            entry = self.log.entry_at(next_idx)
            if entry is None:
                break
            self.state_machine.apply(entry)
            self.last_applied = next_idx

    def _compute_state_at(self, target_index: int) -> dict[str, Any]:
        if target_index == self.last_applied:
            return self.state_machine.dump_snapshot()
        temp_sm = KVStateMachine()
        temp_sm.load_snapshot(self.log.snapshot.state, self.log.snapshot_index)
        for idx in range(self.log.snapshot_index + 1, target_index + 1):
            entry = self.log.entry_at(idx)
            if entry is None:
                raise ValueError(f"Missing log entry {idx} while computing snapshot")
            temp_sm.apply(entry)
        return temp_sm.dump_snapshot()

    def take_snapshot(self, up_to_index: int | None = None) -> Snapshot | None:
        """Compact log up to `up_to_index` (defaults to `last_applied`), keeping suffix."""
        if not self.alive:
            return None
        target = self.last_applied if up_to_index is None else min(int(up_to_index), self.last_applied)
        if target <= self.log.snapshot_index:
            return None
        snap_state = self._compute_state_at(target)
        snap = self.log.compact(target, snap_state)
        self._persist()
        checkpoint(
            "raft.snapshot_compacted",
            node_id=self.node_id,
            snapshot_index=snap.last_included_index,
            snapshot_term=snap.last_included_term,
            remaining_entries=len(self.log.entries),
        )
        return snap

    def handle_install_snapshot(self, req: InstallSnapshotRequest) -> InstallSnapshotResponse:
        checkpoint(
            "raft.install_snapshot_received",
            node_id=self.node_id,
            leader_id=req.leader_id,
            term=req.term,
            last_included_index=req.last_included_index,
            last_included_term=req.last_included_term,
        )

        if req.term < self.current_term:
            return InstallSnapshotResponse(
                term=self.current_term,
                follower_id=self.node_id,
                accepted=False,
                match_index=self.commit_index,
            )

        if req.term > self.current_term or self.role != Role.FOLLOWER:
            self._become_follower(req.term, leader_id=req.leader_id)
        else:
            self.leader_id = req.leader_id
            self._reset_election_timer()

        # Monotonicity guard: ignore stale/duplicate snapshot that would regress commitIndex
        if req.last_included_index <= self.commit_index or req.last_included_index <= self.log.snapshot_index:
            return InstallSnapshotResponse(
                term=self.current_term,
                follower_id=self.node_id,
                accepted=True,
                match_index=max(self.commit_index, self.log.snapshot_index),
            )

        self.log.install_snapshot(
            req.last_included_index,
            req.last_included_term,
            req.data,
        )
        self.state_machine.load_snapshot(req.data, req.last_included_index)

        old_commit = self.commit_index
        self.commit_index = max(self.commit_index, req.last_included_index)
        self.last_applied = max(self.last_applied, req.last_included_index)
        if self.commit_index > old_commit:
            self.commit_epoch_history.append((self.boot_epoch, self.commit_index))
            checkpoint(
                "raft.commit_advanced",
                node_id=self.node_id,
                term=self.current_term,
                old_commit=old_commit,
                new_commit=self.commit_index,
            )

        self._persist()
        self._apply_committed()
        return InstallSnapshotResponse(
            term=self.current_term,
            follower_id=self.node_id,
            accepted=True,
            match_index=self.log.snapshot_index,
        )

    def handle_install_snapshot_response(self, resp: InstallSnapshotResponse) -> list[tuple[str, Any]]:
        if resp.term > self.current_term:
            self._become_follower(resp.term)
            return []
        if self.role != Role.LEADER or resp.term != self.current_term:
            return []

        if resp.accepted:
            peer = resp.follower_id
            self.match_index[peer] = max(self.match_index.get(peer, 0), resp.match_index)
            self.next_index[peer] = max(
                self.next_index.get(peer, 1),
                self.match_index[peer] + 1,
            )
            self._advance_leader_commit()
            if self.next_index[peer] <= self.log.last_log_index():
                return [(peer, self.build_replication_rpc_for_peer(peer))]
        return []

    def crash(self) -> None:
        self.alive = False
        self.role = Role.FOLLOWER
        self.votes_received.clear()

    def restart(self) -> None:
        """Recover node strictly from durable storage (resets volatile state)."""
        state = self.storage.load_state()
        self.current_term = int(state["current_term"])
        self.voted_for = state["voted_for"]
        self.log = RaftLog(snapshot=state["snapshot"], entries=state["entries"])

        self.boot_epoch += 1
        self.role = Role.FOLLOWER
        self.leader_id = None
        self.votes_received.clear()
        self.next_index.clear()
        self.match_index.clear()
        self._reset_election_timer()

        self.state_machine.load_snapshot(
            self.log.snapshot.state,
            self.log.snapshot_index,
        )
        self.commit_index = self.log.snapshot_index
        self.last_applied = self.log.snapshot_index
        self.commit_epoch_history.append((self.boot_epoch, self.commit_index))
        self.alive = True

        checkpoint(
            "raft.node_restarted",
            node_id=self.node_id,
            current_term=self.current_term,
            voted_for=self.voted_for,
            snapshot_index=self.log.snapshot_index,
        )
