"""Multi-node deterministic Raft cluster simulator & safety auditor (Gold Reference)."""

from __future__ import annotations

from typing import Any

from .network_chaos import NetworkChaosRouter
from .node import RaftNode
from .types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    InstallSnapshotRequest,
    InstallSnapshotResponse,
    LogEntry,
    RequestVoteRequest,
    RequestVoteResponse,
    Role,
)


class RaftCluster:
    """Deterministic multi-node Raft cluster with discrete ticks, chaos hooks, and safety audit."""

    def __init__(
        self,
        node_ids: list[str] | None = None,
        seed: int = 42,
        election_timeout_min: int = 6,
        election_timeout_max: int = 12,
        heartbeat_interval: int = 2,
    ) -> None:
        ids = list(node_ids) if node_ids is not None else ["n1", "n2", "n3"]
        self.node_ids: list[str] = ids
        self.tick_count: int = 0
        self.network = NetworkChaosRouter(ids, seed=seed)
        self.nodes: dict[str, RaftNode] = {
            nid: RaftNode(
                node_id=nid,
                peer_ids=ids,
                seed=seed + (idx + 1) * 97,
                election_timeout_min=election_timeout_min,
                election_timeout_max=election_timeout_max,
                heartbeat_interval=heartbeat_interval,
            )
            for idx, nid in enumerate(ids)
        }
        # Historical audit tracking
        self.leaders_by_term: dict[int, set[str]] = {}
        self.leader_log_snapshots: list[dict[str, Any]] = []
        self.first_commit_term_by_idx: dict[int, int] = {}

    def _enqueue(self, src: str, outgoing: list[tuple[str, Any]]) -> None:
        for dst, rpc in outgoing:
            self.network.send(src, dst, rpc, self.tick_count)

    def _record_leader_state(self, node: RaftNode) -> None:
        if node.role == Role.LEADER and node.alive:
            s = self.leaders_by_term.setdefault(node.current_term, set())
            if node.node_id not in s:
                s.add(node.node_id)
                self.leader_log_snapshots.append(
                    {
                        "tick": self.tick_count,
                        "term": node.current_term,
                        "leader_id": node.node_id,
                        "snapshot_index": node.log.snapshot_index,
                        "snapshot_term": node.log.snapshot_term,
                        "entries": [e.to_dict() for e in node.log.entries],
                    }
                )

    def _dispatch_rpc(self, src: str, dst: str, payload: Any) -> None:
        node = self.nodes[dst]
        if not node.alive:
            return
        if isinstance(payload, RequestVoteRequest):
            resp = node.handle_request_vote(payload)
            self._enqueue(dst, [(src, resp)])
        elif isinstance(payload, RequestVoteResponse):
            out = node.handle_request_vote_response(payload)
            self._record_leader_state(node)
            self._enqueue(dst, out)
        elif isinstance(payload, AppendEntriesRequest):
            resp = node.handle_append_entries(payload)
            self._enqueue(dst, [(src, resp)])
        elif isinstance(payload, AppendEntriesResponse):
            out = node.handle_append_entries_response(payload)
            self._enqueue(dst, out)
        elif isinstance(payload, InstallSnapshotRequest):
            resp = node.handle_install_snapshot(payload)
            self._enqueue(dst, [(src, resp)])
        elif isinstance(payload, InstallSnapshotResponse):
            out = node.handle_install_snapshot_response(payload)
            self._enqueue(dst, out)

    def step(self) -> None:
        """Advance cluster by 1 logical tick: deliver ready RPCs, then tick nodes."""
        self.tick_count += 1
        ready = self.network.deliver_ready(self.tick_count)
        for env in ready:
            self._dispatch_rpc(env.src, env.dst, env.payload)

        for nid in self.node_ids:
            node = self.nodes[nid]
            if not node.alive:
                continue
            out = node.tick()
            self._record_leader_state(node)
            self._enqueue(nid, out)

        for node in self.nodes.values():
            if node.alive and node.commit_index > 0:
                for c_idx in range(1, node.commit_index + 1):
                    if c_idx not in self.first_commit_term_by_idx:
                        self.first_commit_term_by_idx[c_idx] = node.current_term

    def run_ticks(self, ticks: int) -> None:
        for _ in range(ticks):
            self.step()

    def get_leaders(self) -> list[RaftNode]:
        return [
            self.nodes[nid] for nid in self.node_ids if self.nodes[nid].alive and self.nodes[nid].role == Role.LEADER
        ]

    def get_leader(self) -> RaftNode | None:
        leaders = self.get_leaders()
        if not leaders:
            return None
        leaders.sort(key=lambda n: n.current_term, reverse=True)
        return leaders[0]

    def wait_for_leader(self, max_ticks: int = 80) -> RaftNode | None:
        for _ in range(max_ticks):
            leader = self.get_leader()
            if leader is not None:
                return leader
            self.step()
        return self.get_leader()

    def propose(self, command: dict[str, Any], trigger_replicate: bool = True) -> LogEntry | None:
        leader = self.get_leader()
        if leader is None:
            return None
        entry = leader.propose(command)
        if entry is not None and trigger_replicate:
            self._enqueue(leader.node_id, leader.build_replication_rpcs())
        return entry

    def crash_node(self, node_id: str) -> None:
        self.nodes[node_id].crash()

    def restart_node(self, node_id: str) -> None:
        self.nodes[node_id].restart()

    def partition(self, groups: list[list[str] | set[str]]) -> None:
        self.network.partition(groups)

    def heal_all(self) -> None:
        self.network.heal_all()

    def trigger_election(self, node_id: str) -> None:
        node = self.nodes[node_id]
        if not node.alive:
            return
        out = node.start_election()
        self._record_leader_state(node)
        self._enqueue(node_id, out)

    def send_replication(self, leader_id: str, peers: list[str] | None = None) -> None:
        leader = self.nodes[leader_id]
        if not leader.alive or leader.role != Role.LEADER:
            return
        targets = leader.peers if peers is None else [p for p in peers if p != leader_id]
        out = [(p, leader.build_replication_rpc_for_peer(p)) for p in targets]
        self._enqueue(leader_id, out)

    def audit_safety(self) -> dict[str, Any]:
        """Audit Election Safety, Log Matching, Leader Completeness & State Machine Safety."""
        violations: list[str] = []

        # 1. Election Safety: <= 1 leader per term
        for term, leaders in sorted(self.leaders_by_term.items()):
            if len(leaders) > 1:
                violations.append(f"election_safety: multiple leaders in term {term}: {sorted(leaders)}")

        # 2. Log Matching & Contiguity
        all_nodes = [self.nodes[nid] for nid in self.node_ids]
        for node in all_nodes:
            prev_idx = node.log.snapshot_index
            prev_term = node.log.snapshot_term
            for entry in node.log.entries:
                if entry.index != prev_idx + 1:
                    violations.append(f"log_contiguity: {node.node_id} gap {prev_idx} -> {entry.index}")
                if entry.term < prev_term:
                    violations.append(
                        f"log_term_monotonicity: {node.node_id} idx={entry.index} term {entry.term} < {prev_term}"
                    )
                prev_idx = entry.index
                prev_term = entry.term

            # Within-epoch commitIndex monotonicity
            last_epoch = -1
            last_ci = -1
            for epoch, ci in node.commit_epoch_history:
                if epoch == last_epoch and ci < last_ci:
                    violations.append(f"commit_monotonicity: {node.node_id} epoch={epoch} regressed {last_ci} -> {ci}")
                last_epoch = epoch
                last_ci = ci

        # Pairwise Log Matching check across current node logs
        for i in range(len(all_nodes)):
            for j in range(i + 1, len(all_nodes)):
                a = all_nodes[i]
                b = all_nodes[j]
                min_shared = max(a.log.snapshot_index, b.log.snapshot_index) + 1
                max_shared = min(a.log.last_log_index(), b.log.last_log_index())
                matched_up_to = 0
                for idx in range(max_shared, min_shared - 1, -1):
                    if a.log.term_at(idx) == b.log.term_at(idx):
                        matched_up_to = idx
                        break
                if matched_up_to > 0:
                    for idx in range(min_shared, matched_up_to + 1):
                        ea = a.log.entry_at(idx)
                        eb = b.log.entry_at(idx)
                        if ea is not None and eb is not None:
                            if ea.term != eb.term or ea.command != eb.command:
                                violations.append(
                                    f"log_matching: {a.node_id} vs {b.node_id} diverge at idx={idx} below matched idx={matched_up_to}"
                                )
                                break

        # 3. State Machine Safety: no two nodes applied different commands at same index
        applied_by_idx: dict[int, tuple[int, dict[str, Any], str]] = {}
        for node in all_nodes:
            for item in node.state_machine.applied_history:
                idx = int(item["index"])
                term = int(item["term"])
                cmd = item["command"]
                if idx in applied_by_idx:
                    p_term, p_cmd, p_nid = applied_by_idx[idx]
                    if p_term != term or p_cmd != cmd:
                        violations.append(
                            f"state_machine_safety: idx={idx} {p_nid} applied ({p_term},{p_cmd}) vs {node.node_id} ({term},{cmd})"
                        )
                else:
                    applied_by_idx[idx] = (term, cmd, node.node_id)

        # 4. Leader Completeness: every entry committed in term T_c must appear in every leader with term > T_c
        for idx, (e_term, e_cmd, _) in sorted(applied_by_idx.items()):
            eff_commit_term = max(e_term, self.first_commit_term_by_idx.get(idx, e_term))
            for snap in self.leader_log_snapshots:
                if snap["term"] <= eff_commit_term:
                    continue
                if idx <= snap["snapshot_index"]:
                    continue
                found = None
                for entry in snap["entries"]:
                    if entry["index"] == idx:
                        found = entry
                        break
                if found is None or found["term"] != e_term or found["command"] != e_cmd:
                    violations.append(
                        f"leader_completeness: leader {snap['leader_id']} in term {snap['term']} missing committed idx={idx} term={e_term}"
                    )

        return {
            "safe": len(violations) == 0,
            "violations": sorted(set(violations)),
            "leaders_by_term": {str(k): sorted(v) for k, v in sorted(self.leaders_by_term.items())},
            "applied_index_count": len(applied_by_idx),
        }
