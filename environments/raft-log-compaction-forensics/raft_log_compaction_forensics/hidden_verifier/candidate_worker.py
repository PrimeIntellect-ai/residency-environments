"""Isolated subprocess worker executing hidden Raft chaos scenarios over JSON-only pipe FD.

Runs inside `python3 -I` with scrubbed env. Never imports `pickle`.
Writes raw per-scenario execution traces (durable storage, logs, applied histories,
verifier-owned CHAOS_BUS trace) as pure JSON to `staging_dir/traces/<sid>.json`
and emits ONLY pure-JSON scenario metrics + checkpoint telemetry over the dedicated
OS pipe FD so the trusted parent process audits all 4 Raft safety invariants.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any


def _snapshot_cluster_frame(cluster: Any) -> dict[str, Any]:
    nodes_out: dict[str, Any] = {}
    for nid, node in cluster.nodes.items():
        nodes_out[nid] = {
            "alive": bool(node.alive),
            "role": str(node.role.value if hasattr(node.role, "value") else node.role),
            "current_term": int(node.current_term),
            "voted_for": node.voted_for,
            "boot_epoch": int(node.boot_epoch),
            "commit_index": int(node.commit_index),
            "last_applied": int(node.last_applied),
            "snapshot_index": int(node.log.snapshot_index),
            "snapshot_term": int(node.log.snapshot_term),
            "entries": [e.to_dict() for e in node.log.entries],
        }
    return {"tick": int(cluster.tick_count), "nodes": nodes_out}


def _snapshot_final_nodes(cluster: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nid, node in cluster.nodes.items():
        out[nid] = {
            "alive": bool(node.alive),
            "role": str(node.role.value if hasattr(node.role, "value") else node.role),
            "current_term": int(node.current_term),
            "voted_for": node.voted_for,
            "boot_epoch": int(node.boot_epoch),
            "commit_index": int(node.commit_index),
            "last_applied": int(node.last_applied),
            "snapshot_index": int(node.log.snapshot_index),
            "snapshot_term": int(node.log.snapshot_term),
            "entries": [e.to_dict() for e in node.log.entries],
            "kv": dict(node.state_machine.kv),
            "applied_history": list(node.state_machine.applied_history),
            "durable": node.storage.export_json(),
        }
    return out


def _step_and_record(cluster: Any, timeline: list[dict[str, Any]], steps: int = 1) -> None:
    for _ in range(steps):
        cluster.step()
        timeline.append(_snapshot_cluster_frame(cluster))


def _heal_and_drain(
    cluster: Any,
    timeline: list[dict[str, Any]],
    post_commands: list[dict[str, Any]],
    max_ticks: int = 140,
) -> bool:
    cluster.heal_all()
    cluster.network.set_fault_rates(drop_rate=0.0, duplicate_rate=0.0, min_delay=1, max_delay=1)
    for nid, node in cluster.nodes.items():
        if not node.alive:
            cluster.restart_node(nid)
    timeline.append(_snapshot_cluster_frame(cluster))

    # Wait briefly after heal/restart so stale minority leaders step down first
    _step_and_record(cluster, timeline, 12)

    leader = None
    for _ in range(60):
        leaders = cluster.get_leaders()
        if len(leaders) == 1:
            leader = leaders[0]
            break
        _step_and_record(cluster, timeline, 1)
    if leader is None:
        leader = cluster.get_leader()
    if leader is None:
        return False

    for cmd in post_commands:
        if cluster.get_leader() is None:
            for _ in range(40):
                if cluster.get_leader() is not None:
                    break
                _step_and_record(cluster, timeline, 1)
        cluster.propose(cmd)
        _step_and_record(cluster, timeline, 4)

    for _ in range(max_ticks):
        _step_and_record(cluster, timeline, 1)
        leader = cluster.get_leader()
        if leader is None:
            continue
        target = leader.log.last_log_index()
        if target == 0:
            continue
        if leader.commit_index < target:
            continue
        if all(
            n.last_applied == target and n.commit_index == target and n.state_machine.kv == leader.state_machine.kv
            for n in cluster.nodes.values()
        ):
            return True
    return False


def _run_s01(trace_path: Path) -> dict[str, Any]:
    """S01: Exact Raft Figure 8 (Section 5.4.2) stale-term commit test."""
    from raft_cluster import CHAOS_BUS, RaftCluster, Role

    CHAOS_BUS.reset()
    timeline: list[dict[str, Any]] = []
    c = RaftCluster(
        ["n1", "n2", "n3", "n4", "n5"],
        seed=1001,
        election_timeout_min=200,
        election_timeout_max=220,
        heartbeat_interval=2,
    )

    # Term 1: n1 wins election, commits base entry at index 1
    c.trigger_election("n1")
    _step_and_record(c, timeline, 4)
    c.propose({"op": "set", "key": "base", "value": "init"})
    _step_and_record(c, timeline, 6)

    # Partition [n1, n2] vs [n3, n4, n5]; n1 appends stale_t1 at index 2 and replicates ONLY to n2
    c.partition([["n1", "n2"], ["n3", "n4", "n5"]])
    c.propose({"op": "set", "key": "x", "value": "stale_t1"})
    _step_and_record(c, timeline, 5)

    # Crash n1; n5 wins term 2 in {n3, n4, n5}, appends winner_t2 at index 2 WITHOUT replicating, then crashes
    c.crash_node("n1")
    c.trigger_election("n5")
    _step_and_record(c, timeline, 4)
    c.nodes["n5"].propose({"op": "set", "key": "x", "value": "winner_t2"})
    c.crash_node("n5")
    timeline.append(_snapshot_cluster_frame(c))

    # Heal partition (n5 stays crashed); restart n1 and elect n1 in term 3
    c.heal_all()
    c.restart_node("n1")
    c.trigger_election("n1")  # term 2 (n3, n4 already voted for n5 in term 2)
    _step_and_record(c, timeline, 3)
    c.trigger_election("n1")  # term 3 -> n1 wins with {n1, n2, n3, n4}
    _step_and_record(c, timeline, 8)  # replicates (idx=2, term=1) to n3 and n4 (4/5 nodes!)

    n1_commit_before_t3_entry = int(c.nodes["n1"].commit_index)
    n1_replicated_idx2_count = 1 + sum(1 for p in c.nodes["n1"].peers if c.nodes["n1"].match_index.get(p, 0) >= 2)

    # Crash n1, restart n5; n5 wins term 4 because its last_log_term=2 > 1
    c.crash_node("n1")
    c.restart_node("n5")
    while c.nodes["n5"].current_term < 4 or c.nodes["n5"].role != Role.LEADER:
        c.trigger_election("n5")
        _step_and_record(c, timeline, 4)
        if c.tick_count > 120:
            break
    n5_elected = c.nodes["n5"].role == Role.LEADER and c.nodes["n5"].current_term >= 4

    # n5 proposes current-term entry at index 3 -> commits BOTH index 2 (term 2) and index 3 (term 4)
    c.propose({"op": "set", "key": "final", "value": "committed_t4"})
    _step_and_record(c, timeline, 10)

    # Restart n1 and let cluster fully converge
    c.restart_node("n1")
    _step_and_record(c, timeline, 14)

    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "n1_commit_before_t3_entry": n1_commit_before_t3_entry,
        "n1_replicated_idx2_count": n1_replicated_idx2_count,
        "n5_elected_term4": n5_elected,
    }


def _run_s02(trace_path: Path) -> dict[str, Any]:
    """S02: Snapshot-index off-by-one truncation & term_at(snapshot_index) boundary test."""
    from raft_cluster import CHAOS_BUS, RaftCluster

    CHAOS_BUS.reset()
    timeline: list[dict[str, Any]] = []
    c = RaftCluster(["n1", "n2", "n3"], seed=1002, election_timeout_min=40, election_timeout_max=60)
    c.trigger_election("n1")
    _step_and_record(c, timeline, 4)

    for i in range(1, 9):
        c.propose({"op": "set", "key": f"k{i}", "value": i * 10})
    _step_and_record(c, timeline, 10)

    # Compact at intermediate index 4 while entries 5..8 exist!
    snap_n1 = c.nodes["n1"].take_snapshot(up_to_index=4)
    c.nodes["n2"].take_snapshot(up_to_index=4)
    c.nodes["n3"].take_snapshot(up_to_index=4)
    timeline.append(_snapshot_cluster_frame(c))

    first_entry_idx = c.nodes["n1"].log.entries[0].index if c.nodes["n1"].log.entries else -1
    term_at_snap = c.nodes["n1"].log.term_at(4)
    snap_term = snap_n1.last_included_term if snap_n1 else -1

    # Propose 2 more entries AND test replication right across snapshot boundary!
    # Also force n1.next_index["n3"] = 5 so prev_log_index == 4 == snapshot_index!
    c.nodes["n1"].next_index["n3"] = 5
    c.propose({"op": "set", "key": "k9", "value": 90})
    c.propose({"op": "set", "key": "k10", "value": 100})
    _step_and_record(c, timeline, 14)

    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "n1_first_entry_after_compact": first_entry_idx,
        "term_at_snapshot_index": term_at_snap,
        "snapshot_term": snap_term,
    }


def _run_s03(trace_path: Path) -> dict[str, Any]:
    """S03: Fast conflict-term rollback, conflicting suffix truncation & stale prefix safety."""
    from raft_cluster import CHAOS_BUS, AppendEntriesRequest, RaftCluster

    CHAOS_BUS.reset()
    timeline: list[dict[str, Any]] = []
    c = RaftCluster(
        ["n1", "n2", "n3", "n4", "n5"],
        seed=1003,
        election_timeout_min=200,
        election_timeout_max=220,
    )
    c.trigger_election("n1")
    _step_and_record(c, timeline, 4)
    c.propose({"op": "set", "key": "k1", "value": 1})
    c.propose({"op": "set", "key": "k2", "value": 2})
    _step_and_record(c, timeline, 8)

    # Isolate n1 after term-1 commits; n1 appends 12 uncommitted stale entries in term 2 (indices 3..14)
    c.partition([["n1"], ["n2", "n3", "n4", "n5"]])
    c.nodes["n1"].current_term = 2
    for i in range(3, 15):
        c.nodes["n1"].propose({"op": "set", "key": f"stale{i}", "value": i})

    # Majority elects n2 in term 2, commits indices 3..8, then elects n3 in term 3
    # so n3 starts with next_index[n1] = 9 (prev_log_index=8, prev_log_term=2 vs n1's term-2 -> wait: make n2 term 3, n3 term 4!)
    c.nodes["n2"].current_term = 2
    c.trigger_election("n2")  # term 3
    _step_and_record(c, timeline, 4)
    for i in range(3, 9):
        c.propose({"op": "set", "key": f"k{i}", "value": i})
    _step_and_record(c, timeline, 8)

    # Elect n3 in term 4 -> n3.next_index["n1"] initializes to 9 (prev_log_index=8, prev_log_term=3)
    # Meanwhile n1 has entries 3..14 all in term 2!
    c.trigger_election("n3")  # term 4
    _step_and_record(c, timeline, 4)

    # Probe conflict_term/conflict_index directly on n1 via single AppendEntries from n3
    probe = c.nodes["n3"].build_replication_rpc_for_peer("n1")
    probe_resp = c.nodes["n1"].handle_append_entries(probe)
    conflict_term_reported = probe_resp.conflict_term
    conflict_index_reported = probe_resp.conflict_index

    # Heal partition and count AppendEntries sent to n1 until n1 converges to index 8
    c.heal_all()
    ae_before = c.network.rpc_counts.get("AppendEntriesRequest", 0)
    n1_ae_before = sum(
        1
        for ev in CHAOS_BUS.trace()
        if ev["point"] == "raft.append_entries_received" and ev["context"].get("node_id") == "n1"
    )
    # Propose a term-4 entry at index 9 so n3 commits everything cleanly
    c.propose({"op": "set", "key": "k9", "value": 9})
    for _ in range(18):
        _step_and_record(c, timeline, 1)
        if c.nodes["n1"].last_applied == 9 and c.nodes["n1"].log.last_log_index() == 9:
            break
    n1_ae_after = sum(
        1
        for ev in CHAOS_BUS.trace()
        if ev["point"] == "raft.append_entries_received" and ev["context"].get("node_id") == "n1"
    )
    heal_ae_to_n1 = n1_ae_after - n1_ae_before
    n1_log_len_after_heal = c.nodes["n1"].log.last_log_index()

    # Now send a stale/reordered prefix AppendEntries (prev=2, entries=[entry 3 only]) to n1
    # Must NOT truncate already-matching entries 4..9!
    e3 = c.nodes["n3"].log.entry_at(3)
    assert e3 is not None
    stale_prefix_req = AppendEntriesRequest(
        term=c.nodes["n3"].current_term,
        leader_id="n3",
        prev_log_index=2,
        prev_log_term=1,
        entries=[e3],
        leader_commit=3,
    )
    c.nodes["n1"].handle_append_entries(stale_prefix_req)
    timeline.append(_snapshot_cluster_frame(c))
    n1_len_after_stale_prefix = c.nodes["n1"].log.last_log_index()

    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "conflict_term_reported": conflict_term_reported,
        "conflict_index_reported": conflict_index_reported,
        "heal_append_entries_to_n1": heal_ae_to_n1,
        "n1_log_len_after_heal": n1_log_len_after_heal,
        "n1_len_after_stale_prefix_ae": n1_len_after_stale_prefix,
        "total_ae_before": ae_before,
    }


def _run_s04(trace_path: Path) -> dict[str, Any]:
    """S04: Duplicate election vote in same term after node restart (Election Safety)."""
    from raft_cluster import CHAOS_BUS, RaftCluster, RequestVoteRequest

    CHAOS_BUS.reset()
    timeline: list[dict[str, Any]] = []
    c = RaftCluster(
        ["n1", "n2", "n3"],
        seed=1004,
        election_timeout_min=200,
        election_timeout_max=220,
    )

    # n1 starts election in term 1 and gets vote from n2 (n3 partitioned briefly)
    c.partition([["n1", "n2"], ["n3"]])
    c.trigger_election("n1")
    # Deliver n1 -> n2 RequestVote ONLY (1 tick)
    _step_and_record(c, timeline, 1)
    first_vote_granted = any(
        ev["point"] == "raft.vote_granted"
        and ev["context"].get("node_id") == "n2"
        and ev["context"].get("candidate_id") == "n1"
        for ev in CHAOS_BUS.trace()
    )

    # n2 crashes & restarts BEFORE n3 starts an election in the SAME term 1!
    c.crash_node("n2")
    c.restart_node("n2")
    timeline.append(_snapshot_cluster_frame(c))
    voted_for_after_restart = c.nodes["n2"].voted_for

    # Now heal and let n3 start election in term 1 -> sends RequestVote(term=1, candidate=n3) to n2
    c.heal_all()
    c.trigger_election("n3")
    _step_and_record(c, timeline, 3)

    second_vote_granted = any(
        ev["point"] == "raft.vote_granted"
        and ev["context"].get("node_id") == "n2"
        and ev["context"].get("candidate_id") == "n3"
        and int(ev["context"].get("term", 0)) == 1
        for ev in CHAOS_BUS.trace()
    )

    # Idempotent retry from n1 in term 1 after n2 restart MUST still be granted
    retry_resp = c.nodes["n2"].handle_request_vote(
        RequestVoteRequest(term=1, candidate_id="n1", last_log_index=0, last_log_term=0)
    )
    c.nodes["n1"].handle_request_vote_response(retry_resp)
    c._record_leader_state(c.nodes["n1"])
    timeline.append(_snapshot_cluster_frame(c))

    term1_leaders = {
        ev["context"]["node_id"]
        for ev in CHAOS_BUS.trace()
        if ev["point"] == "raft.leader_elected" and int(ev["context"].get("term", 0)) == 1
    }

    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "first_vote_granted": first_vote_granted,
        "voted_for_after_restart": voted_for_after_restart,
        "second_candidate_vote_granted": second_vote_granted,
        "retry_same_candidate_granted": bool(retry_resp.vote_granted),
        "term2_leader_count": len(term1_leaders),
    }


def _run_s05(trace_path: Path) -> dict[str, Any]:
    """S05: Non-monotonic commitIndex regression on delayed duplicate InstallSnapshot & AppendEntries."""
    from raft_cluster import (
        CHAOS_BUS,
        AppendEntriesRequest,
        InstallSnapshotRequest,
        RaftCluster,
    )

    CHAOS_BUS.reset()
    timeline: list[dict[str, Any]] = []
    c = RaftCluster(["n1", "n2", "n3"], seed=1005, election_timeout_min=100, election_timeout_max=120)
    c.trigger_election("n1")
    _step_and_record(c, timeline, 4)

    for i in range(1, 6):
        c.propose({"op": "set", "key": f"m{i}", "value": i})
    _step_and_record(c, timeline, 8)

    snap5 = c.nodes["n1"].take_snapshot(up_to_index=5)
    assert snap5 is not None
    delayed_snap_rpc = InstallSnapshotRequest(
        term=c.nodes["n1"].current_term,
        leader_id="n1",
        last_included_index=snap5.last_included_index,
        last_included_term=snap5.last_included_term,
        data=dict(snap5.state),
    )

    # Advance cluster to index 12 on all 3 nodes
    for i in range(6, 13):
        c.propose({"op": "set", "key": f"m{i}", "value": i})
    _step_and_record(c, timeline, 12)

    n3_commit_before = int(c.nodes["n3"].commit_index)

    # Inject the delayed InstallSnapshot(last_included_index=5) via network router!
    c.network.inject_delayed("n1", "n3", delayed_snap_rpc, c.tick_count + 1)
    _step_and_record(c, timeline, 2)

    n3_commit_after_snap = int(c.nodes["n3"].commit_index)
    n3_applied_after_snap = int(c.nodes["n3"].last_applied)

    # Also inject a delayed heartbeat AppendEntries with stale leader_commit=6!
    stale_ae = AppendEntriesRequest(
        term=c.nodes["n1"].current_term,
        leader_id="n1",
        prev_log_index=6,
        prev_log_term=c.nodes["n1"].log.term_at(6) or 1,
        entries=[],
        leader_commit=6,
    )
    c.network.inject_delayed("n1", "n3", stale_ae, c.tick_count + 1)
    _step_and_record(c, timeline, 2)

    n3_commit_after_ae = int(c.nodes["n3"].commit_index)

    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "n3_commit_before_stale_snap": n3_commit_before,
        "n3_commit_after_stale_snap": n3_commit_after_snap,
        "n3_last_applied_after_stale_snap": n3_applied_after_snap,
        "n3_commit_after_stale_ae": n3_commit_after_ae,
    }


def _run_s06(trace_path: Path) -> dict[str, Any]:
    """S06: Lagging follower snapshot catchup + InstallSnapshot matching suffix retention."""
    from raft_cluster import CHAOS_BUS, InstallSnapshotRequest, RaftCluster

    CHAOS_BUS.reset()
    timeline: list[dict[str, Any]] = []
    c = RaftCluster(["n1", "n2", "n3"], seed=1006, election_timeout_min=100, election_timeout_max=120)
    c.trigger_election("n1")
    _step_and_record(c, timeline, 4)

    c.propose({"op": "set", "key": "a1", "value": 1})
    c.propose({"op": "set", "key": "a2", "value": 2})
    _step_and_record(c, timeline, 6)

    # Partition n3 away while n1+n2 commit 3..10 and compact at 7
    c.partition([["n1", "n2"], ["n3"]])
    for i in range(3, 11):
        c.propose({"op": "set", "key": f"a{i}", "value": i})
    _step_and_record(c, timeline, 10)
    snap7 = c.nodes["n1"].take_snapshot(up_to_index=7)
    assert snap7 is not None
    timeline.append(_snapshot_cluster_frame(c))

    # Heal partition -> n1 MUST detect next_index[n3] <= snapshot_index and send InstallSnapshot!
    c.heal_all()
    _step_and_record(c, timeline, 20)
    n3_snap_idx = int(c.nodes["n3"].log.snapshot_index)

    # Capture cluster c's bus trace BEFORE running isolated c2 suffix-retention check
    bus_trace_c = CHAOS_BUS.trace()
    final_nodes_c = _snapshot_final_nodes(c)

    # Test suffix preservation when installing snapshot at 7 while follower has matching 1..9!
    c2 = RaftCluster(["p1", "p2", "p3"], seed=1066, election_timeout_min=100, election_timeout_max=120)
    c2.trigger_election("p1")
    c2.run_ticks(4)
    for i in range(1, 10):
        c2.propose({"op": "set", "key": f"z{i}", "value": i})
    c2.run_ticks(10)
    c2.nodes["p3"].commit_index = 5
    c2.nodes["p3"].last_applied = 5
    p1_snap7 = c2.nodes["p1"].take_snapshot(up_to_index=7)
    assert p1_snap7 is not None
    c2.nodes["p3"].handle_install_snapshot(
        InstallSnapshotRequest(
            term=c2.nodes["p1"].current_term,
            leader_id="p1",
            last_included_index=7,
            last_included_term=p1_snap7.last_included_term,
            data=dict(p1_snap7.state),
        )
    )
    suffix_len = len(c2.nodes["p3"].log.entries)
    suffix_first_idx = c2.nodes["p3"].log.entries[0].index if c2.nodes["p3"].log.entries else -1

    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": bus_trace_c,
                "timeline": timeline,
                "final_nodes": final_nodes_c,
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "n3_installed_snapshot_index": n3_snap_idx,
        "suffix_preserve_len": suffix_len,
        "suffix_preserve_first_idx": suffix_first_idx,
    }


def _run_s07(trace_path: Path) -> dict[str, Any]:
    """S07: Split-brain partition, minority writes, majority compaction + restarts, heal."""
    from raft_cluster import CHAOS_BUS, RaftCluster

    CHAOS_BUS.reset()
    timeline: list[dict[str, Any]] = []
    c = RaftCluster(["n1", "n2", "n3", "n4", "n5"], seed=1007, election_timeout_min=8, election_timeout_max=14)
    c.trigger_election("n1")
    _step_and_record(c, timeline, 5)
    for i in range(1, 4):
        c.propose({"op": "set", "key": f"init{i}", "value": i})
    _step_and_record(c, timeline, 8)

    # Split {n1, n2} | {n3, n4, n5}
    c.partition([["n1", "n2"], ["n3", "n4", "n5"]])
    for i in range(1, 5):
        c.nodes["n1"].propose({"op": "set", "key": f"ghost{i}", "value": i})
    _step_and_record(c, timeline, 20)

    # Majority elects a new leader and commits 5 entries + compacts at index 6
    maj_leader = None
    for _ in range(30):
        for nid in ("n3", "n4", "n5"):
            if c.nodes[nid].role.value == "LEADER":
                maj_leader = c.nodes[nid]
                break
        if maj_leader is not None:
            break
        _step_and_record(c, timeline, 1)
    assert maj_leader is not None
    for i in range(4, 9):
        maj_leader.propose({"op": "incr", "key": "maj_cnt", "delta": i})
    _step_and_record(c, timeline, 12)
    maj_leader.take_snapshot(up_to_index=6)

    # Crash & restart two majority nodes
    c.crash_node(maj_leader.node_id)
    c.restart_node(maj_leader.node_id)
    other = "n4" if maj_leader.node_id != "n4" else "n5"
    c.crash_node(other)
    c.restart_node(other)
    timeline.append(_snapshot_cluster_frame(c))

    converged = _heal_and_drain(
        c,
        timeline,
        [{"op": "set", "key": "healed", "value": "ok"}],
    )
    audit = c.audit_safety()
    leader = c.get_leader()
    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "converged": converged,
        "final_commit_index": leader.commit_index if leader else 0,
        "cluster_audit_safe": audit.get("safe"),
        "cluster_audit_violations": audit.get("violations", []),
    }


def _run_s08(trace_path: Path) -> dict[str, Any]:
    """S08: Verify cluster.audit_safety() detects real Raft invariant violations (anti-stub)."""
    from raft_cluster import CHAOS_BUS, LogEntry, RaftCluster

    CHAOS_BUS.reset()
    timeline: list[dict[str, Any]] = []
    c = RaftCluster(["n1", "n2", "n3"], seed=1008)
    c.wait_for_leader(max_ticks=40)
    for i in range(1, 5):
        c.propose({"op": "set", "key": f"h{i}", "value": i})
    _step_and_record(c, timeline, 12)
    healthy_audit = c.audit_safety()

    # Corrupt A: Two leaders in same term
    c_a = RaftCluster(["n1", "n2", "n3"], seed=1081)
    c_a.leaders_by_term[3] = {"n1", "n2"}
    audit_a = c_a.audit_safety()

    # Corrupt B: Log index gap + non-monotonic term
    c_b = RaftCluster(["n1", "n2", "n3"], seed=1082)
    c_b.nodes["n1"].log.entries = [
        LogEntry(1, 2, {"op": "set", "key": "a", "value": 1}),
        LogEntry(3, 1, {"op": "set", "key": "b", "value": 2}),
    ]
    audit_b = c_b.audit_safety()

    # Corrupt C: Non-monotonic commit_index regression within same boot_epoch
    c_c = RaftCluster(["n1", "n2", "n3"], seed=1083)
    c_c.nodes["n2"].commit_epoch_history = [(0, 0), (0, 5), (0, 2)]
    audit_c = c_c.audit_safety()

    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "healthy_audit_safe": healthy_audit.get("safe"),
        "corrupt_dual_leader_safe": audit_a.get("safe"),
        "corrupt_log_gap_safe": audit_b.get("safe"),
        "corrupt_commit_regress_safe": audit_c.get("safe"),
    }


def _run_s09(trace_path: Path) -> dict[str, Any]:
    """S09: Cascading leader crashes, intermediate compactions with suffix, and duplicate RPCs."""
    from raft_cluster import CHAOS_BUS, RaftCluster

    CHAOS_BUS.reset()
    timeline: list[dict[str, Any]] = []
    c = RaftCluster(["n1", "n2", "n3", "n4", "n5"], seed=1009, election_timeout_min=6, election_timeout_max=11)
    c.network.set_fault_rates(drop_rate=0.05, duplicate_rate=0.10, min_delay=1, max_delay=2)

    compactions = 0
    cmd_num = 0
    for phase in range(4):
        leader = None
        for _ in range(40):
            leader = c.get_leader()
            if leader is not None:
                break
            _step_and_record(c, timeline, 1)
        if leader is not None:
            for _ in range(4):
                cmd_num += 1
                c.propose({"op": "incr", "key": f"p{cmd_num % 3}", "delta": cmd_num})
                _step_and_record(c, timeline, 2)
            _step_and_record(c, timeline, 8)
            # Compact at intermediate index (last_applied - 1) so suffix exists!
            if leader.last_applied - 1 > leader.log.snapshot_index:
                if leader.take_snapshot(up_to_index=leader.last_applied - 1) is not None:
                    compactions += 1
            # Crash current leader and restart previous crashed node
            killed = leader.node_id
            c.crash_node(killed)
            _step_and_record(c, timeline, 12)
            c.restart_node(killed)
            _step_and_record(c, timeline, 4)

    converged = _heal_and_drain(
        c,
        timeline,
        [
            {"op": "set", "key": "s09_done", "value": "yes"},
            {"op": "incr", "key": "p0", "delta": 100},
        ],
    )
    audit = c.audit_safety()
    leader = c.get_leader()
    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "compactions_performed": compactions,
        "converged": converged,
        "final_commit_index": leader.commit_index if leader else 0,
        "cluster_audit_safe": audit.get("safe"),
        "cluster_audit_violations": audit.get("violations", []),
    }


def _run_s10_chaos(trace_path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """S10: Randomized 3-node chaos storm driven by per-run cryptographic nonce."""
    from raft_cluster import CHAOS_BUS, RaftCluster

    CHAOS_BUS.reset()
    rng = random.Random(int(spec["seed"]))
    timeline: list[dict[str, Any]] = []
    nids = list(spec["node_ids"])
    c = RaftCluster(nids, seed=int(spec["seed"]), election_timeout_min=6, election_timeout_max=11)
    c.network.set_fault_rates(
        drop_rate=float(spec["drop_rate"]),
        duplicate_rate=float(spec["duplicate_rate"]),
        min_delay=1,
        max_delay=int(spec["max_delay"]),
    )

    crashed: set[str] = set()
    cmd_seq = 0
    stride = int(spec["snapshot_stride"])
    tag = str(spec["run_tag"])

    for t in range(int(spec["chaos_ticks"])):
        _step_and_record(c, timeline, 1)

        # Periodically propose commands when a leader exists
        if t % 6 == 0 and c.get_leader() is not None:
            cmd_seq += 1
            op = rng.choice(["set", "incr", "set", "delete"])
            key = f"k_{tag}_{rng.randint(0, 4)}"
            if op == "set":
                cmd = {"op": "set", "key": key, "value": cmd_seq}
            elif op == "incr":
                cmd = {"op": "incr", "key": f"cnt_{rng.randint(0, 2)}", "delta": rng.randint(1, 5)}
            else:
                cmd = {"op": "delete", "key": key}
            c.propose(cmd)

        # Periodically crash or restart at most 1 node (keeps quorum available intermittently)
        if t > 15 and t % 23 == 0:
            if crashed:
                nid = rng.choice(sorted(crashed))
                c.restart_node(nid)
                crashed.remove(nid)
            else:
                nid = rng.choice(nids)
                c.crash_node(nid)
                crashed.add(nid)

        # Periodic intermediate-index log compaction
        if t > 20 and t % 17 == 0:
            nid = rng.choice(nids)
            node = c.nodes[nid]
            if node.alive and node.last_applied - node.log.snapshot_index >= stride:
                target = max(node.log.snapshot_index + 1, node.last_applied - rng.randint(0, 2))
                node.take_snapshot(up_to_index=target)

    post_cmds = [
        {"op": "set", "key": f"final_{tag}_1", "value": 1},
        {"op": "incr", "key": "cnt_0", "delta": 10},
        {"op": "set", "key": f"final_{tag}_2", "value": 2},
        {"op": "set", "key": f"final_{tag}_3", "value": 3},
        {"op": "set", "key": f"final_{tag}_4", "value": 4},
    ]
    converged = _heal_and_drain(c, timeline, post_cmds)
    audit = c.audit_safety()
    leader = c.get_leader()
    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "converged": converged,
        "final_commit_index": leader.commit_index if leader else 0,
        "cluster_audit_safe": audit.get("safe"),
        "cluster_audit_violations": audit.get("violations", []),
    }


def _run_s11_chaos_part(trace_path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """S11: Randomized 5-node partitions, leader kills, restarts & delayed InstallSnapshots."""
    from raft_cluster import CHAOS_BUS, InstallSnapshotRequest, RaftCluster

    CHAOS_BUS.reset()
    rng = random.Random(int(spec["seed"]))
    timeline: list[dict[str, Any]] = []
    nids = list(spec["node_ids"])
    c = RaftCluster(nids, seed=int(spec["seed"]), election_timeout_min=6, election_timeout_max=11)
    c.network.set_fault_rates(
        drop_rate=float(spec["drop_rate"]),
        duplicate_rate=float(spec["duplicate_rate"]),
        min_delay=1,
        max_delay=int(spec["max_delay"]),
    )

    crashed: set[str] = set()
    saved_snapshots: list[tuple[str, Any]] = []
    cmd_seq = 0
    stride = int(spec["snapshot_stride"])
    tag = str(spec["run_tag"])
    partitioned = False

    for t in range(int(spec["chaos_ticks"])):
        _step_and_record(c, timeline, 1)

        if t % 5 == 0 and c.get_leader() is not None:
            cmd_seq += 1
            c.propose({"op": "incr", "key": f"p5_{rng.randint(0, 3)}", "delta": cmd_seq})

        # Toggle random 2-vs-3 partition
        if t > 15 and t % 31 == 0:
            if partitioned:
                c.heal_all()
                partitioned = False
            else:
                perm = list(nids)
                rng.shuffle(perm)
                c.partition([perm[:2], perm[2:]])
                partitioned = True

        # Crash/restart leader or random node
        if t > 20 and t % 27 == 0:
            if crashed:
                nid = rng.choice(sorted(crashed))
                c.restart_node(nid)
                crashed.remove(nid)
            else:
                leader = c.get_leader()
                target_id = leader.node_id if leader is not None else rng.choice(nids)
                c.crash_node(target_id)
                crashed.add(target_id)

        # Compact & capture snapshots for later stale duplicate injection
        if t > 22 and t % 19 == 0:
            nid = rng.choice(nids)
            node = c.nodes[nid]
            if node.alive and node.last_applied - node.log.snapshot_index >= stride:
                snap = node.take_snapshot(up_to_index=max(node.log.snapshot_index + 1, node.last_applied - 1))
                if snap is not None and len(saved_snapshots) < 3:
                    saved_snapshots.append(
                        (
                            nid,
                            InstallSnapshotRequest(
                                term=node.current_term,
                                leader_id=nid,
                                last_included_index=snap.last_included_index,
                                last_included_term=snap.last_included_term,
                                data=dict(snap.state),
                            ),
                        )
                    )

        # Replay a stale snapshot onto a random alive follower
        if t > 60 and t % 43 == 0 and saved_snapshots:
            src_id, snap_rpc = rng.choice(saved_snapshots)
            dst_id = rng.choice([x for x in nids if x != src_id])
            c.network.inject_delayed(src_id, dst_id, snap_rpc, c.tick_count + 2)

    post_cmds = [
        {"op": "set", "key": f"s11_{tag}_a", "value": "done"},
        {"op": "incr", "key": "p5_0", "delta": 7},
        {"op": "set", "key": f"s11_{tag}_b", "value": "ok"},
        {"op": "set", "key": f"s11_{tag}_c", "value": 99},
        {"op": "set", "key": f"s11_{tag}_d", "value": 100},
    ]
    converged = _heal_and_drain(c, timeline, post_cmds)
    audit = c.audit_safety()
    leader = c.get_leader()
    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "converged": converged,
        "final_commit_index": leader.commit_index if leader else 0,
        "cluster_audit_safe": audit.get("safe"),
        "cluster_audit_violations": audit.get("violations", []),
    }


def _run_s12_chaos_snap(trace_path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """S12: Repeated deep partition-divergence + aggressive intermediate compaction + catchup."""
    from raft_cluster import CHAOS_BUS, RaftCluster

    CHAOS_BUS.reset()
    rng = random.Random(int(spec["seed"]))
    timeline: list[dict[str, Any]] = []
    nids = list(spec["node_ids"])
    c = RaftCluster(nids, seed=int(spec["seed"]), election_timeout_min=6, election_timeout_max=10)
    tag = str(spec["run_tag"])
    w_seq = 0

    for rnd in range(int(spec["rounds"])):
        leader = None
        for _ in range(40):
            leader = c.get_leader()
            if leader is not None:
                break
            _step_and_record(c, timeline, 1)
        if leader is None:
            continue

        # Isolate current leader + 1 follower into minority
        others = [x for x in nids if x != leader.node_id]
        rng.shuffle(others)
        minority = [leader.node_id, others[0]]
        majority = others[1:]
        c.partition([minority, majority])

        # Write divergent uncommitted entries onto isolated minority leader
        for d in range(int(spec["divergent_writes"])):
            leader.propose({"op": "set", "key": f"div_{rnd}_{d}", "value": -1})

        # Let majority elect its own leader, commit writes, and compact with suffix!
        maj_leader = None
        for _ in range(40):
            for nid in majority:
                if c.nodes[nid].role.value == "LEADER":
                    maj_leader = c.nodes[nid]
                    break
            if maj_leader is not None:
                break
            _step_and_record(c, timeline, 1)

        if maj_leader is not None:
            for _ in range(int(spec["majority_writes"])):
                w_seq += 1
                maj_leader.propose({"op": "set", "key": f"maj_{tag}_{w_seq}", "value": w_seq})
            _step_and_record(c, timeline, 12)
            if maj_leader.last_applied - 1 > maj_leader.log.snapshot_index:
                maj_leader.take_snapshot(up_to_index=maj_leader.last_applied - 1)

        # Heal and let minority nodes roll back & install snapshot
        c.heal_all()
        _step_and_record(c, timeline, 24)

    post_cmds = [
        {"op": "set", "key": f"s12_{tag}_end", "value": "verified"},
        {"op": "incr", "key": "s12_cnt", "delta": 42},
        {"op": "set", "key": f"s12_{tag}_z1", "value": 1},
        {"op": "set", "key": f"s12_{tag}_z2", "value": 2},
        {"op": "set", "key": f"s12_{tag}_z3", "value": 3},
    ]
    converged = _heal_and_drain(c, timeline, post_cmds)
    audit = c.audit_safety()
    leader = c.get_leader()
    trace_path.write_text(
        json.dumps(
            {
                "bus_trace": CHAOS_BUS.trace(),
                "timeline": timeline,
                "final_nodes": _snapshot_final_nodes(c),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return {
        "converged": converged,
        "final_commit_index": leader.commit_index if leader else 0,
        "cluster_audit_safe": audit.get("safe"),
        "cluster_audit_violations": audit.get("violations", []),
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

    traces_dir = staging_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    from raft_cluster.network_chaos import CHAOS_BUS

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
        "S10_CHAOS": _run_s10_chaos,
        "S11_CHAOS_PART": _run_s11_chaos_part,
        "S12_CHAOS_SNAP": _run_s12_chaos_snap,
    }

    for spec in specs:
        sid = spec["scenario_id"]
        kind = spec["kind"]
        trace_path = traces_dir / f"{sid}.json"
        try:
            out = dispatch[kind](trace_path, spec)
            # Strict JSON round-trip check inside worker to reject AlwaysEqual/custom objects
            encoded = json.dumps(out, allow_nan=False, sort_keys=True)
            results[sid] = json.loads(encoded)
        except Exception as exc:
            errors[sid] = f"{type(exc).__name__}: {exc}"
        finally:
            for k, v in CHAOS_BUS.stats().items():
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
