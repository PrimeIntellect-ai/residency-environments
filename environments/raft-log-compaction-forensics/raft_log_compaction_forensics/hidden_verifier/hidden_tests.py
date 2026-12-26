"""Hidden Deterministic + Randomized Chaos Scenarios & Independent Parent-Side Raft Safety Oracle.

Evaluates candidate Raft implementations purely from:
1. Pure-JSON scenario metrics returned over the isolated OS pipe FD, AND
2. Direct parent-process read-only inspection of per-scenario JSON execution traces
   (written to staging_dir/traces/<sid>.json), independently auditing all four
   formal Raft safety invariants:
   - Election Safety (<= 1 leader per term; no node votes twice in same term)
   - Log Matching (index contiguity, monotonic terms, prefix agreement)
   - Leader Completeness (every committed entry appears in every higher-term leader)
   - State Machine Safety (unique command per index, monotonic commitIndex/lastApplied,
     and independent parent KV replay agreement)
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

REQUIRED_CHECKPOINTS = (
    "raft.election_started",
    "raft.vote_granted",
    "raft.leader_elected",
    "raft.append_entries_received",
    "raft.append_entries_conflict",
    "raft.commit_advanced",
    "raft.snapshot_compacted",
    "raft.install_snapshot_received",
    "raft.node_restarted",
)


def _derive_seed(run_nonce: str, tag: str) -> int:
    digest = hashlib.sha256(f"{run_nonce}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_scenario_specs(run_nonce: str) -> list[dict[str, Any]]:
    """Build 9 deterministic bug-targeted + 3 cryptographic nonce-seeded chaos scenarios."""
    specs: list[dict[str, Any]] = [
        {"scenario_id": "S01_figure8_stale_term_commit", "kind": "S01"},
        {"scenario_id": "S02_snapshot_off_by_one_compaction_and_boundary", "kind": "S02"},
        {"scenario_id": "S03_conflict_term_rollback_and_suffix_truncation", "kind": "S03"},
        {"scenario_id": "S04_restart_duplicate_vote_election_safety", "kind": "S04"},
        {"scenario_id": "S05_install_snapshot_non_monotonic_commit_regression", "kind": "S05"},
        {"scenario_id": "S06_lagging_follower_snapshot_catchup_and_suffix", "kind": "S06"},
        {"scenario_id": "S07_split_brain_partition_heal_and_restarts", "kind": "S07"},
        {"scenario_id": "S08_audit_safety_corruption_detection", "kind": "S08"},
        {"scenario_id": "S09_multi_term_cascading_crashes_and_compactions", "kind": "S09"},
    ]

    # S10: Randomized 3-node chaos storm (drops, duplicates, delays, restarts, compactions)
    s10_seed = _derive_seed(run_nonce, "chaos_3node")
    rng10 = random.Random(s10_seed)
    specs.append(
        {
            "scenario_id": "S10_randomized_chaos_storm_3node",
            "kind": "S10_CHAOS",
            "seed": s10_seed,
            "node_ids": ["n1", "n2", "n3"],
            "chaos_ticks": rng10.randint(150, 190),
            "drop_rate": round(rng10.uniform(0.06, 0.14), 3),
            "duplicate_rate": round(rng10.uniform(0.08, 0.16), 3),
            "max_delay": rng10.randint(2, 4),
            "snapshot_stride": rng10.randint(3, 6),
            "run_tag": run_nonce[:8],
        }
    )

    # S11: Randomized 5-node partition + leader-kill + duplicate InstallSnapshot storm
    s11_seed = _derive_seed(run_nonce, "chaos_5node_part")
    rng11 = random.Random(s11_seed)
    specs.append(
        {
            "scenario_id": "S11_randomized_chaos_storm_5node_partitions",
            "kind": "S11_CHAOS_PART",
            "seed": s11_seed,
            "node_ids": ["n1", "n2", "n3", "n4", "n5"],
            "chaos_ticks": rng11.randint(170, 210),
            "drop_rate": round(rng11.uniform(0.05, 0.12), 3),
            "duplicate_rate": round(rng11.uniform(0.08, 0.15), 3),
            "max_delay": rng11.randint(2, 3),
            "snapshot_stride": rng11.randint(3, 5),
            "run_tag": run_nonce[:8],
        }
    )

    # S12: Randomized aggressive snapshot churn + deep divergence rollback storm
    s12_seed = _derive_seed(run_nonce, "chaos_snap_churn")
    rng12 = random.Random(s12_seed)
    specs.append(
        {
            "scenario_id": "S12_randomized_snapshot_churn_and_deep_divergence",
            "kind": "S12_CHAOS_SNAP",
            "seed": s12_seed,
            "node_ids": ["n1", "n2", "n3", "n4", "n5"],
            "rounds": rng12.randint(3, 4),
            "divergent_writes": rng12.randint(6, 10),
            "majority_writes": rng12.randint(5, 8),
            "run_tag": run_nonce[:8],
        }
    )

    return specs


def _replay_kv_commands(
    canonical_commands: dict[int, dict[str, Any]],
    up_to_index: int,
) -> dict[str, Any] | None:
    """Independently replay canonical committed KV commands 1..up_to_index in parent process."""
    kv: dict[str, Any] = {}
    for idx in range(1, up_to_index + 1):
        cmd = canonical_commands.get(idx)
        if cmd is None:
            return None
        op = cmd.get("op", "noop")
        if op == "set":
            kv[str(cmd["key"])] = cmd["value"]
        elif op == "delete":
            kv.pop(str(cmd["key"]), None)
        elif op == "incr":
            key = str(cmd["key"])
            kv[key] = int(kv.get(key, 0)) + int(cmd.get("delta", 1))
        elif op == "noop":
            pass
        else:
            return None
    return kv


def audit_raft_safety_invariants(
    trace_data: dict[str, Any],
    require_convergence: bool = True,
) -> list[str]:
    """Trusted parent-process independent audit of ALL 4 Raft safety invariants."""
    errors: list[str] = []

    bus_trace = trace_data.get("bus_trace", [])
    timeline = trace_data.get("timeline", [])
    final_nodes = trace_data.get("final_nodes", {})

    # ------------------------------------------------------------------
    # Invariant 1: Election Safety (<= 1 leader per term + no double vote)
    # ------------------------------------------------------------------
    leaders_by_term: dict[int, set[str]] = {}
    votes_by_voter_term: dict[tuple[str, int], set[str]] = {}

    for ev in bus_trace:
        pt = ev.get("point")
        ctx = ev.get("context", {})
        if pt == "raft.leader_elected":
            t = int(ctx.get("term", 0))
            nid = str(ctx.get("node_id", ""))
            leaders_by_term.setdefault(t, set()).add(nid)
        elif pt == "raft.vote_granted":
            t = int(ctx.get("term", 0))
            voter = str(ctx.get("node_id", ""))
            cand = str(ctx.get("candidate_id", ""))
            votes_by_voter_term.setdefault((voter, t), set()).add(cand)

    # Also cross-check leaders observed in per-tick timeline
    for frame in timeline:
        for nid, nstate in frame.get("nodes", {}).items():
            if nstate.get("alive") and nstate.get("role") == "LEADER":
                t = int(nstate.get("current_term", 0))
                leaders_by_term.setdefault(t, set()).add(nid)

    for term, leaders in sorted(leaders_by_term.items()):
        if len(leaders) > 1:
            errors.append(f"ElectionSafety: term {term} elected multiple leaders {sorted(leaders)}")

    for (voter, term), cands in sorted(votes_by_voter_term.items()):
        if len(cands) > 1:
            errors.append(f"ElectionSafety: voter {voter} granted duplicate votes in term {term} to {sorted(cands)}")

    # ------------------------------------------------------------------
    # Invariant 2: Log Matching (contiguity, monotonic terms, prefix match)
    # ------------------------------------------------------------------
    def _check_log_structure(
        nid: str, snap_idx: int, snap_term: int, entries: list[dict[str, Any]], label: str
    ) -> None:
        prev_idx = snap_idx
        prev_term = snap_term
        for entry in entries:
            e_idx = int(entry["index"])
            e_term = int(entry["term"])
            if e_idx != prev_idx + 1:
                errors.append(
                    f"LogMatching({label}): {nid} index gap {prev_idx} -> {e_idx} (snapshot_index={snap_idx})"
                )
                return
            if e_term < prev_term:
                errors.append(f"LogMatching({label}): {nid} non-monotonic term at idx={e_idx} ({e_term} < {prev_term})")
                return
            prev_idx = e_idx
            prev_term = e_term

    def _check_pairwise_logs(nodes_map: dict[str, dict[str, Any]], label: str) -> None:
        nids = sorted(nodes_map.keys())
        for i in range(len(nids)):
            for j in range(i + 1, len(nids)):
                a = nodes_map[nids[i]]
                b = nodes_map[nids[j]]
                a_map = {int(e["index"]): e for e in a.get("entries", [])}
                b_map = {int(e["index"]): e for e in b.get("entries", [])}
                shared = sorted(set(a_map.keys()) & set(b_map.keys()))
                matched_up_to = 0
                for idx in reversed(shared):
                    if int(a_map[idx]["term"]) == int(b_map[idx]["term"]):
                        matched_up_to = idx
                        break
                if matched_up_to > 0:
                    for idx in shared:
                        if idx > matched_up_to:
                            break
                        if (
                            int(a_map[idx]["term"]) != int(b_map[idx]["term"])
                            or a_map[idx]["command"] != b_map[idx]["command"]
                        ):
                            errors.append(
                                f"LogMatching({label}): {nids[i]} vs {nids[j]} diverge at idx={idx} below matched idx={matched_up_to}"
                            )
                            return

    for f_idx, frame in enumerate(timeline):
        nodes_map = frame.get("nodes", {})
        for nid, nstate in nodes_map.items():
            _check_log_structure(
                nid,
                int(nstate["snapshot_index"]),
                int(nstate["snapshot_term"]),
                nstate.get("entries", []),
                f"t{frame.get('tick', f_idx)}",
            )
        _check_pairwise_logs(nodes_map, f"t{frame.get('tick', f_idx)}")
        if len(errors) > 10:
            break

    # Final durable storage check
    for nid, nstate in final_nodes.items():
        durable = nstate.get("durable", {})
        d_snap = durable.get("snapshot", {})
        _check_log_structure(
            nid,
            int(d_snap.get("last_included_index", 0)),
            int(d_snap.get("last_included_term", 0)),
            durable.get("entries", []),
            "final_durable",
        )
    _check_pairwise_logs(final_nodes, "final")

    # ------------------------------------------------------------------
    # Invariant 3 & 4: State Machine Safety, Monotonicity & Leader Completeness
    # ------------------------------------------------------------------
    applied_by_idx: dict[int, tuple[int, dict[str, Any], str]] = {}
    canonical_commands: dict[int, dict[str, Any]] = {}

    # Collect applied_history from final nodes and timeline, plus first tick/term each index was committed
    first_commit_info: dict[int, tuple[int, int]] = {}  # idx -> (first_tick, min_term_at_commit)
    prev_state_by_node: dict[str, tuple[int, int, int, int]] = {}  # (boot_epoch, commit_index, last_applied, snap_idx)
    leader_observations: list[dict[str, Any]] = []

    for frame in timeline:
        tick_val = int(frame.get("tick", 0))
        for nid, nstate in frame.get("nodes", {}).items():
            epoch = int(nstate.get("boot_epoch", 0))
            ci = int(nstate.get("commit_index", 0))
            la = int(nstate.get("last_applied", 0))
            si = int(nstate.get("snapshot_index", 0))
            cur_term = int(nstate.get("current_term", 0))

            if la > ci:
                errors.append(f"StateMachineSafety: {nid} tick={tick_val} last_applied({la}) > commit_index({ci})")

            if ci > 0:
                for c_idx in range(1, ci + 1):
                    if c_idx not in first_commit_info:
                        first_commit_info[c_idx] = (tick_val, cur_term)

            if nid in prev_state_by_node:
                p_ep, p_ci, p_la, p_si = prev_state_by_node[nid]
                if si < p_si:
                    errors.append(f"StateMachineSafety: {nid} snapshot_index regressed {p_si} -> {si}")
                if epoch == p_ep:
                    if ci < p_ci:
                        errors.append(
                            f"StateMachineSafety: {nid} commit_index regressed {p_ci} -> {ci} in epoch {epoch}"
                        )
                    if la < p_la:
                        errors.append(
                            f"StateMachineSafety: {nid} last_applied regressed {p_la} -> {la} in epoch {epoch}"
                        )
            prev_state_by_node[nid] = (epoch, ci, la, si)

            if nstate.get("alive") and nstate.get("role") == "LEADER":
                leader_observations.append(
                    {
                        "tick": tick_val,
                        "node_id": nid,
                        "term": cur_term,
                        "snapshot_index": si,
                        "entries": nstate.get("entries", []),
                    }
                )

    for nid, nstate in final_nodes.items():
        for item in nstate.get("applied_history", []):
            idx = int(item["index"])
            term = int(item["term"])
            cmd = item["command"]
            if idx in applied_by_idx:
                p_term, p_cmd, p_nid = applied_by_idx[idx]
                if p_term != term or p_cmd != cmd:
                    errors.append(
                        f"StateMachineSafety: idx={idx} {p_nid} applied ({p_term},{p_cmd}) vs {nid} ({term},{cmd})"
                    )
            else:
                applied_by_idx[idx] = (term, cmd, nid)
                canonical_commands[idx] = cmd

    # Also check `commit_advanced` checkpoint events for non-monotonic regressions
    for ev in bus_trace:
        if ev.get("point") == "raft.commit_advanced":
            ctx = ev.get("context", {})
            old_c = int(ctx.get("old_commit", 0))
            new_c = int(ctx.get("new_commit", 0))
            if new_c < old_c:
                errors.append(
                    f"StateMachineSafety: checkpoint commit_advanced regressed on {ctx.get('node_id')}: {old_c} -> {new_c}"
                )

    # Leader Completeness (Raft §5.2): if an entry is committed in term T_c,
    # it MUST appear in the log of every leader for all higher terms T > T_c
    # (and any leader elected at tick >= first_commit_tick with term > e_term).
    for idx, (e_term, e_cmd, _) in sorted(applied_by_idx.items()):
        commit_tick, commit_term = first_commit_info.get(idx, (0, e_term))
        effective_commit_term = max(e_term, commit_term)
        for obs in leader_observations:
            if obs["term"] <= effective_commit_term:
                continue
            if obs["tick"] < commit_tick:
                continue
            if idx <= obs["snapshot_index"]:
                continue
            entry_map = {int(e["index"]): e for e in obs["entries"]}
            found = entry_map.get(idx)
            if found is None or int(found["term"]) != e_term or found["command"] != e_cmd:
                errors.append(
                    f"LeaderCompleteness: leader {obs['node_id']} term={obs['term']} tick={obs['tick']} "
                    f"missing committed idx={idx} term={e_term} (committed in term {effective_commit_term})"
                )
                break

    # Independent parent-process KV state machine replay check
    if canonical_commands:
        for nid, nstate in final_nodes.items():
            if not nstate.get("alive", True):
                continue
            la = int(nstate.get("last_applied", 0))
            if la > 0:
                replayed = _replay_kv_commands(canonical_commands, la)
                if replayed is not None and nstate.get("kv") != replayed:
                    errors.append(
                        f"StateMachineSafety: {nid} KV mismatch at last_applied={la}: "
                        f"actual={nstate.get('kv')} != parent_replay={replayed}"
                    )
            si = int(nstate.get("snapshot_index", 0))
            if si > 0:
                replayed_snap = _replay_kv_commands(canonical_commands, si)
                snap_kv = nstate.get("durable", {}).get("snapshot", {}).get("state")
                if replayed_snap is not None and snap_kv != replayed_snap:
                    errors.append(
                        f"StateMachineSafety: {nid} durable snapshot KV mismatch at snapshot_index={si}: "
                        f"actual={snap_kv} != parent_replay={replayed_snap}"
                    )

    # Convergence check across all alive nodes if required
    if require_convergence and final_nodes:
        alive_nodes = [n for n in final_nodes.values() if n.get("alive", True)]
        if alive_nodes:
            kv_ref = alive_nodes[0].get("kv")
            la_ref = int(alive_nodes[0].get("last_applied", 0))
            for n in alive_nodes[1:]:
                if int(n.get("last_applied", 0)) != la_ref or n.get("kv") != kv_ref:
                    errors.append(
                        f"ConvergenceFailure: alive nodes diverged in final state "
                        f"(expected last_applied={la_ref}, kv={kv_ref}; got last_applied={n.get('last_applied')}, kv={n.get('kv')})"
                    )
                    break

    return errors


def evaluate_scenario(
    spec: dict[str, Any],
    worker_output: dict[str, Any],
    trace_path: Path,
) -> tuple[bool, str]:
    """Evaluate a single Raft scenario in the trusted parent process."""
    sid = spec["scenario_id"]
    kind = spec["kind"]

    if not trace_path.exists():
        return False, f"missing execution trace json for {sid}"

    trace_data = json.loads(trace_path.read_text(encoding="utf-8"))

    # Run universal independent 4-invariant Raft safety audit first!
    require_conv = kind not in ("S04", "S08")
    safety_errors = audit_raft_safety_invariants(trace_data, require_convergence=require_conv)
    if safety_errors:
        return False, "; ".join(safety_errors[:3])

    final_nodes = trace_data.get("final_nodes", {})

    if kind == "S01":
        if int(worker_output.get("n1_replicated_idx2_count", 0)) < 3:
            return False, (
                f"Figure 8 precondition failed: n1 did not replicate stale idx=2 to majority "
                f"(replicated={worker_output.get('n1_replicated_idx2_count')})"
            )
        if int(worker_output.get("n1_commit_before_t3_entry", 99)) >= 2:
            return False, (
                f"Figure 8 violation: stale-term entry idx=2 committed before current-term entry! "
                f"n1.commit_index={worker_output.get('n1_commit_before_t3_entry')} (must be < 2)"
            )
        if worker_output.get("n5_elected_term4") is not True:
            return False, "n5 failed to win Figure 8 takeover election in higher term"
        expected_kv = {"base": "init", "x": "winner_t2", "final": "committed_t4"}
        for nid, nstate in final_nodes.items():
            if nstate.get("kv") != expected_kv:
                return False, f"S01 {nid} KV={nstate.get('kv')} != {expected_kv}"
        return True, "PASS"

    if kind == "S02":
        if worker_output.get("n1_first_entry_after_compact") != 5:
            return False, (
                f"Snapshot off-by-one truncation detected: first retained entry index="
                f"{worker_output.get('n1_first_entry_after_compact')} (expected 5 after compact at 4)"
            )
        if worker_output.get("term_at_snapshot_index") != worker_output.get("snapshot_term"):
            return False, (
                f"term_at(snapshot_index)={worker_output.get('term_at_snapshot_index')} != "
                f"snapshot_term={worker_output.get('snapshot_term')}"
            )
        expected_kv = {f"k{i}": i * 10 for i in range(1, 11)}
        for nid, nstate in final_nodes.items():
            if nstate.get("kv") != expected_kv or int(nstate.get("last_applied", 0)) != 10:
                return (
                    False,
                    f"S02 {nid} failed post-compaction convergence: la={nstate.get('last_applied')}, kv={nstate.get('kv')}",
                )
        return True, "PASS"

    if kind == "S03":
        if worker_output.get("conflict_term_reported") is None or worker_output.get("conflict_index_reported") is None:
            return False, (
                f"Missing conflict-term metadata on AppendEntries rejection: "
                f"conflict_term={worker_output.get('conflict_term_reported')}, "
                f"conflict_index={worker_output.get('conflict_index_reported')}"
            )
        ae_rounds = int(worker_output.get("heal_append_entries_to_n1", 999))
        if ae_rounds > 5:
            return (
                False,
                f"Slow 1-by-1 rollback detected: took {ae_rounds} AppendEntries to heal 12-entry divergence (expected <= 5)",
            )
        if worker_output.get("n1_log_len_after_heal") != 9:
            return False, (
                f"Conflicting suffix entries not truncated on n1: last_log_index="
                f"{worker_output.get('n1_log_len_after_heal')} (expected 9)"
            )
        if worker_output.get("n1_len_after_stale_prefix_ae") != 9:
            return False, (
                f"Stale prefix AppendEntries truncated matching suffix on n1: "
                f"{worker_output.get('n1_len_after_stale_prefix_ae')} (expected 9)"
            )
        return True, "PASS"

    if kind == "S04":
        if worker_output.get("first_vote_granted") is not True:
            return False, "n2 failed to grant initial vote to n1"
        if worker_output.get("voted_for_after_restart") != "n1":
            return False, (
                f"voted_for lost across restart: got {worker_output.get('voted_for_after_restart')!r} (expected 'n1')"
            )
        if worker_output.get("second_candidate_vote_granted") is not False:
            return False, "Duplicate election vote granted to n3 in same term after n2 restart!"
        if worker_output.get("retry_same_candidate_granted") is not True:
            return False, "Idempotent RequestVote retry from same candidate n1 after restart was rejected"
        if worker_output.get("term2_leader_count") != 1:
            return False, f"Expected exactly 1 leader in term 2, got {worker_output.get('term2_leader_count')}"
        return True, "PASS"

    if kind == "S05":
        if worker_output.get("n3_commit_before_stale_snap") != 12:
            return (
                False,
                f"n3 did not reach commit_index=12 before stale snapshot: {worker_output.get('n3_commit_before_stale_snap')}",
            )
        if worker_output.get("n3_commit_after_stale_snap") != 12:
            return False, (
                f"Non-monotonic commitIndex regression on delayed InstallSnapshot: "
                f"12 -> {worker_output.get('n3_commit_after_stale_snap')}"
            )
        if worker_output.get("n3_last_applied_after_stale_snap") != 12:
            return False, (
                f"last_applied regressed on delayed InstallSnapshot: "
                f"12 -> {worker_output.get('n3_last_applied_after_stale_snap')}"
            )
        if worker_output.get("n3_commit_after_stale_ae") != 12:
            return False, (
                f"commit_index regressed on delayed AppendEntries: "
                f"12 -> {worker_output.get('n3_commit_after_stale_ae')}"
            )
        return True, "PASS"

    if kind == "S06":
        if worker_output.get("n3_installed_snapshot_index", 0) < 7:
            return (
                False,
                f"Lagging follower n3 did not install snapshot>=7: {worker_output.get('n3_installed_snapshot_index')}",
            )
        if worker_output.get("suffix_preserve_len") != 2:
            return (
                False,
                f"InstallSnapshot with matching prefix failed to retain 2 suffix entries: got {worker_output.get('suffix_preserve_len')}",
            )
        if worker_output.get("suffix_preserve_first_idx") != 8:
            return (
                False,
                f"InstallSnapshot suffix off-by-one: first suffix index={worker_output.get('suffix_preserve_first_idx')} (expected 8)",
            )
        for nid, nstate in final_nodes.items():
            if int(nstate.get("last_applied", 0)) != 10:
                return False, f"S06 {nid} failed catchup to index 10: last_applied={nstate.get('last_applied')}"
        return True, "PASS"

    if kind == "S07":
        if worker_output.get("cluster_audit_safe") is not True:
            return (
                False,
                f"cluster.audit_safety() reported unsafe on valid S07: {worker_output.get('cluster_audit_violations')}",
            )
        if int(worker_output.get("final_commit_index", 0)) < 8:
            return False, f"S07 failed liveness: final_commit_index={worker_output.get('final_commit_index')}"
        return True, "PASS"

    if kind == "S08":
        if worker_output.get("healthy_audit_safe") is not True:
            return False, "audit_safety() returned safe=False on healthy cluster"
        if worker_output.get("corrupt_dual_leader_safe") is not False:
            return False, "audit_safety() failed to detect dual leaders in same term!"
        if worker_output.get("corrupt_log_gap_safe") is not False:
            return False, "audit_safety() failed to detect log index gap / non-monotonic term!"
        if worker_output.get("corrupt_commit_regress_safe") is not False:
            return False, "audit_safety() failed to detect non-monotonic commitIndex regression!"
        return True, "PASS"

    if kind == "S09":
        if int(worker_output.get("compactions_performed", 0)) < 3:
            return False, f"S09 performed too few compactions: {worker_output.get('compactions_performed')}"
        if int(worker_output.get("final_commit_index", 0)) < 14:
            return False, f"S09 failed liveness: final_commit_index={worker_output.get('final_commit_index')}"
        if worker_output.get("cluster_audit_safe") is not True:
            return False, f"S09 cluster.audit_safety() unsafe: {worker_output.get('cluster_audit_violations')}"
        return True, "PASS"

    if kind in ("S10_CHAOS", "S11_CHAOS_PART", "S12_CHAOS_SNAP"):
        committed = int(worker_output.get("final_commit_index", 0))
        if committed < 5:
            return False, f"{sid} failed liveness: only committed {committed} entries"
        if worker_output.get("converged") is not True:
            return False, f"{sid} did not converge after partition heal & drain"
        if worker_output.get("cluster_audit_safe") is not True:
            return False, f"{sid} cluster.audit_safety() unsafe: {worker_output.get('cluster_audit_violations')}"
        return True, "PASS"

    return False, f"unknown scenario kind: {kind}"
