"""Public happy-path smoke tests for `raft-log-compaction-forensics`.

Verifies basic 3-node leader election, sequential log replication, and tail snapshot
compaction. Hidden grading runs deterministic + randomized fault-injection chaos tests.
"""

from __future__ import annotations

import unittest

from raft_cluster import CHAOS_BUS, RaftCluster


class TestRaftSmoke(unittest.TestCase):
    def setUp(self) -> None:
        CHAOS_BUS.reset()

    def test_happy_path_election_and_replication(self) -> None:
        cluster = RaftCluster(["n1", "n2", "n3"], seed=101)
        leader = cluster.wait_for_leader(max_ticks=40)
        self.assertIsNotNone(leader)

        cluster.propose({"op": "set", "key": "alpha", "value": "v1"})
        cluster.propose({"op": "set", "key": "beta", "value": "v2"})
        cluster.propose({"op": "incr", "key": "counter", "delta": 5})
        cluster.propose({"op": "incr", "key": "counter", "delta": 7})
        cluster.propose({"op": "delete", "key": "beta"})
        cluster.run_ticks(20)

        expected = {"alpha": "v1", "counter": 12}
        for nid, node in cluster.nodes.items():
            self.assertEqual(node.commit_index, 5, f"{nid} commit_index mismatch")
            self.assertEqual(node.last_applied, 5, f"{nid} last_applied mismatch")
            self.assertEqual(node.state_machine.kv, expected, f"{nid} KV state mismatch")

        audit = cluster.audit_safety()
        self.assertTrue(audit["safe"])

    def test_happy_path_tail_snapshot(self) -> None:
        cluster = RaftCluster(["n1", "n2", "n3"], seed=202)
        leader = cluster.wait_for_leader(max_ticks=40)
        self.assertIsNotNone(leader)
        assert leader is not None

        for i in range(1, 5):
            cluster.propose({"op": "set", "key": f"k{i}", "value": i})
        cluster.run_ticks(15)

        snap = leader.take_snapshot()
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.last_included_index, 4)
        self.assertEqual(len(leader.log.entries), 0)
        self.assertEqual(snap.state, {"k1": 1, "k2": 2, "k3": 3, "k4": 4})


if __name__ == "__main__":
    unittest.main()
