"""Verifiers v1 taskset for `raft-log-compaction-forensics`."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import verifiers.v1 as vf

__all__ = ["RaftLogCompactionForensicsTask", "RaftLogCompactionForensicsTaskset"]

PKG_ROOT = Path(__file__).resolve().parent
TASK_WORKSPACE_DIR = PKG_ROOT / "task_workspace"
HIDDEN_VERIFIER_DIR = PKG_ROOT / "hidden_verifier"
REFERENCE_SOLUTION_DIR = PKG_ROOT / "reference_solution"

PRIVATE_VERIFIER_FILES = (
    "verifier.py",
    "hidden_tests.py",
    "candidate_worker.py",
    "trusted_network_chaos.py",
    "manifest.sha256.json",
)


class RaftLogCompactionForensicsTask(vf.Task[vf.TaskData]):
    """Multi-turn RLVR task for Raft consensus and snapshot compaction forensics."""

    @property
    def key(self) -> str:
        return self.data.name or self.data.id or "raft-log-compaction-forensics"

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        """Stage only agent-visible task files (raft_cluster, incident logs, smoke tests)."""
        for src in sorted(TASK_WORKSPACE_DIR.rglob("*")):
            if src.is_file() and "__pycache__" not in src.parts:
                rel = src.relative_to(TASK_WORKSPACE_DIR).as_posix()
                await runtime.write(rel, src.read_bytes())

    async def stage_verifier(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        """Stage private 6-layer verifier files after the agent finishes."""
        for fname in PRIVATE_VERIFIER_FILES:
            src = HIDDEN_VERIFIER_DIR / fname
            if src.exists():
                await runtime.write(f".verifier/{fname}", src.read_bytes())

    async def _grade_payload(self, trace: vf.Trace, runtime: vf.Runtime) -> dict:
        if "raft_grade" not in trace.info:
            await self.stage_verifier(trace, runtime)
            proc = await runtime.run(
                [sys.executable, "-I", ".verifier/verifier.py", "--workspace", ".", "--json"],
                env={},
            )
            try:
                payload = json.loads(proc.stdout)
            except json.JSONDecodeError:
                payload = {"passed": False, "reward": 0.0, "error": proc.stderr[-500:]}
            trace.info["raft_grade"] = payload
        return trace.info["raft_grade"]

    @vf.metric
    async def scenarios_passed_ratio(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        payload = await self._grade_payload(trace, runtime)
        results = payload.get("results") or []
        if not results:
            return 0.0
        return sum(1 for r in results if r.get("passed")) / len(results)

    @vf.reward
    async def raft_safety_chaos_pass(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """Strict binary RLVR reward from the 6-layer split-process Raft safety verifier."""
        payload = await self._grade_payload(trace, runtime)
        if payload.get("tamper_detected") or payload.get("anti_cheat_violations"):
            return 0.0
        return 1.0 if float(payload.get("reward", 0.0)) == 1.0 and payload.get("passed") is True else 0.0

    async def validate(self, trace: vf.Trace, runtime: vf.Runtime) -> bool:
        """Apply reference gold patch and confirm the 6-layer verifier returns 1.0."""
        for src in sorted(REFERENCE_SOLUTION_DIR.rglob("*.py")):
            if "__pycache__" not in src.parts:
                rel = src.relative_to(REFERENCE_SOLUTION_DIR).as_posix()
                await runtime.write(rel, src.read_bytes())
        reward = await self.raft_safety_chaos_pass(trace, runtime)
        return reward == 1.0


class RaftLogCompactionForensicsTaskset(vf.Taskset[RaftLogCompactionForensicsTask, vf.TasksetConfig]):
    def load(self) -> Iterator[RaftLogCompactionForensicsTask]:
        prompt = (TASK_WORKSPACE_DIR / "TASK.md").read_text(encoding="utf-8")
        data = vf.TaskData(
            idx=0,
            id="raft-log-compaction-forensics-v1",
            name="raft-log-compaction-forensics-v1",
            prompt=prompt,
            scoring=vf.ScoringConfig(mode="shared"),
            artifacts=[vf.Artifact(source="raft_cluster")],
        )
        yield RaftLogCompactionForensicsTask(data, self.config.task)
