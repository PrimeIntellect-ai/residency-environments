# raft-log-compaction-forensics

Multi-turn Verifiers v1 environment for deterministic multi-node Raft consensus and snapshot compaction incident forensics (`raft_cluster/`) plus 300+ lines of noisy cluster JSONL logs (`raft_elections.jsonl`, `raft_replication.jsonl`, `raft_snapshots.jsonl`).

## Task Overview

- **Incident**: Five interacting Raft safety bugs violate Election Safety, Log Matching, Leader Completeness, and State Machine Safety (stale-term commit, snapshot off-by-one truncation, conflicting log rollback, duplicate term vote persistence, and `commitIndex` regression).
- **Agent Workspace**: Only `task_workspace/` (`raft_cluster/`, `incident_logs/`, `public_tests/`, `TASK.md`) is staged into the agent runtime.
- **6-Layer Split-Process Isolated Grading** (runs natively on `subprocess`, `docker`, and `prime` runtimes; `vf.Artifact(source="raft_cluster")` declared for isolated container scoring):
  1. Verifier SHA-256 integrity manifest check (`manifest.sha256.json`)
  2. Whitelisted artifact extraction (`raft_cluster/*.py` only; symlinks and unexpected files ignored)
  3. Static AST anti-cheat gate (blocks dunder equality spoofing, `sys`/`inspect`/`subprocess` probing, stdlib monkey-patching)
  4. Split-process JSON-only IPC over dedicated OS pipe FD (`python3 -I`, process-group timeout kill — hardened against `prime-envs#1121` pickle/`AlwaysEqual` bypasses)
  5. Verifier-owned `trusted_network_chaos.py` + parent Raft safety invariant audit
  6. 12 deterministic + randomized chaos partition/snapshot scenarios with per-run nonce

## Quickstart

Install from the repository root:

```bash
uv pip install -e ./environments/raft-log-compaction-forensics
```

Run model-free validation (verifies untouched `noop` fails with `0.0` and reference `gold` passes with `1.0`):

```bash
uv run vf-validate raft-log-compaction-forensics --runtime.type subprocess
```

Run evaluation with a model:

```bash
uv run vf-run @ configs/raft-log-compaction-forensics/eval.toml -m <model>
```
