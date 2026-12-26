# dist-tx-forensics

Multi-turn, isolated-grading Verifiers v1 environment for distributed transaction incident forensics across 4 SQLite WAL microservices (`order_service`, `ledger_service`, `outbox_relay`, `coordinator`) plus 321 lines of noisy JSONL incident logs.

## Task Overview

- **Incident**: Five interacting bugs across the services violate atomic outbox creation, balance conservation under concurrent overdrafts, stuck lease recovery, per-account FIFO ordering, and idempotent stale callback handling.
- **Agent Workspace**: Only `task_workspace/` (`services/`, `incident_logs/`, `public_tests/`, `TASK.md`) is staged into the agent runtime.
- **6-Layer Split-Process Isolated Grading** (runs natively on `subprocess`, `docker`, and `prime` runtimes; `vf.Artifact(source="services")` declared for isolated container scoring):
  1. Verifier SHA-256 integrity manifest check (`manifest.sha256.json`)
  2. Whitelisted artifact extraction (`services/*.py` only; symlinks and unexpected files ignored)
  3. Static AST anti-cheat gate (blocks dunder equality spoofing, `sys`/`inspect`/`subprocess` probing, stdlib monkey-patching)
  4. Split-process JSON-only IPC over dedicated OS pipe FD (`python3 -I`, process-group timeout kill — hardened against `prime-envs#1121` pickle/`AlwaysEqual` bypasses)
  5. Verifier-owned `trusted_fault_bus.py` + parent read-only SQLite conservation & FK audit
  6. 12 deterministic + randomized chaos scenarios with per-run nonce

## Quickstart

Install from the repository root:

```bash
uv pip install -e ./environments/dist-tx-forensics
```

Run model-free validation (verifies both untouched `noop` fails with `0.0` and reference `gold` passes with `1.0` through isolated grading):

```bash
uv run vf-validate dist-tx-forensics --runtime.type subprocess
```

Run evaluation with a model:

```bash
uv run vf-run @ configs/dist-tx-forensics/eval.toml -m <model>
```
