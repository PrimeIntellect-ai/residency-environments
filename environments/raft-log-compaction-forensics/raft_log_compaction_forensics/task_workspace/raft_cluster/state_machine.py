"""Deterministic Key-Value State Machine with snapshot serialization and audit log."""

from __future__ import annotations

from typing import Any

from .types import LogEntry


class KVStateMachine:
    """Replicated deterministic key-value store supporting set, delete, incr, noop."""

    def __init__(self) -> None:
        self.kv: dict[str, Any] = {}
        self.last_applied_index: int = 0
        self.applied_history: list[dict[str, Any]] = []

    def apply(self, entry: LogEntry) -> Any:
        if entry.index <= self.last_applied_index:
            return None
        cmd = entry.command
        op = cmd.get("op", "noop")
        result: Any = None
        if op == "set":
            key = str(cmd["key"])
            val = cmd["value"]
            self.kv[key] = val
            result = val
        elif op == "delete":
            key = str(cmd["key"])
            result = self.kv.pop(key, None)
        elif op == "incr":
            key = str(cmd["key"])
            delta = int(cmd.get("delta", 1))
            cur = int(self.kv.get(key, 0))
            self.kv[key] = cur + delta
            result = self.kv[key]
        elif op == "noop":
            result = None
        else:
            raise ValueError(f"Unknown KV command op: {op}")

        self.last_applied_index = entry.index
        self.applied_history.append(
            {
                "index": int(entry.index),
                "term": int(entry.term),
                "command": dict(cmd),
            }
        )
        return result

    def dump_snapshot(self) -> dict[str, Any]:
        return dict(self.kv)

    def load_snapshot(self, state: dict[str, Any], last_included_index: int) -> None:
        self.kv = dict(state)
        self.last_applied_index = int(last_included_index)
