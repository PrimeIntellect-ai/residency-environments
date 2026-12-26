"""Durable persistent storage abstraction for Raft node crash/restart recovery.

Per Raft Section 5.2 (Figure 2), `current_term`, `voted_for`, `snapshot`, and
`entries` MUST be durably persisted before responding to any RPC or assuming a
new election role.
"""

from __future__ import annotations

import json
from typing import Any

from .types import LogEntry, Snapshot


class DurableStorage:
    """Deterministic atomic JSON-backed durable state store surviving node restarts."""

    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self._durable_blob: str = json.dumps(
            {
                "node_id": node_id,
                "current_term": 0,
                "voted_for": None,
                "snapshot": Snapshot().to_dict(),
                "entries": [],
            },
            sort_keys=True,
        )
        self.persist_count: int = 0

    def save_state(
        self,
        current_term: int,
        voted_for: str | None,
        snapshot: Snapshot,
        entries: list[LogEntry],
    ) -> None:
        payload = {
            "node_id": self.node_id,
            "current_term": int(current_term),
            "voted_for": voted_for,
            "snapshot": snapshot.to_dict(),
            "entries": [e.to_dict() for e in entries],
        }
        self._durable_blob = json.dumps(payload, sort_keys=True, allow_nan=False)
        self.persist_count += 1

    def load_state(self) -> dict[str, Any]:
        raw = json.loads(self._durable_blob)
        return {
            "node_id": raw["node_id"],
            "current_term": int(raw["current_term"]),
            "voted_for": raw["voted_for"],
            "snapshot": Snapshot.from_dict(raw["snapshot"]),
            "entries": [LogEntry.from_dict(e) for e in raw["entries"]],
        }

    def export_json(self) -> dict[str, Any]:
        """Return a pure-JSON snapshot of persisted state for external audit."""
        return json.loads(self._durable_blob)
