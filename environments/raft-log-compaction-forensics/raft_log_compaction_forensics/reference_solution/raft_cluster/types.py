"""Core RPC and state data types for the deterministic Raft consensus simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    FOLLOWER = "FOLLOWER"
    CANDIDATE = "CANDIDATE"
    LEADER = "LEADER"


@dataclass
class LogEntry:
    index: int
    term: int
    command: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "term": int(self.term),
            "command": dict(self.command),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogEntry:
        return cls(
            index=int(data["index"]),
            term=int(data["term"]),
            command=dict(data["command"]),
        )


@dataclass
class Snapshot:
    last_included_index: int = 0
    last_included_term: int = 0
    state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "last_included_index": int(self.last_included_index),
            "last_included_term": int(self.last_included_term),
            "state": dict(self.state),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Snapshot:
        return cls(
            last_included_index=int(data.get("last_included_index", 0)),
            last_included_term=int(data.get("last_included_term", 0)),
            state=dict(data.get("state", {})),
        )


@dataclass
class RequestVoteRequest:
    term: int
    candidate_id: str
    last_log_index: int
    last_log_term: int


@dataclass
class RequestVoteResponse:
    term: int
    voter_id: str
    vote_granted: bool


@dataclass
class AppendEntriesRequest:
    term: int
    leader_id: str
    prev_log_index: int
    prev_log_term: int
    entries: list[LogEntry]
    leader_commit: int


@dataclass
class AppendEntriesResponse:
    term: int
    follower_id: str
    success: bool
    match_index: int = 0
    conflict_term: int | None = None
    conflict_index: int | None = None


@dataclass
class InstallSnapshotRequest:
    term: int
    leader_id: str
    last_included_index: int
    last_included_term: int
    data: dict[str, Any]


@dataclass
class InstallSnapshotResponse:
    term: int
    follower_id: str
    accepted: bool
    match_index: int = 0
