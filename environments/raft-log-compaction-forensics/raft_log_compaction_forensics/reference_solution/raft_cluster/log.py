"""Raft replicated log with snapshot compaction and conflict-aware truncation."""

from __future__ import annotations

from typing import Any

from .types import LogEntry, Snapshot


class RaftLog:
    """Manages Raft log entries indexed starting at 1, compacted up to snapshot_index."""

    def __init__(
        self,
        snapshot: Snapshot | None = None,
        entries: list[LogEntry] | None = None,
    ) -> None:
        self.snapshot: Snapshot = snapshot if snapshot is not None else Snapshot()
        self.entries: list[LogEntry] = list(entries) if entries is not None else []

    @property
    def snapshot_index(self) -> int:
        return self.snapshot.last_included_index

    @property
    def snapshot_term(self) -> int:
        return self.snapshot.last_included_term

    def last_log_index(self) -> int:
        if not self.entries:
            return self.snapshot_index
        return self.entries[-1].index

    def last_log_term(self) -> int:
        if not self.entries:
            return self.snapshot_term
        return self.entries[-1].term

    def term_at(self, index: int) -> int | None:
        if index == self.snapshot_index:
            return self.snapshot_term
        if index < self.snapshot_index:
            return None
        pos = index - self.snapshot_index - 1
        if pos < 0 or pos >= len(self.entries):
            return None
        return self.entries[pos].term

    def entry_at(self, index: int) -> LogEntry | None:
        if index <= self.snapshot_index:
            return None
        pos = index - self.snapshot_index - 1
        if pos < 0 or pos >= len(self.entries):
            return None
        return self.entries[pos]

    def entries_from(self, start_index: int) -> list[LogEntry]:
        if start_index <= self.snapshot_index:
            return list(self.entries)
        pos = start_index - self.snapshot_index - 1
        if pos >= len(self.entries):
            return []
        return list(self.entries[pos:])

    def append(self, term: int, command: dict[str, Any]) -> LogEntry:
        entry = LogEntry(
            index=self.last_log_index() + 1,
            term=int(term),
            command=dict(command),
        )
        self.entries.append(entry)
        return entry

    def first_index_of_term(self, term: int) -> int:
        """Return the earliest log index in this log matching `term` (for fast rollback)."""
        for entry in self.entries:
            if entry.term == term:
                return entry.index
        if self.snapshot_term == term and self.snapshot_index > 0:
            return self.snapshot_index
        return self.snapshot_index + 1

    def last_index_of_term(self, term: int) -> int | None:
        """Return the latest log index matching `term`, or None if absent."""
        for entry in reversed(self.entries):
            if entry.term == term:
                return entry.index
        if self.snapshot_term == term and self.snapshot_index > 0:
            return self.snapshot_index
        return None

    def merge_entries(self, new_entries: list[LogEntry]) -> bool:
        """Raft Section 5.3 merge: truncate ONLY on term conflict; preserve matching suffix.

        Returns True if the log was mutated.
        """
        mutated = False
        for i, entry in enumerate(new_entries):
            if entry.index <= self.snapshot_index:
                continue
            pos = entry.index - self.snapshot_index - 1
            if pos < len(self.entries):
                if self.entries[pos].term != entry.term:
                    # Rule 3: delete conflicting entry and ALL entries that follow it
                    self.entries = self.entries[:pos]
                    self.entries.extend(LogEntry(e.index, e.term, dict(e.command)) for e in new_entries[i:])
                    return True
                # Same index and term: keep existing entry (do NOT truncate matching suffix)
            elif pos == len(self.entries):
                self.entries.append(LogEntry(entry.index, entry.term, dict(entry.command)))
                mutated = True
            else:
                raise ValueError(f"Non-contiguous append at index={entry.index} (last={self.last_log_index()})")
        return mutated

    def compact(self, snapshot_index: int, snapshot_state: dict[str, Any]) -> Snapshot:
        """Compact entries <= snapshot_index while strictly preserving entries > snapshot_index."""
        if snapshot_index <= self.snapshot_index:
            return self.snapshot
        if snapshot_index > self.last_log_index():
            raise ValueError(f"Cannot compact past last_log_index: {snapshot_index} > {self.last_log_index()}")
        snap_term = self.term_at(snapshot_index)
        if snap_term is None:
            raise ValueError(f"Missing term for snapshot_index={snapshot_index}")

        # Retain strictly entries with index > snapshot_index (exact cut, NO off-by-one!)
        cut = snapshot_index - self.snapshot_index
        self.entries = self.entries[cut:]
        self.snapshot = Snapshot(
            last_included_index=snapshot_index,
            last_included_term=snap_term,
            state=dict(snapshot_state),
        )
        return self.snapshot

    def install_snapshot(
        self,
        last_included_index: int,
        last_included_term: int,
        snapshot_state: dict[str, Any],
    ) -> bool:
        """Install an incoming snapshot. Preserves matching suffix if present; never regresses."""
        if last_included_index <= self.snapshot_index:
            return False

        existing_term = self.term_at(last_included_index)
        if existing_term is not None and existing_term == last_included_term:
            cut = last_included_index - self.snapshot_index
            self.entries = self.entries[cut:]
        else:
            self.entries = []

        self.snapshot = Snapshot(
            last_included_index=int(last_included_index),
            last_included_term=int(last_included_term),
            state=dict(snapshot_state),
        )
        return True
