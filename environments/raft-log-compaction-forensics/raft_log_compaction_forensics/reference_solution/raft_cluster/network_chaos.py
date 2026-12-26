"""Immutable verifier-owned deterministic Raft network chaos router & telemetry bus.

During isolated grading (Layer 2), the verifier overwrites the candidate's
`raft_cluster/network_chaos.py` with this manifest-verified module so candidate
submissions cannot disable partitions, packet reordering, duplicate RPCs, or
mandatory fault-checkpoint telemetry.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Callable


class SimulatedNodeCrashError(RuntimeError):
    """Raised when a chaos checkpoint injects a sudden node crash."""


class SimulatedPacketDropError(RuntimeError):
    """Raised when a chaos checkpoint injects an explicit RPC drop."""


@dataclass
class _FaultRule:
    point: str
    action: str
    remaining: int
    predicate: Callable[[dict[str, Any]], bool] | None = None


@dataclass
class NetworkChaosBus:
    _rules: list[_FaultRule] = field(default_factory=list)
    _hits: dict[str, int] = field(default_factory=dict)
    _trace: list[dict[str, Any]] = field(default_factory=list)

    def reset(self) -> None:
        self._rules.clear()
        self._hits.clear()
        self._trace.clear()

    def arm(
        self,
        point: str,
        action: str = "crash",
        remaining: int = 1,
        predicate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        self._rules.append(
            _FaultRule(
                point=point,
                action=action,
                remaining=remaining,
                predicate=predicate,
            )
        )

    def checkpoint(self, point: str, **context: Any) -> None:
        self._hits[point] = self._hits.get(point, 0) + 1
        if len(self._trace) < 4000:
            safe_ctx = {k: v for k, v in context.items() if isinstance(v, (str, int, float, bool)) or v is None}
            self._trace.append({"point": point, "context": safe_ctx})

        triggered_action: str | None = None
        for rule in self._rules:
            if rule.point != point or rule.remaining <= 0:
                continue
            if rule.predicate is not None:
                try:
                    if not rule.predicate(context):
                        continue
                except Exception:
                    continue
            rule.remaining -= 1
            triggered_action = rule.action
            break

        if triggered_action == "crash":
            raise SimulatedNodeCrashError(f"simulated node crash at '{point}'")
        if triggered_action == "drop":
            raise SimulatedPacketDropError(f"simulated packet drop at '{point}'")

    def stats(self) -> dict[str, int]:
        return dict(self._hits)

    def trace(self) -> list[dict[str, Any]]:
        return list(self._trace)


CHAOS_BUS = NetworkChaosBus()


def checkpoint(point: str, **context: Any) -> None:
    CHAOS_BUS.checkpoint(point, **context)


@dataclass
class NetworkEnvelope:
    msg_id: int
    src: str
    dst: str
    deliver_tick: int
    rpc_type: str
    payload: Any


class NetworkChaosRouter:
    """Deterministic discrete-event RPC router supporting partitions & packet chaos."""

    def __init__(self, node_ids: list[str], seed: int = 0) -> None:
        self.node_ids = list(node_ids)
        self._rng = random.Random(seed)
        self._groups: list[set[str]] = [set(node_ids)]
        self._blocked_links: set[tuple[str, str]] = set()
        self._drop_rate: float = 0.0
        self._duplicate_rate: float = 0.0
        self._min_delay: int = 1
        self._max_delay: int = 1
        self._queue: list[NetworkEnvelope] = []
        self._next_msg_id: int = 1
        self.sent_count: int = 0
        self.delivered_count: int = 0
        self.dropped_count: int = 0
        self.duplicated_count: int = 0
        self.rpc_counts: dict[str, int] = {}

    def partition(self, groups: list[list[str] | set[str]]) -> None:
        self._groups = [set(g) for g in groups if g]

    def heal_all(self) -> None:
        self._groups = [set(self.node_ids)]
        self._blocked_links.clear()

    def block_link(self, src: str, dst: str) -> None:
        self._blocked_links.add((src, dst))

    def unblock_link(self, src: str, dst: str) -> None:
        self._blocked_links.discard((src, dst))

    def set_fault_rates(
        self,
        drop_rate: float = 0.0,
        duplicate_rate: float = 0.0,
        min_delay: int = 1,
        max_delay: int = 1,
    ) -> None:
        self._drop_rate = max(0.0, min(1.0, float(drop_rate)))
        self._duplicate_rate = max(0.0, min(1.0, float(duplicate_rate)))
        self._min_delay = max(1, int(min_delay))
        self._max_delay = max(self._min_delay, int(max_delay))

    def can_communicate(self, src: str, dst: str) -> bool:
        if (src, dst) in self._blocked_links:
            return False
        for grp in self._groups:
            if src in grp and dst in grp:
                return True
        return False

    def send(self, src: str, dst: str, payload: Any, current_tick: int) -> bool:
        rpc_type = type(payload).__name__
        self.sent_count += 1
        self.rpc_counts[rpc_type] = self.rpc_counts.get(rpc_type, 0) + 1

        if not self.can_communicate(src, dst):
            self.dropped_count += 1
            return False

        if self._drop_rate > 0.0 and self._rng.random() < self._drop_rate:
            self.dropped_count += 1
            return False

        delay = self._rng.randint(self._min_delay, self._max_delay)
        env = NetworkEnvelope(
            msg_id=self._next_msg_id,
            src=src,
            dst=dst,
            deliver_tick=current_tick + delay,
            rpc_type=rpc_type,
            payload=copy.deepcopy(payload),
        )
        self._next_msg_id += 1
        self._queue.append(env)

        if self._duplicate_rate > 0.0 and self._rng.random() < self._duplicate_rate:
            extra_delay = delay + self._rng.randint(1, max(2, self._max_delay + 2))
            dup_env = NetworkEnvelope(
                msg_id=self._next_msg_id,
                src=src,
                dst=dst,
                deliver_tick=current_tick + extra_delay,
                rpc_type=rpc_type,
                payload=copy.deepcopy(payload),
            )
            self._next_msg_id += 1
            self._queue.append(dup_env)
            self.duplicated_count += 1

        return True

    def inject_delayed(self, src: str, dst: str, payload: Any, deliver_tick: int) -> None:
        rpc_type = type(payload).__name__
        env = NetworkEnvelope(
            msg_id=self._next_msg_id,
            src=src,
            dst=dst,
            deliver_tick=int(deliver_tick),
            rpc_type=rpc_type,
            payload=copy.deepcopy(payload),
        )
        self._next_msg_id += 1
        self._queue.append(env)
        self.duplicated_count += 1

    def deliver_ready(self, current_tick: int) -> list[NetworkEnvelope]:
        ready: list[NetworkEnvelope] = []
        remaining: list[NetworkEnvelope] = []
        for env in self._queue:
            if env.deliver_tick <= current_tick:
                if self.can_communicate(env.src, env.dst):
                    ready.append(env)
                else:
                    self.dropped_count += 1
            else:
                remaining.append(env)
        self._queue = remaining
        ready.sort(key=lambda e: (e.deliver_tick, e.msg_id))
        self.delivered_count += len(ready)
        return ready

    def pending_count(self) -> int:
        return len(self._queue)
