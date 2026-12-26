"""Deterministic fault-injection hook bus for chaos & concurrency testing.

NOTE: During hidden evaluation, the grading harness replaces this module with
a read-only verifier-owned copy and verifies that all service checkpoints remain
intact. Do NOT remove or bypass `checkpoint(...)` calls in the service modules.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class SimulatedCrashError(RuntimeError):
    """Simulates an abrupt pod crash / process termination at a checkpoint."""


class TransientDeliveryError(RuntimeError):
    """Simulates a retryable downstream timeout or network partition."""


@dataclass
class _FaultRule:
    point: str
    action: str
    remaining: int
    predicate: Callable[[dict[str, Any]], bool] | None = None
    delay_sec: float = 0.0
    barrier: threading.Barrier | None = None


@dataclass
class FaultBus:
    _lock: threading.RLock = field(default_factory=threading.RLock)
    _rules: list[_FaultRule] = field(default_factory=list)
    _hits: dict[str, int] = field(default_factory=dict)
    _trace: list[dict[str, Any]] = field(default_factory=list)

    def reset(self) -> None:
        with self._lock:
            self._rules.clear()
            self._hits.clear()
            self._trace.clear()

    def arm(
        self,
        point: str,
        action: str = "crash",
        remaining: int = 1,
        predicate: Callable[[dict[str, Any]], bool] | None = None,
        delay_sec: float = 0.0,
        barrier_parties: int = 0,
        barrier_timeout_sec: float = 0.04,
    ) -> None:
        barrier = (
            threading.Barrier(barrier_parties, timeout=barrier_timeout_sec)
            if action == "barrier" and barrier_parties >= 2
            else None
        )
        with self._lock:
            self._rules.append(
                _FaultRule(
                    point=point,
                    action=action,
                    remaining=remaining,
                    predicate=predicate,
                    delay_sec=delay_sec,
                    barrier=barrier,
                )
            )

    def checkpoint(self, point: str, **context: Any) -> None:
        triggered_action: str | None = None
        triggered_delay: float = 0.0
        triggered_barrier: threading.Barrier | None = None

        with self._lock:
            self._hits[point] = self._hits.get(point, 0) + 1
            if len(self._trace) < 500:
                safe_ctx = {k: v for k, v in context.items() if isinstance(v, (str, int, float, bool)) or v is None}
                self._trace.append({"point": point, "context": safe_ctx})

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
                triggered_delay = rule.delay_sec
                triggered_barrier = rule.barrier
                break

        if triggered_action == "crash":
            raise SimulatedCrashError(f"simulated crash injected at checkpoint '{point}'")
        if triggered_action == "transient":
            raise TransientDeliveryError(f"transient delivery failure injected at checkpoint '{point}'")
        if triggered_action == "delay" and triggered_delay > 0:
            time.sleep(triggered_delay)
        if triggered_action == "barrier" and triggered_barrier is not None:
            try:
                triggered_barrier.wait()
            except threading.BrokenBarrierError:
                pass

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._hits)

    def trace(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._trace)


FAULT_BUS = FaultBus()


def checkpoint(point: str, **context: Any) -> None:
    FAULT_BUS.checkpoint(point, **context)
