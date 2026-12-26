from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from functools import wraps
from typing import Any, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Any])


class PipelineMetrics:
    """Bounded, in-memory timing and queue health counters for one app process."""

    SAMPLE_LIMIT = 120

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stages: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.SAMPLE_LIMIT)
        )
        self._queue_waits: deque[float] = deque(maxlen=self.SAMPLE_LIMIT)
        self._counters: dict[str, int] = defaultdict(int)

    def record_stage(self, stage: str, elapsed_ms: float) -> None:
        with self._lock:
            self._stages[stage].append(max(0.0, float(elapsed_ms)))

    def record_queue_wait(self, elapsed_ms: float) -> None:
        with self._lock:
            self._queue_waits.append(max(0.0, float(elapsed_ms)))

    def increment(self, counter: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[counter] += max(0, int(amount))

    @staticmethod
    def _summary(values: deque[float]) -> dict[str, int | float]:
        if not values:
            return {"samples": 0, "last_ms": 0, "average_ms": 0, "p95_ms": 0}
        ordered = sorted(values)
        p95_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
        return {
            "samples": len(values),
            "last_ms": round(values[-1]),
            "average_ms": round(sum(values) / len(values)),
            "p95_ms": round(ordered[p95_index]),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            stages = {
                name: self._summary(values)
                for name, values in sorted(self._stages.items())
            }
            return {
                "stages": stages,
                "queue_wait": self._summary(self._queue_waits),
                "counters": dict(self._counters),
                "window_size": self.SAMPLE_LIMIT,
            }


def timed_stage(stage: str) -> Callable[[F], F]:
    """Measure a synchronous model-provider method when it exposes metrics."""

    def decorate(function: F) -> F:
        @wraps(function)
        def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            metrics = getattr(self, "metrics", None)
            started = time.perf_counter()
            try:
                return function(self, *args, **kwargs)
            finally:
                if metrics is not None:
                    metrics.record_stage(stage, (time.perf_counter() - started) * 1000)

        return cast(F, wrapped)

    return decorate
