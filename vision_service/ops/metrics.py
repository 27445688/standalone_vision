"""Rolling stage timings and loop rate for the periodic performance log."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque


class RollingMetrics:
    def __init__(self, window: int = 300) -> None:
        self.window = window
        self.samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=self.window))
        self.frames = 0
        self.started = time.monotonic()

    def record(self, timings_ms: dict[str, float]) -> None:
        self.frames += 1
        for stage, value in timings_ms.items():
            self.samples[stage].append(float(value))

    def snapshot(self) -> dict[str, object]:
        elapsed = max(1e-3, time.monotonic() - self.started)
        stages = {}
        for stage, values in self.samples.items():
            ordered = sorted(values)
            if ordered:
                stages[stage] = {"avg": round(sum(ordered) / len(ordered), 1),
                                 "p95": round(ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)], 1)}
        return {"loop_fps": round(self.frames / elapsed, 2), "stages_ms": stages}

    def reset(self) -> None:
        self.samples.clear()
        self.frames = 0
        self.started = time.monotonic()
