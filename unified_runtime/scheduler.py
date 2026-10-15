"""Time-based engine cadence for the unified runtime."""

from __future__ import annotations

import time
import csv
import io
import shutil
import subprocess
import math
import threading
from collections import deque
from typing import Any, Callable, Mapping, Sequence


class RateGate:
    def __init__(self, fps: float) -> None:
        self.fps = max(0.1, float(fps))
        self.interval_s = 1.0 / self.fps
        self.next_at = 0.0
        self.runs = 0

    def due(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        return self.next_at <= 0.0 or current >= self.next_at

    def mark(self, now: float | None = None) -> None:
        current = time.monotonic() if now is None else float(now)
        if self.next_at <= 0.0:
            self.next_at = current + self.interval_s
        else:
            self.next_at = max(self.next_at + self.interval_s, current + self.interval_s * 0.25)
        self.runs += 1


class AdaptiveRateGate:
    """Source-clocked cadence derived from measured inference cost."""

    def __init__(self, utilization_share: float, *, smoothing: float = 0.25) -> None:
        self.utilization_share = max(0.01, min(1.0, float(utilization_share)))
        self.smoothing = max(0.01, min(1.0, float(smoothing)))
        self.average_elapsed_s = 0.0
        self.next_at = 0.0
        self.target_fps = 0.0
        self.source_fps = 0.0
        self.runs = 0

    def due(self, source_fps: float, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        source_rate = max(0.1, float(source_fps))
        self.source_fps = source_rate
        sustainable = (
            source_rate
            if self.average_elapsed_s <= 0.0
            else self.utilization_share / self.average_elapsed_s
        )
        self.target_fps = max(0.1, min(source_rate, sustainable))
        return self.next_at <= 0.0 or current >= self.next_at

    def mark(self, elapsed_s: float, now: float | None = None) -> None:
        elapsed = max(1e-6, float(elapsed_s))
        if self.average_elapsed_s <= 0.0:
            self.average_elapsed_s = elapsed
        else:
            self.average_elapsed_s = (
                self.average_elapsed_s * (1.0 - self.smoothing)
                + elapsed * self.smoothing
            )
        current = time.monotonic() if now is None else float(now)
        sustainable = self.utilization_share / self.average_elapsed_s
        self.target_fps = max(
            0.1,
            min(self.source_fps or sustainable, sustainable),
        )
        interval_s = 1.0 / max(0.1, self.target_fps)
        # Cadence is start-to-start. Inference time already consumed part of
        # the interval and must not be added a second time.
        self.next_at = max(current, current - elapsed + interval_s)
        self.runs += 1


class GlobalInferenceScheduler:
    """Allocate one inference-time budget across all stages.

    Stage weights divide the long-run utilization target, while ``plan`` also
    prevents a single source frame from being assigned more estimated work
    than its share of that frame interval. Overdue work is ordered by its
    scheduled deadline, so a stage that did not fit remains first in line on
    the next frame.
    """

    def __init__(
        self,
        utilization_share: float,
        stage_weights: Mapping[str, float],
        *,
        default_stage_ms: Mapping[str, float] | None = None,
        priority: Sequence[str] = (),
        max_stages_per_frame: int | None = None,
        smoothing: float = 0.25,
        gate_factory: Callable[..., Any] = AdaptiveRateGate,
    ) -> None:
        self.utilization_share = max(0.05, min(1.0, float(utilization_share)))
        weights = {
            str(name): max(0.0, float(weight))
            for name, weight in stage_weights.items()
        }
        total_weight = sum(weights.values())
        if total_weight <= 0.0:
            raise ValueError("global inference stage weights must have a positive sum")
        self.stage_weights = {
            name: weight / total_weight for name, weight in weights.items()
        }
        self.default_stage_s = {
            name: max(0.0001, float((default_stage_ms or {}).get(name, 1.0)) / 1000.0)
            for name in self.stage_weights
        }
        priority_index = {name: index for index, name in enumerate(priority)}
        self._priority = {
            name: priority_index.get(name, len(priority_index))
            for name in self.stage_weights
        }
        self.max_stages_per_frame = (
            None
            if max_stages_per_frame is None
            else max(1, int(max_stages_per_frame))
        )
        self._gates = {
            name: gate_factory(
                self.utilization_share * normalized_weight,
                smoothing=smoothing,
            )
            for name, normalized_weight in self.stage_weights.items()
        }
        self.last_budget_ms = 0.0
        self.last_estimated_ms = 0.0
        self.last_plan: tuple[str, ...] = ()

    def plan(
        self,
        source_fps: float,
        now: float | None = None,
    ) -> frozenset[str]:
        current = time.monotonic() if now is None else float(now)
        source_rate = max(0.1, float(source_fps))
        budget_s = self.utilization_share / source_rate
        due: list[tuple[float, int, str, float]] = []
        for name, gate in self._gates.items():
            if not gate.due(source_rate, current):
                continue
            next_at = float(getattr(gate, "next_at", 0.0) or 0.0)
            deadline = next_at if next_at > 0.0 else float("-inf")
            average = float(getattr(gate, "average_elapsed_s", 0.0) or 0.0)
            estimate = average if average > 0.0 else self.default_stage_s[name]
            due.append((deadline, self._priority[name], name, estimate))

        remaining = budget_s
        selected: list[str] = []
        estimated = 0.0
        for _deadline, _priority, name, estimate in sorted(due):
            if (
                self.max_stages_per_frame is not None
                and len(selected) >= self.max_stages_per_frame
            ):
                break
            if estimate <= remaining or not selected:
                selected.append(name)
                estimated += estimate
                remaining = max(0.0, remaining - estimate)

        self.last_budget_ms = budget_s * 1000.0
        self.last_estimated_ms = estimated * 1000.0
        self.last_plan = tuple(selected)
        return frozenset(selected)

    def mark(self, stage: str, elapsed_s: float, now: float | None = None) -> None:
        self._gates[stage].mark(elapsed_s, now)

    @property
    def target_fps(self) -> dict[str, float]:
        return {
            name: float(getattr(gate, "target_fps", 0.0) or 0.0)
            for name, gate in self._gates.items()
        }

    @property
    def average_ms(self) -> dict[str, float]:
        return {
            name: float(getattr(gate, "average_elapsed_s", 0.0) or 0.0) * 1000.0
            for name, gate in self._gates.items()
        }


class RuntimeMetrics:
    def __init__(self) -> None:
        self.stage_total_ms: dict[str, float] = {}
        self.stage_runs: dict[str, int] = {}
        self.stage_samples: dict[str, deque[float]] = {}
        self.started_at = time.monotonic()
        self.loop_frames = 0

    def snapshot(self, elapsed_s: float) -> dict[str, Any]:
        elapsed = max(0.001, float(elapsed_s))
        return {
            "loop_fps": round(self.loop_frames / elapsed, 2),
            "stage_fps": {
                stage: round(runs / elapsed, 2)
                for stage, runs in self.stage_runs.items()
            },
            "average_ms": {
                stage: round(self.average_ms(stage), 2)
                for stage in self.stage_runs
            },
            "p95_ms": {
                stage: round(sorted(samples)[math.ceil(len(samples) * .95) - 1], 2)
                for stage, samples in self.stage_samples.items() if samples
            },
        }

    def record(self, stage: str, elapsed_s: float) -> None:
        self.stage_total_ms[stage] = self.stage_total_ms.get(stage, 0.0) + max(
            0.0, float(elapsed_s) * 1000.0
        )
        self.stage_runs[stage] = self.stage_runs.get(stage, 0) + 1
        self.stage_samples.setdefault(stage, deque(maxlen=1024)).append(
            max(0.0, float(elapsed_s) * 1000.0)
        )

    def average_ms(self, stage: str) -> float:
        return self.stage_total_ms.get(stage, 0.0) / max(
            1, self.stage_runs.get(stage, 0)
        )

    def reset_window(self) -> None:
        self.stage_total_ms.clear()
        self.stage_runs.clear()
        self.stage_samples.clear()
        self.started_at = time.monotonic()
        self.loop_frames = 0


class GpuMetrics:
    """Best-effort NVIDIA utilisation sampler; never blocks the runtime."""

    def __init__(self, interval_s: float = 5.0) -> None:
        self.executable = shutil.which("nvidia-smi")
        self.interval_s = max(.1, float(interval_s))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._latest: dict[str, Any] = {"available": False}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self.executable and self._thread is None and not self._stop.is_set():
                self._thread = threading.Thread(target=self._run, name="gpu-metrics", daemon=True)
                self._thread.start()
            return dict(self._latest)

    def _run(self) -> None:
        while not self._stop.is_set():
            result = self._sample()
            result["sampled_at_ms"] = int(time.time() * 1000)
            with self._lock:
                self._latest = result
            self._stop.wait(self.interval_s)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.2)

    def _sample(self) -> dict[str, Any]:
        if not self.executable:
            return {"available": False}
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            result = subprocess.run(
                [
                    self.executable,
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=True,
                creationflags=creationflags,
            )
            rows = list(csv.reader(io.StringIO(result.stdout.strip())))
            if not rows or len(rows[0]) < 3:
                return {"available": False}
            utilisation, memory_used, memory_total = (
                int(value.strip()) for value in rows[0][:3]
            )
            return {
                "available": True,
                "utilization_percent": utilisation,
                "memory_used_mib": memory_used,
                "memory_total_mib": memory_total,
            }
        except (OSError, ValueError, subprocess.SubprocessError):
            return {"available": False}
