from __future__ import annotations

import unittest

from unified_runtime.scheduler import (
    AdaptiveRateGate,
    GlobalInferenceScheduler,
    RateGate,
    RuntimeMetrics,
)


class SchedulerTests(unittest.TestCase):
    def test_rate_gate_uses_elapsed_time_not_source_frame_number(self) -> None:
        gate = RateGate(5)
        self.assertTrue(gate.due(1.0))
        gate.mark(1.0)
        self.assertFalse(gate.due(1.19))
        self.assertTrue(gate.due(1.20))

    def test_metrics_average_only_counts_stage_runs(self) -> None:
        metrics = RuntimeMetrics()
        metrics.record("face", 0.1)
        metrics.record("face", 0.2)
        self.assertAlmostEqual(metrics.average_ms("face"), 150.0)

    def test_adaptive_gate_uses_source_as_cap_and_measured_cost_as_budget(self) -> None:
        gate = AdaptiveRateGate(0.5, smoothing=1.0)
        self.assertTrue(gate.due(15.0, 1.0))
        self.assertEqual(gate.target_fps, 15.0)
        gate.mark(0.1, 1.0)
        self.assertFalse(gate.due(15.0, 1.05))
        self.assertTrue(gate.due(15.0, 1.10))
        self.assertEqual(gate.target_fps, 5.0)

    def test_global_scheduler_limits_each_plan_to_one_shared_frame_budget(self) -> None:
        scheduler = GlobalInferenceScheduler(
            0.5,
            {"face": 1, "object": 1, "gesture": 1},
            default_stage_ms={"face": 30, "object": 30, "gesture": 30},
            priority=("object", "gesture", "face"),
        )

        first = scheduler.plan(10.0, now=1.0)

        self.assertEqual(first, {"object"})
        self.assertLessEqual(
            scheduler.last_estimated_ms,
            scheduler.last_budget_ms,
        )

    def test_global_scheduler_keeps_unselected_due_stage_for_next_frame(self) -> None:
        scheduler = GlobalInferenceScheduler(
            0.5,
            {"face": 1, "object": 1, "gesture": 1},
            default_stage_ms={"face": 30, "object": 30, "gesture": 30},
            priority=("object", "gesture", "face"),
        )
        self.assertEqual(scheduler.plan(10.0, now=1.0), {"object"})
        scheduler.mark("object", 0.03, now=1.0)

        self.assertEqual(scheduler.plan(10.0, now=1.01), {"gesture"})

    def test_global_scheduler_can_hard_limit_one_stage_per_source_frame(self) -> None:
        scheduler = GlobalInferenceScheduler(
            1.0,
            {"face": 1, "object": 1, "gesture": 1},
            default_stage_ms={"face": 5, "object": 5, "gesture": 5},
            priority=("object", "gesture", "face"),
            max_stages_per_frame=1,
        )

        self.assertEqual(scheduler.plan(10.0, now=1.0), {"object"})
        self.assertEqual(scheduler.last_plan, ("object",))


if __name__ == "__main__":
    unittest.main()
