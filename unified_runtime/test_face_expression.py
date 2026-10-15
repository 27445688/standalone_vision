from __future__ import annotations

import queue
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from unified_runtime.face_expression import (
    EXPRESSION_LABELS,
    EXPRESSION_ZH,
    EmotiEffOnnxBackend,
    FaceExpressionRuntime,
    _ExpressionResult,
)


class _Backend:
    providers = ["test"]

    def __init__(self, probabilities: list[np.ndarray] | None = None) -> None:
        self.probabilities: queue.Queue[np.ndarray] = queue.Queue()
        for value in probabilities or []:
            self.probabilities.put(value)

    def predict(self, _crop):
        return self.probabilities.get(timeout=1)


class _CudaBackend(_Backend):
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]


def probabilities(label: str, confidence: float = 0.8) -> np.ndarray:
    values = np.full(len(EXPRESSION_LABELS), (1.0 - confidence) / 6.0, np.float32)
    values[EXPRESSION_LABELS.index(label)] = confidence
    return values


def selected(track_id: int = 1) -> dict:
    return {
        "track_id": track_id,
        "name": "张三",
        "fresh": True,
        "detection_confidence": 0.95,
        "bbox": {"x1": 100, "y1": 100, "x2": 260, "y2": 300},
    }


def raw_track(track_id: int = 1):
    return SimpleNamespace(
        track_id=track_id,
        state="tracked",
        bbox=(100.0, 100.0, 260.0, 300.0),
    )


class FaceExpressionRuntimeTests(unittest.TestCase):
    def runtime(self, backend=None, **overrides) -> FaceExpressionRuntime:
        config = {
            "enabled": True,
            "max_fps": 100,
            "minimum_face_width": 20,
            "minimum_detection_confidence": 0.5,
            "minimum_blur": 0,
            "ema_alpha": 1.0,
            "confidence_threshold": 0.42,
            "score_margin": 0.1,
            "confirm_frames": 3,
            "high_confidence_threshold": 0.99,
            "high_confidence_margin": 0.99,
            "minimum_hold_ms": 800,
            "transition_hold_ms": 500,
            "stale_ms": 1500,
            "memory_ms": 5000,
        }
        config.update(overrides)
        return FaceExpressionRuntime(
            config,
            project_root=Path("."),
            backend=backend or _Backend(),
        )

    def test_official_model_has_expected_shape_and_probabilities(self) -> None:
        model = Path("face_runtime/model/emotieff/enet_b2_7.onnx")
        backend = EmotiEffOnnxBackend(
            model,
            providers=["CPUExecutionProvider"],
            expected_sha256=(
                "7863032d8c0c0bc259aa0dd7b8ebf6b607af454e7a0ea82be2b37767914ecd0f"
            ),
        )
        crop = np.full((260, 260, 3), 127, dtype=np.uint8)
        result = backend.predict(crop)
        self.assertEqual(result.shape, (7,))
        self.assertAlmostEqual(float(result.sum()), 1.0, places=5)
        self.assertTrue(np.all(np.isfinite(result)))

    def test_all_seven_room_labels_are_chinese(self) -> None:
        self.assertEqual(
            [EXPRESSION_ZH[label] for label in EXPRESSION_LABELS],
            ["愤怒", "厌恶", "恐惧", "高兴", "中性", "悲伤", "惊讶"],
        )

    def test_cpu_provider_uses_reduced_inference_frequency(self) -> None:
        runtime = self.runtime(max_fps=10, cpu_max_fps=2)
        self.assertEqual(runtime.max_fps, 2)
        self.assertEqual(runtime._interval_ms, 500)

    def test_cuda_provider_keeps_configured_inference_frequency(self) -> None:
        runtime = self.runtime(
            backend=_CudaBackend(),
            max_fps=10,
            cpu_max_fps=2,
        )
        self.assertEqual(runtime.max_fps, 10)
        self.assertEqual(runtime._interval_ms, 100)

    def test_three_reliable_results_confirm_expression(self) -> None:
        runtime = self.runtime()
        for at_ms in (1_000, 1_350):
            runtime._apply_probabilities(1, probabilities("happiness"), at_ms)
            self.assertIsNone(runtime.snapshot(1, at_ms=at_ms).expression)
        runtime._apply_probabilities(1, probabilities("happiness"), 1_700)
        snapshot = runtime.snapshot(1, at_ms=1_700)
        self.assertEqual(snapshot.expression, "高兴")
        self.assertEqual(snapshot.state, "stable")
        self.assertGreater(snapshot.confidence, 0.7)
        self.assertEqual(set(snapshot.probabilities), set(EXPRESSION_LABELS))

    def test_low_confidence_does_not_become_neutral_and_stale_becomes_null(self) -> None:
        runtime = self.runtime(confirm_frames=1)
        ambiguous = np.full(7, 1.0 / 7.0, np.float32)
        runtime._apply_probabilities(1, ambiguous, 1_000)
        self.assertIsNone(runtime.snapshot(1, at_ms=1_000).expression)
        runtime._apply_probabilities(1, probabilities("neutral"), 1_100)
        self.assertEqual(runtime.snapshot(1, at_ms=1_100).expression, "中性")
        self.assertIsNone(runtime.snapshot(1, at_ms=2_601).expression)

    def test_minimum_hold_and_confirmation_prevent_label_flicker(self) -> None:
        runtime = self.runtime(confirm_frames=2, minimum_hold_ms=800)
        runtime._apply_probabilities(1, probabilities("neutral"), 1_000)
        runtime._apply_probabilities(1, probabilities("neutral"), 1_350)
        self.assertEqual(runtime.snapshot(1, at_ms=1_350).expression, "中性")
        runtime._apply_probabilities(1, probabilities("surprise"), 1_500)
        runtime._apply_probabilities(1, probabilities("surprise"), 1_800)
        self.assertEqual(runtime.snapshot(1, at_ms=1_800).expression, "中性")
        runtime._apply_probabilities(1, probabilities("surprise"), 2_200)
        runtime._apply_probabilities(1, probabilities("surprise"), 2_500)
        self.assertEqual(runtime.snapshot(1, at_ms=2_500).expression, "惊讶")

    def test_results_are_isolated_by_track_id(self) -> None:
        runtime = self.runtime(confirm_frames=1)
        runtime._apply_probabilities(1, probabilities("happiness"), 1_000)
        runtime._apply_probabilities(2, probabilities("sadness"), 1_000)
        self.assertEqual(runtime.snapshot(1, at_ms=1_000).expression, "高兴")
        self.assertEqual(runtime.snapshot(2, at_ms=1_000).expression, "悲伤")

    def test_observe_enriches_only_selected_track_and_suspends_during_registration(self) -> None:
        runtime = self.runtime(confirm_frames=1)
        runtime._apply_probabilities(1, probabilities("happiness"), 1_000)
        frame = np.zeros((400, 400, 3), np.uint8)
        frame[100:300, 100:260] = 120
        enriched = runtime.observe(
            frame=frame,
            raw_tracks=[raw_track(1), raw_track(2)],
            selected_track=selected(1),
            frame_id=1,
            captured_at_ms=1_000,
            at_ms=1_000,
        )
        self.assertEqual(enriched["track_id"], 1)
        self.assertEqual(enriched["expression"], "高兴")
        suspended = runtime.observe(
            frame=frame,
            raw_tracks=[raw_track(1)],
            selected_track=selected(1),
            frame_id=2,
            captured_at_ms=1_100,
            at_ms=1_100,
            suspended=True,
        )
        self.assertIsNone(suspended["expression"])

    def test_late_worker_result_cannot_attach_to_other_track(self) -> None:
        runtime = self.runtime(confirm_frames=1)
        runtime._result_queue.put_nowait(
            _ExpressionResult(
                track_id=1,
                frame_id=1,
                captured_at_ms=1_000,
                probabilities=probabilities("fear"),
                elapsed_ms=5.0,
            )
        )
        runtime._drain_results(1_100)
        self.assertEqual(runtime.snapshot(1, at_ms=1_100).expression, "恐惧")
        self.assertIsNone(runtime.snapshot(2, at_ms=1_100).expression)

    def test_async_worker_processes_selected_face_without_blocking_observe(self) -> None:
        backend = _Backend([probabilities("surprise")])
        runtime = self.runtime(backend=backend, confirm_frames=1)
        runtime.start()
        try:
            rng = np.random.default_rng(7)
            frame = rng.integers(0, 256, size=(400, 400, 3), dtype=np.uint8)
            started = time.perf_counter()
            first = runtime.observe(
                frame=frame,
                raw_tracks=[raw_track(1)],
                selected_track=selected(1),
                frame_id=1,
                captured_at_ms=1_000,
                at_ms=1_000,
            )
            self.assertLess((time.perf_counter() - started) * 1000.0, 100.0)
            self.assertIsNone(first["expression"])
            deadline = time.monotonic() + 2.0
            while runtime._result_queue.empty() and time.monotonic() < deadline:
                time.sleep(0.01)
            second = runtime.observe(
                frame=frame,
                raw_tracks=[raw_track(1)],
                selected_track=selected(1),
                frame_id=2,
                captured_at_ms=1_005,
                at_ms=1_005,
            )
            self.assertEqual(second["expression"], "惊讶")
            self.assertEqual(runtime.inference_runs, 1)
        finally:
            runtime.close()

    def test_high_confidence_fast_path_confirms_in_one_result(self) -> None:
        runtime = self.runtime(
            initial_confirm_frames=2,
            switch_confirm_frames=2,
            high_confidence_threshold=0.65,
            high_confidence_margin=0.25,
        )
        runtime._apply_probabilities(1, probabilities("happiness", 0.80), 1_000)
        self.assertEqual(runtime.snapshot(1, at_ms=1_000).expression, "高兴")

    def test_candidate_does_not_keep_old_expression_fresh_indefinitely(self) -> None:
        runtime = self.runtime(
            confirm_frames=1,
            switch_confirm_frames=10,
            transition_hold_ms=500,
            minimum_hold_ms=0,
        )
        runtime._apply_probabilities(1, probabilities("neutral"), 1_000)
        self.assertEqual(runtime.snapshot(1, at_ms=1_000).expression, "中性")
        for at_ms in (1_200, 1_400, 1_600):
            runtime._apply_probabilities(1, probabilities("surprise"), at_ms)
        self.assertIsNone(runtime.snapshot(1, at_ms=1_601).expression)

    def test_missing_model_degrades_without_worker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = FaceExpressionRuntime(
                {
                    "enabled": True,
                    "model_path": "missing.onnx",
                },
                project_root=Path(directory),
            )
            self.assertFalse(runtime.available)
            self.assertIn("missing", (runtime.last_error or "").lower())
            enriched = runtime.observe(
                frame=np.zeros((400, 400, 3), np.uint8),
                raw_tracks=[raw_track(1)],
                selected_track=selected(1),
                frame_id=1,
                captured_at_ms=1_000,
                at_ms=1_000,
            )
            self.assertIsNone(enriched["expression"])


if __name__ == "__main__":
    unittest.main()
