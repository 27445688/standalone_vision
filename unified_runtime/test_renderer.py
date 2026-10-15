from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from unified_runtime.renderer import UnifiedRenderer


class _Frame:
    shape = (720, 1280, 3)


class _FakeCv2:
    def __init__(self) -> None:
        self.rectangles: list[tuple] = []

    def rectangle(self, frame, start, end, color, thickness):
        self.rectangles.append((start, end, color, thickness))
        return frame


class UnifiedRendererTests(unittest.TestCase):
    def test_selected_room_face_is_thick_purple_and_labelled_sending(self) -> None:
        cv2 = _FakeCv2()
        renderer = UnifiedRenderer(cv2, show_gesture_label=False)
        tracks = [
            {
                "track_id": 10,
                "name": None,
                "bbox_norm": [0.10, 0.20, 0.30, 0.50],
            },
            {
                "track_id": 11,
                "name": "张三",
                "bbox_norm": [0.60, 0.20, 0.80, 0.50],
            },
        ]
        captions: list[str] = []

        def fake_draw_text(frame, text, *_args, **_kwargs):
            captions.append(text)
            return frame

        with (
            patch("unified_runtime.renderer.draw_text", side_effect=fake_draw_text),
            patch("unified_runtime.renderer.render_hand_debug"),
        ):
            renderer.render(
                _Frame(),
                face_tracks=tracks,
                selected_face_track_id=11,
                selected_face_expression="高兴",
                object_tracks=[],
                entities=[],
                gesture=SimpleNamespace(hands=[], raw={}, pointing_ray=None),
            )

        self.assertEqual(cv2.rectangles[0][2:], ((0, 220, 255), 2))
        self.assertEqual(cv2.rectangles[1][2:], ((255, 0, 255), 4))
        self.assertEqual(captions[0], "face id=10 unknown")
        self.assertEqual(
            captions[1],
            "SENDING face id=11 张三 expression=高兴",
        )

    def test_selected_room_object_is_thick_purple_and_labelled_sending(self) -> None:
        cv2 = _FakeCv2()
        renderer = UnifiedRenderer(cv2, show_gesture_label=False)
        tracks = [
            {
                "track_id": 20,
                "label": "chair",
                "bbox_norm": [0.10, 0.20, 0.30, 0.60],
            },
            {
                "track_id": 21,
                "label": "cup",
                "bbox_norm": [0.60, 0.30, 0.75, 0.65],
            },
        ]
        captions: list[str] = []

        def fake_draw_text(frame, text, *_args, **_kwargs):
            captions.append(text)
            return frame

        with (
            patch("unified_runtime.renderer.draw_text", side_effect=fake_draw_text),
            patch("unified_runtime.renderer.render_hand_debug"),
        ):
            renderer.render(
                _Frame(),
                face_tracks=[],
                object_tracks=tracks,
                selected_object_track_id=21,
                entities=[],
                gesture=SimpleNamespace(hands=[], raw={}, pointing_ray=None),
            )

        self.assertEqual(cv2.rectangles[0][2:], ((40, 220, 80), 2))
        self.assertEqual(cv2.rectangles[1][2:], ((255, 0, 255), 4))
        self.assertEqual(captions[0], "chair id=20")
        self.assertEqual(captions[1], "SENDING object id=21 cup")

    def test_active_face_registration_is_visible_with_live_sample_count(self) -> None:
        cv2 = _FakeCv2()
        renderer = UnifiedRenderer(cv2, show_gesture_label=False)
        captions: list[str] = []

        def fake_draw_text(frame, text, *_args, **_kwargs):
            captions.append(text)
            return frame

        with (
            patch("unified_runtime.renderer.draw_text", side_effect=fake_draw_text),
            patch("unified_runtime.renderer.render_hand_debug"),
        ):
            renderer.render(
                _Frame(),
                face_tracks=[],
                object_tracks=[],
                entities=[],
                gesture=SimpleNamespace(hands=[], raw={}, pointing_ray=None),
                face_registration={
                    "name": "张三",
                    "saved": 6,
                    "target_samples": 18,
                    "track_id": 12,
                },
            )

        self.assertIn("REGISTERING face 张三 6/18 track=12", captions)

        captions.clear()
        with (
            patch("unified_runtime.renderer.draw_text", side_effect=fake_draw_text),
            patch("unified_runtime.renderer.render_hand_debug"),
        ):
            renderer.render(
                _Frame(),
                face_tracks=[],
                object_tracks=[],
                entities=[],
                gesture=SimpleNamespace(hands=[], raw={}, pointing_ray=None),
                face_registration={
                    "state": "completed",
                    "name": "张三",
                    "saved": 18,
                    "target_samples": 18,
                    "track_id": 12,
                },
            )
        self.assertIn("REGISTERED face 张三 18/18 track=12", captions)

    def test_runtime_metrics_are_drawn_in_top_left(self) -> None:
        cv2 = _FakeCv2()
        renderer = UnifiedRenderer(cv2, show_gesture_label=False)
        captions: list[str] = []

        with (
            patch("unified_runtime.renderer.draw_text", side_effect=lambda frame, text, *_args, **_kwargs: captions.append(text) or frame),
            patch("unified_runtime.renderer.render_hand_debug"),
        ):
            renderer.render(
                _Frame(),
                stream_fps=14.8,
                coordinate_latency_ms={"face": 72.0, "object": 96.0},
                face_tracks=[],
                object_tracks=[],
                entities=[],
                gesture=SimpleNamespace(hands=[], raw={}, pointing_ray=None),
            )

        self.assertEqual(
            captions[:3],
            ["Stream FPS: 14.8", "Face Latency: 72.0 ms", "Object Latency: 96.0 ms"],
        )


if __name__ == "__main__":
    unittest.main()
