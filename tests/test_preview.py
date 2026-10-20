from __future__ import annotations

import unittest

import cv2
import numpy as np

from tests.helpers import people_frame, person
from tests.test_gesture import GestureCoreTests
from vision_service.gaze.controller import GazeDecision
from vision_service.ops.preview import (Preview, TextPainter, description_text, gaze_text, gesture_text,
                                        registration_text)


class PreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = people_frame([person(1, (100, 100, 400, 700), (180, 150, 300, 290), name="张三")],
                                  width=1280, height=720)
        self.gaze = GazeDecision(self.frame.people[0], "default", "tracking", "person_1", None)

    def test_status_texts(self) -> None:
        self.assertEqual(gaze_text(self.gaze), "注视：默认看最大的脸 · 跟踪 person_1")
        self.assertEqual(gaze_text(GazeDecision(None, "default", "idle", None, None)), "注视：默认看最大的脸 · 画面无人脸")
        self.assertIsNone(gesture_text(None))
        self.assertEqual(gesture_text({"state": "idle", "hands": []}), "手势：未检测到手")
        self.assertEqual(gesture_text({"state": "active", "finger": "index", "hands": [{}]}), "手势：单指指令 active（食指）")
        self.assertIsNone(registration_text(None))
        self.assertIn("采集 5/18", registration_text({"name": "张三", "state": "capturing", "saved": 5,
                                                       "target_samples": 18}))
        self.assertEqual(registration_text({"name": "张三", "state": "completed"}), "注册完成：张三")
        self.assertIn("registration_timeout",
                      registration_text({"name": "张三", "state": "failed", "error": "registration_timeout"}))
        self.assertEqual(description_text({"enabled": True, "last_description": "一人站立", "last_source": "vlm"}),
                         "描述（模型）：一人站立")
        self.assertEqual(description_text({"enabled": True, "last_description": None}), "描述：等待第一条…")

    def test_render_draws_overlays_without_a_window(self) -> None:
        preview = Preview(cv2, 1280)
        plain = preview.render(self.frame, self.gaze)
        hands = {"state": "idle", "finger": None,
                 "hands": [{"landmarks": GestureCoreTests._single_index_landmarks(), "name": "Pointing_Up", "score": 0.9}]}
        full = preview.render(self.frame, self.gaze, {"name": "张三", "state": "capturing", "saved": 3,
                                                       "target_samples": 18, "track_id": 101}, hands,
                              {"enabled": True, "last_description": "画面中有一人站在门口。" * 12, "last_source": "vlm"})
        self.assertEqual(plain.shape, (720, 1280, 3))
        self.assertTrue(plain.any())
        self.assertGreater(int(np.count_nonzero(full[600:] != plain[600:])), 0, "the description must be drawn")
        self.assertGreater(int(np.count_nonzero(full != plain)), int(np.count_nonzero(plain)) // 10)

    def test_waiting_screen_draws_every_line(self) -> None:
        preview = Preview(cv2, 960)
        one = preview.render_waiting(["等待 camera-a 推流"])
        three = preview.render_waiting(["等待 camera-a 推流", "画面到达后自动显示", "x" * 300])
        self.assertEqual(one.shape, (540, 960, 3))
        self.assertGreater(int(np.count_nonzero(three != one)), 0)

    def test_gaze_target_label_shows_its_expression(self) -> None:
        preview = Preview(cv2, 1280)
        plain = preview.render(self.frame, self.gaze)
        happy = preview.render(self.frame, self.gaze, expressions={"person_1": "高兴"})
        self.assertGreater(int(np.count_nonzero(happy[:120] != plain[:120])), 0)

    def test_long_description_wraps_to_the_frame_width(self) -> None:
        painter = TextPainter(cv2)
        lines = painter.wrap("描述" * 200, 600, 24)
        self.assertGreater(len(lines), 1)
        self.assertEqual("".join(lines), "描述" * 200)

    @unittest.skipUnless(TextPainter(cv2).font_path, "no CJK font on this machine")
    def test_chinese_name_is_drawn_with_a_cjk_font(self) -> None:
        painter = TextPainter(cv2)
        blank = np.zeros((80, 300, 3), np.uint8)
        han = painter.draw(blank.copy(), [("张三", (10, 50), (255, 255, 255))], 32)
        unknown = painter.draw(blank.copy(), [("??", (10, 50), (255, 255, 255))], 32)
        self.assertFalse(np.array_equal(han, unknown), "Chinese must not render as question marks")

    @unittest.skipUnless(TextPainter(cv2).font_path, "no CJK font on this machine")
    def test_labels_are_cached_and_clipped_at_the_frame_edges(self) -> None:
        painter = TextPainter(cv2)
        items = [("张三 person_1", (-30, 20), (0, 255, 0)), ("描述：门口有人", (250, 79), (255, 255, 255)),
                 ("越界", (500, 500), (255, 255, 255))]
        first = painter.draw(np.zeros((80, 300, 3), np.uint8), items, 24)
        second = painter.draw(np.zeros((80, 300, 3), np.uint8), items, 24)
        self.assertTrue(first.any())
        self.assertTrue(np.array_equal(first, second), "cached tiles must draw the same pixels")
        self.assertEqual(len(painter._sprites), 3)

    def test_without_a_cjk_font_falls_back_to_opencv(self) -> None:
        painter = TextPainter(cv2, fonts=())
        image = painter.draw(np.zeros((60, 300, 3), np.uint8), [("张三 person_1", (5, 40), (0, 255, 0))], 24)
        self.assertTrue(image.any())


if __name__ == "__main__":
    unittest.main()
