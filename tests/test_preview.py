from __future__ import annotations

import unittest

import cv2
import numpy as np

from tests.helpers import people_frame, person
from vision_service.gaze.controller import GazeDecision
from vision_service.ops.preview import Preview, TextPainter, registration_text


class PreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = people_frame([person(1, (100, 100, 400, 700), (180, 150, 300, 290), name="张三")],
                                  width=1280, height=720)
        self.gaze = GazeDecision(self.frame.people[0], "default", "tracking", "person_1", None)

    def test_registration_banner_text(self) -> None:
        self.assertIsNone(registration_text(None))
        self.assertIn("采集 5/18", registration_text({"name": "张三", "state": "capturing", "saved": 5,
                                                       "target_samples": 18}))
        self.assertEqual(registration_text({"name": "张三", "state": "completed"}), "注册完成：张三")
        self.assertIn("registration_timeout",
                      registration_text({"name": "张三", "state": "failed", "error": "registration_timeout"}))

    def test_render_draws_labels_and_banner_without_a_window(self) -> None:
        preview = Preview(cv2, 1280)
        plain = preview.render(self.frame, self.gaze)
        banner = preview.render(self.frame, self.gaze, {"name": "张三", "state": "capturing", "saved": 3,
                                                         "target_samples": 18, "track_id": 1})
        self.assertEqual(plain.shape, (720, 1280, 3))
        self.assertTrue(plain.any())
        self.assertGreater(int(np.count_nonzero(banner != plain)), 0, "the registration banner must be drawn")

    @unittest.skipUnless(TextPainter(cv2).font_path, "no CJK font on this machine")
    def test_chinese_name_is_drawn_with_a_cjk_font(self) -> None:
        painter = TextPainter(cv2)
        blank = np.zeros((80, 300, 3), np.uint8)
        han = painter.draw(blank.copy(), [("张三", (10, 50), (255, 255, 255))], 32)
        unknown = painter.draw(blank.copy(), [("??", (10, 50), (255, 255, 255))], 32)
        self.assertFalse(np.array_equal(han, unknown), "Chinese must not render as question marks")

    def test_without_a_cjk_font_falls_back_to_opencv(self) -> None:
        painter = TextPainter(cv2, fonts=())
        image = painter.draw(np.zeros((60, 300, 3), np.uint8), [("张三 person_1", (5, 40), (0, 255, 0))], 24)
        self.assertTrue(image.any())


if __name__ == "__main__":
    unittest.main()
