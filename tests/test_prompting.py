from __future__ import annotations

import unittest

import numpy as np

from tests.helpers import people_frame, person
from vision_service.config import DescriptionConfig
from vision_service.description.prompting import clean_spoken, scene_request


class PromptingTests(unittest.TestCase):
    def test_roster_uses_names_only_for_identified_people(self) -> None:
        frame = people_frame([person(1, (100, 100, 500, 1000), (200, 150, 300, 280), name="张三"),
                              person(2, (800, 300, 1100, 900), (900, 320, 980, 420), state="pending"),
                              person(3, (1500, 300, 1700, 500))])
        prompt, image = scene_request(frame, frame.people, DescriptionConfig(scene_prompt="{people}"))
        self.assertEqual(prompt, "1号（左边，离我比较近）是张三；2号（中间）是一位朋友；3号（右边，离我比较远）是一位朋友")
        self.assertFalse(np.array_equal(image, frame.frame.image), "people must be numbered on the image")
        self.assertFalse(frame.frame.image.any(), "the perception frame itself must stay untouched")

    def test_names_can_be_turned_off(self) -> None:
        frame = people_frame([person(1, (100, 100, 500, 1000), (200, 150, 300, 280), name="张三")])
        prompt, _image = scene_request(frame, frame.people, DescriptionConfig(scene_prompt="{people}", mention_names=False))
        self.assertNotIn("张三", prompt)

    def test_empty_scene_uses_its_own_prompt_and_the_raw_image(self) -> None:
        frame = people_frame([])
        config = DescriptionConfig()
        prompt, image = scene_request(frame, [], config)
        self.assertEqual(prompt, config.empty_scene_prompt)
        self.assertIs(image, frame.frame.image)

    def test_clean_spoken_drops_leaked_box_numbers(self) -> None:
        self.assertEqual(clean_spoken("我看到1号是张三在左边，2号是一位朋友在右边。"), "我看到张三在左边，一位朋友在右边。")
        self.assertEqual(clean_spoken("我看到张三坐在桌前。"), "我看到张三坐在桌前。")


if __name__ == "__main__":
    unittest.main()
