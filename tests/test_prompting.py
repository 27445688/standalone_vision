from __future__ import annotations

import unittest

import numpy as np

from tests.helpers import people_frame, person
from vision_service.config import DescriptionConfig
from vision_service.description.prompting import name_people, scene_request


class PromptingTests(unittest.TestCase):
    def test_prompt_states_the_exact_number_of_boxes(self) -> None:
        frame = people_frame([person(1, (100, 100, 500, 1000), (200, 150, 300, 280), name="张三"),
                              person(2, (800, 300, 1100, 900), (900, 320, 980, 420), state="pending"),
                              person(3, (1500, 300, 1700, 500))])
        prompt, image, names = scene_request(frame, frame.people, DescriptionConfig(scene_prompt="[{who}]"))
        self.assertEqual(prompt, "[图里有3个人，用黄色框分别标为1号、2号、3号]")
        self.assertEqual(names, ["张三", None, None], "only identified people are named")
        self.assertFalse(np.array_equal(image, frame.frame.image), "people must be numbered on the image")
        self.assertFalse(frame.frame.image.any(), "the perception frame itself must stay untouched")
        single = people_frame([person(1, (100, 100, 500, 1000))])
        self.assertEqual(scene_request(single, single.people, DescriptionConfig(scene_prompt="{who}"))[0],
                         "图里只有1个人，用黄色框标为1号")

    def test_names_can_be_turned_off(self) -> None:
        frame = people_frame([person(1, (100, 100, 500, 1000), (200, 150, 300, 280), name="张三")])
        _prompt, _image, names = scene_request(frame, frame.people, DescriptionConfig(mention_names=False))
        self.assertEqual(names, [None])

    def test_empty_scene_uses_its_own_prompt_and_the_raw_image(self) -> None:
        frame = people_frame([])
        config = DescriptionConfig()
        prompt, image, names = scene_request(frame, [], config)
        self.assertEqual((prompt, names), (config.empty_scene_prompt, []))
        self.assertIs(image, frame.frame.image)

    def test_numbers_become_names_and_strangers_stay_distinct(self) -> None:
        names = ["张增增", None, None]
        self.assertEqual(name_people("1号的人坐在桌前看手机，2号拿着白色水杯，3号站在门口。2号在笑。", names),
                         "张增增坐在桌前看手机，一位朋友拿着白色水杯，另一位朋友站在门口。一位朋友在笑。")
        self.assertEqual(name_people("1号正在低头打字。", ["张增增"]), "张增增正在低头打字。")
        self.assertEqual(name_people("桌上有一台笔记本电脑。", []), "桌上有一台笔记本电脑。")


if __name__ == "__main__":
    unittest.main()
