from __future__ import annotations

import unittest

from vision_service.description.actions import ACTIONS, LabelSmoother, canonical_action, holding_key


class VocabularyTests(unittest.TestCase):
    def test_synonyms_from_real_data_share_one_label(self) -> None:
        for text in ("专注看屏幕", "专注看电脑", "学习电脑", "使用电脑", "用电脑", "坐着看电脑"):
            self.assertEqual(canonical_action(text), "看电脑", text)
        self.assertEqual(canonical_action("学习专注"), "专注做事")
        self.assertEqual(canonical_action("专注学习"), "专注做事")
        self.assertEqual(canonical_action("坐着听音频"), "戴着耳机")
        self.assertEqual(canonical_action("站着看手机"), "看手机")
        self.assertEqual(canonical_action("坐着"), "坐着")
        self.assertIsNone(canonical_action("军人肖像"))
        self.assertIsNone(canonical_action(None))
        self.assertEqual(len(set(ACTIONS)), len(ACTIONS))

    def test_holding_key_ignores_colour(self) -> None:
        self.assertEqual(holding_key("黑色的手机"), "手机")
        self.assertEqual(holding_key("白色水杯"), "水杯")


class SmootherTests(unittest.TestCase):
    def test_hysteresis_and_hold(self) -> None:
        smoother = LabelSmoother(confirm=2, hold_ms=3000)
        self.assertEqual(smoother.update("p", "看电脑", 0), "看电脑")      # first value is taken at once
        self.assertEqual(smoother.update("p", "看手机", 1000), "看电脑")   # one round is not enough
        self.assertEqual(smoother.update("p", "看电脑", 2000), "看电脑")
        self.assertEqual(smoother.update("p", "看手机", 3000), "看电脑")
        self.assertEqual(smoother.update("p", "看手机", 4000), "看手机")   # two rounds in a row
        self.assertEqual(smoother.update("p", None, 5000), "看手机")       # nothing usable: hold
        self.assertIsNone(smoother.update("p", None, 8000))                # ...but not forever
        self.assertIsNone(smoother.current("q", 0))

    def test_key_compares_values(self) -> None:
        smoother = LabelSmoother(confirm=2, hold_ms=3000, key=holding_key)
        smoother.update("p", "黑色的手机", 0)
        self.assertEqual(smoother.update("p", "手机", 1000), "手机")      # same object, newest wording

    def test_forget_missing(self) -> None:
        smoother = LabelSmoother(confirm=2, hold_ms=1000)
        smoother.update("gone", "坐着", 0)
        smoother.forget_missing(set(), 5000)
        self.assertIsNone(smoother.current("gone", 5000))


if __name__ == "__main__":
    unittest.main()
