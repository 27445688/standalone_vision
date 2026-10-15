from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .class_catalog import load_class_catalog
from .command_state import ObjectCommandState


ROOT = Path(__file__).resolve().parent


class ClassCatalogTests(unittest.TestCase):
    def setUp(self) -> None:
        clock = patch("common.vision_protocol.now_ms", return_value=100)
        clock.start()
        self.addCleanup(clock.stop)

    def test_coco80_catalog_has_complete_ordered_bilingual_classes(self) -> None:
        catalog = load_class_catalog(ROOT / "datasets" / "coco80.json")

        self.assertEqual(len(catalog.names), 80)
        self.assertEqual(catalog.names[0], "person")
        self.assertEqual(catalog.names[41], "cup")
        self.assertEqual(catalog.names[79], "toothbrush")
        self.assertEqual(catalog.chinese_names["cell phone"], "手机")
        self.assertEqual(catalog.chinese_aliases["遥控器"], "remote")

    def test_catalog_validates_model_name_order(self) -> None:
        catalog = load_class_catalog(ROOT / "datasets" / "coco80.json")
        catalog.validate_model_names(catalog.names)

        wrong_names = list(catalog.names)
        wrong_names[41] = "mug"
        with self.assertRaisesRegex(ValueError, "first_mismatch_index=41"):
            catalog.validate_model_names(wrong_names)

    def test_chinese_catalog_name_routes_to_resident_model_class(self) -> None:
        catalog = load_class_catalog(ROOT / "datasets" / "coco80.json")
        state = ObjectCommandState(
            supported_classes=set(catalog.names),
            class_aliases=catalog.chinese_aliases,
            force_open_vocab=False,
            configured_target=None,
            auto_motion_default=False,
        )

        decision = state.apply(
            {
                "action": "track_object",
                "intent": "track_object",
                "query": "手机",
                "request_id": "catalog_chinese_phone",
                "priority": 70,
                "issued_at_ms": 1,
            }
        )

        self.assertTrue(decision.accepted)
        self.assertEqual(decision.mode, "named_target")
        self.assertEqual(state.requested_target_class, "cell phone")

    def test_catalog_rejects_declared_count_mismatch(self) -> None:
        payload = {
            "name": "broken",
            "class_count": 2,
            "classes": [{"id": 0, "name": "cup", "name_zh": "杯子"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "count mismatch"):
                load_class_catalog(path)


if __name__ == "__main__":
    unittest.main()
