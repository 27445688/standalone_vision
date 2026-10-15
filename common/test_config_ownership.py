from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_json(relative_path: str) -> dict:
    payload = json.loads((ROOT / relative_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AssertionError(f"{relative_path} must contain a JSON object")
    return payload


class ConfigOwnershipTests(unittest.TestCase):
    def test_avoidance_config_contains_only_shared_avoidance_policy(self) -> None:
        config = load_json("avoidance.json")

        self.assertEqual(set(config), {"face", "object"})
        self.assertNotIn("model_backend", config["face"])
        self.assertNotIn("preview", config)
        self.assertNotIn("attention", config)
        self.assertNotIn("execution", config)

    def test_face_and_object_own_their_preview_switches(self) -> None:
        face = load_json("face_runtime/config.json")
        object_config = load_json("object_runtime/config.json")

        self.assertIn(face["model_backend"], {"insightface", "opencv_sface"})
        self.assertIs(type(face["preview"]["enabled"]), bool)
        self.assertIs(type(object_config["preview"]["enabled"]), bool)

    def test_unified_owns_production_face_attention(self) -> None:
        unified = load_json("unified_runtime/config.json")
        attention = load_json("attention_runtime/config.json")

        self.assertIsInstance(unified["face_attention"], dict)
        self.assertIs(unified["face_attention"]["enabled"], True)
        from unified_runtime.face_attention import FaceAttentionSelector
        observation = {"tracks": [{"track_id": 1, "bbox": {"x1": 0, "y1": 0, "x2": 20, "y2": 20}}]}
        self.assertIsNotNone(FaceAttentionSelector(unified["face_attention"]).select(observation).track)
        self.assertIsNone(FaceAttentionSelector({**unified["face_attention"], "enabled": False}).select(observation).track)
        self.assertIs(attention["enabled"], False)
        self.assertIsInstance(attention["policy"], dict)
        self.assertIn("ambient_face_enabled", attention["policy"])
        self.assertIn("execution_coordinate_max_age_ms", attention["policy"])
        self.assertIn("lost_hold_ms", attention["policy"])


if __name__ == "__main__":
    unittest.main()
