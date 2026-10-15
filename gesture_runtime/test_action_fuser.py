from __future__ import annotations

import unittest

from .action_fuser import MultiCameraGestureFuser


def action(camera_id: str, phase: str, timestamp_ms: int) -> dict[str, object]:
    return {
        "command": "CROSS_EYES",
        "phase": phase,
        "camera_id": camera_id,
        "confidence": 0.9,
        "timestamp_ms": timestamp_ms,
        "gesture_instance_id": f"{camera_id}:gesture",
        "phase_seq": timestamp_ms,
    }


class MultiCameraGestureFuserTests(unittest.TestCase):
    def test_second_camera_does_not_emit_a_duplicate_start(self) -> None:
        fuser = MultiCameraGestureFuser(900, 300)
        started = fuser.ingest(action("reb_face", "start", 1000), 1000)
        self.assertEqual(started["phase"], "start")
        fused = fuser.ingest(action("reb_object", "start", 1001), 1001)
        self.assertEqual(fused["phase"], "active")
        self.assertEqual(fused["camera_id"], "reb_face")
        self.assertEqual(fused["gesture_instance_id"], started["gesture_instance_id"])
        self.assertGreater(fused["phase_seq"], started["phase_seq"])

    def test_repeated_same_source_start_becomes_active(self) -> None:
        fuser = MultiCameraGestureFuser(900, 300)
        started = fuser.ingest(action("reb_object", "start", 1000), 1000)
        repeated = fuser.ingest(action("reb_object", "start", 1001), 1001)
        self.assertEqual(started["phase"], "start")
        self.assertEqual(repeated["phase"], "active")
        self.assertEqual(
            repeated["gesture_instance_id"], started["gesture_instance_id"]
        )

    def test_one_camera_stop_does_not_stop_other_live_source(self) -> None:
        fuser = MultiCameraGestureFuser(900, 300)
        fuser.ingest(action("reb_face", "start", 1000), 1000)
        fuser.ingest(action("reb_object", "start", 1001), 1001)
        fused = fuser.ingest(action("reb_face", "stop", 1010), 1010)
        self.assertEqual(fused["phase"], "active")
        self.assertEqual(fused["camera_id"], "reb_object")
        self.assertEqual(fuser.ingest(action("reb_object", "stop", 1020), 1020)["phase"], "stop")

    def test_clear_ignores_active_heartbeats_until_fresh_start(self) -> None:
        fuser = MultiCameraGestureFuser(900, 300)
        fuser.ingest(action("reb_face", "start", 1000), 1000)
        self.assertEqual(fuser.block_until_fresh_start(1010)["phase"], "stop")
        fuser.ingest(action("reb_object", "stop", 1011), 1011)
        self.assertEqual(fuser.ingest(action("reb_face", "active", 1012), 1012)["phase"], "stop")
        self.assertEqual(fuser.ingest(action("reb_face", "start", 1020), 1020)["phase"], "start")

    def test_expired_source_falls_back_before_stopping(self) -> None:
        fuser = MultiCameraGestureFuser(100, 300)
        fuser.ingest(action("reb_face", "start", 1000), 1000)
        fuser.ingest(action("reb_object", "start", 1050), 1050)
        fused = fuser.current(1101)
        self.assertEqual(fused["phase"], "active")
        self.assertEqual(fused["camera_id"], "reb_object")
        self.assertEqual(fuser.current(1151)["phase"], "stop")

    def test_expired_source_requires_a_fresh_start(self) -> None:
        fuser = MultiCameraGestureFuser(100, 300)
        fuser.ingest(action("reb_face", "start", 1000), 1000)
        self.assertEqual(fuser.current(1101)["phase"], "stop")
        self.assertEqual(fuser.ingest(action("reb_face", "active", 1110), 1110)["phase"], "stop")
        self.assertEqual(fuser.ingest(action("reb_face", "start", 1120), 1120)["phase"], "start")

    def test_selected_geometry_is_forwarded_and_stop_clears_it(self) -> None:
        fuser = MultiCameraGestureFuser(900, 300)
        source = action("reb_object", "start", 1000)
        source.update(
            {
                "finger": "middle",
                "tip_norm": {"x": 0.7, "y": 0.2},
                "ray": {"origin": {"x": 0.7, "y": 0.2}},
                "hand_area_ratio": 0.12,
                "hand_width_ratio": 0.3,
                "hand_height_ratio": 0.4,
                "active_finger_length_ratio": 0.2,
                "observation_frame_id": 77,
            }
        )
        started = fuser.ingest(source, 1000)
        self.assertEqual(started["finger"], "middle")
        self.assertEqual(started["tip_norm"], {"x": 0.7, "y": 0.2})
        self.assertEqual(started["observation_frame_id"], 77)

        stopped = fuser.ingest(action("reb_object", "stop", 1001), 1001)
        self.assertEqual(stopped["phase"], "stop")
        self.assertIsNone(stopped["finger"])
        self.assertIsNone(stopped["tip_norm"])
        self.assertIsNone(stopped["ray"])
        self.assertIsNone(stopped["observation_frame_id"])


if __name__ == "__main__":
    unittest.main()
