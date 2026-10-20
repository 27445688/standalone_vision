from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vision_service.ops.supervisor import StatusReporter, backoff, health_status, log_tail, vision_command


def report(*, connected=True, frames=0, latest_age_ms=None, source_fps=0.0, room_connected=True, room_error=None):
    room = {"url": "ws://room/robot/roomv2/reb_visualdata", "connected": room_connected, "last_error": room_error}
    return {"robot": "A", "loop_age_ms": 100,
            "source": {"connected": connected, "frames": frames, "latest_age_ms": latest_age_ms,
                       "source_fps": source_fps, "kind": "livekit", "detail": "robot-test/camera-a"},
            "outputs": {"perception": room, "description": {**room, "url": "ws://room/robot/roomv2/reb_visualllm"}}}


def keys(status):
    return [key for key, _message in status]


class SupervisorTests(unittest.TestCase):
    def test_backoff_grows_and_is_capped(self) -> None:
        self.assertEqual([backoff(n) for n in (0, 1, 2, 3, 5, 10)], [2.0, 2.0, 4.0, 8.0, 32.0, 60.0])


    def test_vision_command_opens_the_preview_only_when_asked(self) -> None:
        robot = ["--robot", "A"]
        self.assertIn("--headless", vision_command(robot, preview=False))
        with_window = vision_command(robot, preview=True)
        self.assertIn("--preview", with_window)
        self.assertNotIn("--headless", with_window)


class HealthStatusTests(unittest.TestCase):
    def test_http_down(self) -> None:
        self.assertEqual(keys(health_status(None, with_camera=False)), ["http-down"])

    def test_livekit_not_connected(self) -> None:
        status = health_status(report(connected=False), with_camera=False)
        self.assertEqual(keys(status), ["source-down"])
        self.assertIn("robot-test", status[0][1])

    def test_no_video_names_the_identity_and_both_remedies(self) -> None:
        status = health_status(report(), with_camera=False)
        self.assertEqual(keys(status), ["no-video"])
        self.assertIn("camera-a", status[0][1])
        self.assertIn("camera_sender --robot A", status[0][1])
        self.assertIn("WITH_CAMERA_SENDER=1", status[0][1])

    def test_no_video_with_local_sender_points_at_its_log(self) -> None:
        status = health_status(report(), with_camera=True)
        self.assertIn("camera.log", status[0][1])
        self.assertNotIn("WITH_CAMERA_SENDER", status[0][1])

    def test_stale_video_counts_as_no_video(self) -> None:
        self.assertEqual(keys(health_status(report(frames=900, latest_age_ms=8000), with_camera=False)),
                         ["no-video"])

    def test_room_disconnected_is_reported_with_its_error(self) -> None:
        status = health_status(report(frames=10, latest_age_ms=30, source_fps=30.0, room_connected=False,
                                      room_error="refused"), with_camera=False)
        self.assertEqual(keys(status), ["video", "room-down:perception", "room-down:description"])
        self.assertIn("30 fps", status[0][1])
        self.assertIn("refused", status[1][1])

    def test_running(self) -> None:
        status = health_status(report(frames=10, latest_age_ms=30, source_fps=29.6), with_camera=False)
        self.assertEqual(keys(status), ["ok"])
        self.assertIn("30 fps", status[0][1])


class StatusReporterTests(unittest.TestCase):
    def test_problems_print_once_after_settling_and_ok_prints_at_once(self) -> None:
        reporter = StatusReporter(settle_s=10.0)
        no_video = [("no-video", "no video")]
        self.assertIsNone(reporter.update(no_video, now=0.0))
        self.assertIsNone(reporter.update(no_video, now=9.0))
        self.assertEqual(reporter.update(no_video, now=10.0), ["no video"])
        self.assertIsNone(reporter.update(no_video, now=30.0))
        self.assertEqual(reporter.update([("ok", "running 30 fps")], now=31.0), ["running 30 fps"])
        self.assertIsNone(reporter.update([("ok", "running 29 fps")], now=32.0))

    def test_a_brief_problem_is_not_printed(self) -> None:
        reporter = StatusReporter(settle_s=10.0)
        self.assertEqual(reporter.update([("ok", "running")], now=0.0), ["running"])
        self.assertIsNone(reporter.update([("http-down", "restarting")], now=1.0))
        self.assertIsNone(reporter.update([("ok", "running")], now=3.0))


class LogTailTests(unittest.TestCase):
    def test_returns_the_last_lines_and_survives_bad_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vision.log"
            path.write_bytes(b"".join(f"line {i}\n".encode() for i in range(100)) + b"bad \xff\n")
            self.assertEqual(log_tail(path, 3), ["line 98", "line 99", "bad �"])
            self.assertEqual(log_tail(Path(tmp) / "missing.log", 3), [])


if __name__ == "__main__":
    unittest.main()
