from __future__ import annotations

import json
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from unified_runtime.face_registration_api import FaceRegistrationHttpApi
from unified_runtime.runtime_health import RuntimeHealth
from unified_runtime.scheduler import GpuMetrics, RuntimeMetrics
from scripts.check_runtime_environment import inspect_environment


class RuntimeObservabilityTests(unittest.TestCase):
    def test_readiness_expires_even_when_http_remains_alive(self):
        health = RuntimeHealth(1000)
        self.assertFalse(health.snapshot(at_ms=1000)["ready"])
        health.mark("input", at_ms=1000)
        health.mark("inference", at_ms=1100)
        self.assertTrue(health.snapshot(at_ms=1200)["ready"])
        self.assertFalse(health.snapshot(at_ms=2101)["ready"])
        health.mark("input", at_ms=2200)
        health.mark("inference", at_ms=2200, error="detector_failed")
        self.assertFalse(health.snapshot(at_ms=2200)["ready"])

    def test_gpu_snapshot_does_not_wait_for_subprocess(self):
        entered, release = threading.Event(), threading.Event()
        sampler = GpuMetrics()
        sampler.executable = "fake-nvidia-smi"
        def sample():
            entered.set()
            release.wait(2)
            return {"available": True}
        try:
            with patch.object(sampler, "_sample", side_effect=sample):
                self.assertFalse(sampler.snapshot()["available"])
                self.assertTrue(entered.wait(1))
                self.assertFalse(sampler.snapshot()["available"])
                release.set()
                sampler.close()
        finally:
            release.set()
            sampler.close()

    def test_latency_percentile_and_window_reset(self):
        metrics = RuntimeMetrics()
        for index in range(1, 101):
            metrics.record("latency", index / 1000)
        self.assertEqual(metrics.snapshot(1)["p95_ms"]["latency"], 95)
        metrics.reset_window()
        self.assertEqual(metrics.snapshot(1)["p95_ms"], {})

    def test_auth_protects_management_and_token_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "operations.sqlite3"
            config = {"host": "127.0.0.1", "port": 0, "require_auth": True,
                      "auth_token_env": "VISION_TEST_UNUSED_TOKEN"}
            api = FaceRegistrationHttpApi(config, queue.Queue(), state_path=state)
            api.start()
            try:
                token = (Path(directory) / "face_api.token").read_text().strip()
                with self.assertRaises(HTTPError) as denied:
                    urlopen(api.url, timeout=2)
                self.assertEqual(denied.exception.code, 401)
                request = Request(api.url, headers={"Authorization": f"Bearer {token}"})
                with urlopen(request, timeout=2) as response:
                    self.assertTrue(json.load(response)["ok"])
            finally:
                api.close()
            api = FaceRegistrationHttpApi(config, queue.Queue(), state_path=state)
            try:
                api.start()
                self.assertEqual(api._auth_token, token)
            finally:
                api.close()

    def test_metadata_checker_detects_installed_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pins.txt"
            path.write_text("example==1.0\n", encoding="utf-8")
            self.assertTrue(inspect_environment(path, lambda _: "1.0")["matches"])
            self.assertFalse(inspect_environment(path, lambda _: "2.0")["matches"])


if __name__ == "__main__":
    unittest.main()
