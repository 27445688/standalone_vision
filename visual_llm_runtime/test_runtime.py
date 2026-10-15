from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from visual_llm_runtime.client import LMStudioVisionClient
from visual_llm_runtime.main import FrameChangeGate
from visual_llm_runtime.publisher import VisualDescriptionPublisher


ROOT = Path(__file__).resolve().parents[1]


class _Response:
    def __init__(self, payload):
        self.body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _size=-1):
        return self.body


class _StreamResponse:
    def __init__(self, events):
        self.body = b"\n\n".join(
            b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8")
            for event in events
        ) + b"\n\ndata: [DONE]\n\n"
        self.sent = False
        self.lines = iter(self.body.splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _size=-1):
        if self.sent:
            return b""
        self.sent = True
        return self.body

    def readline(self):
        return next(self.lines, b"")


class VisualDescriptionRuntimeTests(unittest.TestCase):
    def client(self, api_url="http://localhost:1234/v1/chat/completions"):
        return LMStudioVisionClient(
            cv2,
            {
                "api_url": api_url,
                "model": "minicpm-v-4.6",
                "reasoning": "off",
                "image_max_edge": 768,
                "jpeg_quality": 75,
            },
        )

    def test_request_is_streaming_thinking_off_image_chat(self):
        payload = self.client().request_payload(
            np.zeros((720, 1280, 3), dtype=np.uint8)
        )
        self.assertEqual(payload["model"], "minicpm-v-4.6")
        self.assertIs(payload["enable_thinking"], False)
        self.assertIs(payload["stream"], True)
        content = payload["messages"][0]["content"]
        self.assertEqual([item["type"] for item in content], ["image_url", "text"])
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_response_uses_only_message_content(self):
        response = {
            "output": [
                {"type": "reasoning", "content": "hidden"},
                {"type": "message", "content": "  画面中有一张桌子。  "},
            ],
            "stats": {"reasoning_output_tokens": 0},
        }
        with patch("visual_llm_runtime.client.urlopen", return_value=_Response(response)):
            description, stats = self.client("http://localhost:1234/api/v1/chat").describe(
                np.zeros((10, 10, 3), dtype=np.uint8)
            )
        self.assertEqual(description, "画面中有一张桌子。")
        self.assertEqual(stats["reasoning_output_tokens"], 0)

    def test_stream_ignores_reasoning_and_cleans_visual_prefix(self):
        events = [
            {"choices": [{"delta": {"reasoning_content": "分析"}}]},
            {"choices": [{"delta": {"content": "画面：桌上"}}]},
            {"choices": [{"delta": {"content": "有一个杯子。"}}]},
        ]
        with patch(
            "visual_llm_runtime.client.urlopen",
            return_value=_StreamResponse(events),
        ):
            description, stats = self.client().describe(
                np.zeros((10, 10, 3), dtype=np.uint8)
            )
        self.assertEqual(description, "桌上有一个杯子。")
        self.assertEqual(stats["reasoning_chunks"], 1)
        self.assertIsNotNone(stats["ttft_ms"])

    def test_model_check_prefers_loaded_matching_variant_instance(self):
        models = {
            "models": [
                {
                    "key": "minicpm-v-4.6@q8_0",
                    "loaded_instances": [],
                    "capabilities": {
                        "vision": True,
                        "reasoning": {"allowed_options": ["off", "on"]},
                    },
                },
                {
                    "key": "minicpm-v-4.6@f16",
                    "loaded_instances": [{"id": "minicpm-v-4.6@f16:2"}],
                    "capabilities": {
                        "vision": True,
                        "reasoning": {"allowed_options": ["off", "on"]},
                    },
                },
            ]
        }
        client = self.client()
        with patch(
            "visual_llm_runtime.client.urlopen", return_value=_Response(models)
        ):
            report = client.check_model()
        self.assertEqual(report["request_model"], "minicpm-v-4.6@f16:2")
        self.assertEqual(client.request_model, "minicpm-v-4.6@f16:2")

    def test_change_gate_skips_static_frames_and_forces_refresh(self):
        gate = FrameChangeGate(
            cv2,
            minimum_difference=0.05,
            force_refresh_interval_s=10.0,
        )
        dark = np.zeros((100, 100, 3), dtype=np.uint8)
        bright = np.full((100, 100, 3), 255, dtype=np.uint8)
        self.assertTrue(gate.should_submit(dark, 1.0)[0])
        self.assertFalse(gate.should_submit(dark, 2.0)[0])
        self.assertTrue(gate.should_submit(bright, 3.0)[0])
        self.assertTrue(gate.should_submit(bright, 14.0)[0])

    def test_room_payload_has_exactly_three_requested_fields(self):
        payload = VisualDescriptionPublisher.payload("画面中有一人。", 123)
        self.assertEqual(
            payload,
            {
                "type": "visualllm",
                "description": "画面中有一人。",
                "timestamp": 123,
            },
        )
        self.assertEqual(set(payload), {"type", "description", "timestamp"})

    def test_default_room_is_reb_visualllm(self):
        config = json.loads(
            (ROOT / "visual_llm_runtime/config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            config["output"]["room_url"],
            "ws://192.168.1.47:8090/robot/room/reb_visualllm",
        )
        self.assertEqual(config["output"]["publish_interval_s"], 1.0)


if __name__ == "__main__":
    unittest.main()
