from __future__ import annotations

import base64
import json
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from vision_service.description.cloud_client import CloudError, CloudVLMClient


def sse(*chunks: dict, done: bool = True) -> list[bytes]:
    lines = [f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode() for chunk in chunks]
    return lines + ([b"data: [DONE]\n\n"] if done else [])


def delta(text: str) -> dict:
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}


class RecordingTransport:
    def __init__(self, lines: list[bytes]) -> None:
        self.lines = lines
        self.calls: list[dict] = []

    def __call__(self, url, headers, body, timeout_s):
        self.calls.append({"url": url, "headers": headers, "body": json.loads(body), "timeout_s": timeout_s})
        yield from self.lines


def image(height: int = 720, width: int = 1280) -> np.ndarray:
    return np.zeros((height, width, 3), np.uint8)


class CloudClientTests(unittest.TestCase):
    def client(self, transport, key: str = "sk-test") -> CloudVLMClient:
        return CloudVLMClient(cv2, "https://example.test/v1/chat/completions", "qwen-test", api_key=key,
                              transport=transport)

    def test_streams_the_answer_from_one_openai_style_request(self) -> None:
        transport = RecordingTransport([b": keep-alive\n", *sse(
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
            delta("左边是"), delta("白墙。"), {"choices": [], "usage": {"completion_tokens": 4}})])
        chunks = list(self.client(transport).stream("SYSTEM", "PROMPT", image(), max_edge=640, max_tokens=300,
                                                    temperature=0.2, timeout_s=3.0))
        self.assertEqual("".join(chunks), "左边是白墙。")
        call = transport.calls[0]
        self.assertEqual(call["url"], "https://example.test/v1/chat/completions")
        self.assertEqual(call["headers"]["Authorization"], "Bearer sk-test")
        self.assertEqual(call["timeout_s"], 3.0)
        body = call["body"]
        self.assertEqual((body["model"], body["stream"], body["enable_thinking"], body["max_tokens"],
                          body["temperature"]), ("qwen-test", True, False, 300, 0.2))
        self.assertEqual(body["messages"][0], {"role": "system", "content": "SYSTEM"})
        content = body["messages"][1]["content"]
        self.assertEqual(content[1], {"type": "text", "text": "PROMPT"})
        url = content[0]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        sent = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(sent.shape[:2], (360, 640))  # the long edge is scaled down to max_edge

    def test_an_error_chunk_raises(self) -> None:
        transport = RecordingTransport(sse({"error": {"code": "DataInspectionFailed", "message": "bad input"}}))
        with self.assertRaises(CloudError) as caught:
            list(self.client(transport).stream("S", "P", image(8, 8), max_edge=64, max_tokens=10, temperature=0,
                                               timeout_s=1))
        self.assertIn("DataInspectionFailed", str(caught.exception))

    def test_a_stream_that_ends_without_done_raises(self) -> None:
        transport = RecordingTransport(sse(delta("左边是"), done=False))
        with self.assertRaises(CloudError):
            list(self.client(transport).stream("S", "P", image(8, 8), max_edge=64, max_tokens=10, temperature=0,
                                               timeout_s=1))

    def test_without_a_key_it_is_not_configured(self) -> None:
        self.assertFalse(self.client(RecordingTransport([]), key="").configured)
        self.assertTrue(self.client(RecordingTransport([])).configured)


class HttpTransportTests(unittest.TestCase):
    """The default transport against a local HTTP server."""

    def serve(self, status: int, lines: list[bytes]) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream" if status == 200 else "application/json")
                self.end_headers()
                for line in lines:
                    self.wfile.write(line)
                    self.wfile.flush()

            def log_message(self, *_args) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"

    def ask(self, url: str, key: str = "k") -> str:
        client = CloudVLMClient(cv2, url, "m", api_key=key)
        return "".join(client.stream("S", "P", image(8, 8), max_edge=64, max_tokens=10, temperature=0, timeout_s=3))

    def test_streams_over_http(self) -> None:
        self.assertEqual(self.ask(self.serve(200, sse(delta("中间有"), delta("桌子。")))), "中间有桌子。")

    def test_http_errors_become_cloud_errors_with_the_status(self) -> None:
        url = self.serve(401, [b'{"error": {"code": "InvalidApiKey", "message": "Invalid API-key provided."}}'])
        with self.assertRaises(CloudError) as caught:
            self.ask(url, key="bad")
        self.assertIn("401", str(caught.exception))
        self.assertIn("InvalidApiKey", str(caught.exception))

    def test_an_unreachable_server_is_a_cloud_error(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with self.assertRaises(CloudError):
            self.ask(f"http://127.0.0.1:{port}/v1/chat/completions")


if __name__ == "__main__":
    unittest.main()
