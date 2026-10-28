"""Alibaba Cloud Model Studio (百炼) vision model over its OpenAI-compatible Chat Completions API.

The answer is streamed so a caller with a deadline can keep the sentences that
arrived in time.  Thinking is switched off (``enable_thinking: false``): the brain
holds its reply until the description arrives, and qwen3.8-flash answers a
1280x720 frame in about 1.3-1.9 s without it.  The API key is read from the
environment variable named by ``cloud_vlm.api_key_env``; without one the client
reports itself unconfigured and callers use the local model instead.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from vision_service.description.vlm_client import encode_jpeg

DEFAULT_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"


class CloudError(RuntimeError):
    pass


def _http_lines(url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> Iterator[bytes]:
    """POST ``body`` and yield the response line by line; ``timeout_s`` bounds every socket wait."""
    request = Request(url, data=body, headers=headers, method="POST")
    try:
        response = urlopen(request, timeout=timeout_s)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise CloudError(f"HTTP {exc.code}: {detail}") from exc
    except (URLError, OSError) as exc:
        raise CloudError(f"request failed: {exc}") from exc
    with response:
        try:
            yield from response
        except OSError as exc:  # timeouts and resets in the middle of the stream
            raise CloudError(f"stream interrupted: {exc}") from exc


class CloudVLMClient:
    def __init__(self, cv2_module: Any, url: str, model: str, *, api_key: str, jpeg_quality: int = 85,
                 transport: Callable[[str, dict[str, str], bytes, float], Iterator[bytes]] = _http_lines) -> None:
        self.cv2 = cv2_module
        self.url = url
        self.model = model
        self.api_key = api_key
        self.jpeg_quality = max(30, min(95, int(jpeg_quality)))
        self._transport = transport

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def stream(self, system: str, prompt: str, image: Any, *, max_edge: int, max_tokens: int,
               temperature: float, timeout_s: float) -> Iterator[str]:
        """Yield the answer's text as it arrives; raise ``CloudError`` on any failure.

        Nothing is sent until the first ``next()``, so a worker thread does the network I/O.
        """
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": encode_jpeg(self.cv2, image, max_edge,
                                                                            self.jpeg_quality)}},
                    {"type": "text", "text": prompt}]},
            ],
            "stream": True,
            "enable_thinking": False,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                   "Accept": "text/event-stream"}
        finished = False
        for raw in self._transport(self.url, headers, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                   timeout_s):
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                finished = True
                break
            try:
                chunk = json.loads(data)
            except ValueError as exc:
                raise CloudError(f"unreadable stream chunk: {data[:120]}") from exc
            if chunk.get("error"):
                raise CloudError(f"model error: {json.dumps(chunk['error'], ensure_ascii=False)[:300]}")
            for choice in chunk.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text
        if not finished:
            raise CloudError("stream ended before [DONE]")
