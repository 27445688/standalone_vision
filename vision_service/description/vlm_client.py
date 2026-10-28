"""LM Studio client for MiniCPM-V using the native ``/api/v1/chat`` endpoint.

Reasoning is switched off (``"reasoning": "off"``): with it on, MiniCPM-V 4.6
spends ~1.5 s thinking before the first word.  ``store`` is off so the server
does not accumulate a conversation per call.
"""

from __future__ import annotations

import base64
import json
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

import numpy as np

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_PREFIX = re.compile(r"^(?:画面|画面事实|当前画面|描述)\s*[:：]\s*")
_CJK_SPACE = re.compile(r"(?<=[㐀-鿿])\s+(?=[㐀-鿿])")


class VLMError(RuntimeError):
    pass


def clean_text(value: str, max_chars: int) -> str:
    text = _PREFIX.sub("", _THINK.sub("", str(value or "")).strip())
    text = _CJK_SPACE.sub("", " ".join(text.strip().strip('"“”').split()))
    return text[:max_chars].rstrip("，,；; ")


def encode_jpeg(cv2: Any, image: Any, max_edge: int, quality: int) -> str:
    """A ``data:image/jpeg;base64,...`` URL of ``image`` with its long edge at most ``max_edge``."""
    height, width = image.shape[:2]
    scale = min(1.0, max_edge / max(1, width, height))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise VLMError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(np.asarray(encoded).tobytes()).decode("ascii")


class LMStudioClient:
    def __init__(self, cv2_module: Any, chat_url: str, model: str, *, api_token: str = "",
                 timeout_s: float = 8.0, jpeg_quality: int = 80) -> None:
        """``chat_url`` is the native endpoint, e.g. http://host:1234/api/v1/chat."""
        self.cv2 = cv2_module
        parts = urlsplit(chat_url.rstrip("/"))
        path = parts.path if parts.path and parts.path != "/" else "/api/v1/chat"
        self.chat_url = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
        self.models_url = urlunsplit((parts.scheme, parts.netloc, "/api/v1/models", "", ""))
        self.model = model
        self.api_token = api_token
        self.timeout_s = max(1.0, float(timeout_s))
        self.jpeg_quality = max(30, min(95, int(jpeg_quality)))

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers

    def encode(self, image: Any, max_edge: int) -> str:
        return encode_jpeg(self.cv2, image, max_edge, self.jpeg_quality)

    def _request(self, method: str, url: str, body: dict[str, Any] | None = None,
                 timeout: float | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = Request(url, data=data, headers=self._headers(), method=method)
        try:
            with urlopen(request, timeout=timeout or self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise VLMError(f"LM Studio HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise VLMError(f"LM Studio request failed: {exc}") from exc

    def check(self) -> dict[str, Any]:
        payload = self._request("GET", self.models_url, timeout=min(self.timeout_s, 5.0))
        model = next((item for item in payload.get("models") or [] if item.get("key") == self.model), None)
        if model is None:
            raise VLMError(f"model {self.model!r} not found at {self.models_url}")
        capabilities = model.get("capabilities") or {}
        if not capabilities.get("vision"):
            raise VLMError(f"model {self.model!r} is not vision capable")
        reasoning = capabilities.get("reasoning") or {}
        if reasoning and "off" not in (reasoning.get("allowed_options") or []):
            raise VLMError(f"model {self.model!r} cannot switch reasoning off")
        return {"model": self.model, "loaded_instances": len(model.get("loaded_instances") or [])}

    def ask(self, prompt: str, image: Any, *, max_edge: int, max_tokens: int = 128,
            max_chars: int = 240, timeout_s: float | None = None) -> tuple[str, dict[str, Any]]:
        """``timeout_s`` overrides the client's timeout for this call (a caller with a deadline)."""
        started = time.perf_counter()
        body = {
            "model": self.model,
            "reasoning": "off",
            "store": False,
            "temperature": 0,
            "max_output_tokens": int(max_tokens),
            "input": [{"type": "text", "content": prompt},
                      {"type": "image", "data_url": self.encode(image, max_edge)}],
        }
        payload = self._request("POST", self.chat_url, body, timeout=timeout_s)
        message = next((item.get("content") for item in payload.get("output") or []
                        if isinstance(item, dict) and item.get("type") == "message"), "")
        text = clean_text(message, max_chars)
        if not text:
            raise VLMError("LM Studio returned no message")
        stats = dict(payload.get("stats") or {})
        stats["wall_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return text, stats
