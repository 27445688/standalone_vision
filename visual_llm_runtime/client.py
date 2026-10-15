"""LM Studio MiniCPM visual-description client."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

import numpy as np


class LMStudioVisionClient:
    def __init__(self, cv2_module: Any, config: dict[str, Any]) -> None:
        self.cv2 = cv2_module
        self.api_url = str(
            config.get("api_url") or "http://localhost:1234/v1/chat/completions"
        ).strip()
        self.model = str(config.get("model") or "minicpm-v-4.6").strip()
        self.request_model = self.model
        self.prompt = str(
            config.get("prompt")
            or "只输出一行，以‘画面：’开头。只写当前帧能确认的客观事实，不要猜身份或意图，不要添加解释。"
        ).strip()
        self.reasoning = str(config.get("reasoning") or "off").strip()
        self.temperature = float(config.get("temperature", 0.1))
        self.max_output_tokens = max(16, int(config.get("max_output_tokens", 96)))
        self.context_length = max(1024, int(config.get("context_length", 4096)))
        self.timeout_s = max(1.0, float(config.get("request_timeout_s", 60.0)))
        self.image_max_edge = max(224, int(config.get("image_max_edge", 768)))
        self.jpeg_quality = max(30, min(95, int(config.get("jpeg_quality", 75))))
        self.max_description_chars = max(
            20, int(config.get("max_description_chars", 240))
        )
        self.api_token_env = str(config.get("api_token_env") or "LM_STUDIO_API_TOKEN")
        if not self.api_url or not self.model:
            raise ValueError("LM Studio api_url and model must not be empty")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        token = str(os.environ.get(self.api_token_env, "") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _models_url(self) -> str:
        parts = urlsplit(self.api_url)
        return urlunsplit((parts.scheme, parts.netloc, "/api/v1/models", "", ""))

    def check_model(self) -> dict[str, Any]:
        request = Request(self._models_url(), headers=self._headers(), method="GET")
        with urlopen(request, timeout=min(self.timeout_s, 10.0)) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = payload.get("models") if isinstance(payload, dict) else None
        candidates = []
        for item in models if isinstance(models, list) else []:
            key = str(item.get("key") or "")
            if key == self.model or key.startswith(self.model + "@"):
                candidates.append(item)
        candidates.sort(
            key=lambda item: (
                bool(item.get("loaded_instances")),
                str(item.get("key") or "") == self.model,
            ),
            reverse=True,
        )
        for item in candidates:
            capabilities = item.get("capabilities") or {}
            if not bool(capabilities.get("vision")):
                raise RuntimeError(f"LM Studio model is not vision-capable: {self.model}")
            reasoning = capabilities.get("reasoning") or {}
            allowed = reasoning.get("allowed_options") or []
            if self.reasoning not in allowed:
                raise RuntimeError(
                    f"LM Studio model does not allow reasoning={self.reasoning!r}: {allowed}"
                )
            loaded_instances = item.get("loaded_instances") or []
            self.request_model = str(
                (loaded_instances[0].get("id") if loaded_instances else None)
                or item.get("key")
                or self.model
            )
            return {
                "model": self.model,
                "request_model": self.request_model,
                "vision": True,
                "reasoning": self.reasoning,
                "loaded_instances": len(loaded_instances),
            }
        raise RuntimeError(f"LM Studio model not found: {self.model}")

    def _encode_frame(self, frame: Any) -> str:
        height, width = frame.shape[:2]
        scale = min(1.0, self.image_max_edge / max(1, width, height))
        if scale < 1.0:
            frame = self.cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=getattr(self.cv2, "INTER_AREA", 3),
            )
        ok, encoded = self.cv2.imencode(
            ".jpg",
            frame,
            [int(self.cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("failed to encode visual-description frame as JPEG")
        data = np.asarray(encoded, dtype=np.uint8).tobytes()
        return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")

    def request_payload(self, frame: Any) -> dict[str, Any]:
        image_url = self._encode_frame(frame)
        if self.api_url.rstrip("/").endswith("/v1/chat/completions"):
            return {
                "model": self.request_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": self.prompt},
                        ],
                    }
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_output_tokens,
                "enable_thinking": False,
                "stream": True,
            }
        return {
            "model": self.request_model,
            "input": [
                {"type": "text", "content": self.prompt},
                {"type": "image", "data_url": image_url},
            ],
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "reasoning": self.reasoning,
            "context_length": self.context_length,
            "store": False,
            "stream": False,
        }

    def describe(self, frame: Any) -> tuple[str, dict[str, Any]]:
        if self.api_url.rstrip("/").endswith("/v1/chat/completions"):
            return self._describe_openai_stream(frame)
        return self._describe_native(frame)

    def _clean_description(self, value: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", str(value or ""), flags=re.S | re.I)
        text = re.sub(
            r"^(?:画面|画面事实|当前画面)\s*[:：]\s*", "", text.strip()
        )
        text = " ".join(text.strip().strip('"“”').split())
        text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
        if len(text) > self.max_description_chars:
            text = text[: self.max_description_chars].rstrip("，,；; ")
        return text

    def _describe_native(self, frame: Any) -> tuple[str, dict[str, Any]]:
        body = json.dumps(
            self.request_payload(frame),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        request = Request(
            self.api_url,
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"LM Studio HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"LM Studio request failed: {exc}") from exc
        outputs = payload.get("output") if isinstance(payload, dict) else None
        description = ""
        for item in outputs if isinstance(outputs, list) else []:
            if isinstance(item, dict) and item.get("type") == "message":
                description = str(item.get("content") or "")
                if description.strip():
                    break
        description = self._clean_description(description)
        if not description:
            raise RuntimeError("LM Studio returned no message content")
        return description, dict(payload.get("stats") or {})

    def _describe_openai_stream(self, frame: Any) -> tuple[str, dict[str, Any]]:
        body = json.dumps(
            self.request_payload(frame),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        request = Request(
            self.api_url,
            data=body,
            headers=self._headers(),
            method="POST",
        )
        started = time.perf_counter()
        first_content_at: float | None = None
        chunks: list[str] = []
        reasoning_chunks = 0
        done = False
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                data_lines: list[bytes] = []
                while not done:
                    line = response.readline()
                    if not line:
                        if data_lines:
                            done, first_content_at, reasoning_chunks = self._consume_sse_event(
                                data_lines,
                                chunks,
                                first_content_at,
                                reasoning_chunks,
                            )
                        break
                    stripped = line.rstrip(b"\r\n")
                    if stripped:
                        if stripped.startswith(b"data:"):
                            data_lines.append(stripped[5:].lstrip())
                        continue
                    if not data_lines:
                        continue
                    done, first_content_at, reasoning_chunks = self._consume_sse_event(
                        data_lines,
                        chunks,
                        first_content_at,
                        reasoning_chunks,
                    )
                    data_lines = []
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"LM Studio HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"LM Studio request failed: {exc}") from exc
        finished = time.perf_counter()
        description = self._clean_description("".join(chunks))
        if not description:
            raise RuntimeError("LM Studio stream returned no message content")
        return description, {
            "ttft_ms": None
            if first_content_at is None
            else round((first_content_at - started) * 1000.0, 1),
            "model_ms": round((finished - started) * 1000.0, 1),
            "reasoning_chunks": reasoning_chunks,
        }

    @staticmethod
    def _consume_sse_event(
        data_lines: list[bytes],
        chunks: list[str],
        first_content_at: float | None,
        reasoning_chunks: int,
    ) -> tuple[bool, float | None, int]:
        raw_data = b"\n".join(data_lines)
        if raw_data == b"[DONE]":
            return True, first_content_at, reasoning_chunks
        event = json.loads(raw_data.decode("utf-8"))
        choices = event.get("choices") or []
        delta = choices[0].get("delta") if choices else {}
        delta = delta if isinstance(delta, dict) else {}
        content = str(delta.get("content") or "")
        if content:
            if first_content_at is None:
                first_content_at = time.perf_counter()
            chunks.append(content)
        if delta.get("reasoning") or delta.get("reasoning_content"):
            reasoning_chunks += 1
        return False, first_content_at, reasoning_chunks
