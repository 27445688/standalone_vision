"""Describe the newest LiveKit frame with MiniCPM and publish at 1 Hz."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Callable


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from common.livekit_video_source import LiveKitVideoSource
from visual_llm_runtime.client import LMStudioVisionClient
from visual_llm_runtime.publisher import VisualDescriptionPublisher


class LatestFrameDescriptionWorker:
    """One in-flight inference plus one replaceable newest pending frame."""

    def __init__(
        self,
        client: LMStudioVisionClient,
        on_result: Callable[[str, int, dict[str, Any]], None],
    ) -> None:
        self.client = client
        self.on_result = on_result
        self._condition = threading.Condition()
        self._pending: tuple[Any, int, int] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="visual-description-inference",
            daemon=True,
        )
        self.submitted = 0
        self.completed = 0
        self.failed = 0

    def start(self) -> None:
        self._thread.start()

    def submit(self, frame: Any, timestamp: int, frame_id: int) -> None:
        with self._condition:
            self._pending = (frame.copy(), int(timestamp), int(frame_id))
            self.submitted += 1
            self._condition.notify_all()

    def close(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=self.client.timeout_s + 2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._condition:
                self._condition.wait_for(
                    lambda: self._pending is not None or self._stop.is_set(),
                    timeout=0.5,
                )
                if self._stop.is_set():
                    return
                pending, self._pending = self._pending, None
            if pending is None:
                continue
            frame, timestamp, frame_id = pending
            started = time.perf_counter()
            try:
                description, stats = self.client.describe(frame)
            except Exception as exc:
                self.failed += 1
                print(
                    f"[VISUAL_LLM] inference failed frame={frame_id}: {exc}",
                    flush=True,
                )
                continue
            self.completed += 1
            elapsed_s = time.perf_counter() - started
            self.on_result(description, timestamp, stats)
            ttft_ms = stats.get("ttft_ms")
            model_ms = stats.get("model_ms")
            print(
                f"[VISUAL_LLM] description frame={frame_id} elapsed_s={elapsed_s:.2f} "
                f"ttft_ms={ttft_ms} model_ms={model_ms} text={description!r}",
                flush=True,
            )


class FrameChangeGate:
    """Submit changed scenes while forcing an occasional refresh."""

    def __init__(
        self,
        cv2_module: Any,
        *,
        minimum_difference: float = 0.025,
        force_refresh_interval_s: float = 10.0,
        signature_width: int = 32,
        signature_height: int = 18,
    ) -> None:
        self.cv2 = cv2_module
        self.minimum_difference = max(0.0, float(minimum_difference))
        self.force_refresh_interval_s = max(1.0, float(force_refresh_interval_s))
        self.signature_size = (
            max(8, int(signature_width)),
            max(8, int(signature_height)),
        )
        self._last_signature: Any = None
        self._last_submitted_at = 0.0

    def _signature(self, frame: Any):
        small = self.cv2.resize(
            frame,
            self.signature_size,
            interpolation=getattr(self.cv2, "INTER_AREA", 3),
        )
        if getattr(small, "ndim", 0) == 3:
            small = self.cv2.cvtColor(small, self.cv2.COLOR_BGR2GRAY)
        return small.astype("float32") / 255.0

    def should_submit(self, frame: Any, now: float) -> tuple[bool, float]:
        signature = self._signature(frame)
        if self._last_signature is None:
            difference = 1.0
            submit = True
        else:
            difference = float(abs(signature - self._last_signature).mean())
            submit = (
                difference >= self.minimum_difference
                or now - self._last_submitted_at >= self.force_refresh_interval_s
            )
        if submit:
            self._last_signature = signature
            self._last_submitted_at = now
        return submit, difference


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("visual_llm_runtime config must be a JSON object")
    return payload


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--livekit-url", default=None)
    parser.add_argument("--room-output-url", default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--max-descriptions", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = _load(args.config.resolve())
    enabled = config.get("enabled")
    if type(enabled) is not bool:
        raise ValueError("visual_llm_runtime config enabled must be true or false")
    if not enabled and not args.check:
        print("[VISUAL_LLM] disabled", flush=True)
        return 0

    camera = dict(config.get("camera") or {})
    model = dict(config.get("model") or {})
    output = dict(config.get("output") or {})
    livekit_url = str(args.livekit_url or camera.get("url") or "").strip()
    room_url = str(args.room_output_url or output.get("room_url") or "").strip()
    source_identity = str(camera.get("source_identity") or "camera-a").strip()
    client = LMStudioVisionClient(cv2, model)
    if args.check:
        report = client.check_model()
        if not livekit_url.lower().startswith(("ws://", "wss://")):
            raise ValueError("visual LLM LiveKit URL must use ws:// or wss://")
        if not room_url.lower().startswith(("ws://", "wss://")):
            raise ValueError("visual LLM room URL must use ws:// or wss://")
        print(
            f"[VISUAL_LLM_CHECK] ready model={report['model']} "
            f"request_model={report['request_model']} "
            f"vision={report['vision']} reasoning={report['reasoning']} "
            f"loaded_instances={report['loaded_instances']} output={room_url}",
            flush=True,
        )
        return 0

    model_report = client.check_model()
    publisher = VisualDescriptionPublisher(
        room_url,
        publish_interval_s=float(output.get("publish_interval_s", 1.0)),
        maximum_description_age_ms=int(
            output.get("maximum_description_age_ms", 30_000)
        ),
    )
    stop = threading.Event()
    completed = 0

    def on_result(description: str, timestamp: int, stats: dict[str, Any]) -> None:
        nonlocal completed
        publisher.update(description, timestamp)
        completed += 1
        if args.max_descriptions > 0 and completed >= args.max_descriptions:
            stop.set()
        reasoning_tokens = int(stats.get("reasoning_output_tokens") or 0)
        if reasoning_tokens:
            print(
                f"[VISUAL_LLM] warning reasoning_tokens={reasoning_tokens}",
                flush=True,
            )

    worker = LatestFrameDescriptionWorker(client, on_result)
    api_key_env = str(camera.get("api_key_env") or "LIVEKIT_API_KEY")
    api_secret_env = str(camera.get("api_secret_env") or "LIVEKIT_API_SECRET")
    capture = LiveKitVideoSource(
        cv2,
        livekit_url,
        str(camera.get("room") or "robot-test"),
        source_identity,
        receiver_identity=str(camera.get("receiver_identity") or ""),
        api_key=os.environ.get(api_key_env, "devkey"),
        api_secret=os.environ.get(api_secret_env, "secret"),
        fps=30,
        read_timeout_s=float(camera.get("read_timeout_s", 1.0)),
    )

    def stop_handler(*_args: Any) -> None:
        stop.set()

    for name in ("SIGINT", "SIGTERM"):
        value = getattr(signal, name, None)
        if value is not None:
            try:
                signal.signal(value, stop_handler)
            except (ValueError, OSError):
                pass

    sample_interval_s = max(
        0.1, float(camera.get("frame_sample_interval_s", 1.0))
    )
    change_gate = FrameChangeGate(
        cv2,
        minimum_difference=float(camera.get("minimum_frame_difference", 0.025)),
        force_refresh_interval_s=float(
            camera.get("force_refresh_interval_s", 10.0)
        ),
        signature_width=int(camera.get("signature_width", 32)),
        signature_height=int(camera.get("signature_height", 18)),
    )
    next_sample = 0.0
    publisher.start()
    worker.start()
    print(
        f"[VISUAL_LLM] livekit={livekit_url} source_identity={source_identity} "
        f"model={client.request_model} api={client.api_url} output={room_url} "
        f"sample_interval_s={sample_interval_s:g} publish_interval_s="
        f"{publisher.publish_interval_s:g}",
        flush=True,
    )
    try:
        while not stop.is_set():
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            now = time.monotonic()
            if now < next_sample:
                continue
            next_sample = now + sample_interval_s
            should_submit, difference = change_gate.should_submit(frame, now)
            if not should_submit:
                continue
            timestamp = int(
                capture.last_frame_observed_at_ms
                or capture.last_frame_received_at_ms
                or time.time() * 1000
            )
            worker.submit(frame, timestamp, capture.last_frame_sequence)
    finally:
        capture.release()
        worker.close()
        publisher.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
