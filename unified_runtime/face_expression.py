"""Asynchronous EmotiEffLib facial-expression inference for one selected face.

The Face engine remains responsible for detection, tracking, identity and
registration. This module consumes only the face selected by social attention,
keeps one latest-only inference worker, and owns per-track temporal smoothing.
No expression result is allowed to influence identity or attention selection.
"""

from __future__ import annotations

import math
import hashlib
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


EXPRESSION_LABELS: tuple[str, ...] = (
    "anger",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
)
EXPRESSION_ZH: dict[str, str] = {
    "anger": "愤怒",
    "disgust": "厌恶",
    "fear": "恐惧",
    "happiness": "高兴",
    "neutral": "中性",
    "sadness": "悲伤",
    "surprise": "惊讶",
}


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _integer(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


@dataclass(slots=True)
class ExpressionSnapshot:
    track_id: Any
    expression: str | None
    updated_at_ms: int | None
    confidence: float | None
    margin: float | None
    state: str
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class _ExpressionTask:
    track_id: Any
    frame_id: int | str
    captured_at_ms: int
    crop_bgr: np.ndarray


@dataclass(slots=True)
class _ExpressionResult:
    track_id: Any
    frame_id: int | str
    captured_at_ms: int
    probabilities: np.ndarray | None
    elapsed_ms: float
    error: str | None = None


@dataclass(slots=True)
class _TrackState:
    ema: np.ndarray | None = None
    stable_label: str | None = None
    stable_since_ms: int = 0
    stable_evidence_at_ms: int = 0
    candidate_label: str | None = None
    candidate_frames: int = 0
    candidate_evidence_at_ms: int = 0
    last_result_ms: int = 0
    last_frame_id: int | str | None = None
    confidence: float | None = None
    margin: float | None = None


class EmotiEffOnnxBackend:
    """Local-path adapter for the official EmotiEffLib enet_b2_7 model."""

    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        model_path: Path,
        *,
        providers: Sequence[str] | None = None,
        expected_sha256: str | None = None,
    ) -> None:
        requested = [str(provider) for provider in (providers or ["CPUExecutionProvider"])]
        if os.name == "nt" and "CUDAExecutionProvider" in requested:
            # The CUDA PyTorch wheel supplies compatible CUDA/cuDNN DLLs.
            # Load it before ONNX Runtime so Windows can resolve those DLLs.
            try:
                import torch  # noqa: F401
            except Exception:
                pass
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"EmotiEff model is missing: {self.model_path}")
        expected_hash = str(expected_sha256 or "").strip().lower()
        if expected_hash:
            digest = hashlib.sha256()
            with self.model_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual_hash = digest.hexdigest().lower()
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"EmotiEff model checksum mismatch: expected={expected_hash} "
                    f"actual={actual_hash}"
                )
        available = set(ort.get_available_providers())
        selected = [provider for provider in requested if provider in available]
        if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in selected:
            selected.append("CPUExecutionProvider")
        if not selected:
            raise RuntimeError(
                f"No requested ONNX provider is available: requested={requested} "
                f"available={sorted(available)}"
            )
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=selected,
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) < 1:
            raise RuntimeError("Unexpected EmotiEff ONNX input/output structure")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        shape = list(inputs[0].shape)
        self.image_size = int(shape[-1]) if len(shape) >= 4 and isinstance(shape[-1], int) else 260
        output_shape = list(outputs[0].shape)
        if output_shape and isinstance(output_shape[-1], int) and output_shape[-1] != len(EXPRESSION_LABELS):
            raise RuntimeError(
                f"EmotiEff model must output {len(EXPRESSION_LABELS)} classes, "
                f"got {output_shape[-1]}"
            )
        self.providers = self.session.get_providers()

    def predict(self, crop_bgr: np.ndarray) -> np.ndarray:
        import cv2

        image = np.asarray(crop_bgr)
        if image.ndim != 3 or image.shape[2] < 3 or image.size == 0:
            raise ValueError("expression crop must be a non-empty BGR image")
        resized = cv2.resize(
            image[:, :, :3],
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_CUBIC,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - self.mean) / self.std
        tensor = normalized.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        logits = np.asarray(
            self.session.run([self.output_name], {self.input_name: tensor})[0],
            dtype=np.float32,
        ).reshape(-1)
        if logits.size != len(EXPRESSION_LABELS) or not np.all(np.isfinite(logits)):
            raise RuntimeError(f"invalid EmotiEff output shape/value: {logits.shape}")
        shifted = logits - float(np.max(logits))
        exp = np.exp(shifted)
        return exp / max(1e-8, float(exp.sum()))


class FaceExpressionRuntime:
    """Latest-only async scheduler and temporal expression state owner."""

    def __init__(
        self,
        config: Mapping[str, Any] | None,
        *,
        project_root: Path,
        backend: Any | None = None,
    ) -> None:
        values = dict(config or {})
        self.enabled = bool(values.get("enabled", True))
        raw_model = Path(
            str(
                values.get("model_path")
                or "face_runtime/model/emotieff/enet_b2_7.onnx"
            )
        )
        self.model_path = raw_model if raw_model.is_absolute() else (project_root / raw_model).resolve()
        self.max_fps = max(0.1, _number(values.get("max_fps"), 3.0))
        self.cpu_max_fps = max(
            0.1,
            min(self.max_fps, _number(values.get("cpu_max_fps"), self.max_fps)),
        )
        self.minimum_face_width = max(1, _integer(values.get("minimum_face_width"), 90))
        self.minimum_detection_confidence = max(
            0.0,
            min(1.0, _number(values.get("minimum_detection_confidence"), 0.85)),
        )
        self.minimum_blur = max(0.0, _number(values.get("minimum_blur"), 25.0))
        self.crop_scale = max(1.0, min(2.0, _number(values.get("crop_scale"), 1.25)))
        self.ema_alpha = max(0.05, min(1.0, _number(values.get("ema_alpha"), 0.40)))
        self.confidence_threshold = max(
            0.0, min(1.0, _number(values.get("confidence_threshold"), 0.42))
        )
        self.score_margin = max(0.0, min(1.0, _number(values.get("score_margin"), 0.10)))
        legacy_confirm = max(1, _integer(values.get("confirm_frames"), 2))
        self.initial_confirm_frames = max(
            1,
            _integer(values.get("initial_confirm_frames"), legacy_confirm),
        )
        self.switch_confirm_frames = max(
            1,
            _integer(values.get("switch_confirm_frames"), legacy_confirm),
        )
        self.high_confidence_threshold = max(
            self.confidence_threshold,
            min(1.0, _number(values.get("high_confidence_threshold"), 0.65)),
        )
        self.high_confidence_margin = max(
            self.score_margin,
            min(1.0, _number(values.get("high_confidence_margin"), 0.25)),
        )
        self.minimum_hold_ms = max(0, _integer(values.get("minimum_hold_ms"), 400))
        self.transition_hold_ms = max(
            0,
            _integer(values.get("transition_hold_ms"), 500),
        )
        self.stale_ms = max(100, _integer(values.get("stale_ms"), 1_500))
        self.memory_ms = max(self.stale_ms, _integer(values.get("memory_ms"), 5_000))
        self.providers = [str(item) for item in values.get("providers", ["CPUExecutionProvider"])]
        self.model_sha256 = str(values.get("model_sha256") or "").strip().lower()
        self._next_submit_at_ms = 0
        self._task_queue: queue.Queue[_ExpressionTask] = queue.Queue(maxsize=1)
        self._result_queue: queue.Queue[_ExpressionResult] = queue.Queue(maxsize=8)
        self._states: dict[str, _TrackState] = {}
        self._last_selected_key: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.backend = backend
        self.available = False
        self.last_error: str | None = None
        self.average_inference_ms = 0.0
        self.inference_runs = 0
        if self.enabled:
            try:
                self.backend = backend or EmotiEffOnnxBackend(
                    self.model_path,
                    providers=self.providers,
                    expected_sha256=self.model_sha256,
                )
                active_providers = list(
                    getattr(self.backend, "providers", self.providers)
                )
                if "CUDAExecutionProvider" not in active_providers:
                    self.max_fps = min(self.max_fps, self.cpu_max_fps)
                self.available = True
            except Exception as exc:
                self.last_error = str(exc)
                print(f"[FACE_EXPRESSION] unavailable: {exc}", flush=True)
        self._interval_ms = int(round(1_000.0 / self.max_fps))

    @staticmethod
    def _key(track_id: Any) -> str:
        return f"track:{track_id}"

    def start(self) -> None:
        if not self.available or (self._thread and self._thread.is_alive()):
            return
        self._thread = threading.Thread(
            target=self._worker,
            name="face-expression-inference",
            daemon=True,
        )
        self._thread.start()
        print(
            f"[FACE_EXPRESSION] model={self.model_path.name} "
            f"labels={len(EXPRESSION_LABELS)} max_fps={self.max_fps:g} "
            f"providers={getattr(self.backend, 'providers', self.providers)}",
            flush=True,
        )

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                task = self._task_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            started = time.perf_counter()
            try:
                probabilities = self.backend.predict(task.crop_bgr)
                error = None
            except Exception as exc:
                probabilities = None
                error = str(exc)
            result = _ExpressionResult(
                track_id=task.track_id,
                frame_id=task.frame_id,
                captured_at_ms=task.captured_at_ms,
                probabilities=probabilities,
                elapsed_ms=(time.perf_counter() - started) * 1_000.0,
                error=error,
            )
            try:
                self._result_queue.put_nowait(result)
            except queue.Full:
                try:
                    self._result_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._result_queue.put_nowait(result)
                except queue.Full:
                    pass

    def _drain_results(self, now_ms: int) -> None:
        while True:
            try:
                result = self._result_queue.get_nowait()
            except queue.Empty:
                break
            self.inference_runs += 1
            if self.average_inference_ms <= 0.0:
                self.average_inference_ms = result.elapsed_ms
            else:
                self.average_inference_ms = self.average_inference_ms * 0.8 + result.elapsed_ms * 0.2
            if result.error is not None or result.probabilities is None:
                self.last_error = result.error
                continue
            observed_at = result.captured_at_ms
            if observed_at <= 0 or not 0 <= now_ms - observed_at < self.stale_ms:
                continue
            previous = self._states.get(self._key(result.track_id))
            if previous is not None:
                if observed_at <= previous.last_result_ms:
                    continue
                if previous.last_frame_id is not None:
                    if str(result.frame_id) == str(previous.last_frame_id):
                        continue
                    try:
                        if int(result.frame_id) <= int(previous.last_frame_id):
                            continue
                    except (TypeError, ValueError):
                        pass
            self._apply_probabilities(result.track_id, result.probabilities, observed_at)
            state = self._states.get(self._key(result.track_id))
            if state is not None and state.last_result_ms == observed_at:
                state.last_frame_id = result.frame_id
        for key in [
            key
            for key, state in self._states.items()
            if state.last_result_ms > 0 and now_ms - state.last_result_ms > self.memory_ms
        ]:
            self._states.pop(key, None)

    def _apply_probabilities(
        self,
        track_id: Any,
        probabilities: np.ndarray,
        now_ms: int,
    ) -> None:
        key = self._key(track_id)
        state = self._states.setdefault(key, _TrackState())
        if state.last_result_ms > 0 and now_ms <= state.last_result_ms:
            return
        values = np.asarray(probabilities, dtype=np.float32).reshape(-1)
        if values.size != len(EXPRESSION_LABELS) or not np.all(np.isfinite(values)):
            return
        if state.last_result_ms > 0 and now_ms - state.last_result_ms >= self.stale_ms:
            state = _TrackState()
            self._states[key] = state
        state.ema = (
            values.copy()
            if state.ema is None
            else self.ema_alpha * values + (1.0 - self.ema_alpha) * state.ema
        )
        order = np.argsort(state.ema)[::-1]
        best_index, second_index = int(order[0]), int(order[1])
        confidence = float(state.ema[best_index])
        margin = confidence - float(state.ema[second_index])
        label = EXPRESSION_LABELS[best_index]
        state.last_result_ms = now_ms
        state.confidence = confidence
        state.margin = margin
        reliable = (
            confidence >= self.confidence_threshold
            and margin >= self.score_margin
        )
        if not reliable:
            state.candidate_label = None
            state.candidate_frames = 0
            state.candidate_evidence_at_ms = 0
            return
        if state.stable_label == label:
            state.stable_evidence_at_ms = now_ms
            state.candidate_label = None
            state.candidate_frames = 0
            state.candidate_evidence_at_ms = 0
            return
        if state.candidate_label == label:
            state.candidate_frames += 1
        else:
            state.candidate_label = label
            state.candidate_frames = 1
        state.candidate_evidence_at_ms = now_ms
        high_confidence = (
            confidence >= self.high_confidence_threshold
            and margin >= self.high_confidence_margin
        )
        required_frames = (
            1
            if high_confidence
            else (
                self.initial_confirm_frames
                if state.stable_label is None
                else self.switch_confirm_frames
            )
        )
        hold_complete = (
            state.stable_label is None
            or now_ms - state.stable_since_ms >= self.minimum_hold_ms
        )
        if hold_complete and state.candidate_frames >= required_frames:
            state.stable_label = label
            state.stable_since_ms = now_ms
            state.stable_evidence_at_ms = now_ms
            state.candidate_label = None
            state.candidate_frames = 0
            state.candidate_evidence_at_ms = 0

    @staticmethod
    def _track_bbox(raw_track: Any) -> tuple[float, float, float, float] | None:
        try:
            values = np.asarray(raw_track.bbox, dtype=np.float32).reshape(-1)
            x1, y1, x2, y2 = (float(values[index]) for index in range(4))
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
        return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

    def _crop(self, frame: np.ndarray, raw_track: Any) -> np.ndarray | None:
        bbox = self._track_bbox(raw_track)
        if bbox is None:
            return None
        x1, y1, x2, y2 = bbox
        width, height = x2 - x1, y2 - y1
        if min(width, height) < self.minimum_face_width:
            return None
        side = max(width, height) * self.crop_scale
        center_x = (x1 + x2) * 0.5
        center_y = (y1 + y2) * 0.5 - side * 0.04
        frame_height, frame_width = frame.shape[:2]
        left = max(0, min(frame_width - 1, int(math.floor(center_x - side * 0.5))))
        top = max(0, min(frame_height - 1, int(math.floor(center_y - side * 0.5))))
        right = max(left + 1, min(frame_width, int(math.ceil(center_x + side * 0.5))))
        bottom = max(top + 1, min(frame_height, int(math.ceil(center_y + side * 0.5))))
        crop = np.asarray(frame[top:bottom, left:right]).copy()
        if crop.size == 0:
            return None
        import cv2

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < self.minimum_blur:
            return None
        return crop

    def _submit(self, task: _ExpressionTask) -> None:
        try:
            self._task_queue.put_nowait(task)
            return
        except queue.Full:
            pass
        try:
            self._task_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._task_queue.put_nowait(task)
        except queue.Full:
            pass

    def snapshot(self, track_id: Any, *, at_ms: int) -> ExpressionSnapshot:
        state = self._states.get(self._key(track_id))
        if state is None:
            return ExpressionSnapshot(track_id, None, None, None, None, "pending")
        probabilities = (
            {
                label: round(float(state.ema[index]), 6)
                for index, label in enumerate(EXPRESSION_LABELS)
            }
            if state.ema is not None
            else {}
        )
        freshness_limit = (
            min(self.stale_ms, self.transition_hold_ms)
            if state.candidate_label is not None
            and state.candidate_label != state.stable_label
            else self.stale_ms
        )
        stable_label = (
            state.stable_label
            if state.stable_label is not None
            and state.stable_evidence_at_ms > 0
            and 0 <= at_ms - state.stable_evidence_at_ms < freshness_limit
            else None
        )
        expression = EXPRESSION_ZH.get(stable_label) if stable_label else None
        return ExpressionSnapshot(
            track_id=track_id,
            expression=expression,
            updated_at_ms=state.stable_evidence_at_ms or None,
            confidence=state.confidence,
            margin=state.margin,
            state=("stable" if expression is not None else "uncertain"),
            probabilities=probabilities,
        )

    def observe(
        self,
        *,
        frame: np.ndarray,
        raw_tracks: Sequence[Any],
        selected_track: Mapping[str, Any] | None,
        frame_id: int | str,
        captured_at_ms: int,
        suspended: bool = False,
        at_ms: int | None = None,
    ) -> dict[str, Any] | None:
        now_ms = int(time.time() * 1000) if at_ms is None else int(at_ms)
        self._drain_results(now_ms)
        if not isinstance(selected_track, Mapping):
            self._last_selected_key = None
            return None
        enriched = dict(selected_track)
        track_id = enriched.get("track_id")
        if track_id is None:
            enriched["expression"] = None
            return enriched
        key = self._key(track_id)
        if key != self._last_selected_key:
            self._last_selected_key = key
            self._next_submit_at_ms = 0
        snapshot = self.snapshot(track_id, at_ms=now_ms)
        enriched["expression"] = None if suspended else snapshot.expression
        if (
            suspended or not self.available or enriched.get("fresh") is False
            or not 0 <= now_ms - captured_at_ms < self.stale_ms
        ):
            return enriched
        detection = _number(
            enriched.get("detection_confidence"),
            _number(enriched.get("confidence")),
        )
        if detection < self.minimum_detection_confidence or now_ms < self._next_submit_at_ms:
            return enriched
        raw_track = next(
            (
                item
                for item in raw_tracks
                if str(getattr(item, "track_id", "")) == str(track_id)
                and str(getattr(item, "state", "tracked")) == "tracked"
            ),
            None,
        )
        if raw_track is None:
            return enriched
        crop = self._crop(frame, raw_track)
        if crop is None:
            return enriched
        self._submit(
            _ExpressionTask(
                track_id=track_id,
                frame_id=frame_id,
                captured_at_ms=int(captured_at_ms),
                crop_bgr=crop,
            )
        )
        self._next_submit_at_ms = now_ms + self._interval_ms
        return enriched
