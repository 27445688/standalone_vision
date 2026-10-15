"""Standalone selectable face-detection and recognition runtime.

The runtime has four deliberately separate responsibilities:

* the selected backend owns model loading and inference;
* :class:`FaceTrackManager` turns detections into stable multi-face tracks.
* :class:`RoomCommandSubscriber` normalizes commands and ASR from ``reb_main``.
* the main loop publishes perception and target candidates; it never drives a
  motor.  Attention may add a cloud visual decision, while the embedded
  controller remains the only owner of servo/PWM actuation.
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import math
import os
import queue
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np

if __package__ in {None, ""}:  # Direct Windows script mode.
    from face_library import FaceLibrary, RegistrationSession, normalize_embedding
else:
    from .face_library import FaceLibrary, RegistrationSession, normalize_embedding


ROOT = Path(__file__).resolve().parent
STANDALONE_ROOT = ROOT.parent
if str(STANDALONE_ROOT) not in sys.path:
    sys.path.insert(0, str(STANDALONE_ROOT))

from common.preview_window import StreamPreview
from common.shared_config import load_shared_config
from gesture_runtime.fusion import (
    GestureCommandLifecycle,
    GestureEngine,
    PointingConfirmation,
    SingleFingerCommandDetector,
    clip_pointing_ray,
    compute_pointing_ray,
    empty_gesture,
    finger_tip_norm,
    hand_bbox_norm,
    hand_size_metrics,
    is_confirmed_index_pointing,
    ray_box_score,
    ray_target_intersection,
    render_hand_debug,
    should_suppress_gesture_command,
    should_run_gesture_inference,
)
from common.room_command_subscriber import RoomCommandSubscriber
from common.room_event_publisher import RoomEventPublisher
from common.video_source import WebSocketImageSource
from common.vision_protocol import TrackingPriorityGate, make_perception_event


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"config must be a JSON object: {path}")
    return data


def open_camera(source: int | str, width: int, height: int, fps: int):
    return WebSocketImageSource(cv2, str(source), width, height, fps)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def normalized_bbox(bbox: tuple[float, float, float, float], width: int, height: int) -> dict[str, float]:
    x1, y1, x2, y2 = bbox
    width = max(1, int(width))
    height = max(1, int(height))
    x1 = max(0.0, min(float(width), float(x1)))
    y1 = max(0.0, min(float(height), float(y1)))
    x2 = max(x1, min(float(width), float(x2)))
    y2 = max(y1, min(float(height), float(y2)))
    return {
        "x1": round(x1 / width, 6),
        "y1": round(y1 / height, 6),
        "x2": round(x2 / width, 6),
        "y2": round(y2 / height, 6),
    }


def pixel_bbox(bbox: tuple[float, float, float, float], width: int, height: int) -> dict[str, int | float]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(width), int(round(x1))))
    y1 = max(0, min(int(height), int(round(y1))))
    x2 = max(x1, min(int(width), int(round(x2))))
    y2 = max(y1, min(int(height), int(round(y2))))
    area = max(0, x2 - x1) * max(0, y2 - y1)
    box_width = max(0, x2 - x1)
    box_height = max(0, y2 - y1)
    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "area_ratio": round(area / max(1, int(width) * int(height)), 6),
        "width_ratio": round(box_width / max(1, int(width)), 6),
        "height_ratio": round(box_height / max(1, int(height)), 6),
    }


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 1e-8 else 0.0


def bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)


def center_distance_norm(a: tuple[float, float], b: tuple[float, float], width: int, height: int) -> float:
    return math.hypot((a[0] - b[0]) / max(1.0, width), (a[1] - b[1]) / max(1.0, height))


def variance_of_laplacian(image: Optional[np.ndarray]) -> float:
    if image is None or image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def draw_text(frame: np.ndarray, text: str, position: tuple[int, int], color: tuple[int, int, int], font_size: int = 22) -> np.ndarray:
    if text.isascii():
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
        return frame
    try:
        from PIL import Image, ImageDraw

        font = _preview_font(font_size)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        ImageDraw.Draw(image).text(position, text, font=font, fill=(color[2], color[1], color[0]))
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except Exception:
        cv2.putText(frame, text.encode("ascii", errors="replace").decode("ascii"), position, cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
        return frame


@functools.lru_cache(maxsize=8)
def _preview_font(font_size: int) -> Any:
    from PIL import ImageFont

    candidates = (
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc",
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "simhei.ttf",
        Path("/System/Library/Fonts/PingFang.ttc"),
    )
    font_path = next((item for item in candidates if item.exists()), None)
    return (
        ImageFont.truetype(str(font_path), int(font_size))
        if font_path
        else ImageFont.load_default()
    )


class ModelUnavailable(RuntimeError):
    pass


SUPPORTED_FACE_BACKENDS = {"insightface", "opencv_sface"}


def face_embedding_from_detection(face: Any) -> Optional[np.ndarray]:
    for key in ("normed_embedding", "embedding"):
        normalized = normalize_embedding(getattr(face, key, None))
        if normalized is not None:
            return normalized
    return None


class InsightFaceBackend:
    """Lazy InsightFace FaceAnalysis wrapper (SCRFD detector + ArcFace)."""

    backend_id = "insightface"
    detector_name = "SCRFD"
    recognition_name = "ArcFace"
    embedding_model = "arcface"
    recognition_overrides: dict[str, Any] = {}

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.model_name = str(config.get("name", "buffalo_l"))
        self.model_root = Path(config.get("root", ROOT / "model" / "insightface"))
        if not self.model_root.is_absolute():
            self.model_root = ROOT / self.model_root
        requested = config.get("providers", ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.requested_providers = [str(item) for item in requested]
        self.ort_version = "unavailable"
        self.available_providers: list[str] = []
        self.provider_probe_error: Optional[str] = None
        self.fallback_reason: Optional[str] = None
        self.providers = self._available_providers(self.requested_providers)
        if (
            "CUDAExecutionProvider" in self.requested_providers
            and "CUDAExecutionProvider" not in self.providers
        ):
            detail = (
                f"onnxruntime={self.ort_version} "
                f"available={self.available_providers or ['none']}"
            )
            if self.provider_probe_error:
                detail += f" probe_error={self.provider_probe_error}"
            self.fallback_reason = (
                f"CUDAExecutionProvider unavailable; {detail}"
            )
        configured_ctx = config.get("ctx_id")
        if "CUDAExecutionProvider" in self.providers:
            self.ctx_id = int(configured_ctx if configured_ctx is not None else 0)
        else:
            # InsightFace expects -1 for CPU execution.  A stale ctx_id=0 in
            # a shared config must not make a CPU-only host fail at prepare().
            self.ctx_id = -1
        self.det_size = tuple(int(item) for item in config.get("det_size", [640, 640]))
        self.app: Any = None
        self.error: Optional[str] = None
        self._cpu_fallback_attempted = False

    def _available_providers(self, requested: list[str]) -> list[str]:
        if os.name == "nt" and "CUDAExecutionProvider" in requested:
            # A CUDA-enabled PyTorch wheel carries compatible CUDA/cuDNN DLLs.
            # Importing it before ONNX Runtime lets Windows resolve those DLLs;
            # face-only deployments may instead provide CUDA on PATH.
            try:
                import torch  # noqa: F401
            except Exception:
                pass
        try:
            import onnxruntime as ort

            self.ort_version = str(getattr(ort, "__version__", "unknown"))
            self.available_providers = [
                str(item) for item in ort.get_available_providers()
            ]
            available = set(self.available_providers)
            selected = [item for item in requested if item in available]
            if selected:
                return selected
        except Exception as exc:
            self.provider_probe_error = str(exc)
        return ["CPUExecutionProvider"]

    def _create_app(self, face_analysis_type: Any) -> Any:
        app = face_analysis_type(
            name=self.model_name,
            root=str(self.model_root),
            allowed_modules=["detection", "recognition"],
            providers=self.providers,
        )
        app.prepare(ctx_id=self.ctx_id, det_size=self.det_size)
        return app

    def _session_providers(self) -> dict[str, list[str]]:
        active: dict[str, list[str]] = {}
        models = getattr(self.app, "models", {})
        if not isinstance(models, dict):
            return active
        for name, model in models.items():
            session = getattr(model, "session", None)
            getter = getattr(session, "get_providers", None)
            if callable(getter):
                try:
                    active[str(name)] = [str(item) for item in getter()]
                except Exception:
                    continue
        return active

    @property
    def active_providers(self) -> list[str]:
        active: list[str] = []
        for providers in self._session_providers().values():
            for provider in providers:
                if provider not in active:
                    active.append(provider)
        return active or list(self.providers)

    @property
    def accelerator(self) -> str:
        return (
            "cuda"
            if "CUDAExecutionProvider" in self.active_providers
            else "cpu"
        )

    def load(self) -> "InsightFaceBackend":
        if self.app is not None:
            return self
        try:
            from insightface.app import FaceAnalysis
        except Exception as exc:
            self.error = f"unable to import InsightFace runtime: {exc}"
            raise ModelUnavailable(self.error) from exc
        self.model_root.mkdir(parents=True, exist_ok=True)
        try:
            self.app = self._create_app(FaceAnalysis)
        except Exception as exc:
            if "CUDAExecutionProvider" in self.providers:
                gpu_error = str(exc)
                self._cpu_fallback_attempted = True
                self.providers = ["CPUExecutionProvider"]
                self.ctx_id = -1
                try:
                    self.app = self._create_app(FaceAnalysis)
                    self.fallback_reason = f"CUDA session initialization failed: {gpu_error}"
                    print(
                        f"[FACE_MODEL] accelerator_fallback from=cuda to=cpu "
                        f"reason={gpu_error!r}",
                        flush=True,
                    )
                except Exception as cpu_exc:
                    self.app = None
                    self.error = (
                        f"unable to load InsightFace {self.model_name} with CUDA "
                        f"({gpu_error}) or CPU ({cpu_exc}). Run "
                        "face_runtime\\download_models.bat and verify CUDA/cuDNN or model files."
                    )
                    raise ModelUnavailable(self.error) from cpu_exc
            else:
                self.app = None
                self.error = (
                    f"unable to load InsightFace {self.model_name} (SCRFD+ArcFace): {exc}. "
                    "Run face_runtime\\download_models.bat or check model_root/network."
                )
                raise ModelUnavailable(self.error) from exc
        print(
            f"[FACE_MODEL] name={self.model_name} detector=SCRFD recognition=ArcFace "
            f"accelerator={self.accelerator} providers={self.active_providers} "
            f"sessions={self._session_providers()} configured={self.providers} "
            f"requested={self.requested_providers} "
            f"ort_available={self.available_providers} ort_version={self.ort_version} "
            f"root={self.model_root}",
            flush=True,
        )
        return self

    def fallback_to_cpu(self, reason: Exception | str) -> bool:
        """Rebuild the backend once on CPU after a CUDA inference failure."""

        if self._cpu_fallback_attempted or "CUDAExecutionProvider" not in self.providers:
            return False
        self._cpu_fallback_attempted = True
        try:
            from insightface.app import FaceAnalysis

            self.app = None
            self.providers = ["CPUExecutionProvider"]
            self.ctx_id = -1
            self.app = self._create_app(FaceAnalysis)
        except Exception as exc:
            self.app = None
            self.error = f"CUDA inference failed ({reason}); CPU fallback failed ({exc})"
            raise ModelUnavailable(self.error) from exc
        self.fallback_reason = f"CUDA inference failed: {reason}"
        print(
            f"[FACE_MODEL] accelerator_fallback from=cuda to=cpu reason={str(reason)!r}",
            flush=True,
        )
        return True

    @property
    def ready(self) -> bool:
        return self.app is not None

    def detect(self, frame: np.ndarray) -> list[Any]:
        if self.app is None:
            raise ModelUnavailable(self.error or "InsightFace backend is not loaded")
        result = self.app.get(frame)
        return list(result or [])

    @staticmethod
    def face_embedding(face: Any) -> Optional[np.ndarray]:
        return face_embedding_from_detection(face)

    def embed_crop(self, image: np.ndarray) -> Optional[np.ndarray]:
        if self.app is None:
            raise ModelUnavailable(self.error or "InsightFace backend is not loaded")
        image = np.asarray(image)
        if image.size == 0:
            return None
        # Registration images are aligned 112x112 crops.  Calling the
        # recognition model directly avoids a second detector pass and works
        # for the existing train_faces images.
        recognition = None
        models = getattr(self.app, "models", {})
        if isinstance(models, dict):
            recognition = models.get("recognition")
        if recognition is not None and hasattr(recognition, "get_feat"):
            try:
                return normalize_embedding(recognition.get_feat(image))
            except Exception:
                pass
        faces = self.detect(image)
        if not faces:
            return None
        best = max(faces, key=lambda item: self._bbox_area(getattr(item, "bbox", None)))
        return self.face_embedding(best)

    @staticmethod
    def _bbox_area(value: Any) -> float:
        try:
            row = np.asarray(value, dtype=np.float32).reshape(-1)
            return max(0.0, float(row[2] - row[0])) * max(0.0, float(row[3] - row[1]))
        except Exception:
            return 0.0

    def aligned_crop(self, frame: np.ndarray, face: Any, output_size: tuple[int, int] = (112, 112)) -> Optional[np.ndarray]:
        bbox = getattr(face, "bbox", None)
        kps = getattr(face, "kps", None)
        if kps is not None:
            try:
                from insightface.utils import face_align

                crop = face_align.norm_crop(frame, np.asarray(kps, dtype=np.float32), image_size=int(output_size[0]))
                if crop is not None and crop.size:
                    return cv2.resize(crop, output_size, interpolation=cv2.INTER_CUBIC)
            except Exception:
                pass
        try:
            x1, y1, x2, y2 = [float(item) for item in np.asarray(bbox).reshape(-1)[:4]]
        except Exception:
            return None
        width, height = max(1.0, x2 - x1), max(1.0, y2 - y1)
        side = max(width, height) * 1.35
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5 - side * 0.08
        frame_h, frame_w = frame.shape[:2]
        ix1, iy1 = int(round(cx - side * 0.5)), int(round(cy - side * 0.5))
        ix2, iy2 = int(round(cx + side * 0.5)), int(round(cy + side * 0.5))
        pad = (max(0, -ix1), max(0, -iy1), max(0, ix2 - frame_w), max(0, iy2 - frame_h))
        if any(pad):
            frame = cv2.copyMakeBorder(frame, pad[1], pad[3], pad[0], pad[2], cv2.BORDER_REPLICATE)
            ix1, ix2, iy1, iy2 = ix1 + pad[0], ix2 + pad[0], iy1 + pad[1], iy2 + pad[1]
        crop = frame[iy1:iy2, ix1:ix2]
        return cv2.resize(crop, output_size, interpolation=cv2.INTER_CUBIC) if crop.size else None


@dataclass
class OpenCVSFaceDetection:
    """YuNet detection adapted to the runtime's backend-neutral face shape."""

    bbox: np.ndarray
    det_score: float
    normed_embedding: Optional[np.ndarray]
    raw: np.ndarray
    kps: Optional[np.ndarray] = None


class OpenCVSFaceBackend:
    """Lightweight CPU backend using OpenCV YuNet detection and SFace."""

    backend_id = "opencv_sface"
    model_name = "opencv_yunet_sface"
    detector_name = "YuNet"
    recognition_name = "SFace"
    embedding_model = "sface"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.detector_path = self._model_path(
            config.get(
                "detector_model",
                "model/opencv/face_detection_yunet_2023mar.onnx",
            )
        )
        self.recognizer_path = self._model_path(
            config.get(
                "recognizer_model",
                "model/opencv/face_recognition_sface_2021dec.onnx",
            )
        )
        self.model_root = self.detector_path.parent
        self.score_threshold = float(config.get("score_threshold", 0.85))
        self.nms_threshold = float(config.get("nms_threshold", 0.3))
        self.top_k = int(config.get("top_k", 5000))
        self.recognition_overrides = dict(config.get("recognition", {}))
        self.requested_providers = ["OpenCVDNNCPU"]
        self.available_providers = ["OpenCVDNNCPU"]
        self.providers = ["OpenCVDNNCPU"]
        self.ort_version = "not-used"
        self.provider_probe_error: Optional[str] = None
        self.fallback_reason: Optional[str] = None
        self.error: Optional[str] = None
        self.detector: Any = None
        self.recognizer: Any = None

    @staticmethod
    def _model_path(value: Any) -> Path:
        path = Path(str(value))
        return path if path.is_absolute() else ROOT / path

    @property
    def accelerator(self) -> str:
        return "cpu"

    @property
    def active_providers(self) -> list[str]:
        return list(self.providers)

    @property
    def ready(self) -> bool:
        return self.detector is not None and self.recognizer is not None

    def load(self) -> "OpenCVSFaceBackend":
        missing = [
            str(path)
            for path in (self.detector_path, self.recognizer_path)
            if not path.is_file()
        ]
        if missing:
            self.error = f"OpenCV YuNet/SFace model file missing: {missing}"
            raise ModelUnavailable(self.error)
        detector_factory = getattr(cv2, "FaceDetectorYN_create", None)
        if not callable(detector_factory):
            detector_type = getattr(cv2, "FaceDetectorYN", None)
            detector_factory = getattr(detector_type, "create", None)
        recognizer_factory = getattr(cv2, "FaceRecognizerSF_create", None)
        if not callable(detector_factory) or not callable(recognizer_factory):
            self.error = (
                "OpenCV build must provide FaceDetectorYN and FaceRecognizerSF; "
                "install opencv-contrib-python>=4.10"
            )
            raise ModelUnavailable(self.error)
        try:
            self.detector = detector_factory(
                str(self.detector_path),
                "",
                (320, 320),
                self.score_threshold,
                self.nms_threshold,
                self.top_k,
            )
            self.recognizer = recognizer_factory(str(self.recognizer_path), "")
        except Exception as exc:
            self.detector = None
            self.recognizer = None
            self.error = f"unable to load OpenCV YuNet/SFace: {exc}"
            raise ModelUnavailable(self.error) from exc
        print(
            f"[FACE_MODEL] backend={self.backend_id} detector={self.detector_name} "
            f"recognition={self.recognition_name} accelerator=cpu "
            f"providers={self.providers} detector_model={self.detector_path} "
            f"recognizer_model={self.recognizer_path}",
            flush=True,
        )
        return self

    def fallback_to_cpu(self, reason: Exception | str) -> bool:
        # OpenCV's standard Windows wheel runs this backend on CPU already.
        return False

    def embed_crop(self, image: np.ndarray) -> Optional[np.ndarray]:
        if self.recognizer is None:
            raise ModelUnavailable(self.error or "SFace recognizer is not loaded")
        image = np.asarray(image)
        if image.size == 0:
            return None
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        image = cv2.resize(image, (112, 112), interpolation=cv2.INTER_CUBIC)
        return normalize_embedding(self.recognizer.feature(image))

    def aligned_crop(
        self,
        frame: np.ndarray,
        face: Any,
        output_size: tuple[int, int] = (112, 112),
    ) -> Optional[np.ndarray]:
        if self.recognizer is None:
            raise ModelUnavailable(self.error or "SFace recognizer is not loaded")
        # Unified wraps ROI detections with source-coordinate bbox/keypoints.
        # Rebuild YuNet's [x,y,w,h, five landmarks, score] row from those
        # coordinates rather than unwrapping a row that still belongs to a crop.
        row = np.empty(0, dtype=np.float32)
        try:
            bbox = np.asarray(getattr(face, "bbox"), dtype=np.float32).reshape(4)
            kps = np.asarray(getattr(face, "kps"), dtype=np.float32).reshape(10)
            if np.all(np.isfinite(bbox)) and np.all(np.isfinite(kps)):
                x1, y1, x2, y2 = bbox
                row = np.concatenate((
                    [x1, y1, x2 - x1, y2 - y1], kps,
                    [safe_float(getattr(face, "det_score", 1.0), 1.0)],
                )).astype(np.float32)
        except (AttributeError, TypeError, ValueError):
            # Original standalone detections may supply only a numeric row.
            # A wrapped detection object is not a row; use its global bbox below.
            try:
                row = np.asarray(getattr(face, "raw", face), dtype=np.float32).reshape(-1)
            except (TypeError, ValueError):
                pass
        if row.size >= 15:
            for candidate in (row, row.reshape(1, -1)):
                try:
                    crop = self.recognizer.alignCrop(frame, candidate)
                    if crop is not None and crop.size:
                        return cv2.resize(
                            crop,
                            output_size,
                            interpolation=cv2.INTER_CUBIC,
                        )
                except Exception:
                    continue
        try:
            bbox = np.asarray(getattr(face, "bbox"), dtype=np.float32).reshape(-1)
            x1, y1, x2, y2 = [float(item) for item in bbox[:4]]
            if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
                return None
        except Exception:
            return None
        frame_h, frame_w = frame.shape[:2]
        ix1 = max(0, min(frame_w, int(math.floor(x1))))
        iy1 = max(0, min(frame_h, int(math.floor(y1))))
        ix2 = max(ix1, min(frame_w, int(math.ceil(x2))))
        iy2 = max(iy1, min(frame_h, int(math.ceil(y2))))
        crop = frame[iy1:iy2, ix1:ix2]
        return (
            cv2.resize(crop, output_size, interpolation=cv2.INTER_CUBIC)
            if crop.size
            else None
        )

    def detect(self, frame: np.ndarray) -> list[OpenCVSFaceDetection]:
        if not self.ready:
            raise ModelUnavailable(self.error or "OpenCV YuNet/SFace is not loaded")
        frame_h, frame_w = frame.shape[:2]
        self.detector.setInputSize((frame_w, frame_h))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return []
        rows = np.asarray(faces, dtype=np.float32)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        detections: list[OpenCVSFaceDetection] = []
        for row in rows:
            row = np.asarray(row, dtype=np.float32).reshape(-1)
            if row.size < 15:
                continue
            x, y, width, height = [float(item) for item in row[:4]]
            if width <= 0.0 or height <= 0.0:
                continue
            bbox = np.asarray(
                [x, y, x + width, y + height],
                dtype=np.float32,
            )
            kps = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
            adapted = OpenCVSFaceDetection(
                bbox=bbox,
                det_score=float(row[14]),
                normed_embedding=None,
                raw=row.copy(),
                kps=kps,
            )
            crop = self.aligned_crop(frame, adapted)
            try:
                adapted.normed_embedding = (
                    self.embed_crop(crop) if crop is not None else None
                )
            except Exception:
                adapted.normed_embedding = None
            detections.append(adapted)
        return detections


def resolve_face_backend_name(config: dict[str, Any]) -> str:
    if "model_backend" not in config:
        raise ValueError(
            "face_runtime/config.json model_backend is required and must be "
            "insightface or opencv_sface"
        )
    value = config["model_backend"]
    if not isinstance(value, str) or value not in SUPPORTED_FACE_BACKENDS:
        allowed = ", ".join(sorted(SUPPORTED_FACE_BACKENDS))
        raise ValueError(
            f"face_runtime/config.json model_backend must be one of: {allowed}"
        )
    return value


def build_face_backend(
    config: dict[str, Any],
) -> InsightFaceBackend | OpenCVSFaceBackend:
    backend_name = resolve_face_backend_name(config)
    if backend_name == "opencv_sface":
        return OpenCVSFaceBackend(dict(config.get("opencv_sface", {})))
    return InsightFaceBackend(dict(config.get("model", {})))


@dataclass
class FaceObservation:
    bbox: tuple[float, float, float, float]
    detection_confidence: float
    embedding: Optional[np.ndarray]
    raw: Any

    @property
    def center(self) -> tuple[float, float]:
        return bbox_center(self.bbox)


@dataclass
class FaceTrack:
    track_id: int
    bbox: tuple[float, float, float, float]
    detection_confidence: float
    embedding: Optional[np.ndarray]
    created_frame: int
    last_seen_frame: int
    last_seen_at: float
    hits: int = 1
    missed: int = 0
    state: str = "tracked"
    raw: Any = None
    identity_name: Optional[str] = None
    identity_candidate: Optional[str] = None
    identity_score: Optional[float] = None
    identity_margin: Optional[float] = None
    identity_votes: int = 0
    identity_history: collections.deque = field(default_factory=lambda: collections.deque(maxlen=7))
    last_recognition_frame: int = -1
    motion_offset: float = 0.0
    previous_center: Optional[tuple[float, float]] = None

    @property
    def center(self) -> tuple[float, float]:
        return bbox_center(self.bbox)


class FaceTrackManager:
    """IoU/center/embedding association with monotonic track IDs."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.max_missed = max(1, int(config.get("max_missed_frames", 12)))
        self.reacquire_memory_s = max(
            0.1, float(config.get("reacquire_memory_s", 2.5))
        )
        self.max_distance_norm = max(0.01, float(config.get("max_center_distance_norm", 0.20)))
        self.min_iou = max(0.0, float(config.get("min_iou", 0.05)))
        self.min_embedding_similarity = max(-1.0, float(config.get("min_embedding_similarity", 0.45)))
        self.embedding_conflict_similarity = max(
            -1.0,
            float(
                config.get(
                    "embedding_conflict_similarity",
                    self.min_embedding_similarity,
                )
            ),
        )
        self.smoothing = min(1.0, max(0.0, float(config.get("bbox_smoothing_alpha", 0.65))))
        self.next_id = 1
        self.tracks: dict[int, FaceTrack] = {}

    def reset(self) -> None:
        self.tracks.clear()
        self.next_id = 1

    @staticmethod
    def _embedding_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        if a is None or b is None:
            return -1.0
        return float(np.dot(a, b))

    def _pair_score(self, track: FaceTrack, obs: FaceObservation, width: int, height: int) -> Optional[float]:
        iou = bbox_iou(track.bbox, obs.bbox)
        distance = center_distance_norm(track.center, obs.center, width, height)
        embedding = self._embedding_similarity(track.embedding, obs.embedding)
        if (
            track.embedding is not None
            and obs.embedding is not None
            and embedding < self.embedding_conflict_similarity
        ):
            # When both active-backend embeddings exist, a clear identity conflict
            # must veto a spatially convenient pairing. Fragmenting a track
            # for a moment is safer than handing person A's locked ID to B.
            return None
        spatial_ok = iou >= self.min_iou or distance <= self.max_distance_norm
        identity_ok = embedding >= self.min_embedding_similarity if embedding >= 0 else False
        if not spatial_ok and not identity_ok:
            return None
        distance_score = max(0.0, 1.0 - distance / self.max_distance_norm)
        embedding_score = max(0.0, (embedding + 1.0) * 0.5) if embedding >= 0 else 0.0
        return iou * 0.52 + distance_score * 0.28 + embedding_score * 0.20

    def update(self, observations: list[FaceObservation], frame_index: int, now: float, width: int, height: int) -> list[FaceTrack]:
        pairs: list[tuple[float, int, int]] = []
        existing = list(self.tracks.values())
        for track in existing:
            for index, observation in enumerate(observations):
                score = self._pair_score(track, observation, width, height)
                if score is not None:
                    pairs.append((score, track.track_id, index))
        pairs.sort(reverse=True)
        assigned_tracks: set[int] = set()
        assigned_observations: set[int] = set()
        for _, track_id, index in pairs:
            if track_id in assigned_tracks or index in assigned_observations:
                continue
            track = self.tracks[track_id]
            observation = observations[index]
            old_center = track.center
            alpha = self.smoothing
            track.bbox = tuple(alpha * current + (1.0 - alpha) * previous for current, previous in zip(observation.bbox, track.bbox))
            track.detection_confidence = observation.detection_confidence
            if observation.embedding is not None:
                track.embedding = observation.embedding
            track.raw = observation.raw
            track.last_seen_frame = frame_index
            track.last_seen_at = now
            track.hits += 1
            track.missed = 0
            track.state = "tracked"
            track.previous_center = old_center
            track.motion_offset = center_distance_norm(old_center, track.center, width, height)
            assigned_tracks.add(track_id)
            assigned_observations.add(index)

        for index, observation in enumerate(observations):
            if index in assigned_observations:
                continue
            track = FaceTrack(
                track_id=self.next_id,
                bbox=observation.bbox,
                detection_confidence=observation.detection_confidence,
                embedding=observation.embedding,
                created_frame=frame_index,
                last_seen_frame=frame_index,
                last_seen_at=now,
                raw=observation.raw,
            )
            self.tracks[self.next_id] = track
            self.next_id += 1
            assigned_tracks.add(track.track_id)

        for track_id, track in list(self.tracks.items()):
            if track_id in assigned_tracks:
                continue
            track.missed += 1
            track.state = "lost"
            if (
                track.missed > self.max_missed
                or now - track.last_seen_at > self.reacquire_memory_s
            ):
                del self.tracks[track_id]

        return sorted(self.tracks.values(), key=lambda item: item.track_id)


def observation_from_face(face: Any) -> Optional[FaceObservation]:
    try:
        row = np.asarray(getattr(face, "bbox"), dtype=np.float32).reshape(-1)
        if row.size < 4:
            return None
        bbox = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None
    except Exception:
        return None
    confidence = safe_float(getattr(face, "det_score", 0.0))
    embedding = face_embedding_from_detection(face)
    return FaceObservation(bbox=bbox, detection_confidence=confidence, embedding=embedding, raw=face)


def update_identity(track: FaceTrack, result: dict[str, Any], config: dict[str, Any]) -> None:
    candidate = str(result.get("name") or "unknown")
    score = result.get("score")
    window = max(1, int(config.get("vote_window", 7)))
    min_votes = max(1, min(window, int(config.get("min_votes", 4))))
    track.identity_history = collections.deque(track.identity_history, maxlen=window)
    track.identity_history.append((candidate, score))
    track.identity_candidate = result.get("candidate_name") or (candidate if candidate != "unknown" else None)
    track.identity_score = safe_float(score, 0.0) if score is not None else None
    track.identity_margin = safe_float(result.get("margin"), 0.0) if result.get("margin") is not None else None
    counts = collections.Counter(name for name, _ in track.identity_history if name != "unknown")
    if not counts:
        track.identity_name = None
        track.identity_votes = 0
        return
    name, votes = counts.most_common(1)[0]
    recent = list(track.identity_history)[-min_votes:]
    if votes >= min_votes and len(recent) == min_votes and all(item[0] == name for item in recent):
        track.identity_name = name
        track.identity_votes = votes
    elif track.identity_name != name:
        track.identity_name = None
        track.identity_votes = votes


def choose_target(tracks: Iterable[FaceTrack], mode: str, name: Optional[str], track_id: Optional[int]) -> Optional[FaceTrack]:
    candidates = [item for item in tracks if item.state == "tracked"]
    if mode == "idle":
        return None
    if track_id is not None:
        exact = next((item for item in candidates if item.track_id == track_id), None)
        if exact is not None:
            return exact
    if mode == "named" and name:
        # A low-confidence candidate is useful for diagnostics, but it must not
        # become a gaze target until temporal voting has confirmed the name.
        named = [item for item in candidates if item.identity_name == name]
        if named:
            return max(named, key=lambda item: (item.identity_score or 0.0, item.detection_confidence))
        return None
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item.detection_confidence, (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])))


def is_unique_identified_face(
    tracks: Iterable[FaceTrack], selected: Optional[FaceTrack]
) -> bool:
    """Confirm that an unqualified current-face reference has one answer."""

    if selected is None or selected.state != "tracked" or not selected.identity_name:
        return False
    current = [item for item in tracks if item.state == "tracked"]
    return len(current) == 1 and current[0].track_id == selected.track_id


def resolve_current_face_reference(
    tracks: Iterable[FaceTrack],
    selected: Optional[FaceTrack],
    *,
    pointing_candidate: Optional[FaceTrack],
    implicit_pointing: bool,
    pointing_status: str,
) -> tuple[Optional[FaceTrack], str, str, bool]:
    """Resolve a current-face identity question without choosing by strength."""

    current = [track for track in tracks if track.state == "tracked"]
    if implicit_pointing:
        if pointing_candidate is None:
            reason = (
                "pointing_candidates_too_close"
                if pointing_status == "ambiguous"
                else "pointing_target_not_confirmed"
            )
            return None, "ambiguous", reason, False
        if pointing_candidate.identity_name:
            return (
                pointing_candidate,
                "identified",
                "pointing_reference_confirmed",
                True,
            )
        return pointing_candidate, "unknown", "identity_unconfirmed", False
    if is_unique_identified_face(current, selected):
        return selected, "identified", "unique_current_face", True
    if len(current) > 1:
        return None, "ambiguous", "multiple_current_faces", False
    return (
        None,
        "unknown",
        "identity_unconfirmed" if current else "face_not_found",
        False,
    )


def track_payload(track: FaceTrack, width: int, height: int, ttl_ms: int) -> dict[str, Any]:
    bbox = pixel_bbox(track.bbox, width, height)
    center = track.center
    cx_norm, cy_norm = center[0] / max(1, width), center[1] / max(1, height)
    target_confidence = (
        track.identity_score
        if track.identity_name is not None and track.identity_score is not None
        else track.detection_confidence
    )
    return {
        "track_id": track.track_id,
        "name": track.identity_name,
        "candidate_name": track.identity_candidate,
        "confidence": round(float(target_confidence), 6),
        "state": track.state,
        "fresh": track.state == "tracked",
        "bbox": bbox,
        "bbox_norm": normalized_bbox(track.bbox, width, height),
        "area_ratio": bbox["area_ratio"],
        "width_ratio": bbox["width_ratio"],
        "height_ratio": bbox["height_ratio"],
        "center": {"x": int(round(center[0])), "y": int(round(center[1]))},
        "center_norm": {"x": round(cx_norm, 6), "y": round(cy_norm, 6)},
        "error_x_norm": round(cx_norm - 0.5, 6),
        "error_y_norm": round(cy_norm - 0.5, 6),
        "detection_confidence": round(track.detection_confidence, 6),
        "identity": {
            "name": track.identity_name,
            "candidate": track.identity_candidate,
            "confidence": round(track.identity_score, 6) if track.identity_score is not None else None,
            "margin": round(track.identity_margin, 6) if track.identity_margin is not None else None,
            "votes": track.identity_votes,
        },
        "motion_offset_norm": round(track.motion_offset, 6),
        "lost_frames": track.missed,
        "ttl_ms": int(ttl_ms),
    }


def published_track_payloads(
    tracks: Iterable[FaceTrack],
    width: int,
    height: int,
    ttl_ms: int,
) -> list[dict[str, Any]]:
    """Project only live observations onto the external perception contract."""

    return [
        track_payload(track, width, height, ttl_ms)
        for track in tracks
        if track.state == "tracked"
    ]


def print_audit(report: dict[str, Any]) -> None:
    print(
        f"[LIBRARY] model={report.get('embedding_model')} "
        f"index={report.get('index_path')} index_valid={report.get('index_valid')} "
        f"model_labels_match={report.get('model_labels_match')}"
    )
    for person in report.get("people", []):
        print(f"[LIBRARY] id={person['id']} name={person['name']} declared={person['declared_samples']} actual={person['actual_samples']} directory_exists={person['directory_exists']}")
    for orphan in report.get("orphans", []):
        print(f"[LIBRARY] orphan id={orphan['id']} name={orphan['name']} actual={orphan['actual_samples']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone selectable face runtime")
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--stream-url", default=None)
    parser.add_argument("--room-output-url", default=None)
    parser.add_argument("--room-command-url", default=None, help="reb_main command/ASR room URL")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--disable-gesture", action="store_true", help="Disable MediaPipe gesture inference")
    parser.add_argument("--register", metavar="NAME")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--delete", metavar="NAME")
    parser.add_argument("--check-model", action="store_true", help="load/check the selected face backend and exit")
    parser.add_argument("--download-model", action="store_true", help="download InsightFace weights when selected, otherwise check bundled model files")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def default_avoidance_config() -> dict[str, Any]:
    """Load the shared Face/Object avoidance policy without hiding errors."""

    return load_shared_config(STANDALONE_ROOT / "avoidance.json")


def default_gesture_config() -> dict[str, Any]:
    path = STANDALONE_ROOT / "gesture_runtime" / "config.json"
    return load_config(path)


def resolve_gesture_model_path(config: dict[str, Any]) -> Path:
    path = Path(str(config.get("model", "model/gesture_recognizer.task")))
    if not path.is_absolute():
        path = STANDALONE_ROOT / "gesture_runtime" / path
    return path.resolve()


def gesture_request_id_for_action(action: str, request_id: Any) -> Any:
    return request_id if action == "track_gesture" else None


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    config = load_config(Path(args.config))
    avoidance_root = default_avoidance_config()
    backend = build_face_backend(config)
    library_root = config.get("library", {}).get("root", "data/face_db")
    library = FaceLibrary(
        ROOT / library_root,
        embedding_model=backend.embedding_model,
    )

    if args.audit:
        print_audit(library.audit(repair_orphans=False))
        return

    # Training and deletion use exactly the same selected embedder as runtime.
    if args.train or args.delete:
        try:
            backend.load()
            if args.train:
                result = library.train(backend.embed_crop, repair_orphans=True)
                print(
                    f"[TRAIN] model={backend.embedding_model} "
                    f"people={result['people']} samples={result['samples']} "
                    f"skipped={result['skipped']}"
                )
            else:
                result = library.delete_person(args.delete, backend.embed_crop)
                print(json.dumps(result, ensure_ascii=False, indent=2))
        except Exception as exc:
            print(f"[FACE] management failed: {exc}")
            raise SystemExit(1) from exc
        return

    if args.check_model or args.download_model:
        try:
            backend.load()
            print(
                f"[FACE_MODEL] ready backend={backend.backend_id} "
                f"name={backend.model_name} root={backend.model_root} "
                f"providers={backend.active_providers}"
            )
        except Exception as exc:
            print(f"[FACE_MODEL] unavailable: {exc}")
            raise SystemExit(1)
        return

    communication = config.get("communication", {})
    stream_config = config.get("camera", {})
    stream_url = str(args.stream_url or stream_config.get("url") or "").strip()
    if not stream_url.lower().startswith(("ws://", "wss://")):
        raise ValueError(f"camera.url must be a WebSocket image room URL: {stream_url!r}")
    output_url = args.room_output_url or communication.get("room_output_url") or "ws://192.168.1.19:8090/robot/room/reb_visualdata"
    command_url = args.room_command_url or communication.get("room_command_url") or "ws://192.168.1.19:8090/robot/room/reb_main"
    publisher = RoomEventPublisher(
        output_url,
        "vision.perception",
        "face",
        reliable_spool_path=STANDALONE_ROOT / "runtime_state" / "reliable" / "face.sqlite3",
    )
    command_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=128)
    subscriber = RoomCommandSubscriber(
        command_url,
        "face",
        "face",
        command_queue,
        allow_asr=True,
    )
    camera_id = str(stream_config.get("id", "reb_vision"))
    width = int(stream_config.get("width", 640))
    height = int(stream_config.get("height", 480))
    fps = int(stream_config.get("fps", 30))
    ttl_ms = int(config.get("output", {}).get("ttl_ms", 500))
    tracking_config = config.get("tracking", {})
    recognition_config = dict(config.get("recognition", {}))
    recognition_config.update(backend.recognition_overrides)
    registration_config = config.get("registration", {})
    gesture_config = default_gesture_config()
    single_finger_config = gesture_config.get("single_finger_command", {})
    preview_config = config.get("preview", {})
    if not isinstance(preview_config, dict):
        raise ValueError("face_runtime/config.json preview must be a JSON object")
    configured_preview_enabled = preview_config.get("enabled", True)
    if type(configured_preview_enabled) is not bool:
        raise ValueError(
            "face_runtime/config.json preview.enabled must be JSON true or false"
        )
    preview_enabled = configured_preview_enabled and not args.headless

    def publish_status(state: str, **fields: Any) -> None:
        publisher.publish_reliable(
            make_perception_event(
                "face",
                camera_id=camera_id,
                state=state,
                source="face",
                event_kind="runtime_status",
                runtime_status={
                    "state": state,
                    "model_backend": backend.backend_id,
                    "model": backend.model_name,
                    **fields,
                },
            )
        )

    try:
        backend.load()
    except ModelUnavailable as exc:
        publisher.start()
        publish_status(
            "model_unavailable",
            model_backend=backend.backend_id,
            model=backend.model_name,
            error=str(exc),
        )
        print(f"[FACE] {exc}", flush=True)
        publisher.close()
        raise SystemExit(2) from exc

    # Rebuild a missing/new index from the retained registration images.
    audit = library.audit(repair_orphans=False)
    if (
        not library.index_path.exists()
        or not audit.get("index_valid")
        or not audit.get("model_labels_match")
    ):
        sample_count = sum(int(item.get("actual_samples", 0)) for item in audit.get("people", []))
        if sample_count:
            try:
                result = library.train(backend.embed_crop, repair_orphans=True)
                print(
                    f"[FACE_DB] rebuilt {backend.embedding_model} index "
                    f"people={result['people']} samples={result['samples']} "
                    f"skipped={result['skipped']}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[FACE_DB] rebuild failed; recognition remains unavailable: {exc}", flush=True)

    publisher.start()
    if backend.fallback_reason:
        publish_status(
            "accelerator_fallback",
            model_backend=backend.backend_id,
            model=backend.model_name,
            accelerator=backend.accelerator,
            providers=backend.active_providers,
            reason=backend.fallback_reason,
        )
    subscriber.start()
    capture = open_camera(stream_url, width, height, fps)
    tracker_manager = FaceTrackManager(tracking_config)
    gesture_engine: GestureEngine | None = None
    if bool(gesture_config.get("enabled", True)) and not args.disable_gesture:
        gesture_model_path = resolve_gesture_model_path(gesture_config)
        try:
            gesture_engine = GestureEngine(
                gesture_model_path,
                int(gesture_config.get("smoothing_window", 5)),
                float(gesture_config.get("min_hand_detection_confidence", 0.5)),
                float(gesture_config.get("min_hand_presence_confidence", 0.5)),
                float(gesture_config.get("min_tracking_confidence", 0.5)),
                int(gesture_config.get("num_hands", 2)),
            )
        except Exception as exc:
            capture.release()
            subscriber.close()
            publisher.close()
            raise RuntimeError(f"MediaPipe gesture runtime failed to initialize: {exc}") from exc
    single_finger_detector = SingleFingerCommandDetector(single_finger_config)
    gesture_lifecycle = GestureCommandLifecycle(
        float(single_finger_config.get("heartbeat_interval_s", 0.5)),
        float(single_finger_config.get("neutral_rearm_s", 0.25)),
    )
    current_gesture = empty_gesture()
    gesture_request_id: Any = None
    registration: Optional[RegistrationSession] = None
    registration_request_id: Any = None
    target_mode = "idle"
    target_name: Optional[str] = None
    target_track_id: Optional[int] = None
    active_request_id: Any = None
    identification_requested = False
    identification_reference: str | None = None
    current_identification_reference = False
    pointing_mode = False
    pointing_config = gesture_config.get("pointing", {})
    pointing_confirmation = PointingConfirmation(
        int(pointing_config.get("confirm_frames", 3)),
        float(pointing_config.get("min_ray_score", 0.42)),
        float(pointing_config.get("min_score_margin", 0.08)),
    )
    tracking_gate = TrackingPriorityGate()
    if args.register:
        registration = RegistrationSession(library, args.register, args.samples or int(registration_config.get("samples", 18)), float(registration_config.get("sample_gap_s", 0.3)), int(registration_config.get("min_face_width", 90)), float(registration_config.get("min_blur", 45.0)))
    preview = StreamPreview(cv2, "Standalone Face Runtime", preview_enabled, width, height, 20, 40)
    frame_index = 0
    last_log_at = time.monotonic()
    last_wait_log = 0.0
    stream_online = False
    recognition_interval = max(1, int(recognition_config.get("interval_frames", 3)))
    log_interval = max(1.0, float(config.get("output", {}).get("log_interval_s", 5.0)))
    perf_window_started = last_log_at
    perf_frames = 0
    perf_gesture_calls = 0
    perf_face_ms = 0.0
    perf_face_max_ms = 0.0
    perf_gesture_ms = 0.0
    perf_loop_ms = 0.0
    perf_loop_max_ms = 0.0
    avoidance = avoidance_root.get("face", {})
    avoidance_enabled = bool(avoidance.get("enabled", False))
    avoidance_threshold = safe_float(avoidance.get("area_ratio_threshold", 0.45), 0.45)

    def people_snapshot() -> list[dict[str, Any]]:
        return [{"id": int(item["id"]), "name": str(item["name"]), "samples": int(item["actual_samples"])} for item in library.audit(False).get("people", [])]

    def publish_management(action: str, state: str, request_id: Any, **fields: Any) -> None:
        publisher.publish_reliable(
            make_perception_event(
                "face",
                camera_id=camera_id,
                state=state,
                source="face",
                event_kind="management",
                management={
                    "action": action,
                    "state": state,
                    "request_id": request_id,
                    **fields,
                },
            )
        )

    def process_commands() -> None:
        nonlocal registration, registration_request_id, target_mode, target_name, target_track_id
        nonlocal active_request_id, identification_requested, identification_reference
        nonlocal current_identification_reference
        nonlocal pointing_mode
        nonlocal gesture_request_id
        while True:
            try:
                command = command_queue.get_nowait()
            except queue.Empty:
                return
            action = str(command.get("action") or "").strip().lower()
            request_id = command.get("request_id") or command.get("command_id")
            if action == "clear_tracking":
                target_mode, target_name, target_track_id = "idle", None, None
                active_request_id, gesture_request_id = request_id, None
                identification_requested, identification_reference = False, None
                current_identification_reference = False
                pointing_mode = False
                pointing_confirmation.reset()
                held_before_clear = single_finger_detector.held_pose
                gesture_lifecycle.block_if_held(
                    held_before_clear,
                    bool(single_finger_detector.last_result.get("valid")),
                )
                single_finger_detector.reset_confirmation()
                tracking_gate.clear(command)
                publish_management(action, "completed", request_id, mode="idle")
            elif action in {"track_face", "track_object", "track_gesture", "track_visual"}:
                acquired, priority_fields = tracking_gate.try_acquire(command)
                if not acquired:
                    publish_management(action, "rejected", request_id, **priority_fields)
                    continue

                if action not in {"track_face", "track_visual"}:
                    # This command does not select a face target.  Keep the
                    # shared priority gate synchronized and retain the request
                    # id only when this camera's parallel gesture signal owns it.
                    target_mode, target_name, target_track_id = "idle", None, None
                    active_request_id, pointing_mode = request_id, False
                    identification_requested, identification_reference = False, None
                    current_identification_reference = False
                    pointing_confirmation.reset()
                    gesture_request_id = gesture_request_id_for_action(
                        action,
                        request_id,
                    )
                    publish_management(
                        action,
                        "completed",
                        request_id,
                        mode="standby",
                        routed_to=command.get("target"),
                        **priority_fields,
                    )
                    continue

                name = str(command.get("name") or command.get("target_name") or command.get("query") or "").strip() or None
                registered_names = set(library.person_names())
                if action == "track_visual" and (not name or name not in registered_names):
                    target_mode, target_name, target_track_id = "idle", None, None
                    active_request_id, gesture_request_id = request_id, None
                    identification_requested, identification_reference = False, None
                    current_identification_reference = False
                    pointing_mode = False
                    pointing_confirmation.reset()
                    publish_management(
                        action,
                        "ignored",
                        request_id,
                        name=name,
                        reason="not a registered face",
                        **priority_fields,
                    )
                    continue
                if action == "track_face" and name and name not in registered_names:
                    target_mode, target_name, target_track_id = "idle", None, None
                    active_request_id, gesture_request_id = request_id, None
                    identification_requested, identification_reference = False, None
                    current_identification_reference = False
                    pointing_mode = False
                    pointing_confirmation.reset()
                    publish_management(
                        action,
                        "failed",
                        request_id,
                        name=name,
                        reason="unknown person",
                        **priority_fields,
                    )
                    continue

                try:
                    incoming_track_id = int(command["track_id"]) if command.get("track_id") is not None else None
                except (TypeError, ValueError):
                    target_mode, target_name, target_track_id = "idle", None, None
                    active_request_id, gesture_request_id = request_id, None
                    identification_requested, identification_reference = False, None
                    current_identification_reference = False
                    pointing_mode = False
                    pointing_confirmation.reset()
                    publish_management(action, "failed", request_id, reason="invalid track_id")
                    continue

                target_name = name
                target_track_id = incoming_track_id
                target_mode = "named" if target_name else "auto"
                active_request_id = request_id
                gesture_request_id = gesture_request_id_for_action(action, request_id)
                command_intent = str(command.get("intent") or "").strip().lower()
                command_reference = str(
                    command.get("reference") or "scene"
                ).strip().lower()
                identification_requested = command_intent == "identify_face"
                identification_reference = (
                    command_reference if identification_requested else None
                )
                current_identification_reference = bool(
                    identification_requested
                    and command_reference == "current"
                    and incoming_track_id is None
                )
                pointing_mode = bool(
                    command.get("gesture_required")
                    or command_intent == "point_to_face"
                    or (
                        identification_requested
                        and command_reference == "pointing"
                    )
                )
                pointing_confirmation.reset()
                publish_management(
                    action,
                    "completed",
                    request_id,
                    mode=target_mode,
                    target_name=target_name,
                    track_id=target_track_id,
                    **priority_fields,
                )
            elif action == "register_face":
                name = str(command.get("name") or "").strip()
                if not name:
                    publish_management("register_face", "failed", request_id, error="name is required")
                    continue
                if registration is not None:
                    cancelled = registration.cancel()
                    publish_management("register_face", "cancelled", registration_request_id, name=registration.name, **cancelled)
                try:
                    registration = RegistrationSession(library, name, int(command.get("samples") or args.samples or registration_config.get("samples", 18)), float(registration_config.get("sample_gap_s", 0.3)), int(registration_config.get("min_face_width", 90)), float(registration_config.get("min_blur", 45.0)), command.get("track_id"))
                    registration_request_id = request_id
                    publish_management("register_face", "started", request_id, name=name, target_samples=registration.target_samples, track_id=registration.track_id)
                except Exception as exc:
                    registration = None
                    publish_management("register_face", "failed", request_id, name=name, error=str(exc))
            elif action == "cancel_register_face":
                if registration is None:
                    publish_management(action, "ignored", request_id, reason="no active registration")
                    continue
                name = registration.name
                result = registration.cancel()
                registration = None
                registration_request_id = None
                publish_management(action, "completed", request_id, name=name, **result)
            elif action == "delete_face":
                name = str(command.get("name") or "").strip()
                if not name:
                    publish_management("delete_face", "failed", request_id, error="name is required")
                    continue
                try:
                    result = library.delete_person(name, backend.embed_crop)
                    publish_management("delete_face", "completed" if result.get("deleted") else "not_found", request_id, **result, people=people_snapshot())
                except Exception as exc:
                    publish_management("delete_face", "failed", request_id, name=name, error=str(exc))
            elif action == "train_face":
                try:
                    result = library.train(backend.embed_crop, repair_orphans=True)
                    publish_management("train_face", "completed", request_id, **result, people=people_snapshot())
                except Exception as exc:
                    publish_management("train_face", "failed", request_id, error=str(exc))
            elif action in {"reload_face", "refresh_face"}:
                try:
                    result = library.refresh_index(force=True)
                    reset_tracks = 0
                    for track in tracker_manager.tracks.values():
                        track.identity_name = None
                        track.identity_candidate = None
                        track.identity_score = None
                        track.identity_margin = None
                        track.identity_votes = 0
                        track.identity_history.clear()
                        track.last_recognition_frame = -1
                        reset_tracks += 1
                    result["identity_tracks_reset"] = reset_tracks
                    publish_management(
                        action,
                        "completed" if result.get("available") else "failed",
                        request_id,
                        **result,
                    )
                except Exception as exc:
                    publish_management(action, "failed", request_id, error=str(exc))
            elif action == "audit_face":
                publish_management("audit_face", "completed", request_id, audit=library.audit(False), people=people_snapshot())
            elif action:
                publish_management(action, "ignored", request_id, reason="unsupported face command")

    print_audit(library.audit(False))
    print(
        f"[FACE] source={stream_url} backend={backend.backend_id} "
        f"model={backend.model_name} detector={backend.detector_name} "
        f"recognition={backend.recognition_name}"
    )
    print(f"[ROOM_CMD] enabled={subscriber.enabled} url={command_url}")
    print(f"[ROOM_WS] enabled={publisher.enabled} url={output_url}")
    print("[FACE] keys: R=register T=train A=audit Q/ESC=exit")
    publish_status(
        "waiting_for_stream",
        stream=stream_url,
        model_backend=backend.backend_id,
        model=backend.model_name,
    )

    try:
        while True:
            process_commands()
            ok, frame = capture.read()
            if not ok or frame is None:
                if stream_online:
                    preview.hide()
                    publish_status("stream_offline", stream=stream_url)
                if time.monotonic() - last_wait_log >= 5.0:
                    print(f"[FACE] waiting for stream source={stream_url}", flush=True)
                    last_wait_log = time.monotonic()
                stream_online = False
                time.sleep(0.05)
                continue
            frame_received_at_ms = (
                capture.last_frame_received_at_ms or int(time.time() * 1000)
            )
            if not stream_online:
                stream_online = True
                publish_status("stream_online", stream=stream_url)
            frame_process_started = time.perf_counter()
            frame_index += 1
            frame_h, frame_w = frame.shape[:2]
            # Tracking, loss/reacquisition, gesture heartbeats, and
            # registration sampling are process-local durations.  A wall
            # clock adjustment must not extend or prematurely expire them.
            now = time.monotonic()
            gesture_updated = False
            if gesture_engine and should_run_gesture_inference(
                frame_index,
                int(gesture_config.get("interval", 2)),
                pointing_mode or current_identification_reference,
            ):
                gesture_started = time.perf_counter()
                try:
                    current_gesture = gesture_engine.infer(frame)
                except Exception as exc:
                    print(f"[FACE_GESTURE] inference_error={exc}", flush=True)
                    current_gesture = empty_gesture()
                perf_gesture_ms += (time.perf_counter() - gesture_started) * 1000.0
                perf_gesture_calls += 1
                gesture_updated = True
            if gesture_updated:
                single_finger_detector.update(
                    current_gesture,
                    now=now,
                    frame_size=(frame_w, frame_h),
                )
            gesture_metrics = hand_size_metrics(
                current_gesture.get("landmarks", []),
                single_finger_detector.active_finger,
                (frame_w, frame_h),
            )
            current_gesture.update(gesture_metrics)
            index_pointing_active = is_confirmed_index_pointing(
                single_finger_detector.active,
                single_finger_detector.active_finger,
            )
            pointing_ray = (
                compute_pointing_ray(current_gesture, (frame_w, frame_h))
                if index_pointing_active
                else None
            )
            face_inference_started = time.perf_counter()
            try:
                observations = [item for item in (observation_from_face(face) for face in backend.detect(frame)) if item is not None]
            except Exception as exc:
                if backend.fallback_to_cpu(exc):
                    publish_status(
                        "accelerator_fallback",
                        model_backend=backend.backend_id,
                        model=backend.model_name,
                        accelerator=backend.accelerator,
                        providers=backend.active_providers,
                        reason=backend.fallback_reason,
                    )
                    try:
                        observations = [item for item in (observation_from_face(face) for face in backend.detect(frame)) if item is not None]
                    except Exception as fallback_exc:
                        print(f"[FACE] inference_error={fallback_exc}", flush=True)
                        observations = []
                else:
                    print(f"[FACE] inference_error={exc}", flush=True)
                    observations = []
            face_inference_ms = (time.perf_counter() - face_inference_started) * 1000.0
            perf_face_ms += face_inference_ms
            perf_face_max_ms = max(perf_face_max_ms, face_inference_ms)
            tracks = tracker_manager.update(observations, frame_index, now, frame_w, frame_h)
            for track in tracks:
                if track.state != "tracked" or track.embedding is None:
                    continue
                if track.last_recognition_frame >= 0 and frame_index - track.last_recognition_frame < recognition_interval:
                    continue
                track.last_recognition_frame = frame_index
                support_threshold = recognition_config.get("support_threshold")
                update_identity(
                    track,
                    library.match(
                        track.embedding,
                        threshold=float(
                            recognition_config.get(
                                "similarity_threshold",
                                0.42,
                            )
                        ),
                        margin=float(recognition_config.get("min_margin", 0.04)),
                        support_threshold=(
                            float(support_threshold)
                            if support_threshold is not None
                            else None
                        ),
                        min_support=int(
                            recognition_config.get("min_support", 1)
                        ),
                        top_samples=int(
                            recognition_config.get("top_samples", 3)
                        ),
                    ),
                    recognition_config,
                )

            selected = choose_target(tracks, target_mode, target_name, target_track_id)
            implicit_pointing = bool(
                current_identification_reference and index_pointing_active
            )
            effective_pointing_mode = bool(pointing_mode or implicit_pointing)
            pointing_candidate: FaceTrack | None = None
            pointing_scores: dict[int, float] = {}
            pointing_hits: dict[int, dict[str, Any]] = {}
            ranked_pointing: list[tuple[int, float]] = []
            if effective_pointing_mode:
                if pointing_ray is not None:
                    for track in tracks:
                        if track.state != "tracked":
                            continue
                        hit = ray_target_intersection(
                            pointing_ray,
                            {"bbox": track.bbox, "track_id": track.track_id},
                            (frame_w, frame_h),
                        )
                        if hit is None:
                            continue
                        score = ray_box_score(pointing_ray, track.bbox, (frame_w, frame_h))
                        pointing_scores[track.track_id] = score
                        pointing_hits[track.track_id] = hit
                        ranked_pointing.append((track.track_id, score))
                    ranked_pointing.sort(key=lambda item: item[1], reverse=True)
                    if pointing_confirmation.update_ranked(ranked_pointing):
                        pointing_candidate = next(
                            (
                                track
                                for track in tracks
                                if track.track_id == pointing_confirmation.candidate_id
                            ),
                            None,
                        )
                else:
                    pointing_confirmation.reset("waiting_for_point")
                selected = pointing_candidate
            else:
                pointing_confirmation.reset()

            if current_identification_reference:
                (
                    selected,
                    identification_state,
                    identification_reason,
                    current_reference_confirmed,
                ) = resolve_current_face_reference(
                    tracks,
                    selected,
                    pointing_candidate=pointing_candidate,
                    implicit_pointing=implicit_pointing,
                    pointing_status=pointing_confirmation.status,
                )
            elif identification_requested and identification_reference == "pointing":
                selected = pointing_candidate
                if pointing_candidate is None:
                    identification_state = "ambiguous"
                    identification_reason = (
                        "pointing_candidates_too_close"
                        if pointing_confirmation.status == "ambiguous"
                        else "pointing_target_not_confirmed"
                    )
                    current_reference_confirmed = False
                elif pointing_candidate.identity_name:
                    identification_state = "identified"
                    identification_reason = "pointing_reference_confirmed"
                    current_reference_confirmed = True
                else:
                    identification_state = "unknown"
                    identification_reason = "identity_unconfirmed"
                    current_reference_confirmed = False
            else:
                identification_state = "not_requested"
                identification_reason = None
                current_reference_confirmed = False

            if selected is not None and target_track_id is None and target_mode == "named":
                target_track_id = selected.track_id

            clipped_pointing_ray = (
                clip_pointing_ray(
                    pointing_ray,
                    {
                        "bbox": pointing_candidate.bbox,
                        "track_id": pointing_candidate.track_id,
                    },
                    (frame_w, frame_h),
                )
                if pointing_candidate is not None
                else pointing_ray
            )
            pointing_ray = clipped_pointing_ray

            # Lost tracks remain private to FaceTrackManager for short-term
            # re-association.  Publishing them would let the arbiter act on a
            # stale coordinate until TTL expiry.
            track_items = published_track_payloads(tracks, frame_w, frame_h, ttl_ms)
            selected_payload = track_payload(selected, frame_w, frame_h, ttl_ms) if selected is not None else {
                "state": (
                    identification_state
                    if identification_requested
                    else (
                        "ambiguous"
                        if effective_pointing_mode
                        and pointing_confirmation.status == "ambiguous"
                        else ("lost" if target_mode == "named" else "none")
                    )
                ),
                "track_id": target_track_id,
                "target_name": target_name,
                "request_id": active_request_id,
                "ttl_ms": ttl_ms,
            }
            selected_payload["mode"] = target_mode
            selected_payload["target_name"] = target_name
            selected_payload["identification_reference_confirmed"] = current_reference_confirmed
            if identification_requested:
                selected_payload["identification"] = {
                    "state": identification_state,
                    "reason": identification_reason,
                    "reference": (
                        "pointing"
                        if implicit_pointing or identification_reference == "pointing"
                        else "current"
                    ),
                    "track_id": selected.track_id if selected is not None else None,
                    "name": selected.identity_name if selected is not None else None,
                }
            if selected is not None:
                selected_payload.update(
                    {
                        "request_id": active_request_id,
                        "pointing_confirmed": bool(
                            effective_pointing_mode
                            and pointing_candidate is not None
                            and selected.track_id == pointing_candidate.track_id
                        ),
                        "ray_score": round(pointing_scores.get(selected.track_id, 0.0), 4),
                    }
                )
                if isinstance((pointing_ray or {}).get("end_norm"), dict):
                    selected_payload["pointing_endpoint_norm"] = dict(
                        pointing_ray["end_norm"]
                    )

            gesture_suppressed_by_pointing = bool(
                should_suppress_gesture_command(
                    effective_pointing_mode,
                    single_finger_detector.active,
                )
            )
            gesture_step = gesture_lifecycle.step(
                now=now,
                gesture_updated=gesture_updated,
                detector_active=single_finger_detector.command_active,
                detector_valid=single_finger_detector.held_pose,
                active_finger=single_finger_detector.active_finger,
                suppressed_by_pointing=gesture_suppressed_by_pointing,
                held_pose=single_finger_detector.held_pose,
                neutral_detected=not single_finger_detector.held_pose,
            )
            gesture_state = gesture_step.state or (
                "active" if single_finger_detector.command_active else "idle"
            )
            gesture_due = gesture_step.due
            gesture_finger = gesture_step.finger or single_finger_detector.active_finger
            gesture_actionable = gesture_step.actionable
            gesture_tip_norm = finger_tip_norm(current_gesture, gesture_finger)
            gesture_event = {
                "detected": bool(current_gesture.get("landmarks")),
                "state": gesture_state,
                "name": current_gesture.get("name", "no_hand"),
                "score": round(float(current_gesture.get("score") or 0.0), 4),
                "finger": gesture_finger,
                "handedness": current_gesture.get("handedness", "unknown"),
                "handedness_score": current_gesture.get("handedness_score", 0.0),
                "command": single_finger_detector.command,
                "actionable": gesture_actionable,
                "suppressed_by_pointing": gesture_suppressed_by_pointing,
                "blocked_until_release": gesture_step.blocked_until_release,
                "pointing_pose_valid": pointing_ray is not None,
                "ray": pointing_ray if gesture_state != "stop" else None,
                "tip_norm": gesture_tip_norm if gesture_state != "stop" else None,
                "gesture_instance_id": gesture_step.gesture_instance_id,
                "phase_seq": gesture_step.phase_seq,
                **gesture_metrics,
            }
            if gesture_due:
                hand_bbox = hand_bbox_norm(current_gesture.get("landmarks", []))
                gesture_target = None
                if gesture_state != "stop" and hand_bbox is not None:
                    gesture_target = {
                        "track_id": f"hand:{camera_id}:{current_gesture.get('handedness', 'unknown')}",
                        "label": single_finger_detector.command,
                        "command": single_finger_detector.command,
                        "finger": gesture_finger,
                        "confidence": round(single_finger_detector.active_score, 4),
                        "state": gesture_state,
                        "request_id": gesture_request_id or gesture_step.gesture_instance_id,
                        "gesture_instance_id": gesture_step.gesture_instance_id,
                        "phase_seq": gesture_step.phase_seq,
                        "tip_norm": gesture_tip_norm,
                        "ray": pointing_ray,
                        "bbox_norm": hand_bbox,
                        **gesture_metrics,
                    }
                publisher.publish_perception(
                    make_perception_event(
                        "gesture",
                        camera_id=camera_id,
                        frame_id=frame_index,
                        tracks=[gesture_target] if gesture_target is not None else [],
                        target=gesture_target,
                        state=gesture_state,
                        source="gesture",
                        request_id=gesture_request_id,
                        gesture=gesture_event,
                    ),
                    reliable=True,
                )

            pointing_candidate_items = []
            for candidate_id, candidate_score in ranked_pointing[:5]:
                candidate_track = next(
                    (track for track in tracks if track.track_id == candidate_id),
                    None,
                )
                hit = pointing_hits.get(candidate_id, {})
                pointing_candidate_items.append(
                    {
                        "track_id": candidate_id,
                        "name": (
                            candidate_track.identity_name
                            if candidate_track is not None
                            else None
                        ),
                        "ray_score": round(candidate_score, 4),
                        "hit": True,
                        "hit_source": hit.get("source"),
                        "hit_distance_norm": hit.get("distance_norm"),
                    }
                )
            score_margin = (
                round(ranked_pointing[0][1] - ranked_pointing[1][1], 4)
                if len(ranked_pointing) > 1
                else None
            )
            pointing_event = {
                "requested": pointing_mode,
                "implicit_reference": implicit_pointing,
                "active": effective_pointing_mode,
                "state": pointing_confirmation.status,
                "confirmed": pointing_candidate is not None,
                "confirm_frames": pointing_confirmation.confirm_frames,
                "required_frames": pointing_confirmation.required_frames,
                "min_ray_score": pointing_confirmation.min_score,
                "min_score_margin": pointing_confirmation.min_score_margin,
                "score_margin": score_margin,
                "pose_valid": pointing_ray is not None,
                "ray": pointing_ray,
                "track_id": pointing_candidate.track_id if pointing_candidate is not None else None,
                "ray_score": round(pointing_scores.get(pointing_candidate.track_id, 0.0), 4) if pointing_candidate is not None else 0.0,
                "candidates": pointing_candidate_items,
            }
            perception_state = (
                "tracking"
                if selected is not None
                else (
                    identification_state
                    if identification_requested
                    else (
                        "ambiguous"
                        if effective_pointing_mode
                        and pointing_confirmation.status == "ambiguous"
                        else (
                            "waiting_for_point"
                            if effective_pointing_mode
                            else ("searching" if target_mode == "named" else "idle")
                        )
                    )
                )
            )
            event_timestamp_ms = int(time.time() * 1000)
            payload = make_perception_event(
                "face",
                camera_id=camera_id,
                frame_id=frame_index,
                tracks=track_items,
                target=selected_payload,
                state=perception_state,
                source="face",
                # Room/protocol timestamps are Unix epoch milliseconds.
                # ``now`` above is monotonic and remains internal to tracking
                # deadlines, so do not expose it as a wall-clock timestamp.
                timestamp_ms=event_timestamp_ms,
                captured_at_ms=frame_received_at_ms,
                ttl_ms=ttl_ms,
                # Anchor freshness to frame arrival at this algorithm host so
                # a slow inference result cannot extend its own control life.
                expires_at_ms=frame_received_at_ms + ttl_ms,
                detected=bool(track_items),
                gesture=gesture_event,
                pointing=pointing_event,
            )
            if identification_requested:
                payload["identification"] = {
                    "state": identification_state,
                    "reason": identification_reason,
                    "reference": (
                        "pointing"
                        if implicit_pointing or identification_reference == "pointing"
                        else "current"
                    ),
                    "track_id": selected.track_id if selected is not None else None,
                    "name": selected.identity_name if selected is not None else None,
                    "request_id": active_request_id,
                }
            largest_face_payload = max(
                track_items,
                key=lambda item: safe_float(item.get("bbox", {}).get("area_ratio")),
                default=None,
            )
            current_area_ratio = safe_float((largest_face_payload or {}).get("bbox", {}).get("area_ratio"))
            payload["avoidance"] = {
                "detected": bool(avoidance_enabled and current_area_ratio >= avoidance_threshold),
                "source": "face",
                "current_area_ratio": current_area_ratio,
                "threshold": avoidance_threshold,
                "bbox": (largest_face_payload or {}).get("bbox") if avoidance_enabled and current_area_ratio >= avoidance_threshold else None,
            }
            publisher.publish_perception(payload)

            # Registration follows a requested track when supplied, otherwise
            # the currently selected/strongest face.  The lock prevents another
            # face entering the frame from contaminating a person's samples.
            if registration is not None:
                registration_track = next((item for item in tracks if item.state == "tracked" and registration.track_id is not None and item.track_id == registration.track_id), None)
                if registration.track_id is None:
                    registration_track = selected or choose_target(tracks, "auto", None, None)
                if registration_track is not None:
                    if registration.track_id is None:
                        # Lock the first accepted track for the whole session;
                        # another face entering later cannot contaminate it.
                        registration.track_id = registration_track.track_id
                    crop = backend.aligned_crop(frame, registration_track.raw)
                    saved, reason = registration.try_capture(crop, int(registration_track.bbox[2] - registration_track.bbox[0]), variance_of_laplacian(crop), now)
                    if saved:
                        publish_management("register_face", "progress", registration_request_id, name=registration.name, saved=registration.saved, target_samples=registration.target_samples, track_id=registration.track_id or registration_track.track_id)
                    if registration.complete:
                        finished_name, finished_request = registration.name, registration_request_id
                        try:
                            result = registration.finalize(backend.embed_crop)
                            registration = None
                            registration_request_id = None
                            publish_management("register_face", "completed", finished_request, name=finished_name, people_count=result["people"], samples=result["samples"], people=people_snapshot())
                        except Exception as exc:
                            registration = None
                            registration_request_id = None
                            publish_management("register_face", "failed", finished_request, name=finished_name, error=str(exc))

            # Headless mode skips all drawing work, including expensive PIL
            # color conversion for Chinese labels.  Published data is built
            # above and is therefore identical with or without a preview.
            if preview.enabled:
                for track in tracks:
                    if track.state != "tracked":
                        continue
                    box = pixel_bbox(track.bbox, frame_w, frame_h)
                    is_selected = bool(selected and selected.track_id == track.track_id)
                    is_pointing_target = bool(
                        pointing_candidate
                        and pointing_candidate.track_id == track.track_id
                    )
                    selected_color = (0, 220, 255) if is_selected else (40, 220, 80)
                    cv2.rectangle(frame, (box["x1"], box["y1"]), (box["x2"], box["y2"]), selected_color, 3 if is_selected else 2)
                    name = track.identity_name or (f"?/{track.identity_candidate}" if track.identity_candidate else "unknown")
                    point_text = " POINT" if is_pointing_target else ""
                    frame = draw_text(frame, f"id={track.track_id} {name} {track.detection_confidence:.2f}{point_text}", (box["x1"], max(22, box["y1"] - 8)), selected_color)
                if registration is not None:
                    frame = draw_text(frame, f"register={registration.name} {registration.saved}/{registration.target_samples}", (10, 28), (0, 220, 255))
                render_hand_debug(
                    cv2,
                    frame,
                    current_gesture,
                    pointing_ray,
                    text=f"gesture={current_gesture.get('name', 'no_hand')} score={float(current_gesture.get('score') or 0.0):.2f}",
                )
            key = preview.show(frame)
            loop_ms = (time.perf_counter() - frame_process_started) * 1000.0
            perf_frames += 1
            perf_loop_ms += loop_ms
            perf_loop_max_ms = max(perf_loop_max_ms, loop_ms)
            metrics_now = time.monotonic()
            if metrics_now - last_log_at >= log_interval:
                elapsed = max(0.001, metrics_now - perf_window_started)
                source_metrics = capture.metrics_snapshot()
                performance = {
                    "model_backend": backend.backend_id,
                    "accelerator": backend.accelerator,
                    "providers": backend.active_providers,
                    "processed_fps": round(perf_frames / elapsed, 2),
                    "face_infer_avg_ms": round(perf_face_ms / max(1, perf_frames), 2),
                    "face_infer_max_ms": round(perf_face_max_ms, 2),
                    "gesture_infer_avg_ms": round(perf_gesture_ms / max(1, perf_gesture_calls), 2),
                    "loop_avg_ms": round(perf_loop_ms / max(1, perf_frames), 2),
                    "loop_max_ms": round(perf_loop_max_ms, 2),
                    "host_output_age_ms": max(0, int(time.time() * 1000) - frame_received_at_ms),
                    "source_fps": round(float(source_metrics["source_fps"]), 2),
                    "dropped_stale": int(source_metrics["consumer_dropped_frames"]),
                    "preview": preview.enabled,
                }
                print(f"[FACE_PERF] {json.dumps(performance, ensure_ascii=True)}", flush=True)
                last_log_at = metrics_now
                perf_window_started = metrics_now
                perf_frames = 0
                perf_gesture_calls = 0
                perf_face_ms = 0.0
                perf_face_max_ms = 0.0
                perf_gesture_ms = 0.0
                perf_loop_ms = 0.0
                perf_loop_max_ms = 0.0
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("a"), ord("A")):
                print_audit(library.audit(False))
            elif key in (ord("t"), ord("T")):
                try:
                    result = library.train(backend.embed_crop, repair_orphans=True)
                    print(
                        f"[TRAIN] model={backend.embedding_model} "
                        f"people={result['people']} samples={result['samples']} "
                        f"skipped={result['skipped']}"
                    )
                except Exception as exc:
                    print(f"[TRAIN] failed: {exc}")
            elif key in (ord("r"), ord("R")):
                name = input("[REGISTER] enter name: ").strip()
                if name:
                    registration = RegistrationSession(library, name, args.samples or int(registration_config.get("samples", 18)), float(registration_config.get("sample_gap_s", 0.3)), int(registration_config.get("min_face_width", 90)), float(registration_config.get("min_blur", 45.0)))
                    registration_request_id = None
    finally:
        capture.release()
        subscriber.close()
        publisher.close()
        if gesture_engine is not None:
            gesture_engine.close()
        preview.close()


def run_self_test() -> None:
    """Dependency-free smoke checks used by CI and Windows setup scripts."""

    assert bbox_iou((0, 0, 10, 10), (5, 5, 15, 15)) > 0.0
    assert normalized_bbox((0, 0, 50, 50), 100, 100)["x2"] == 0.5
    manager = FaceTrackManager({"max_missed_frames": 2})
    fake = FaceObservation((0, 0, 20, 20), 0.9, np.ones(4, dtype=np.float32) / 2.0, object())
    tracks = manager.update([fake], 1, time.monotonic(), 100, 100)
    assert tracks[0].track_id == 1
    tracks = manager.update([FaceObservation((1, 0, 21, 20), 0.9, fake.embedding, object())], 2, time.monotonic(), 100, 100)
    assert tracks[0].track_id == 1
    tracks = manager.update([], 3, time.monotonic(), 100, 100)
    assert tracks[0].state == "lost"
    assert published_track_payloads(tracks, 100, 100, 500) == []
    size = pixel_bbox((10, 20, 50, 80), 100, 100)
    assert size["area_ratio"] == 0.24
    assert size["width_ratio"] == 0.4
    assert size["height_ratio"] == 0.6
    payload = track_payload(tracks[0], 100, 100, 500)
    assert payload["area_ratio"] == payload["bbox"]["area_ratio"]
    assert payload["width_ratio"] == payload["bbox"]["width_ratio"]
    assert payload["height_ratio"] == payload["bbox"]["height_ratio"]
    gesture_config = default_gesture_config()
    assert resolve_gesture_model_path(gesture_config).is_file()

    gate = TrackingPriorityGate()
    accepted, _ = gate.try_acquire({"priority": 80, "request_id": "brain"})
    assert accepted
    accepted, rejection = gate.try_acquire({"priority": 70, "request_id": "asr"})
    assert not accepted and rejection["active_priority"] == 80
    accepted, _ = gate.try_acquire({"priority": 80, "request_id": "peer"})
    assert accepted and gate.request_id == "peer"
    accepted, _ = gate.try_acquire({"priority": 10, "request_id": "still-lower"})
    assert not accepted and gate.priority == 80
    gate.clear()
    accepted, _ = gate.try_acquire({"priority": 10, "request_id": "after-clear"})
    assert accepted and gate.priority == 10

    status = make_perception_event("face", event_kind="runtime_status", state="online")
    management = make_perception_event("face", event_kind="management", state="completed")
    assert status["event_kind"] == "runtime_status"
    assert management["event_kind"] == "management"
    print("[SELF_TEST] face geometry, live-track projection, command priority and protocol helpers passed")


if __name__ == "__main__":
    main()
