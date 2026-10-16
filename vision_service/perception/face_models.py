"""Face detection/recognition backends: OpenCV YuNet+SFace (CPU) or InsightFace.

Ported from the v1 standalone Face runtime; the model code is unchanged.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from vision_service.config import PROJECT_ROOT
from vision_service.gallery.library import normalize_embedding

ROOT = PROJECT_ROOT


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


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
        self.model_root = Path(config.get("root", ROOT / "models" / "insightface"))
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
                        "python -m vision_service.ops.download_models and verify CUDA/cuDNN or model files."
                    )
                    raise ModelUnavailable(self.error) from cpu_exc
            else:
                self.app = None
                self.error = (
                    f"unable to load InsightFace {self.model_name} (SCRFD+ArcFace): {exc}. "
                    "Run python -m vision_service.ops.download_models or check model_root/network."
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
                "models/face/face_detection_yunet_2023mar.onnx",
            )
        )
        self.recognizer_path = self._model_path(
            config.get(
                "recognizer_model",
                "models/face/face_recognition_sface_2021dec.onnx",
            )
        )
        self.model_root = self.detector_path.parent
        self.score_threshold = float(config.get("score_threshold", 0.85))
        # YuNet runs on a copy no wider than this; boxes and landmarks are scaled back and the
        # SFace embedding is still taken from the full-resolution image (0 = never downscale).
        self.detect_max_width = max(0, int(config.get("detect_max_width", 0)))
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
        scale, image = 1.0, frame
        if self.detect_max_width and frame_w > self.detect_max_width:
            scale = frame_w / self.detect_max_width
            image = cv2.resize(frame, (self.detect_max_width, max(1, round(frame_h / scale))),
                               interpolation=cv2.INTER_AREA)
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.detector.detect(image)
        if faces is None:
            return []
        rows = np.asarray(faces, dtype=np.float32)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        if scale != 1.0:
            rows = rows.copy()
            rows[:, :14] *= scale  # box (x, y, w, h) and five landmarks back to full-frame pixels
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


def build_face_backend(
    backend: str,
    opencv_sface: dict[str, Any],
    insightface: dict[str, Any],
) -> InsightFaceBackend | OpenCVSFaceBackend:
    if backend not in SUPPORTED_FACE_BACKENDS:
        raise ValueError(f"face backend must be one of {sorted(SUPPORTED_FACE_BACKENDS)}: {backend!r}")
    if backend == "opencv_sface":
        return OpenCVSFaceBackend(dict(opencv_sface))
    return InsightFaceBackend(dict(insightface))
