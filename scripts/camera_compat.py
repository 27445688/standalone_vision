"""Adaptive Windows camera opening with black-frame rejection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(slots=True)
class FrameQuality:
    mean: float
    std: float
    maximum: int
    bright_fraction: float

    @property
    def label(self) -> str:
        return (
            f"mean={self.mean:.2f} std={self.std:.2f} max={self.maximum} "
            f"bright={self.bright_fraction:.4f}"
        )


@dataclass(slots=True)
class CameraSelection:
    capture: Any
    first_frame: Any
    backend: str
    requested_fourcc: str
    actual_fourcc: str
    width: int
    height: int
    fps: float
    quality: FrameQuality


def frame_quality(frame: Any) -> FrameQuality:
    if frame is None or getattr(frame, "size", 0) <= 0:
        return FrameQuality(0.0, 0.0, 0, 0.0)
    return FrameQuality(
        float(frame.mean()),
        float(frame.std()),
        int(frame.max()),
        float((frame >= 16).mean()),
    )


def frame_is_usable(
    frame: Any,
    *,
    minimum_mean: float = 2.0,
    minimum_std: float = 1.0,
    minimum_maximum: int = 16,
    minimum_bright_fraction: float = 0.002,
) -> tuple[bool, FrameQuality]:
    """Reject only effectively black/blank frames, not ordinary dark scenes."""

    quality = frame_quality(frame)
    structured_low_light = bool(
        quality.std >= float(minimum_std)
        and quality.maximum >= int(minimum_maximum)
        and quality.bright_fraction >= float(minimum_bright_fraction)
    )
    usable = bool(quality.mean >= float(minimum_mean) or structured_low_light)
    return usable, quality


def _dedupe(values: Iterable[Any]) -> list[Any]:
    result: list[Any] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def backend_candidates(cv2: Any, requested: str) -> list[tuple[str, int]]:
    name = str(requested or "auto").strip().lower()
    available = {
        "dshow": ("dshow", int(getattr(cv2, "CAP_DSHOW", 700))),
        "msmf": ("msmf", int(getattr(cv2, "CAP_MSMF", 1400))),
        "any": ("any", int(getattr(cv2, "CAP_ANY", 0))),
    }
    if name != "auto":
        if name not in available:
            raise ValueError("camera backend must be auto, dshow, msmf, or any")
        return [available[name]]
    # DSHOW is normally the most predictable OpenCV backend. Some USB UVC
    # cameras only produce valid pixels through MSMF, so blank-frame rejection
    # must decide rather than a hard-coded backend.
    return _dedupe([available["dshow"], available["msmf"], available["any"]])


def fourcc_candidates(requested: str) -> list[str | None]:
    value = str(requested or "auto").strip().upper()
    if value in {"", "AUTO"}:
        return ["MJPG", None]
    if value in {"DEFAULT", "NONE"}:
        return [None]
    if len(value) != 4:
        raise ValueError("camera fourcc must be auto, default, or a four-character code")
    return [value]


def profile_candidates(width: int, height: int, fps: float) -> list[tuple[int, int, float]]:
    requested = (max(1, int(width)), max(1, int(height)), max(1.0, float(fps)))
    return _dedupe(
        [
            requested,
            (requested[0], requested[1], min(requested[2], 15.0)),
            (1280, 720, 30.0),
            (1280, 720, 15.0),
            (640, 480, 30.0),
            (640, 480, 15.0),
        ]
    )


def _fourcc_text(value: int) -> str:
    if value <= 0:
        return "default"
    text = "".join(chr((value >> (8 * index)) & 0xFF) for index in range(4))
    return text if all(32 <= ord(char) < 127 for char in text) else str(value)


def open_compatible_camera(
    cv2: Any,
    source: int | str,
    *,
    width: int,
    height: int,
    fps: float,
    backend: str = "auto",
    fourcc: str = "auto",
    warmup_frames: int = 12,
    minimum_mean: float = 2.0,
    minimum_std: float = 1.0,
    minimum_maximum: int = 16,
    minimum_bright_fraction: float = 0.002,
) -> CameraSelection:
    """Try backends/formats/profiles until a non-black frame is produced."""

    attempts: list[str] = []
    warmup = max(3, int(warmup_frames))
    for backend_name, backend_code in backend_candidates(cv2, backend):
        backend_open_failed = False
        for requested_fourcc in fourcc_candidates(fourcc):
            if backend_open_failed:
                break
            consecutive_no_read_profiles = 0
            for requested_width, requested_height, requested_fps in profile_candidates(
                width, height, fps
            ):
                capture = cv2.VideoCapture(source, backend_code)
                if not capture.isOpened():
                    capture.release()
                    attempts.append(
                        f"{backend_name}/{requested_fourcc or 'default'}/"
                        f"{requested_width}x{requested_height}:open_failed"
                    )
                    # Backend opening happens before profile properties are
                    # applied, so retrying every resolution cannot change it.
                    backend_open_failed = True
                    break
                if requested_fourcc is not None:
                    capture.set(
                        cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*requested_fourcc),
                    )
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, requested_width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_height)
                capture.set(cv2.CAP_PROP_FPS, requested_fps)
                if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                best_frame = None
                best_quality = FrameQuality(0.0, 0.0, 0, 0.0)
                valid_reads = 0
                for _ in range(warmup):
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        continue
                    valid_reads += 1
                    usable, quality = frame_is_usable(
                        frame,
                        minimum_mean=minimum_mean,
                        minimum_std=minimum_std,
                        minimum_maximum=minimum_maximum,
                        minimum_bright_fraction=minimum_bright_fraction,
                    )
                    if quality.mean + quality.std > best_quality.mean + best_quality.std:
                        best_frame, best_quality = frame, quality
                    if usable and valid_reads >= 3:
                        best_frame, best_quality = frame, quality
                        break

                actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                actual_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
                actual_fourcc = _fourcc_text(
                    int(capture.get(cv2.CAP_PROP_FOURCC) or 0)
                )
                if best_frame is not None:
                    usable, best_quality = frame_is_usable(
                        best_frame,
                        minimum_mean=minimum_mean,
                        minimum_std=minimum_std,
                        minimum_maximum=minimum_maximum,
                        minimum_bright_fraction=minimum_bright_fraction,
                    )
                    if usable:
                        return CameraSelection(
                            capture=capture,
                            first_frame=best_frame,
                            backend=backend_name,
                            requested_fourcc=requested_fourcc or "default",
                            actual_fourcc=actual_fourcc,
                            width=actual_width or int(best_frame.shape[1]),
                            height=actual_height or int(best_frame.shape[0]),
                            fps=actual_fps,
                            quality=best_quality,
                        )
                capture.release()
                reason = "read_failed" if valid_reads == 0 else f"blank({best_quality.label})"
                attempts.append(
                    f"{backend_name}/{requested_fourcc or 'default'}/"
                    f"{requested_width}x{requested_height}@{requested_fps:g}:{reason}"
                )
                if valid_reads == 0:
                    consecutive_no_read_profiles += 1
                    # A busy camera or unusable backend otherwise blocks for
                    # seconds on every possible resolution. Try one alternate
                    # profile, then move to the next format/backend.
                    if consecutive_no_read_profiles >= 2:
                        break
                else:
                    consecutive_no_read_profiles = 0

    detail = "; ".join(attempts[-12:])
    raise RuntimeError(
        "camera opened no usable non-black frame; it may be busy in another app "
        f"or require a different backend/profile. attempts={detail}"
    )
