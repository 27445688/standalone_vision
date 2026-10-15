"""Native DirectShow MJPEG capture through FFmpeg.

The camera's JPEG packets are read without BGR conversion or JPEG re-encoding.
This is required for high-bandwidth modes such as 2560x1440@30 and 4K@30,
where an accidental YUY2 negotiation can reduce the device to 1-5 FPS.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import shutil
import subprocess
import threading
import time


DEVICE_PATTERN = re.compile(r'"(?P<name>.+?)"\s+\(video\)')
MJPEG_MODE_PATTERN = re.compile(
    r"vcodec=mjpeg\s+min\s+s=(?P<width>\d+)x(?P<height>\d+)\s+fps=(?P<fps>[\d.]+)"
    r"(?:\s+max\s+s=(?P<max_width>\d+)x(?P<max_height>\d+)\s+fps=(?P<max_fps>[\d.]+))?",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class MJPEGMode:
    width: int
    height: int
    fps: float


class JPEGStreamParser:
    """Incrementally split a concatenated MJPEG byte stream."""

    def __init__(self, maximum_buffer: int = 32 * 1024 * 1024) -> None:
        self.buffer = bytearray()
        self.maximum_buffer = max(1024 * 1024, int(maximum_buffer))

    def feed(self, chunk: bytes) -> list[bytes]:
        if chunk:
            self.buffer.extend(chunk)
        frames: list[bytes] = []
        while True:
            start = self.buffer.find(b"\xff\xd8")
            if start < 0:
                if len(self.buffer) > 1:
                    del self.buffer[:-1]
                break
            if start:
                del self.buffer[:start]
            end = self.buffer.find(b"\xff\xd9", 2)
            if end < 0:
                break
            end += 2
            frames.append(bytes(self.buffer[:end]))
            del self.buffer[:end]
        if len(self.buffer) > self.maximum_buffer:
            # Preserve a possible SOI tail while preventing unbounded growth
            # when FFmpeg outputs a malformed stream.
            start = self.buffer.rfind(b"\xff\xd8")
            self.buffer = self.buffer[start:] if start >= 0 else bytearray()
        return frames


def resolve_ffmpeg(value: str) -> str:
    configured = str(value or "ffmpeg").strip()
    resolved = shutil.which(configured)
    if resolved:
        return resolved
    raise FileNotFoundError(f"FFmpeg executable not found: {configured!r}")


def _run_text(command: list[str], timeout: float = 10.0) -> str:
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    return completed.stdout or ""


def list_dshow_video_devices(ffmpeg: str) -> list[str]:
    output = _run_text(
        [ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    )
    devices: list[str] = []
    for line in output.splitlines():
        match = DEVICE_PATTERN.search(line)
        if match:
            name = match.group("name").strip()
            if name and name not in devices:
                devices.append(name)
    return devices


def resolve_device_name(ffmpeg: str, camera_name: str, camera_index: int) -> str:
    explicit = str(camera_name or "").strip()
    if explicit:
        return explicit
    devices = list_dshow_video_devices(ffmpeg)
    index = int(camera_index)
    if index < 0 or index >= len(devices):
        raise RuntimeError(
            f"camera index {index} is unavailable; FFmpeg devices={devices}"
        )
    return devices[index]


def list_mjpeg_modes(ffmpeg: str, device_name: str) -> list[MJPEGMode]:
    output = _run_text(
        [
            ffmpeg,
            "-hide_banner",
            "-f",
            "dshow",
            "-list_options",
            "true",
            "-i",
            f"video={device_name}",
        ]
    )
    modes: list[MJPEGMode] = []
    for match in MJPEG_MODE_PATTERN.finditer(output):
        endpoints = [
            MJPEGMode(
                int(match.group("width")),
                int(match.group("height")),
                float(match.group("fps")),
            )
        ]
        if match.group("max_fps") is not None:
            endpoints.append(
                MJPEGMode(
                    int(match.group("max_width")),
                    int(match.group("max_height")),
                    float(match.group("max_fps")),
                )
            )
        for mode in endpoints:
            if mode not in modes:
                modes.append(mode)
    return modes


def select_mjpeg_mode(
    modes: list[MJPEGMode],
    width: int,
    height: int,
    fps: float,
) -> MJPEGMode:
    if not modes:
        raise RuntimeError("camera exposes no DirectShow MJPEG modes")
    requested_width = max(1, int(width))
    requested_height = max(1, int(height))
    requested_fps = max(1.0, float(fps))
    resolutions = sorted({(mode.width, mode.height) for mode in modes})
    if (requested_width, requested_height) in resolutions:
        selected_width, selected_height = requested_width, requested_height
    else:
        bounded = [
            resolution
            for resolution in resolutions
            if resolution[0] <= requested_width
            and resolution[1] <= requested_height
        ]
        candidates = bounded or resolutions
        selected_width, selected_height = max(
            candidates,
            key=lambda resolution: (
                resolution[0] * resolution[1],
                -abs(
                    resolution[0] / max(1, resolution[1])
                    - requested_width / requested_height
                ),
            ),
        )
    frame_rates = [
        mode.fps
        for mode in modes
        if mode.width == selected_width and mode.height == selected_height
    ]
    minimum_fps, maximum_fps = min(frame_rates), max(frame_rates)
    selected_fps = min(maximum_fps, max(minimum_fps, requested_fps))
    return MJPEGMode(selected_width, selected_height, selected_fps)


class FFmpegMJPEGReader:
    """Continuously drain FFmpeg and expose only the newest complete JPEG."""

    def __init__(
        self,
        ffmpeg: str,
        device_name: str,
        mode: MJPEGMode,
        *,
        rtbufsize: str = "8M",
    ) -> None:
        self.ffmpeg = ffmpeg
        self.device_name = device_name
        self.mode = mode
        self.rtbufsize = str(rtbufsize or "8M")
        self.process: subprocess.Popen[bytes] | None = None
        self.parser = JPEGStreamParser()
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._latest_frame: bytes | None = None
        self._latest_frame_at = 0.0
        self._latest_frame_epoch_ms = 0
        self.delivered_frame_metadata: dict[str, int] = {}
        self._latest_sequence = 0
        self._delivered_sequence = 0
        self._consumer_dropped_frames = 0
        self._reader_error: str | None = None

    @property
    def latest_sequence(self) -> int:
        with self._condition:
            return self._latest_sequence

    @property
    def consumer_dropped_frames(self) -> int:
        with self._condition:
            return self._consumer_dropped_frames

    @property
    def latest_frame_age_ms(self) -> float:
        """Age of the newest JPEG after it reached the publisher process."""

        with self._condition:
            received_at = self._latest_frame_at
        if received_at <= 0:
            return float("inf")
        return max(0.0, (time.monotonic() - received_at) * 1000.0)

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "dshow",
            "-rtbufsize",
            self.rtbufsize,
            "-fflags",
            "nobuffer",
            "-video_size",
            f"{self.mode.width}x{self.mode.height}",
            "-framerate",
            f"{self.mode.fps:g}",
            "-vcodec",
            "mjpeg",
            "-thread_queue_size",
            "2",
            "-i",
            f"video={self.device_name}",
            "-an",
            "-c:v",
            "copy",
            "-flush_packets",
            "1",
            "-f",
            "mjpeg",
            "pipe:1",
        ]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.parser = JPEGStreamParser()
        self._stop.clear()
        with self._condition:
            self._latest_frame = None
            self._latest_frame_at = 0.0
            self._latest_sequence = 0
            self._delivered_sequence = 0
            self._consumer_dropped_frames = 0
            self._reader_error = None
        self._reader_thread = threading.Thread(
            target=self._drain_stdout,
            name="ffmpeg-mjpeg-latest-frame",
            daemon=True,
        )
        self._reader_thread.start()

    def _drain_stdout(self) -> None:
        process = self.process
        output = process.stdout if process is not None else None
        if process is None or output is None:
            with self._condition:
                self._reader_error = "FFmpeg MJPEG stdout is unavailable"
                self._condition.notify_all()
            return
        try:
            while not self._stop.is_set():
                chunk = output.read(64 * 1024)
                if not chunk:
                    if not self._stop.is_set():
                        self._reader_error = (
                            f"FFmpeg MJPEG capture stopped code={process.poll()}"
                        )
                    break
                frames = self.parser.feed(chunk)
                if not frames:
                    continue
                with self._condition:
                    # Advancing by every parsed frame preserves an accurate
                    # stale-drop count while retaining only the newest JPEG.
                    self._latest_sequence += len(frames)
                    self._latest_frame = frames[-1]
                    self._latest_frame_at = time.monotonic()
                    self._latest_frame_epoch_ms = int(time.time() * 1000)
                    self._condition.notify_all()
        except Exception as exc:
            if not self._stop.is_set():
                with self._condition:
                    self._reader_error = str(exc)
        finally:
            with self._condition:
                self._condition.notify_all()

    def read_frame(self, timeout_s: float = 5.0) -> bytes:
        self.start()
        with self._condition:
            available = self._condition.wait_for(
                lambda: (
                    self._latest_sequence > self._delivered_sequence
                    or self._reader_error is not None
                    or self._stop.is_set()
                ),
                timeout=max(0.1, float(timeout_s)),
            )
            if not available or self._latest_sequence <= self._delivered_sequence:
                detail = self._reader_error or "timed out waiting for latest MJPEG frame"
                raise RuntimeError(detail)
            sequence_gap = self._latest_sequence - self._delivered_sequence
            self._consumer_dropped_frames += max(0, sequence_gap - 1)
            self._delivered_sequence = self._latest_sequence
            frame = self._latest_frame
            self.delivered_frame_metadata = {"frame_id": self._delivered_sequence,
                                             "captured_at_ms": self._latest_frame_epoch_ms}
        if frame is None:
            raise RuntimeError("latest MJPEG frame is unavailable")
        return frame

    def close(self) -> None:
        process, self.process = self.process, None
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
            if process.stdout is not None:
                process.stdout.close()
        thread, self._reader_thread = self._reader_thread, None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
