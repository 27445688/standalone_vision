from __future__ import annotations

import threading
import time
from typing import Any, Callable


class StreamPreview:
    """OpenCV preview that exists only while its stream has frames."""

    def __init__(
        self,
        cv2_module: Any,
        name: str,
        enabled: bool,
        width: int,
        height: int,
        x: int,
        y: int,
    ) -> None:
        self.cv2 = cv2_module
        self.name = name
        self.enabled = enabled
        self.width = width
        self.height = height
        self.x = x
        self.y = y
        self._created = False
        self._live_thread: threading.Thread | None = None
        self._live_stop = threading.Event()
        self._live_visible = threading.Event()
        self._live_visible.set()
        self._last_key = -1
        self._key_lock = threading.Lock()

    def start_live(
        self,
        frame_provider: Callable[[], tuple[int, Any] | None],
        renderer: Callable[[Any], Any],
        *,
        max_fps: float = 30.0,
    ) -> bool:
        """Continuously display the newest source frame on a GUI-owned thread."""

        if not self.enabled:
            return False
        if self._live_thread is not None:
            return True
        self._live_stop.clear()
        self._live_visible.set()
        self._live_thread = threading.Thread(
            target=self._live_loop,
            args=(frame_provider, renderer, max(1.0, float(max_fps))),
            name="stream-preview",
            daemon=True,
        )
        self._live_thread.start()
        return True

    def _live_loop(
        self,
        frame_provider: Callable[[], tuple[int, Any] | None],
        renderer: Callable[[Any], Any],
        max_fps: float,
    ) -> None:
        last_sequence = -1
        interval_s = 1.0 / max_fps
        next_frame_at = 0.0
        while not self._live_stop.is_set():
            if not self._live_visible.is_set():
                self._destroy_window()
                self._live_stop.wait(0.02)
                continue
            now = time.monotonic()
            if now < next_frame_at:
                self._pump_events()
                self._live_stop.wait(min(0.01, next_frame_at - now))
                continue
            next_frame_at = now + interval_s
            try:
                item = frame_provider()
                if item is None:
                    self._pump_events()
                    continue
                sequence, frame = item
                if int(sequence) == last_sequence:
                    self._pump_events()
                    continue
                last_sequence = int(sequence)
                self._show_frame(renderer(frame))
            except Exception as exc:
                print(f"[PREVIEW] live refresh failed: {exc}", flush=True)
                self._live_stop.wait(0.1)
        self._destroy_window()

    def _create_window(self, frame: Any) -> None:
        if self._created:
            return
        self.cv2.namedWindow(self.name, self.cv2.WINDOW_NORMAL)
        frame_height, frame_width = frame.shape[:2]
        window_width = self.width if self.width > 0 else int(frame_width)
        window_height = self.height if self.height > 0 else int(frame_height)
        self.cv2.resizeWindow(self.name, window_width, window_height)
        self.cv2.moveWindow(self.name, self.x, self.y)
        self._created = True

    def _record_key(self, key: int) -> int:
        value = int(key) & 0xFF
        if value != 0xFF:
            with self._key_lock:
                self._last_key = value
        return value

    def _show_frame(self, frame: Any) -> int:
        self._create_window(frame)
        self.cv2.imshow(self.name, frame)
        return self._record_key(self.cv2.waitKey(1))

    def _pump_events(self) -> None:
        if self._created:
            self._record_key(self.cv2.waitKey(1))

    def poll_key(self) -> int:
        with self._key_lock:
            key = self._last_key
            self._last_key = -1
        return key

    def resume(self) -> None:
        if self.enabled:
            self._live_visible.set()

    def show(self, frame: Any) -> int:
        if not self.enabled:
            return -1
        if self._live_thread is not None:
            return self.poll_key()
        return self._show_frame(frame)

    def hide(self) -> None:
        if not self.enabled or not self._created:
            if self._live_thread is not None:
                self._live_visible.clear()
            return
        if self._live_thread is not None:
            self._live_visible.clear()
            return
        self._destroy_window()

    def _destroy_window(self) -> None:
        if not self._created:
            return
        try:
            self.cv2.destroyWindow(self.name)
            self.cv2.waitKey(1)
        except self.cv2.error:
            pass
        self._created = False

    def close(self) -> None:
        self._live_stop.set()
        self._live_visible.set()
        if (
            self._live_thread is not None
            and self._live_thread is not threading.current_thread()
        ):
            self._live_thread.join(timeout=2.0)
        self._live_thread = None
        self._destroy_window()
