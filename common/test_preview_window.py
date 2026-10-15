from __future__ import annotations

import threading
import unittest

import numpy as np

from .preview_window import StreamPreview


class _FakeCv2:
    WINDOW_NORMAL = 0
    error = RuntimeError

    def __init__(self) -> None:
        self.shown = threading.Event()
        self.call_threads: list[int] = []

    def _record(self) -> None:
        self.call_threads.append(threading.get_ident())

    def namedWindow(self, *_args) -> None:
        self._record()

    def resizeWindow(self, *_args) -> None:
        self._record()

    def moveWindow(self, *_args) -> None:
        self._record()

    def imshow(self, *_args) -> None:
        self._record()
        self.shown.set()

    def waitKey(self, _delay: int) -> int:
        self._record()
        return -1

    def destroyWindow(self, *_args) -> None:
        self._record()


class StreamPreviewTests(unittest.TestCase):
    def test_live_preview_owns_gui_calls_on_background_thread(self) -> None:
        cv2 = _FakeCv2()
        preview = StreamPreview(cv2, "test", True, 320, 240, 0, 0)
        frame = np.zeros((10, 20, 3), dtype=np.uint8)
        supplied = False

        def provider():
            nonlocal supplied
            if supplied:
                return None
            supplied = True
            return 1, frame

        main_thread = threading.get_ident()
        self.assertTrue(preview.start_live(provider, lambda value: value, max_fps=60))
        self.assertTrue(cv2.shown.wait(1.0))
        preview.close()

        self.assertTrue(cv2.call_threads)
        self.assertNotIn(main_thread, cv2.call_threads)


if __name__ == "__main__":
    unittest.main()
