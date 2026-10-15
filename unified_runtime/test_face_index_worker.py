from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from face_runtime.face_library import FaceLibrary, write_image
from unified_runtime.face_index_worker import BackgroundFaceIndex


class BackgroundIndexTests(unittest.TestCase):
    def make_library(self, directory):
        library = FaceLibrary(Path(directory), embedding_model="sface")
        _, person = library.ensure_person("Sample")
        write_image(library.person_dir(person) / "0001.jpg", np.full((20, 20, 3), 100, np.uint8))
        return library

    def test_worker_does_not_publish_until_owner_installs(self):
        with tempfile.TemporaryDirectory() as directory:
            library = self.make_library(directory)
            backend = SimpleNamespace(load=lambda: None, embed_crop=lambda _: np.array([1., 0.]))
            worker = BackgroundFaceIndex(library, lambda: backend)
            worker.thread.join(3)
            self.assertFalse(worker.thread.is_alive())
            self.assertFalse(library.index_path.exists())
            result = worker.install(worker.poll())
            self.assertEqual(result["people"], 1)
            self.assertTrue(library.index_path.exists())

    def test_changed_library_rejects_delayed_index(self):
        with tempfile.TemporaryDirectory() as directory:
            library = self.make_library(directory)
            worker = BackgroundFaceIndex(library, lambda: SimpleNamespace(load=lambda: None, embed_crop=lambda _: np.array([1., 0.])))
            worker.thread.join(3)
            output = worker.poll()
            library.ensure_person("Later")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                worker.install(output)
            self.assertFalse(library.index_path.exists())

    def test_cancelled_worker_cannot_touch_live_index(self):
        with tempfile.TemporaryDirectory() as directory:
            library = self.make_library(directory)
            entered, release = threading.Event(), threading.Event()
            def embed(_):
                entered.set()
                release.wait(2)
                return np.array([1., 0.])
            worker = BackgroundFaceIndex(library, lambda: SimpleNamespace(load=lambda: None, embed_crop=embed))
            try:
                self.assertTrue(entered.wait(2))
                worker.cancel()
            finally:
                release.set()
                worker.thread.join(3)
            self.assertIsNone(worker.poll())
            self.assertFalse(library.index_path.exists())


if __name__ == "__main__":
    unittest.main()
