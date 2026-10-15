"""Build an index in a temporary snapshot using a private model instance."""
from __future__ import annotations

from pathlib import Path
import queue
import shutil
import tempfile
import threading
from typing import Any, Callable

from vision_service.gallery.library import FaceLibrary, RegistrationSession


def library_revision(library: FaceLibrary) -> tuple:
    files = [library.db_path, library.index_path, library.labels_path]
    if library.samples_root.exists():
        files.extend(sorted(p for p in library.samples_root.rglob("*") if p.is_file()))
    return tuple((str(p.relative_to(library.root)), library._file_fingerprint(p)) for p in files)


class BackgroundFaceIndex:
    """Only the owner installs results; the worker never writes live data."""
    def __init__(self, library: FaceLibrary, backend_factory: Callable[[], Any],
                 registration: RegistrationSession | None = None) -> None:
        self.library = library
        self.backend_factory = backend_factory
        self.registration = registration
        self.cancelled = threading.Event()
        self.results: queue.Queue = queue.Queue(maxsize=1)
        self.thread = threading.Thread(target=self._run, name="face-index-builder", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        backend = None
        try:
            with tempfile.TemporaryDirectory(prefix="vision-face-index-") as directory:
                before = library_revision(self.library)
                snapshot = FaceLibrary(Path(directory), embedding_model=self.library.embedding_model,
                                       index_name=self.library.index_path.name, labels_name=self.library.labels_path.name)
                if self.library.db_path.exists():
                    shutil.copy2(self.library.db_path, snapshot.db_path)
                shutil.copytree(self.library.samples_root, snapshot.samples_root, dirs_exist_ok=True)
                if before != library_revision(self.library):
                    raise RuntimeError("face_library_changed_during_snapshot")
                if self.cancelled.is_set():
                    return
                if self.registration is not None:
                    self.registration.populate_snapshot(snapshot)
                backend = self.backend_factory()
                backend.load()
                def embed(image):
                    return None if self.cancelled.is_set() else backend.embed_crop(image)
                result = snapshot.train(embed, repair_orphans=True)
                if self.cancelled.is_set():
                    return
                self.results.put_nowait({"revision": before, "index": snapshot.index_path.read_bytes(),
                                        "labels": snapshot.labels_path.read_bytes(), "result": result})
        except Exception as exc:
            if not self.cancelled.is_set():
                self.results.put_nowait({"error": str(exc)})
        finally:
            if backend is not None and callable(getattr(backend, "close", None)):
                backend.close()

    def poll(self) -> dict | None:
        if self.cancelled.is_set():
            return None
        try:
            return self.results.get_nowait()
        except queue.Empty:
            return None

    def cancel(self) -> None:
        self.cancelled.set()

    def install(self, output: dict) -> dict:
        if self.cancelled.is_set():
            raise RuntimeError("face_index_cancelled")
        if output.get("error"):
            raise RuntimeError(output["error"])
        if output["revision"] != library_revision(self.library):
            raise RuntimeError("face_library_changed_before_index_commit")
        if self.registration is not None:
            result = self.registration.commit(output["index"])
        else:
            self.library.install_index_bytes(output["index"])
            result = {}
        return {**output["result"], **result, "index": str(self.library.index_path)}
