"""Persistent face-registration image library and embedding indexes.

The library deliberately knows nothing about the detector or transport layer.
It stores shared registration images plus one model-specific embedding index,
and receives an embedder callable from the active runtime when that index is
rebuilt.  ArcFace and SFace use separate files because their embeddings are not
interchangeable.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
import io
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PERSON_DIR_PATTERN = re.compile(r"^(?P<name>.+)_(?P<label>\d+)$")
INVALID_PERSON_NAME_PATTERN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
Embedder = Callable[[np.ndarray], Optional[np.ndarray]]


def clean_person_name(name: str) -> str:
    value = str(name or "").strip()
    if not value:
        raise ValueError("Person name cannot be empty")
    if len(value) > 64 or value in {".", ".."} or INVALID_PERSON_NAME_PATTERN.search(value):
        raise ValueError("Person name contains invalid path characters")
    return value


def clean_face_id(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("face_id must be a string or integer")
    text = str(value).strip()
    if not text or len(text) > 128 or any(ord(char) < 32 for char in text):
        raise ValueError("face_id must contain 1-128 visible characters")
    return text


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, flags)
        return image if image is not None and image.size else None
    except Exception:
        return None


def write_image(path: Path, image: np.ndarray) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower() or ".jpg"
        ok, encoded = cv2.imencode(suffix, image)
        if not ok:
            return False
        encoded.tofile(str(path))
        return True
    except Exception:
        return False


def now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def normalize_embedding(value: Any) -> Optional[np.ndarray]:
    """Return one finite, unit-length float32 embedding or ``None``."""

    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    norm = float(np.linalg.norm(array))
    if norm <= 1e-8:
        return None
    return (array / norm).astype(np.float32, copy=False)


class FaceDeletionError(OSError):
    """Deletion was durably revoked, but remaining cleanup must be retried."""
    deleted = True
    cleanup_pending = True


class FaceLibrary:
    """Registration records and one explicitly named embedding index."""

    def __init__(
        self,
        root: Path,
        *,
        embedding_model: str = "arcface",
        index_name: str | None = None,
        labels_name: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.embedding_model = str(embedding_model).strip().lower()
        if not self.embedding_model:
            raise ValueError("embedding_model cannot be empty")
        self.db_path = self.root / "db.json"
        self.samples_root = self.root / "train_faces"
        self.previews_root = self.root / "previews"
        self.index_path = self.root / (
            index_name or f"{self.embedding_model}_index.npz"
        )
        self.labels_path = self.root / (
            labels_name or f"{self.embedding_model}_index.labels.json"
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.samples_root.mkdir(parents=True, exist_ok=True)
        self.previews_root.mkdir(parents=True, exist_ok=True)
        self._index_cache: dict[str, Any] | None = None
        self._index_fingerprint: tuple[Any, Any] | None = None
        self._index_revision = 0

    @staticmethod
    def _file_fingerprint(path: Path) -> tuple[int, int, int, int] | None:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        return (
            int(stat.st_mtime_ns),
            int(stat.st_ctime_ns),
            int(stat.st_size),
            int(getattr(stat, "st_ino", 0)),
        )

    def _current_index_fingerprint(self) -> tuple[Any, Any]:
        return (
            self._file_fingerprint(self.index_path),
            self._file_fingerprint(self.labels_path),
            self._file_fingerprint(self.db_path),
        )

    @property
    def index_revision(self) -> int:
        """Monotonic in-process revision of the loaded face index."""

        return self._index_revision

    def load_db(self) -> dict[str, Any]:
        if not self.db_path.exists():
            return {
                "schema_version": 2,
                "embedding_model": self.embedding_model,
                "next_id": 1,
                "people": [],
            }
        try:
            with self.db_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        data.setdefault("schema_version", 2)
        data.setdefault("embedding_model", self.embedding_model)
        data.setdefault("next_id", 1)
        data.setdefault("people", [])
        if not isinstance(data["people"], list):
            data["people"] = []
        return data

    def save_db(self, db: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temp_path = self.db_path.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(db, handle, ensure_ascii=False, indent=2)
        os.replace(temp_path, self.db_path)

    def image_files(self, directory: Path) -> list[Path]:
        if not directory.is_dir():
            return []
        return sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    def person_dir(self, person: dict[str, Any]) -> Path:
        return self.samples_root / f"{person['name']}_{int(person['id'])}"

    def find_person(self, db: dict[str, Any], name: str) -> Optional[dict[str, Any]]:
        return next((item for item in db["people"] if str(item.get("name")) == name), None)

    def person_names(self) -> list[str]:
        index = self.load_index()
        if index is not None:
            return sorted(set(index["labels_map"].values()))
        return sorted(
            str(item["name"]) for item in self.load_db()["people"]
            if item.get("name") and item.get("registration_state") != "registering"
            and self.image_files(self.person_dir(item))
        )

    def resolve_face_id(
        self, face_id: str, *, name_hint: str | None = None, bind: bool = False,
    ) -> dict[str, Any] | None:
        """Resolve an external face ID; a name can bind a legacy unnamed ID.

        Only the engine calls bind=True. HTTP readers never modify the gallery.
        Existing explicit ID/name bindings cannot be reassigned by a request.
        """
        face_id = clean_face_id(face_id)
        db = self.load_db()
        person = next((p for p in db["people"] if str(p.get("face_id") or "") == face_id), None)
        if person is None:
            person = next((p for p in db["people"] if not p.get("face_id") and str(p["id"]) == face_id), None)
        if person is None and name_hint:
            person = self.find_person(db, clean_person_name(name_hint))
            if person is not None and person.get("face_id") not in {None, "", face_id}:
                raise ValueError("name is already bound to another face_id")
        if person is not None:
            if name_hint and person["name"] != clean_person_name(name_hint):
                raise ValueError("face_id is bound to another name")
            if bind and person.get("face_id") != face_id:
                person["face_id"] = face_id
                self.save_db(db)
        return person

    def ensure_person(self, name: str, *, face_id: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        clean_name = clean_person_name(name)
        if face_id is not None:
            face_id = clean_face_id(face_id)
            self.resolve_face_id(face_id, name_hint=clean_name, bind=True)
        db = self.load_db()
        person = self.find_person(db, clean_name)
        if person is None:
            used_ids = {int(item.get("id", 0)) for item in db["people"]}
            label_id = max(int(db.get("next_id", 1)), max(used_ids, default=0) + 1)
            db["next_id"] = label_id + 1
            person = {
                "id": label_id,
                "name": clean_name,
                "sample_count": 0,
                "created_at": now_text(),
                "updated_at": now_text(),
                "sample_dir": f"train_faces/{clean_name}_{label_id}",
                "embedding_model": self.embedding_model,
            }
            db["people"].append(person)
        if face_id is not None:
            person["face_id"] = face_id
        self.person_dir(person).mkdir(parents=True, exist_ok=True)
        self.save_db(db)
        return db, person

    def audit(self, repair_orphans: bool = False) -> dict[str, Any]:
        db = self.load_db()
        people_by_id = {int(item.get("id", 0)): item for item in db["people"]}
        revoked_ids = {int(item["id"]) for item in db.get("deleted_people", [])}
        directory_by_id: dict[int, tuple[str, Path]] = {}
        for directory in self.samples_root.iterdir():
            if not directory.is_dir():
                continue
            match = PERSON_DIR_PATTERN.match(directory.name)
            if match:
                directory_by_id[int(match.group("label"))] = (match.group("name"), directory)

        orphans: list[dict[str, Any]] = []
        for label_id, (name, directory) in directory_by_id.items():
            if label_id in people_by_id or label_id in revoked_ids:
                continue
            item = {
                "id": label_id,
                "name": name,
                "directory": str(directory),
                "actual_samples": len(self.image_files(directory)),
            }
            orphans.append(item)
            if repair_orphans:
                person = {
                    "id": label_id,
                    "name": clean_person_name(name),
                    "sample_count": item["actual_samples"],
                    "created_at": now_text(),
                    "updated_at": now_text(),
                    "sample_dir": f"train_faces/{directory.name}",
                    "embedding_model": self.embedding_model,
                }
                db["people"].append(person)
                people_by_id[label_id] = person

        changed = False
        people_report: list[dict[str, Any]] = []
        for person in db["people"]:
            directory = self.person_dir(person)
            actual_count = len(self.image_files(directory))
            declared_count = int(person.get("sample_count", 0))
            people_report.append({
                "id": int(person.get("id", 0)),
                "name": str(person.get("name", "")),
                "declared_samples": declared_count,
                "actual_samples": actual_count,
                "directory_exists": directory.is_dir(),
            })
            if repair_orphans and declared_count != actual_count:
                person["sample_count"] = actual_count
                person["sample_dir"] = f"train_faces/{directory.name}"
                person["updated_at"] = now_text()
                person["embedding_model"] = self.embedding_model
                changed = True
        if repair_orphans and orphans:
            db["next_id"] = max(
                int(db.get("next_id", 1)),
                max((int(item.get("id", 0)) for item in db["people"]), default=0) + 1,
            )
            changed = True
        if changed:
            db["embedding_model"] = self.embedding_model
            self.save_db(db)

        labels = self._read_labels()
        index_valid = self.load_index(force=True) is not None
        trainable = {
            str(item.get("id")): str(item.get("name"))
            for item in db["people"]
            if item.get("id") is not None and item.get("registration_state") != "registering"
            and self.image_files(self.person_dir(item))
        }
        return {
            "schema_version": 2,
            "embedding_model": self.embedding_model,
            "people": people_report,
            "orphans": orphans,
            "model_labels": labels,
            "trainable_labels": trainable,
            "model_labels_match": labels == trainable,
            "index_path": str(self.index_path),
            "index_exists": self.index_path.exists(),
            "index_valid": index_valid,
        }

    def _read_labels(self) -> dict[str, str]:
        if not self.labels_path.exists():
            return {}
        try:
            with self.labels_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            return {str(key): str(value) for key, value in data.items()} if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _invalidate_index_cache(self) -> None:
        self._index_cache = None

    def _filter_index_to_db(self, index: dict[str, Any]) -> dict[str, Any]:
        # db.json is also the durable revocation fence. A failed filesystem
        # cleanup must not leave a removed/pending identity recognizable.
        if not self.db_path.exists():
            return index  # Legacy standalone indexes without a gallery db.
        db = self.load_db()
        allowed = {int(person["id"]) for person in db["people"]
                   if person.get("registration_state") != "registering"
                   and not (person.get("registration_session_id")
                            and person.get("registration_session_id") == index.get("generation")
                            and person.get("registration_generation") != index.get("generation"))}
        keep = np.isin(index["labels"], list(allowed))
        result = {**index, "embeddings": index["embeddings"][keep], "labels": index["labels"][keep],
                  "labels_map": {key: value for key, value in index["labels_map"].items()
                                 if int(key) in allowed}}
        if index.get("centroids") is not None and index.get("centroid_labels") is not None:
            keep_centroids = np.isin(index["centroid_labels"], list(allowed))
            result.update(centroids=index["centroids"][keep_centroids],
                          centroid_labels=index["centroid_labels"][keep_centroids])
        return result

    def load_index(self, force: bool = False) -> Optional[dict[str, Any]]:
        for _attempt in range(3):
            fingerprint = self._current_index_fingerprint()
            if self._index_cache is not None and not force and fingerprint == self._index_fingerprint:
                return self._index_cache
            if not self.index_path.exists():
                if fingerprint != self._index_fingerprint:
                    self._index_revision += 1
                self._index_cache, self._index_fingerprint = None, fingerprint
                return None
            try:
                with np.load(self.index_path, allow_pickle=False) as data:
                    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
                    labels = np.asarray(data["labels"], dtype=np.int32)
                    centroids = np.asarray(data["centroids"], dtype=np.float32) if "centroids" in data else None
                    centroid_labels = np.asarray(data["centroid_labels"], dtype=np.int32) if "centroid_labels" in data else None
                    model = str(np.asarray(data["embedding_model"]).reshape(-1)[0]) if "embedding_model" in data else self.embedding_model
                    # New generations carry names and vectors in ONE atomic
                    # file. The JSON sidecar is a legacy export, not authority.
                    labels_map = json.loads(str(data["labels_map_json"].item())) if "labels_map_json" in data else None
                    generation = str(data["generation"].item()) if "generation" in data else None
                if model != self.embedding_model:
                    raise ValueError(f"index model {model!r} does not match {self.embedding_model!r}")
                if embeddings.ndim != 2 or labels.ndim != 1 or len(embeddings) != len(labels):
                    raise ValueError("invalid face index dimensions")
                if not np.all(np.isfinite(embeddings)):
                    raise ValueError("non-finite face index embeddings")
                if labels_map is None:
                    labels_map = self._read_labels()
                loaded = self._filter_index_to_db({
                    "embeddings": embeddings, "labels": labels, "centroids": centroids,
                    "centroid_labels": centroid_labels, "labels_map": labels_map, "generation": generation,
                })
                # Legacy files may still be replaced separately by old tools.
                # Never stamp a mixed read with the final generation's signature.
                if fingerprint != self._current_index_fingerprint():
                    continue
                if fingerprint != self._index_fingerprint:
                    self._index_revision += 1
                self._index_cache, self._index_fingerprint = loaded, fingerprint
                return loaded
            except Exception as exc:
                if fingerprint != self._current_index_fingerprint():
                    continue
                print(f"[FACE_DB] unable to load {self.embedding_model} index: {exc}", flush=True)
                self._index_cache = None
                return None
        self._index_cache = None
        return None

    def commit_index(self, index: dict[str, Any], *, generation: str | None = None) -> str:
        """Install one self-contained recognition generation; names are embedded."""
        token = generation or uuid.uuid4().hex
        index_temp = self.index_path.with_name(self.index_path.name + "." + token + ".tmp")
        labels_temp = self.labels_path.with_name(self.labels_path.name + "." + token + ".tmp")
        labels_map = {str(key): str(value) for key, value in index["labels_map"].items()}
        arrays = {key: value for key, value in index.items()
                  if key in {"embeddings", "labels", "centroids", "centroid_labels"} and value is not None}
        try:
            with index_temp.open("wb") as handle:
                np.savez_compressed(handle, **arrays, embedding_model=np.asarray(self.embedding_model),
                                    labels_map_json=np.asarray(json.dumps(labels_map, ensure_ascii=False)),
                                    generation=np.asarray(token))
            labels_temp.write_text(json.dumps(labels_map, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(labels_temp, self.labels_path)
            os.replace(index_temp, self.index_path)
        finally:
            index_temp.unlink(missing_ok=True)
            labels_temp.unlink(missing_ok=True)
        self._invalidate_index_cache()
        return token

    def install_index_bytes(self, payload: bytes, *, generation: str | None = None) -> str:
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            index = {key: np.asarray(data[key]) for key in
                     ("embeddings", "labels", "centroids", "centroid_labels") if key in data}
            if str(data["embedding_model"].item()) != self.embedding_model:
                raise ValueError("face index model mismatch")
            index["labels_map"] = json.loads(str(data["labels_map_json"].item()))
        return self.commit_index(index, generation=generation)

    def refresh_index(self, *, force: bool = False) -> dict[str, Any]:
        """Refresh an externally replaced index and report the local result."""

        before = self._index_revision
        index = self.load_index(force=force)
        changed = self._index_revision != before
        return {
            "reloaded": bool(index is not None and (force or changed)),
            "changed": changed,
            "available": index is not None,
            "revision": self._index_revision,
            "embedding_model": self.embedding_model,
            "people": len(index.get("labels_map", {})) if index is not None else 0,
            "samples": len(index.get("embeddings", [])) if index is not None else 0,
            "index": str(self.index_path),
        }

    def train(self, embedder: Embedder, repair_orphans: bool = True) -> dict[str, Any]:
        if not callable(embedder):
            raise TypeError("train requires an image -> embedding callable")
        self.audit(repair_orphans=repair_orphans)
        db = self.load_db()
        embeddings: list[np.ndarray] = []
        labels: list[int] = []
        label_map: dict[str, str] = {}
        discovered = unreadable = invalid = skipped = 0

        for person in db["people"]:
            if person.get("registration_state") == "registering":
                continue
            label_id = int(person.get("id", 0))
            sample_files = self.image_files(self.person_dir(person))
            if not sample_files:
                continue
            for path in sample_files:
                discovered += 1
                image = read_image(path, cv2.IMREAD_COLOR)
                if image is None:
                    unreadable += 1
                    skipped += 1
                    continue
                try:
                    embedding = normalize_embedding(embedder(image))
                except Exception:
                    embedding = None
                if embedding is None:
                    invalid += 1
                    skipped += 1
                    continue
                embeddings.append(embedding)
                labels.append(label_id)
            if any(item == label_id for item in labels):
                label_map[str(label_id)] = str(person.get("name", ""))

        if not embeddings:
            raise RuntimeError(
                f"No valid {self.embedding_model} training samples were found "
                f"(discovered={discovered}, unreadable={unreadable}, invalid={invalid})"
            )

        matrix = np.asarray(embeddings, dtype=np.float32)
        label_array = np.asarray(labels, dtype=np.int32)
        centroid_values: list[np.ndarray] = []
        centroid_ids: list[int] = []
        for label_id in sorted(set(labels)):
            mean = matrix[label_array == label_id].mean(axis=0)
            normalized = normalize_embedding(mean)
            if normalized is not None:
                centroid_values.append(normalized)
                centroid_ids.append(label_id)
        centroids = np.asarray(centroid_values, dtype=np.float32)
        centroid_labels = np.asarray(centroid_ids, dtype=np.int32)

        self.commit_index({"embeddings": matrix, "labels": label_array,
                           "centroids": centroids, "centroid_labels": centroid_labels,
                           "labels_map": label_map})
        db["embedding_model"] = self.embedding_model
        db["schema_version"] = 2
        for person in db["people"]:
            person["embedding_model"] = self.embedding_model
            person["sample_count"] = len(self.image_files(self.person_dir(person)))
        self.save_db(db)
        self._invalidate_index_cache()
        return {
            "embedding_model": self.embedding_model,
            "samples": len(embeddings),
            "people": len(label_map),
            "discovered": discovered,
            "unreadable": unreadable,
            "invalid_features": invalid,
            "skipped": skipped,
            "labels": label_map,
            "index": str(self.index_path),
        }

    def match(
        self,
        embedding: Any,
        *,
        threshold: float = 0.42,
        margin: float = 0.04,
        support_threshold: float | None = None,
        min_support: int = 1,
        top_samples: int = 3,
    ) -> dict[str, Any]:
        query = normalize_embedding(embedding)
        index = self.load_index()
        if query is None or index is None:
            return {"matched": False, "name": None, "label_id": None, "score": 0.0, "margin": 0.0}

        sample_scores = np.asarray(index["embeddings"] @ query, dtype=np.float32)
        if support_threshold is not None:
            ranked: list[tuple[int, float, int]] = []
            for label_id in np.unique(index["labels"]):
                scores = sample_scores[index["labels"] == label_id]
                strongest = np.sort(scores)[-max(1, min(int(top_samples), len(scores))):]
                aggregate = float(np.mean(strongest))
                support = int(
                    np.count_nonzero(scores >= float(support_threshold))
                )
                ranked.append((int(label_id), aggregate, support))
            ranked.sort(key=lambda item: item[1], reverse=True)
            if not ranked:
                return {"matched": False, "name": None, "label_id": None, "score": 0.0, "margin": 0.0}
            label_id, best_score, support = ranked[0]
            second_score = ranked[1][1] if len(ranked) > 1 else None
            score_margin = (
                best_score - second_score if second_score is not None else None
            )
            name = index.get("labels_map", {}).get(str(label_id))
            matched = bool(
                name
                and best_score >= float(threshold)
                and support >= max(1, int(min_support))
                and (
                    score_margin is None
                    or score_margin >= float(margin)
                )
            )
            return {
                "matched": matched,
                "name": str(name) if matched else None,
                "label_id": label_id if matched else None,
                "score": round(best_score, 5),
                "margin": (
                    round(score_margin, 5)
                    if score_margin is not None
                    else None
                ),
                "support": support,
                "candidate_name": str(name) if name else None,
            }

        centroids = index.get("centroids")
        centroid_labels = index.get("centroid_labels")
        if centroids is None or centroid_labels is None or len(centroids) == 0:
            centroids = index["embeddings"]
            centroid_labels = index["labels"]
        centroid_scores = np.asarray(centroids @ query, dtype=np.float32)
        # Use the strongest sample as a secondary signal while keeping the
        # centroid as the stable identity score.
        by_label: dict[int, float] = {}
        for label_id, score in zip(index["labels"], sample_scores):
            by_label[int(label_id)] = max(by_label.get(int(label_id), -1.0), float(score))
        scores = [
            0.75 * float(score) + 0.25 * by_label.get(int(label_id), -1.0)
            for score, label_id in zip(centroid_scores, centroid_labels)
        ]
        if not scores:
            return {"matched": False, "name": None, "label_id": None, "score": 0.0, "margin": 0.0}
        order = np.argsort(np.asarray(scores))[::-1]
        best_index = int(order[0])
        best_score = float(scores[best_index])
        second_score = float(scores[int(order[1])]) if len(order) > 1 else -1.0
        score_margin = best_score - second_score
        label_id = int(centroid_labels[best_index])
        name = index.get("labels_map", {}).get(str(label_id))
        matched = bool(name and best_score >= float(threshold) and score_margin >= float(margin))
        return {
            "matched": matched,
            "name": str(name) if matched else None,
            "label_id": label_id if matched else None,
            "score": round(best_score, 5),
            "margin": round(score_margin, 5),
            "candidate_name": str(name) if name else None,
        }

    def recover_interrupted_registrations(self) -> list[dict[str, Any]]:
        """Run once on owner startup, before any automatic gallery training.

        Staging metadata is a small commit journal: db's completed generation
        determines whether to retain published samples or restore the old index.
        """
        staging = self.root / ".registration_staging"
        recovered = []
        for directory in sorted(staging.iterdir()) if staging.exists() else []:
            metadata_path = directory / "session.json"
            if not metadata_path.is_file():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("embedding_model") != self.embedding_model:
                continue
            token = directory.name
            db = self.load_db()
            person = self.find_person(db, metadata["name"])
            completed = bool(person and person.get("registration_generation") == token
                             and person.get("registration_state") == "completed")
            if not completed:
                if metadata.get("phase") == "committing":
                    current = self.index_path.read_bytes() if self.index_path.exists() else None
                    backup = (directory / "previous_index.npz").read_bytes() if metadata.get("had_index") else None
                    current_generation = None
                    if current is not None:
                        with np.load(io.BytesIO(current), allow_pickle=False) as data:
                            current_generation = str(data["generation"].item()) if "generation" in data else None
                    if current_generation == token or current == backup:
                        for destination, filename, existed in (
                            (self.labels_path, "previous_labels.json", metadata.get("had_labels")),
                            (self.index_path, "previous_index.npz", metadata.get("had_index")),
                        ):
                            if not existed:
                                destination.unlink(missing_ok=True)
                            else:
                                temporary = destination.with_name(destination.name + ".recover." + token)
                                try:
                                    temporary.write_bytes((directory / filename).read_bytes())
                                    os.replace(temporary, destination)
                                finally:
                                    temporary.unlink(missing_ok=True)
                    sample_directory = self.samples_root / metadata["sample_directory"]
                    for filename in metadata.get("published_files", []):
                        # The session suffix makes ownership unambiguous even
                        # if another registration writes samples concurrently.
                        if Path(filename).name != filename or not filename.endswith("_" + token + ".jpg"):
                            raise RuntimeError("invalid registration journal sample")
                        (sample_directory / filename).unlink(missing_ok=True)
                if (person is not None and int(person["id"]) == int(metadata["person_id"])
                        and person.get("registration_session_id") == token):
                    remaining = self.image_files(self.person_dir(person))
                    if not remaining:
                        db["people"].remove(person)
                        if self.person_dir(person).exists():
                            self.person_dir(person).rmdir()
                    else:
                        previous = metadata.get("previous_registration_state")
                        if previous is None:
                            person.pop("registration_state", None)
                        else:
                            person["registration_state"] = previous
                        person.pop("registration_session_id", None)
                    self.save_db(db)
            shutil.rmtree(directory)
            self._invalidate_index_cache()
            recovered.append({"face_id": metadata["face_id"], "completed": completed})
        # Older versions captured uncommitted samples directly in train_faces.
        # Preserve those files for inspection, but never silently register them
        # during automatic startup training or a later retry of this identity.
        db = self.load_db()
        changed = False
        for person in db["people"]:
            if person.get("registration_state") != "registering":
                continue
            sample_directory = self.person_dir(person)
            if self.image_files(sample_directory):
                quarantine = self.root / ".registration_quarantine"
                quarantine.mkdir(exist_ok=True)
                os.replace(sample_directory, quarantine / (sample_directory.name + "_" + uuid.uuid4().hex))
                sample_directory.mkdir()
                person["sample_count"] = 0
                person.pop("registration_session_id", None)
                changed = True
        if changed:
            self.save_db(db)
            self._invalidate_index_cache()
        return recovered

    def _prune_index(self) -> None:
        if not self.index_path.exists():
            self.labels_path.unlink(missing_ok=True)
            self._invalidate_index_cache()
            return
        index = self.load_index(force=True)
        if index is None:
            raise RuntimeError("face_index_unavailable; deletion remains revoked, repair index before retry")
        self.commit_index(index)

    def delete_person(self, name: str, embedder: Embedder | None = None) -> dict[str, Any]:
        clean_name = clean_person_name(name)
        db = self.load_db()
        person = self.find_person(db, clean_name)
        tombstones = db.setdefault("deleted_people", [])
        pending = next((item for item in tombstones if item.get("name") == clean_name
                        and item.get("cleanup_pending")), None)
        if person is None and pending is None:
            # Also repairs old-version stale vectors where db deletion already
            # completed. No feature extraction is needed for a deletion.
            self._prune_index()
            return {"deleted": False, "name": clean_name, "reason": "not-found"}
        person = person or pending
        label_id = int(person["id"])
        directory = self.person_dir(person)
        removed_samples = len(self.image_files(directory))
        if pending is None:
            pending = {**person, "cleanup_pending": True}
            tombstones.append(pending)
        db["people"] = [item for item in db["people"] if int(item["id"]) != label_id]
        # This atomic db write is the revocation commit point. load_index
        # filters by it even when pruning or directory removal subsequently fails.
        self.save_db(db)
        self._invalidate_index_cache()
        try:
            self._prune_index()
            if directory.exists():
                shutil.rmtree(directory)
            (self.previews_root / f"{clean_name}.jpg").unlink(missing_ok=True)
            pending["cleanup_pending"] = False
            self.save_db(db)
        except Exception as exc:
            raise FaceDeletionError(str(exc)) from exc
        return {"deleted": True, "name": clean_name, "id": label_id,
                "removed_samples": removed_samples,
                "remaining_samples": sum(len(self.image_files(self.person_dir(item))) for item in db["people"]
                                         if item.get("registration_state") != "registering"),
                "training": None, "index_filtered": True, "cleanup_pending": False}

    def delete_face_id(self, face_id: str, embedder: Embedder | None = None, *, name_hint: str | None = None) -> dict[str, Any]:
        person = self.resolve_face_id(face_id, name_hint=name_hint, bind=True)
        if person is None:
            person = next((item for item in self.load_db().get("deleted_people", [])
                           if str(item.get("face_id") or item["id"]) == str(face_id)
                           and item.get("cleanup_pending")), None)
        if person is None:
            self._prune_index()
            return {"deleted": False, "face_id": face_id, "name": name_hint, "reason": "not-found"}
        return {**self.delete_person(person["name"], embedder), "face_id": face_id}


class RegistrationSession:
    """Capture bounded face crops, then rebuild the active model's index."""

    def __init__(
        self,
        library: FaceLibrary,
        name: str,
        target_samples: int = 18,
        sample_gap_s: float = 0.25,
        min_face_width: int = 64,
        min_blur: float = 20.0,
        track_id: int | None = None,
        *,
        face_id: str | None = None,
    ) -> None:
        self.library = library
        self.name = clean_person_name(name)
        self.target_samples = max(1, int(target_samples))
        self.sample_gap_s = max(0.0, float(sample_gap_s))
        self.min_face_width = max(1, int(min_face_width))
        self.min_blur = max(0.0, float(min_blur))
        self.track_id = int(track_id) if track_id is not None else None
        self.db, self.person = library.ensure_person(self.name, face_id=face_id)
        self.face_id = str(self.person.get("face_id") or self.person["id"])
        self.previous_registration_state = self.person.get("registration_state")
        self.sample_directory = library.person_dir(self.person)
        self.starting_files = set(library.image_files(self.sample_directory))
        self.session_id = uuid.uuid4().hex
        self.directory = library.root / ".registration_staging" / self.session_id
        self.directory.mkdir(parents=True)
        self._published_files: set[Path] = set()
        self._index_committed = False
        self._gallery_committed = False
        self._rollback_failed = False
        self.metadata = {"phase": "capturing", "embedding_model": library.embedding_model,
                         "name": self.name, "face_id": self.face_id, "person_id": int(self.person["id"]),
                         "sample_directory": self.sample_directory.name,
                         "previous_registration_state": self.previous_registration_state}
        self._save_metadata()
        if not self.starting_files or self.previous_registration_state == "registering":
            self.person["registration_state"] = "registering"
        self.person["registration_session_id"] = self.session_id
        library.save_db(self.db)
        self.created_files: set[Path] = set()
        self.saved = 0
        self.last_saved_at = 0.0
        self.next_index = max(
            (int(path.stem) for path in self.starting_files if path.stem.isdecimal()),
            default=0,
        ) + 1
        self.complete = False

    def _save_metadata(self) -> None:
        temporary = self.directory / "session.json.tmp"
        temporary.write_text(json.dumps(self.metadata, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self.directory / "session.json")

    def _sample_name(self, source: Path) -> str:
        return source.stem + "_" + self.session_id + ".jpg"

    def try_capture(self, face_image: Optional[np.ndarray], face_width: int, blur_score: float, now: float) -> tuple[bool, str]:
        if self.complete:
            return False, "complete"
        if face_image is None:
            return False, "no-face-crop"
        if int(face_width) < self.min_face_width:
            return False, "move-closer"
        if float(blur_score) < self.min_blur:
            return False, "hold-still"
        if float(now) - self.last_saved_at < self.sample_gap_s:
            return False, "waiting"
        filename: Path | None = None
        created = False
        try:
            ok, encoded = cv2.imencode(".jpg", face_image)
            if not ok:
                return False, "save-failed"
            while True:
                filename = self.directory / f"{self.next_index:04d}.jpg"
                self.next_index += 1
                try:
                    # Exclusive creation also handles another registration
                    # writing a sample after this session took its snapshot.
                    with filename.open("xb") as handle:
                        created = True
                        handle.write(encoded.tobytes())
                    break
                except FileExistsError:
                    continue
        except Exception:
            if created and filename is not None:
                try:
                    filename.unlink(missing_ok=True)
                except OSError:
                    pass
            return False, "save-failed"
        self.created_files.add(filename)
        write_image(self.directory / "preview.png", face_image)
        self.saved += 1
        self.last_saved_at = float(now)
        self.complete = self.saved >= self.target_samples
        return True, "complete" if self.complete else "captured"

    def populate_snapshot(self, snapshot: FaceLibrary) -> None:
        """Only this registration's candidate may enter its private index build."""
        db = snapshot.load_db()
        person = snapshot.find_person(db, self.name)
        if person is None or int(person["id"]) != int(self.person["id"]):
            raise RuntimeError("registration_person_changed")
        destination = snapshot.person_dir(person)
        destination.mkdir(parents=True, exist_ok=True)
        for path in sorted(self.created_files):
            shutil.copy2(path, destination / self._sample_name(path))
        person["registration_state"] = "completed"
        snapshot.save_db(db)

    def commit(self, index_bytes: bytes) -> dict[str, Any]:
        """Publish samples/index, then release the pending identity in db.json.

        Until the final db write, recognition filters this registering identity.
        On a write error the old index is restored and only this session's new
        files are removed. A failed rollback leaves the identity quarantined.
        """
        db = self.library.load_db()
        person = self.library.find_person(db, self.name)
        if person is None or int(person["id"]) != int(self.person["id"]):
            raise RuntimeError("registration_person_changed")
        old_index = self.library.index_path.read_bytes() if self.library.index_path.exists() else None
        old_labels = self.library.labels_path.read_bytes() if self.library.labels_path.exists() else None
        if old_index is not None:
            (self.directory / "previous_index.npz").write_bytes(old_index)
        if old_labels is not None:
            (self.directory / "previous_labels.json").write_bytes(old_labels)
        self.metadata.update(phase="committing", had_index=old_index is not None, had_labels=old_labels is not None,
                             published_files=[self._sample_name(path) for path in sorted(self.created_files)])
        self._save_metadata()
        try:
            for source in sorted(self.created_files):
                destination = self.sample_directory / self._sample_name(source)
                with destination.open("xb") as handle:
                    self._published_files.add(destination)
                    handle.write(source.read_bytes())
            self.library.install_index_bytes(index_bytes, generation=self.session_id)
            self._index_committed = True
            person.update(registration_state="completed", registration_generation=self.session_id,
                          sample_count=len(self.library.image_files(self.sample_directory)), updated_at=now_text())
            person.pop("registration_session_id", None)
            self.library.save_db(db)
            self._gallery_committed = True
        except Exception:
            if self._index_committed:
                try:
                    for destination, payload in ((self.library.labels_path, old_labels), (self.library.index_path, old_index)):
                        if payload is None:
                            destination.unlink(missing_ok=True)
                        else:
                            staged = destination.with_name(destination.name + ".rollback." + self.session_id)
                            try:
                                staged.write_bytes(payload)
                                os.replace(staged, destination)
                            finally:
                                staged.unlink(missing_ok=True)
                    self._index_committed = False
                except Exception as rollback_error:
                    # cancel() must not expose candidate vectors after an
                    # unsuccessful rollback of an existing identity.
                    self._rollback_failed = True
                    raise RuntimeError("registration_rollback_failed; identity quarantined") from rollback_error
            raise
        finally:
            self.library._invalidate_index_cache()
        preview = read_image(self.directory / "preview.png")
        if preview is not None:
            write_image(self.library.previews_root / f"{self.name}.jpg", preview)
        shutil.rmtree(self.directory)
        return {"saved": self.saved, "target_samples": self.target_samples,
                "sample_count": person["sample_count"]}

    def finalize(self, embedder: Embedder) -> dict[str, Any]:
        try:
            with tempfile.TemporaryDirectory(prefix="face-registration-index-") as directory:
                snapshot = FaceLibrary(Path(directory), embedding_model=self.library.embedding_model,
                                       index_name=self.library.index_path.name, labels_name=self.library.labels_path.name)
                shutil.copy2(self.library.db_path, snapshot.db_path)
                shutil.copytree(self.library.samples_root, snapshot.samples_root, dirs_exist_ok=True)
                self.populate_snapshot(snapshot)
                result = snapshot.train(embedder, repair_orphans=True)
                self.commit(snapshot.index_path.read_bytes())
                return {**result, "index": str(self.library.index_path)}
        except Exception:
            self.cancel()
            raise

    def cancel(self) -> dict[str, Any]:
        if self._rollback_failed:
            raise RuntimeError("registration_rollback_pending; journal retained for owner recovery")
        if self._gallery_committed:
            if self.directory.exists():
                shutil.rmtree(self.directory)
            return {"removed_samples": 0, "remaining_samples": len(self.library.image_files(self.sample_directory)),
                    "person_removed": False, "gallery_committed": True}
        removed = len(self.created_files)
        for path in self._published_files:
            path.unlink(missing_ok=True)
        if self.directory.exists():
            shutil.rmtree(self.directory)
        remaining = self.library.image_files(self.sample_directory)
        db = self.library.load_db()
        person = self.library.find_person(db, self.name)
        same_person = (person is not None and int(person["id"]) == int(self.person["id"])
                       and person.get("registration_session_id") == self.session_id)
        if same_person:
            if not remaining:
                db["people"] = [item for item in db["people"] if int(item["id"]) != int(self.person["id"])]
            elif self.previous_registration_state is None:
                person.pop("registration_state", None)
            else:
                person["registration_state"] = self.previous_registration_state
            if person is not None:
                person.pop("registration_session_id", None)
            self.library.save_db(db)
            self.library._invalidate_index_cache()
        if not remaining and self.sample_directory.exists():
            self.sample_directory.rmdir()
        return {"removed_samples": removed, "remaining_samples": len(remaining),
                "person_removed": bool(same_person and not remaining)}
