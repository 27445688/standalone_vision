"""Scene description bound to the perception frame it describes.

Every ``interval_ms`` one perception snapshot (frame + people from that same
frame) goes to the VLM: one whole-scene call plus one crop per person, run
concurrently.  The scene call asks for what the robot would say it sees, in
plain spoken Chinese; people are referred to by box number and the numbers are
replaced with the recognised names afterwards (see ``prompting``).  The answer
is assembled into a ``visualllm`` v2 message whose people, ids and positions
all come from that snapshot, so binding never depends on the model
recognising anyone.

Publishing runs on its own cadence: the freshest VLM snapshot if it is recent
enough, otherwise a perception-only snapshot with a template sentence, so the
brain's 10 s context window never empties because the VLM is slow or offline.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

from vision_service.config import DescriptionConfig
from vision_service.description.facts import build_facts, ordered_people, template_description
from vision_service.description.prompting import name_people, person_region, scene_request
from vision_service.outputs.messages import person_payload
from vision_service.types import PeopleFrame, Person

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Result:
    snapshot: PeopleFrame
    description: str
    actions: dict[str, str]
    inference_ms: float


def person_crop(snapshot: PeopleFrame, person: Person) -> Any | None:
    image = snapshot.frame.image
    height, width = image.shape[:2]
    box = person_region(person, width, height)
    if box is None:
        return None
    crop = image[int(box.y1):int(box.y2), int(box.x1):int(box.x2)]
    return crop if crop.size and min(crop.shape[:2]) >= 32 else None


class DescriptionService:
    def __init__(self, config: DescriptionConfig, client: Any | None,
                 publish: Callable[[dict[str, Any]], None], *, camera_id: str,
                 clock: Callable[[], int] | None = None) -> None:
        self.config = config
        self.client = client if config.enabled else None
        self.publish = publish
        self.camera_id = camera_id
        self._clock = clock or (lambda: int(time.time() * 1000))
        self._lock = threading.Lock()
        self._busy = False
        self._latest_people: PeopleFrame | None = None
        self._latest_result: _Result | None = None
        self._last_submit_ms = -10**12
        self._last_publish_ms = -10**12
        self._published_people: set[str] | None = None
        self._executor = ThreadPoolExecutor(max_workers=1 + max(1, config.max_people),
                                            thread_name_prefix="vlm") if self.client else None
        self._coordinator = ThreadPoolExecutor(max_workers=1, thread_name_prefix="describe") if self.client else None
        self.runs = 0
        self.failures = 0
        self.last_error: str | None = None
        self.last_inference_ms: float | None = None
        self.last_source: str | None = None

    # --------------------------------------------------------- main thread
    def offer(self, people: PeopleFrame) -> None:
        """Called once per processed frame; starts a VLM run when one is due."""
        now = self._clock()
        with self._lock:
            self._latest_people = people
            due = self._coordinator is not None and not self._busy and now - self._last_submit_ms >= self.config.interval_ms
            if due:
                self._busy = True
                self._last_submit_ms = now
        if due:
            self._coordinator.submit(self._describe, people)

    def tick(self) -> dict[str, Any] | None:
        """Publish on the fixed cadence; returns the message sent (for tests/metrics)."""
        now = self._clock()
        with self._lock:
            if now - self._last_publish_ms < self.config.publish_interval_ms or self._latest_people is None:
                return None
            self._last_publish_ms = now
            result = self._latest_result
            if result is not None and now - result.snapshot.frame.timestamp_ms <= self.config.stale_after_ms:
                message = self._message(result.snapshot, result.description, result.actions, "vlm")
            else:
                people = self._latest_people
                message = self._message(people, template_description(people, mention_names=self.config.mention_names),
                                        {}, "perception")
        self.publish(message)
        return message

    def _message(self, snapshot: PeopleFrame, description: str, actions: dict[str, str], source: str) -> dict[str, Any]:
        facts = build_facts(snapshot, actions=actions, previous_people=self._published_people,
                            max_objects=self.config.max_objects, include_identity=self.config.include_identity)
        self._published_people = {person.subject_id for person in snapshot.people}
        self.last_source = source
        frame = snapshot.frame
        return {
            "type": "visualllm",
            "schema_version": 2,
            "description": description,
            "timestamp": frame.timestamp_ms,
            "facts": facts,
            "camera_id": self.camera_id,
            "frame_id": frame.frame_id,
            "source": source,
            "people": [person_payload(person, frame.width, frame.height) for person in snapshot.people],
        }

    # ------------------------------------------------------------- worker
    def _describe(self, snapshot: PeopleFrame) -> None:
        started = time.perf_counter()
        try:
            people = ordered_people(snapshot.people)[: self.config.max_people]
            prompt, image, names = scene_request(snapshot, people, self.config)
            scene = self._executor.submit(self.client.ask, prompt, image,
                                          max_edge=self.config.image_max_edge, max_tokens=160,
                                          max_chars=self.config.max_description_chars)
            crops = {}
            for person in people:
                crop = person_crop(snapshot, person)
                if crop is not None:
                    crops[person.subject_id] = self._executor.submit(
                        self.client.ask, self.config.person_prompt, crop,
                        max_edge=self.config.crop_max_edge, max_tokens=48, max_chars=24)
            description = name_people(scene.result(timeout=self.config.request_timeout_s)[0], names)
            actions = {}
            for subject_id, future in crops.items():
                try:
                    actions[subject_id] = future.result(timeout=self.config.request_timeout_s)[0]
                except Exception as exc:  # one failed crop must not drop the scene
                    logger.debug("person crop failed for %s: %s", subject_id, exc)
            elapsed = (time.perf_counter() - started) * 1000
            with self._lock:
                self._latest_result = _Result(snapshot, description, actions, elapsed)
                self.runs += 1
                self.last_inference_ms = round(elapsed, 1)
                self.last_error = None
        except Exception as exc:
            with self._lock:
                self.failures += 1
                self.last_error = str(exc) or type(exc).__name__
            logger.warning("scene description failed: %s", self.last_error)
        finally:
            with self._lock:
                self._busy = False

    def status(self) -> dict[str, Any]:
        with self._lock:
            result = self._latest_result
            return {"enabled": self.client is not None, "runs": self.runs, "failures": self.failures,
                    "last_error": self.last_error, "last_inference_ms": self.last_inference_ms,
                    "last_source": self.last_source,
                    "last_description": result.description if result else None,
                    "last_frame_id": result.snapshot.frame.frame_id if result else None}

    def close(self) -> None:
        for executor in (self._coordinator, self._executor):
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
