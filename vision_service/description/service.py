"""Scene description bound to the perception frame it describes.

Every ``interval_ms`` one perception snapshot (frame + people from that same
frame) goes to the VLM, all calls concurrently: one question about the
surroundings on the whole image, and per person one question on that person's
crop (what they are doing, what they hold).  The answers become structured
``observations`` plus a ``description`` with one sentence per person led by
their name (see ``observations``); a larger model on the brain side turns them
into speech.  People, ids, names and positions all come from that snapshot, so
binding never depends on the model recognising anyone.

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
from vision_service.description.actions import LabelSmoother, canonical_action, clothing_key, holding_key
from vision_service.description.facts import CHINESE_LABELS, build_facts, ordered_people
from vision_service.description.observations import (PresenceDebounce, build_observations, compose_description,
                                                     keep_positive, parse_person_answer, person_region)
from vision_service.outputs.messages import person_payload
from vision_service.types import PeopleFrame, Person

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Result:
    snapshot: PeopleFrame
    answers: dict[str, tuple[str | None, ...]]  # subject_id -> (action, holding, detail, clothing)
    environment: str | None
    context: dict[str, Any]  # same-frame extras: looking_at, expressions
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
        self._latest_context: dict[str, Any] = {}
        self._latest_result: _Result | None = None
        self._last_submit_ms = -10**12
        self._last_publish_ms = -10**12
        self._published_people: set[str] | None = None
        self._presence = PresenceDebounce(rounds=2)
        self._last_description: str | None = None
        # Smoothed across VLM rounds (worker thread only): a new label needs two rounds in a row.
        self._actions = LabelSmoother(confirm=2, hold_ms=10_000)
        self._holdings = LabelSmoother(confirm=2, hold_ms=3_000, key=holding_key)
        self._clothing = LabelSmoother(confirm=2, hold_ms=30_000, key=clothing_key)
        self._executor = ThreadPoolExecutor(max_workers=1 + max(1, config.max_people),
                                            thread_name_prefix="vlm") if self.client else None
        self._coordinator = ThreadPoolExecutor(max_workers=1, thread_name_prefix="describe") if self.client else None
        self.runs = 0
        self.failures = 0
        self.last_error: str | None = None
        self.last_inference_ms: float | None = None
        self.last_source: str | None = None

    # --------------------------------------------------------- main thread
    def offer(self, people: PeopleFrame, *, looking_at: str | None = None,
              expressions: dict[str, str] | None = None) -> None:
        """Called once per processed frame with that frame's gaze target and expressions;
        starts a VLM run when one is due."""
        now = self._clock()
        context = {"looking_at": looking_at, "expressions": dict(expressions or {})}
        with self._lock:
            self._latest_people, self._latest_context = people, context
            due = self._coordinator is not None and not self._busy and now - self._last_submit_ms >= self.config.interval_ms
            if due:
                self._busy = True
                self._last_submit_ms = now
        if due:
            self._coordinator.submit(self._describe, people, context)

    def tick(self) -> dict[str, Any] | None:
        """Publish on the fixed cadence; returns the message sent (for tests/metrics)."""
        now = self._clock()
        with self._lock:
            if now - self._last_publish_ms < self.config.publish_interval_ms or self._latest_people is None:
                return None
            self._last_publish_ms = now
            result = self._latest_result
            if result is not None and now - result.snapshot.frame.timestamp_ms <= self.config.stale_after_ms:
                message = self._message(result.snapshot, result.answers, result.environment, result.context, "vlm")
            else:
                message = self._message(self._latest_people, {}, None, self._latest_context, "perception")
        self.publish(message)
        return message

    def _message(self, snapshot: PeopleFrame, answers: dict[str, tuple[str | None, ...]],
                 environment: str | None, context: dict[str, Any], source: str) -> dict[str, Any]:
        people = ordered_people(snapshot.people)[: self.config.max_people]
        observations = build_observations(snapshot, people, answers=answers, environment=environment,
                                          looking_at=context.get("looking_at"), expressions=context.get("expressions"),
                                          mention_names=self.config.mention_names,
                                          object_names=CHINESE_LABELS, max_objects=self.config.max_objects)
        observations["changes"] = self._presence.update({row["subject_id"]: row["label"]
                                                         for row in observations["people"]})
        description = compose_description(observations, self.config.max_description_chars)
        actions = {row["subject_id"]: "，".join(part for part in (row["action"], row["holding"] and f"手里拿着{row['holding']}")
                                                if part)
                   for row in observations["people"] if row["action"] or row["holding"]}
        facts = build_facts(snapshot, actions=actions, previous_people=self._published_people,
                            max_objects=self.config.max_objects, include_identity=self.config.include_identity)
        self._published_people = {person.subject_id for person in snapshot.people}
        self._last_description = description
        self.last_source = source
        frame = snapshot.frame
        return {
            "type": "visualllm",
            "schema_version": 2,
            "description": description,
            "timestamp": frame.timestamp_ms,
            "facts": facts,
            "observations": observations,
            "camera_id": self.camera_id,
            "frame_id": frame.frame_id,
            "source": source,
            "people": [person_payload(person, frame.width, frame.height) for person in snapshot.people],
        }

    # ------------------------------------------------------------- worker
    def _describe(self, snapshot: PeopleFrame, context: dict[str, Any]) -> None:
        started = time.perf_counter()
        try:
            people = ordered_people(snapshot.people)[: self.config.max_people]
            scene = self._executor.submit(self.client.ask, self.config.environment_prompt, snapshot.frame.image,
                                          max_edge=self.config.image_max_edge, max_tokens=60, max_chars=40)
            crops = {}
            for person in people:
                crop = person_crop(snapshot, person)
                if crop is not None:
                    crops[person.subject_id] = self._executor.submit(
                        self.client.ask, self.config.person_prompt, crop,
                        max_edge=self.config.crop_max_edge, max_tokens=80, max_chars=90)
            environment = keep_positive(scene.result(timeout=self.config.request_timeout_s)[0]) or None
            raw = {}
            for subject_id, future in crops.items():
                try:
                    raw[subject_id] = parse_person_answer(future.result(timeout=self.config.request_timeout_s)[0])
                except Exception as exc:  # one failed crop must not drop the scene
                    logger.debug("person crop failed for %s: %s", subject_id, exc)
            answers = self._smooth(people, raw, snapshot.frame.timestamp_ms)
            elapsed = (time.perf_counter() - started) * 1000
            with self._lock:
                self._latest_result = _Result(snapshot, answers, environment, context, elapsed)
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

    def _smooth(self, people: list[Person], raw: dict[str, tuple[str | None, str | None, str | None]],
                now_ms: int) -> dict[str, tuple[str | None, ...]]:
        """Vocabulary label, held object and clothes per person, stable across rounds; the raw wording rides along."""
        answers = {}
        smoothers = (self._actions, self._holdings, self._clothing)
        for person in people:
            subject_id = person.subject_id
            if subject_id in raw:
                detail, holding, clothing = raw[subject_id]
                action = self._actions.update(subject_id, canonical_action(detail), now_ms)
                held = self._holdings.update(subject_id, holding, now_ms)
                worn = self._clothing.update(subject_id, clothing, now_ms)
            else:  # no answer this round (crop too small or failed): keep what we had
                detail = None
                action, held, worn = (smoother.current(subject_id, now_ms) for smoother in smoothers)
            answers[subject_id] = (action, held, detail, worn)
        present = {person.subject_id for person in people}
        for smoother in smoothers:
            smoother.forget_missing(present, now_ms)
        return answers

    def status(self) -> dict[str, Any]:
        with self._lock:
            result = self._latest_result
            return {"enabled": self.client is not None, "runs": self.runs, "failures": self.failures,
                    "last_error": self.last_error, "last_inference_ms": self.last_inference_ms,
                    "last_source": self.last_source,
                    "last_description": self._last_description,
                    "last_frame_id": result.snapshot.frame.frame_id if result else None}

    def close(self) -> None:
        for executor in (self._coordinator, self._executor):
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
