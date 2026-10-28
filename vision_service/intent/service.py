"""Answer the brain's ``vision.intent``: look at one qualifying frame now and describe it.

The brain sends ``vision.intent`` on ``reb_main`` when the user asks the robot to
look ("你看看左边有什么"), after any head turn has finished.  This service takes a
frame - one received after the request when ``fresh_frame`` is set, else the
newest one no older than ``latest_frame_max_age_ms`` - describes it with the
Alibaba Cloud model or the local LM Studio model as ``route`` asks, and sends one
``vision.intent.result`` before ``deadline_ms`` runs out.

What keeps it predictable:

* one request at a time; a newer request supersedes the running one, which is
  answered ``superseded`` at once, and a repeated ``intent_id`` is ignored;
* model calls run on worker threads, so the deadline holds even when a call
  hangs; a cloud answer cut short by the deadline keeps its complete sentences;
* a cloud failure, a missing key or no first word within ``cloud_first_token_ms``
  falls back to the local model while ``local_fallback_min_ms`` is left;
* an ``ok`` is never sent late: past ``deadline_ms`` it becomes ``expired``;
* names come from the local face library only (see ``marks``).
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from vision_service.config import IntentConfig
from vision_service.intent.marks import (Mark, bind_names, choose_marks, complete_sentences, draw_marks, finish,
                                         names_sentence)
from vision_service.intent.protocol import (INTENT_TYPE, IntentRequest, InvalidIntent, parse_intent,
                                            result_message)
from vision_service.types import PeopleFrame

logger = logging.getLogger(__name__)

Reply = Callable[[dict[str, Any], "int | None"], None]  # (result message, expires_at_ms)
SEEN_IDS = 256
MODEL_THREADS = 4  # an abandoned call keeps its thread until its own socket timeout
LOOK_DIRECTIONS = {"look_left": "左边", "look_right": "右边", "look_up": "上面", "look_down": "下面"}


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass(eq=False)
class _Job:
    request: IntentRequest
    reply: Reply
    started: float = field(default_factory=time.monotonic)
    superseded: bool = False
    answered: bool = False


@dataclass(frozen=True)
class _Outcome:
    route: str
    model: str
    description: str = ""
    error: str | None = None


class _Call:
    """One model call on a worker thread; its text grows under the service's condition."""

    def __init__(self, condition: threading.Condition) -> None:
        self.condition = condition
        self.parts: list[str] = []
        self.done = False
        self.error: Exception | None = None
        self.cancelled = False

    def run(self, produce: Callable[[], Iterable[str]]) -> None:
        chunks: Any = None
        try:
            chunks = produce()
            for chunk in chunks:
                with self.condition:
                    if self.cancelled:
                        break
                    self.parts.append(chunk)
                    self.condition.notify_all()
        except Exception as exc:
            self.error = exc
        finally:
            close = getattr(chunks, "close", None)
            if callable(close):  # a streaming answer: close the connection now
                try:
                    close()
                except Exception:
                    pass
            with self.condition:
                self.done = True
                self.condition.notify_all()


class IntentService:
    def __init__(self, config: IntentConfig, *, cloud: Any | None, local: Any | None, publish: Reply,
                 cv2_module: Any) -> None:
        self.config = config
        self.cloud = cloud
        self.local = local
        self.publish = publish
        self.cv2 = cv2_module
        self._condition = threading.Condition()
        self._snapshot: PeopleFrame | None = None
        self._pending: _Job | None = None
        self._active: _Job | None = None
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._closing = False
        self._calls = ThreadPoolExecutor(max_workers=MODEL_THREADS, thread_name_prefix="intent-model")
        self.ok = 0
        self.failures: dict[str, int] = {}
        self.last: dict[str, Any] | None = None
        self._worker = threading.Thread(target=self._run, name="intent", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------- inputs
    def receive(self, text: str) -> None:
        """One ``reb_main`` message (Room thread); only vision.intent v1 is acted on."""
        if INTENT_TYPE not in text:
            return
        received_ms = _now_ms()
        try:
            request = parse_intent(text, received_ms=received_ms)
        except InvalidIntent as exc:
            logger.warning("vision.intent rejected (%s): %s", exc.intent_id or "no usable intent_id", exc)
            if exc.intent_id:
                self._send(self.publish, result_message(
                    exc.intent_id, exc.conversation_id, status="failed", route="cloud", model="", description="",
                    frame_after_request_ms=None, latency_ms=0, error="invalid_request", now_ms=_now_ms()),
                    received_ms + 5000)
            return
        if request is not None:
            self._enqueue(request, self.publish)

    def submit(self, data: dict[str, Any], reply: Reply) -> IntentRequest:
        """A request from the local HTTP API; the result goes to ``reply`` instead of the Room."""
        request = parse_intent({"type": INTENT_TYPE, "data": {
            "version": 1, "intent_id": data.get("intent_id") or f"http-{uuid.uuid4().hex[:12]}",
            "conversation_id": data.get("conversation_id", ""), "route": data.get("route", "cloud"),
            "question": data.get("question", ""), "fresh_frame": data.get("fresh_frame", False),
            "after_action": data.get("after_action"), "deadline_ms": data.get("deadline_ms", 3500)}},
            received_ms=_now_ms())
        if not self._enqueue(request, reply):
            raise InvalidIntent(request.intent_id, request.conversation_id, "intent_id already used")
        return request

    def offer(self, snapshot: PeopleFrame) -> None:
        """Every processed frame (main loop thread)."""
        with self._condition:
            self._snapshot = snapshot
            self._condition.notify_all()

    def _enqueue(self, request: IntentRequest, reply: Reply) -> bool:
        job = _Job(request, reply)
        with self._condition:
            if self._closing:
                return False
            if request.intent_id in self._seen:
                logger.info("vision.intent %s repeated; ignored", request.intent_id)
                return False
            self._seen[request.intent_id] = None
            while len(self._seen) > SEEN_IDS:
                self._seen.popitem(last=False)
            older = [item for item in (self._pending, self._active) if item is not None]
            for item in older:
                item.superseded = True
            self._pending = job
            self._condition.notify_all()
        for item in older:
            self._finish(item, _Outcome(item.request.route, "", error="superseded"))
        return True

    # ------------------------------------------------------------- worker
    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._closing)
                if self._closing:
                    return
                job, self._pending = self._pending, None
                self._active = job
            try:
                self._handle(job)
            except Exception:  # one bad request must not stop the service
                logger.exception("vision.intent %s failed", job.request.intent_id)
                self._finish(job, _Outcome(job.request.route, "", error=f"{job.request.route}_error"))
            finally:
                with self._condition:
                    if self._active is job:
                        self._active = None

    def _stopped(self, job: _Job) -> bool:
        return job.superseded or self._closing

    def _wait(self, predicate: Callable[[], bool], until: float) -> None:
        """Wait (holding the condition) until ``predicate``, closing, or ``until`` (monotonic s)."""
        remaining = until - time.monotonic()
        if remaining > 0:
            self._condition.wait_for(lambda: self._closing or predicate(), remaining)

    def _handle(self, job: _Job) -> None:
        request, config = job.request, self.config
        send_by = job.started + (request.deadline_ms - config.send_margin_ms) / 1000
        scene = self._wait_frame(job, send_by - config.frame_wait_reserve_ms / 1000)
        if self._stopped(job):
            return
        if scene is None:
            self._finish(job, _Outcome(request.route, "", error="no_frame"))
            return
        attempts = (self._ask_cloud, self._ask_local) if request.route == "cloud" else (self._ask_local,)
        outcome = _Outcome(request.route, "", error=f"{request.route}_error")
        for index, ask in enumerate(attempts):
            if index and send_by - time.monotonic() < config.local_fallback_min_ms / 1000:
                break
            if index:
                logger.warning("vision.intent %s: cloud gave %s; asking the local model", request.intent_id,
                               outcome.error)
            outcome = ask(job, scene, send_by)
            if self._stopped(job):
                return
            if outcome.description:
                break
        self._finish(job, outcome, frame_offset=scene.frame.timestamp_ms - request.received_ms)

    def _wait_frame(self, job: _Job, until: float) -> PeopleFrame | None:
        request = job.request
        with self._condition:
            while not self._stopped(job):
                scene = self._snapshot
                if scene is not None and self._fits(scene, request):
                    return scene
                remaining = until - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
        return None

    def _fits(self, scene: PeopleFrame, request: IntentRequest) -> bool:
        stamp = scene.frame.timestamp_ms  # vision-side receive time, same clock as received_ms
        if request.fresh_frame:
            return stamp >= request.received_ms + self.config.fresh_frame_delay_ms
        return _now_ms() - stamp <= self.config.latest_frame_max_age_ms

    def _ask_cloud(self, job: _Job, scene: PeopleFrame, send_by: float) -> _Outcome:
        cloud, config = self.cloud, self.config
        model = str(getattr(cloud, "model", "") or "")
        if cloud is None or not cloud.configured:
            return _Outcome("cloud", model, error="cloud_unavailable")
        marks = self._marks(scene)
        image = draw_marks(self.cv2, scene.frame.image, marks)
        prompt = self._prompt(config.prompt, job.request) + ("\n" + config.marks_prompt if marks else "")
        settings, timeout_s = config.cloud, max(0.5, send_by - time.monotonic())
        call = self._start(lambda: cloud.stream(config.system_prompt, prompt, image,
                                                max_edge=settings.image_max_edge, max_tokens=settings.max_tokens,
                                                temperature=settings.temperature, timeout_s=timeout_s))
        if call is None:
            return _Outcome("cloud", model, error="cloud_error")
        first_by = min(send_by, time.monotonic() + config.cloud_first_token_ms / 1000)
        with self._condition:
            self._wait(lambda: job.superseded or call.done or bool(call.parts), first_by)
            if not (self._stopped(job) or call.done or call.parts):
                call.cancelled = True
                return _Outcome("cloud", model, error="cloud_timeout")
            self._wait(lambda: job.superseded or call.done, send_by)
            call.cancelled = True
            text, error, done = "".join(call.parts), call.error, call.done
        if self._stopped(job):
            return _Outcome("cloud", model)
        if error is not None:
            logger.warning("vision.intent %s: cloud model failed: %s", job.request.intent_id, error)
        if error is not None or not done:  # cut short: keep only whole sentences
            text = complete_sentences(text)
        description = self._compose(text, marks)
        if description:
            return _Outcome("cloud", model, description)
        return _Outcome("cloud", model, error="cloud_timeout" if not done else "cloud_error")

    def _ask_local(self, job: _Job, scene: PeopleFrame, send_by: float) -> _Outcome:
        local, config = self.local, self.config
        model = str(getattr(local, "model", "") or "")
        if local is None:
            return _Outcome("local", model, error="local_error")
        prompt = self._prompt(config.local_prompt, job.request)
        settings, timeout_s = config.local, max(0.5, send_by - time.monotonic())
        call = self._start(lambda: [local.ask(prompt, scene.frame.image, max_edge=settings.image_max_edge,
                                              max_tokens=settings.max_tokens,
                                              max_chars=config.max_description_chars, timeout_s=timeout_s)[0]])
        if call is None:
            return _Outcome("local", model, error="local_error")
        with self._condition:
            self._wait(lambda: job.superseded or call.done, send_by)
            call.cancelled = True
            text, error, done = "".join(call.parts), call.error, call.done
        if self._stopped(job):
            return _Outcome("local", model)
        if not done:
            return _Outcome("local", model, error="expired")
        if error is not None:
            logger.warning("vision.intent %s: local model failed: %s", job.request.intent_id, error)
            return _Outcome("local", model, error="local_error")
        description = self._compose(text, self._marks(scene))
        return _Outcome("local", model, description) if description else _Outcome("local", model, error="local_error")

    def _start(self, produce: Callable[[], Iterable[str]]) -> _Call | None:
        call = _Call(self._condition)
        try:
            self._calls.submit(call.run, produce)
        except RuntimeError:  # shutting down
            return None
        return call

    def _marks(self, scene: PeopleFrame) -> list[Mark]:
        if not self.config.mention_names:
            return []
        return choose_marks(scene.people, scene.frame.width, scene.frame.height, self.config.max_marks)

    def _prompt(self, template: str, request: IntentRequest) -> str:
        action = request.after_action
        direction = LOOK_DIRECTIONS.get(action.script_id) if action and action.receipt == "finished" else None
        context = f"这张画面是机器人刚转向{direction}后拍到的，整张画面就是用户问的那个方向。\n" if direction else ""
        return template.replace("{question}", request.question or "你看到了什么").replace("{context}", context)

    def _compose(self, text: str, marks: list[Mark]) -> str:
        """The model's text with names bound; people it never tagged are listed at the end."""
        bound, used = bind_names(text, marks)
        sentence = names_sentence([mark for mark in marks if mark.number not in used])
        body = finish(bound, self.config.max_description_chars - len(sentence))
        return body + sentence if body else ""

    # ------------------------------------------------------------- output
    def _finish(self, job: _Job, outcome: _Outcome, *, frame_offset: int | None = None) -> None:
        request = job.request
        with self._condition:
            if job.answered:
                return
            job.answered = True
        latency = int((time.monotonic() - job.started) * 1000)
        ok = bool(outcome.description)
        error = None if ok else (outcome.error or f"{outcome.route}_error")
        if ok and latency > request.deadline_ms:  # never a late ok
            ok, error = False, "expired"
        self._send(job.reply, result_message(
            request.intent_id, request.conversation_id, status="ok" if ok else "failed", route=outcome.route,
            model=outcome.model, description=outcome.description if ok else "",
            frame_after_request_ms=frame_offset, latency_ms=latency, error=error, now_ms=_now_ms()),
            request.received_ms + request.deadline_ms)

    def _send(self, reply: Reply, message: dict[str, Any], expires_at_ms: int | None) -> None:
        try:
            reply(message, expires_at_ms)
        except Exception:
            logger.exception("vision.intent result could not be sent")
        data = message["data"]
        with self._condition:
            if data["status"] == "ok":
                self.ok += 1
            else:
                self.failures[data["error"]] = self.failures.get(data["error"], 0) + 1
            self.last = {key: data[key] for key in ("intent_id", "status", "route", "model", "error", "latency_ms",
                                                    "frame_after_request_ms", "description")}
        quiet = data["status"] == "ok" or data["error"] == "superseded"
        (logger.info if quiet else logger.warning)(
            "vision.intent %s %s route=%s model=%s latency=%sms frame=%sms%s %s", data["intent_id"], data["status"],
            data["route"], data["model"] or "-", data["latency_ms"], data["frame_after_request_ms"],
            f" error={data['error']}" if data["error"] else "", data["description"][:60])

    def status(self) -> dict[str, Any]:
        with self._condition:
            return {"enabled": True, "cloud_model": getattr(self.cloud, "model", None),
                    "cloud_configured": bool(self.cloud is not None and self.cloud.configured),
                    "local_model": getattr(self.local, "model", None), "ok": self.ok,
                    "failed": dict(self.failures), "last": dict(self.last) if self.last else None}

    def close(self) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._worker.join(timeout=2)
        self._calls.shutdown(wait=False, cancel_futures=True)
