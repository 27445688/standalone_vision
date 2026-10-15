"""Offline reproductions for the 2026-09-03 source audit.

No camera, model inference, production room connection, or production face
database is used. Exit 1 means a documented defect reproduced; exit 2 means
the reproduction itself failed. These are audit probes, not passing tests.
Run with the project's .venv Python. See docs/代码审计与问题复现.md.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import concurrent.futures
import json
from pathlib import Path
import queue
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np


def finding(issue: str, expected: object, actual: object, reproduced: bool) -> dict:
    return dict(issue=issue, reproduced=bool(reproduced), expected=expected, actual=actual)


def command_routing() -> dict:
    from common.room_command_subscriber import RoomCommandSubscriber

    tree = ast.parse((ROOT / "unified_runtime/main.py").read_text(encoding="utf-8"))
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == "RoomCommandSubscriber")
    # Read the real entrypoint's assembly, rather than inventing a configuration.
    keywords = {kw.arg: kw.value for kw in call.keywords}
    roles = ([ast.literal_eval(n) for n in call.args[1:3]] if len(call.args) >= 3 else
             [ast.literal_eval(keywords[name]) for name in ("target_type", "source")])
    subscriber = RoomCommandSubscriber("ws://offline.invalid", *roles, queue.Queue())
    samples = [
        dict(type="vision.command", action="track_object", target="object", query="cup"),
        dict(type="vision.command", action="track_face", target="face"),
        dict(type="vision.command", action="clear_tracking", target="visual"),
        dict(type="vision.command", action="register_face", target="face", name="Audit"),
        dict(type="asr", text="看着杯子"),
    ]
    accepted = [subscriber._parse_command(json.dumps(p, ensure_ascii=False)) is not None
                for p in samples]
    control = RoomCommandSubscriber("ws://offline.invalid", target_type="visual",
                                    source="unified", command_queue=queue.Queue())
    control_accepted = [control._parse_command(json.dumps(p, ensure_ascii=False)) is not None
                        for p in samples]
    assert all(control_accepted), "Probe inputs must be valid under the supported subscriber role"
    return finding("A01", "All five commands accepted by the Unified subscriber",
                   dict(target_type=roles[0], source=roles[1], accepted=accepted,
                        control_accepted=control_accepted), not all(accepted))


def sface_registration_crop() -> dict:
    from face_runtime.main import OpenCVSFaceBackend, OpenCVSFaceDetection
    from unified_runtime.face_engine import FaceEngine

    detector_result = OpenCVSFaceDetection(
        bbox=np.array([10, 10, 30, 30], np.float32), det_score=0.99,
        normed_embedding=None, raw=np.zeros(15, np.float32))
    translated = FaceEngine._translate_detection(
        detector_result, scale_x=1, scale_y=1, offset_x=50, offset_y=50)
    backend = OpenCVSFaceBackend({})
    backend.recognizer = SimpleNamespace(alignCrop=lambda *_: np.zeros((112, 112, 3), np.uint8))
    frame = np.zeros((100, 100, 3), np.uint8)
    assert backend.aligned_crop(frame, detector_result).shape == (112, 112, 3)
    try:
        crop = backend.aligned_crop(frame, translated)
        actual = "None" if crop is None else list(crop.shape)
        reproduced = False
    except TypeError as exc:
        actual, reproduced = f"TypeError: {exc}", True
    return finding("A02", "A valid crop from the translated detection", actual, reproduced)


def expired_coordinate_send() -> dict:
    from common.room_event_publisher import RoomEventPublisher
    from unified_runtime.output_projection import compact_object

    track = dict(label="cup", bbox=dict(x1=10, y1=20, x2=30, y2=40))
    rich = dict(tracks=[track], target=track, captured_at_ms=1000, expires_at_ms=1500)
    publisher = RoomEventPublisher("ws://offline.invalid", "vision.perception", "unified",
                                   exact_payloads=True, queue_size=128)
    sent = []

    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def send(self, body):
            sent.append(json.loads(body))
            publisher._stop.set()

    publisher.publish_coordinates(compact_object(rich, track), expires_at_ms=rich["expires_at_ms"])
    try:
        # Exercise the actual asynchronous send path, replacing only the socket.
        with patch("websockets.legacy.client.connect", return_value=Connection()):
            try:
                asyncio.run(asyncio.wait_for(publisher._run(), timeout=1))
            except TimeoutError:
                pass
    finally:
        publisher.close()
    return finding("A03", "Expired coordinates discarded before send",
                   dict(sent_count=len(sent), payloads=sent), any(p.get("tracks") for p in sent))


def shared_ray_scaling() -> dict:
    from common.frame_packet import FramePacket
    from gesture_runtime.fusion import GestureCommandStep
    from object_runtime.perception_builder import build_object_perception_event
    from unified_runtime.gesture_pipeline import GestureFrame
    from unified_runtime.main import _gesture_for_source, _scale_pixel_payload

    ray = dict(tip_px=dict(x=10, y=20), end_px=dict(x=30, y=40))
    gesture = GestureFrame({}, {"ray": ray}, GestureCommandStep(None, None, False, False, False),
                           ray, True, True)
    event = build_object_perception_event(
        camera_id="audit", frame_id=1, tracks=[], target=None, state="idle",
        query=None, model_prompt=None, gesture=gesture.event,
        pointing={"ray": ray, "rays": [{"hand_track_id": 1, "ray": ray}]}, avoidance={})
    analysis = FramePacket("audit", 1, 1000, np.zeros((100, 100, 3), np.uint8))
    source = FramePacket("audit", 1, 1000, np.zeros((200, 200, 3), np.uint8))
    rebased = _scale_pixel_payload(event, 2, 2)
    assert rebased["pointing"]["ray"]["tip_px"]["x"] == 20
    source_gesture = _gesture_for_source(gesture, analysis, source)
    actual = dict(analysis_tip_x=gesture.pointing_ray["tip_px"]["x"],
                  source_tip_x=source_gesture.pointing_ray["tip_px"]["x"])
    return finding("A04", dict(analysis_tip_x=10, source_tip_x=20), actual,
                   actual != dict(analysis_tip_x=10, source_tip_x=20))


def fusion_live_track_rebind() -> dict:
    from common.frame_packet import FramePacket
    from unified_runtime.person_face_fusion import PersonFaceFusion

    def person(track_id, left):
        return dict(track_id=track_id, label="person", fresh=True,
                    bbox_norm=[left, 0.05, left + 0.4, 0.95])

    def run(new_first):
        fusion = PersonFaceFusion()
        frame = np.zeros((100, 100, 3), np.uint8)
        face = dict(track_id=7, bbox_norm=[0.33, 0.12, 0.45, 0.30], name="AuditAlice")
        fusion.update(FramePacket("audit", 1, 1000, frame), [face], [person(12, 0.2)])
        people = [person(99, 0.21), person(12, 0.2)]
        if not new_first:
            people.reverse()
        result = fusion.update(FramePacket("audit", 2, 1100, frame), [], people)
        return {str(p["person_track_id"]): dict(name=p["name"], entity_id=p["entity_id"])
                for p in result.entities}

    new_first, existing_first = run(True), run(False)
    return finding("A05", "Identity stays on live person 12 regardless of detection order",
                   dict(new_first=new_first, existing_first=existing_first),
                   new_first["99"]["name"] == "AuditAlice" and new_first != existing_first)


def registration_overwrite() -> dict:
    from face_runtime.face_library import FaceLibrary, RegistrationSession, write_image

    with tempfile.TemporaryDirectory(prefix="vision_audit_samples_") as temp:
        library = FaceLibrary(Path(temp), embedding_model="sface")
        _, person = library.ensure_person("Audit")
        folder = library.person_dir(person)
        for number in (1, 3):
            assert write_image(folder / f"{number:04d}.jpg", np.full((16, 16, 3), 25, np.uint8))
        old_bytes = (folder / "0003.jpg").read_bytes()
        session = RegistrationSession(library, "Audit", min_face_width=1, min_blur=0, sample_gap_s=0)
        saved, reason = session.try_capture(np.full((16, 16, 3), 240, np.uint8), 16, 10, 1)
        actual = dict(saved=saved, reason=reason,
                      files=sorted(p.name for p in folder.glob("*.jpg")),
                      existing_sample_changed=(folder / "0003.jpg").read_bytes() != old_bytes)
    return finding("A06", "Append a third sample without changing 0003.jpg", actual,
                   saved and actual["existing_sample_changed"])


def cancelled_http_status() -> dict:
    from unified_runtime.face_engine import FaceEngine
    from unified_runtime.face_registration_api import FaceRegistrationHttpApi

    api = FaceRegistrationHttpApi({"enabled": False}, queue.Queue())
    api.record_events([dict(action="register_face", state="started", request_id="original", name="Audit")])
    engine = object.__new__(FaceEngine)
    engine.registration = SimpleNamespace(name="Audit", cancel=lambda: {"removed_samples": 0})
    engine.registration_request_id = "original"
    events = engine.apply_command(dict(action="cancel_register_face", request_id="cancel"))
    api.record_events(events)
    response, body = api.enqueue(dict(name="NextAudit", request_id="next"))
    actual = dict(engine_registration=engine.registration,
                  http_state=api.get_status("original")["state"], next_http_status=int(response),
                  next_error=body.get("error"))
    return finding("A07", "Cancelled registration is terminal; next POST accepted", actual,
                   engine.registration is None and response == 409)


def concurrent_http_registration() -> dict:
    from unified_runtime.face_registration_api import FaceRegistrationHttpApi

    # Launch both requests together. Admission now locks across the queue
    # publication boundary, so a barrier inside put_nowait would deadlock.
    rendezvous = threading.Barrier(2)

    pending = queue.Queue()
    api = FaceRegistrationHttpApi({"enabled": False}, pending)

    def enqueue(index):
        rendezvous.wait(timeout=3)
        return api.enqueue(dict(name=f"Audit{index}", request_id=f"r{index}"))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(enqueue, i) for i in range(2)]
        codes = [int(f.result(timeout=5)[0]) for f in futures]
    return finding("A08", "One POST returns 202 and the other 409",
                   dict(statuses=codes, queued=pending.qsize()), codes == [202, 202])


def delayed_expression() -> dict:
    from unified_runtime.face_expression import FaceExpressionRuntime, _ExpressionResult

    runtime = FaceExpressionRuntime({"enabled": False}, project_root=ROOT)
    probabilities = np.array([0, 0, 0, 1, 0, 0, 0], np.float32)
    runtime._result_queue.put_nowait(_ExpressionResult(
        track_id=7, frame_id=1, captured_at_ms=1000, probabilities=probabilities,
        elapsed_ms=9000, error=None))
    runtime._drain_results(10000)
    snapshot = runtime.snapshot(7, at_ms=10000)
    actual = dict(expression=snapshot.expression, updated_at_ms=snapshot.updated_at_ms,
                  source_captured_at_ms=1000, stale_ms=runtime.stale_ms)
    runtime.close()
    return finding("A09", "A nine-second-old expression result is stale", actual,
                   snapshot.expression is not None)


CASES = {
    "A01": command_routing,
    "A02": sface_registration_crop,
    "A03": expired_coordinate_send,
    "A04": shared_ray_scaling,
    "A05": fusion_live_track_rebind,
    "A06": registration_overwrite,
    "A07": cancelled_http_status,
    "A08": concurrent_http_registration,
    "A09": delayed_expression,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append", help="Run selected cases only")
    parser.add_argument("--json-output", type=Path, help="Save machine-readable results")
    args = parser.parse_args()
    results = []
    for key in args.case or CASES:
        try:
            result = CASES[key]()
        except Exception as exc:
            result = dict(issue=key, reproduced=False, probe_error=f"{type(exc).__name__}: {exc}")
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if any("probe_error" in r for r in results):
        return 2
    return 1 if any(r["reproduced"] for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
