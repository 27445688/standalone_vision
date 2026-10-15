"""2026-10-15 business-behaviour reproductions for docs/架构审计与优化方案.md.

Run from the project root (needs numpy + opencv because unified_runtime.main
imports cv2; no camera, network, model file or room server is touched):

    python -B docs/audit/reproduce_2026_10_15_business.py --report docs/audit/2026-10-15-business-reproductions.json

Every check drives the real project classes in memory. Nothing here changes
business code, configuration, the face gallery or runtime_state.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.vision_protocol import infer_asr_route, normalize_command  # noqa: E402
from unified_runtime.face_attention import FaceAttentionSelector  # noqa: E402
from unified_runtime.interaction_context import InteractionContext  # noqa: E402
from unified_runtime.output_projection import compact_face  # noqa: E402
from unified_runtime.runtime_status import RuntimeStatus  # noqa: E402
from unified_runtime.scheduler import GlobalInferenceScheduler  # noqa: E402


def asr_routing() -> list[dict]:
    """Every ASR sentence on reb_main is passed through the keyword router."""
    sentences = [
        "帮我取消明天的闹钟", "停止播放音乐", "我今天坐车来的", "我在读书",
        "你看今天天气怎么样", "谁知道呢", "我想喝杯水", "手机没电了",
        "看我", "这是什么", "把音乐声音调小一点", "你好呀",
    ]
    rows = []
    for text in sentences:
        route = infer_asr_route(text)
        command = normalize_command({"type": "asr", "text": text})
        rows.append({
            "text": text,
            "action": route and route["action"],
            "target": route and route["target"],
            "intent": route and route["intent"],
            "query": route and route["query"],
            "priority": command and command["priority"],
            "tracking_duration_ms": command and command.get("tracking_duration_ms"),
        })
    return rows


def object_tasks_from_asr() -> list[dict]:
    """What ObjectCommandState does with misrouted everyday sentences."""
    from object_runtime.class_catalog import load_class_catalog
    from object_runtime.command_state import ObjectCommandState

    catalog = load_class_catalog(ROOT / "object_runtime" / "datasets" / "coco80.json")
    aliases = dict(catalog.chinese_aliases)
    state = ObjectCommandState(supported_classes=set(aliases.values()), class_aliases=aliases,
                               force_open_vocab=False, configured_target=None, auto_motion_default=False)
    rows = []
    for text in ("我在读书", "我想喝杯水", "手机没电了", "你看今天天气怎么样"):
        command = normalize_command({"type": "asr", "text": text})
        if command["action"] == "track_visual":  # route_command: not a registered face name
            command.update(action="track_object", target="object")
        decision = state.apply(command)
        rows.append({"text": text, "accepted": decision.accepted, "mode": decision.mode,
                     "coco_class": state.requested_target_class,
                     "yoloe_prompt": state.requested_model_query,
                     "deadline_ms": state.tracking_deadline_ms})
    return rows


def _face_perception(now: int, tracks: list[dict]) -> dict:
    return {"tracks": tracks, "captured_at_ms": now, "expires_at_ms": now + 500,
            "frame_width": 1920, "frame_height": 1080}


def sticky_pause() -> list[dict]:
    """A global clear keeps Face paused until an explicit track_face."""
    now = int(time.time() * 1000)
    ctx, attention = InteractionContext({}), FaceAttentionSelector({})
    face = {"track_id": 1, "state": "tracked", "fresh": True,
            "bbox": {"x1": 10, "y1": 10, "x2": 110, "y2": 130}}
    rows = []

    def sample(step: str, at_ms: int) -> None:
        # A fresh observation at every step, so expiry cannot explain [].
        decision = attention.select(_face_perception(at_ms, [face]), at_ms=at_ms)
        focus = ctx.select_face(decision.track, face_tracks=[face], at_ms=at_ms)
        rows.append({"step": step, "mode": ctx.mode, "context_face_paused": ctx.face_paused,
                     "attention_paused": attention._paused,  # noqa: SLF001 - diagnostic only
                     "face_output": "face#1" if focus else "[]"})

    sample("initial", now)
    clear = normalize_command({"type": "asr", "text": "帮我取消明天的闹钟"}, received_at_ms=now)
    ctx.commit_command(ctx.prepare_command(clear, at_ms=now))
    attention.apply_command(clear, accepted=True, at_ms=now)
    sample("after ASR '帮我取消明天的闹钟'", now + 10)
    track = normalize_command({"type": "vision.command", "action": "track_object", "target": "object",
                               "query": "杯子", "tracking_duration_ms": 3000}, received_at_ms=now + 100)
    ctx.commit_command(ctx.prepare_command(track, at_ms=now + 100))
    sample("after track_object 杯子 (3 s)", now + 200)
    while ctx.tick(at_ms=now + 5_000):
        pass
    sample("object task expired (+5 s)", now + 5_000)
    sample("+1 hour, fresh face still visible", now + 3_600_000)
    return rows


def named_face_status() -> dict:
    """track_face name=张三 while only 李四 is visible."""
    from unified_runtime.main import _face_focus_perception  # imports cv2

    now = int(time.time() * 1000)
    ctx, attention, status = InteractionContext({}), FaceAttentionSelector({}), RuntimeStatus()
    command = normalize_command({"type": "vision.command", "action": "track_face", "target": "face",
                                 "query": "张三", "request_id": "req_zs"}, received_at_ms=now)
    ctx.commit_command(ctx.prepare_command(command, at_ms=now))
    status.record_command(command, "accepted", "accepted", at_ms=now)
    stranger = {"track_id": 7, "name": "李四", "state": "tracked", "fresh": True,
                "bbox": {"x1": 100, "y1": 80, "x2": 260, "y2": 280}}
    # FaceEngine in named mode would find no 张三: target None, state searching.
    engine = {**_face_perception(now, [stranger]), "target": None, "state": "searching"}
    decision = attention.select(engine, at_ms=now)
    focus = ctx.select_face(decision.track, face_tracks=[stranger], at_ms=now)
    projected = _face_focus_perception(engine, focus)
    status.observe(context=ctx, face_perception=projected, at_ms=now)
    record = status.snapshot(at_ms=now)["commands"][0]
    return {"engine_state": engine["state"], "published": compact_face(projected, focus),
            "http_state": record["state"], "http_reason": record["reason"]}


def multi_person_references() -> list[dict]:
    now = int(time.time() * 1000)
    ctx = InteractionContext({})
    ctx.observe(entities=[],
                face_tracks=[{"track_id": 1, "state": "tracked"}, {"track_id": 2, "state": "tracked"}],
                person_tracks=[{"track_id": 11, "label": "person", "bbox_norm": [0, 0, .4, 1]},
                               {"track_id": 12, "label": "person", "bbox_norm": [.5, 0, .9, 1]}],
                at_ms=now)
    rows = []
    for text in ("指向的那个杯子", "看我手里的东西", "这是什么"):
        command = normalize_command({"type": "asr", "text": text}, received_at_ms=now)
        decision = ctx.prepare_command(command, at_ms=now)
        rows.append({"text": text, "reference": command["reference"],
                     "accepted": decision.accepted, "reason": decision.reason})
    return rows


def scheduler_rates() -> list[dict]:
    """Simulated steady state with fixed stage costs and a 30 FPS source."""
    rows = []
    for label, costs in (("default_stage_ms", {"face": 48, "object": 42, "gesture": 15}),
                         ("faster", {"face": 30, "object": 20, "gesture": 12}),
                         ("slower", {"face": 80, "object": 60, "gesture": 25})):
        scheduler = GlobalInferenceScheduler(0.85, {"face": .25, "object": .45, "gesture": .30},
                                             default_stage_ms=costs,
                                             priority=["object", "gesture", "face"],
                                             max_stages_per_frame=1)
        period, duration = 1 / 30, 60.0
        clock, next_frame, loops = 0.0, 0.0, 0
        runs = {name: 0 for name in costs}
        while clock < duration:
            clock = max(clock, next_frame)
            loops += 1
            next_frame = (int(clock / period) + 1) * period
            for stage in scheduler.plan(30.0, clock):
                elapsed = costs[stage] / 1000
                clock += elapsed
                scheduler.mark(stage, elapsed, clock)
                runs[stage] += 1
            clock += 0.002
        rows.append({"costs_ms": costs, "stage_hz": {k: round(v / duration, 2) for k, v in runs.items()},
                     "loop_hz": round(loops / duration, 1)})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = {
        "generated_at_ms": int(time.time() * 1000),
        "asr_routing": asr_routing(),
        "object_tasks_from_asr": object_tasks_from_asr(),
        "sticky_pause": sticky_pause(),
        "named_face_status": named_face_status(),
        "multi_person_references": multi_person_references(),
        "scheduler_simulation": scheduler_rates(),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
