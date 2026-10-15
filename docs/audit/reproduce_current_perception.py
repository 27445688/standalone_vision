"""Read-only reproduction of three perception audit findings.

Run: YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/path/to/standalone_vision python3 docs/audit/reproduce_current_perception.py

Uses real state machines and engine process code with in-memory detector stubs.
No model construction, downloads, network, filesystem samples, or project edits.
Assertions describe currently observed bugs, not desired future behavior.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import os
os.environ["YOLO_AUTOINSTALL"] = "false"

from types import SimpleNamespace
import json
import numpy as np

from common.frame_packet import FramePacket
from gesture_runtime.fusion import GestureCommandStep, PointingConfirmation, hand_bbox_norm
from object_runtime.command_state import ObjectCommandState
from object_runtime.identification import held_candidate_score
from object_runtime.reference_resolver import ResidentQueryFallbackPolicy
from object_runtime.target_selector import TargetSelector
from unified_runtime.gesture_pipeline import GestureFrame, GestureHandFrame
from unified_runtime.interaction_context import InteractionContext
from unified_runtime.object_engine import ObjectEngine
from unified_runtime.person_face_fusion import PersonFaceFusion


def make_candidate(track_id, box):
    x1, y1, x2, y2 = box
    return {"track_id": track_id, "class": "cup", "confidence": .99,
            "stable_confidence": .99, "bbox": tuple(box),
            "center": ((x1 + x2) / 2, (y1 + y2) / 2),
            "area": (x2 - x1) * (y2 - y1), "fresh": True, "source": "yolo26"}


def make_engine(candidate):
    engine = ObjectEngine.__new__(ObjectEngine)
    engine.command_state = ObjectCommandState(supported_classes={"cup"}, class_aliases={},
        force_open_vocab=False, configured_target=None, auto_motion_default=False)
    # Three distinct frames so the result cannot depend on single-frame confirmation.
    engine.selector = TargetSelector({"target_candidate_confirm_frames": 3})
    engine.pointing_confirmation = PointingConfirmation(3, .42, .08)
    engine.auto_pointing = False
    engine.track_cache = {}
    engine.track_hold_s = 1.5
    engine.minimum_area_ratio = .002
    engine.ttl_ms = 500
    engine.avoidance_threshold = .7
    engine.avoidance_excluded = {"person"}
    engine.held_reference_min_score = .15
    engine.fallback = ResidentQueryFallbackPolicy({"enabled": False}, .3)
    engine.fallback_diagnostics = {}
    engine.open_vocab = SimpleNamespace(clear=lambda: None, set_query=lambda query: None,
        update=lambda *args, **kwargs: None, last_error=None)
    engine.resident_detector = SimpleNamespace(
        detect=lambda *args, **kwargs: ([dict(candidate)], [dict(candidate)]))
    return engine


def make_gesture(boxes, frame_id):
    step = GestureCommandStep(None, None, False, False, False)
    hands = []
    for index, (x1, y1, x2, y2) in enumerate(boxes, 1):
        raw = {"landmarks": [{"x": x1, "y": y1}, {"x": x2, "y": y2}] +
               [{"x": (x1 + x2) / 2, "y": (y1 + y2) / 2}] * 19}
        hands.append(GestureHandFrame(index, raw, {}, step, None, False, True, True,
            frame_id, 1000 + frame_id * 100))
    return GestureFrame(hands[0].raw, {}, step, None, False, True, hands,
        frame_id, 1000 + frame_id * 100)


def packet(frame_id):
    return FramePacket("audit", frame_id, 1000 + frame_id * 100,
                       np.zeros((100, 100, 3), np.uint8))


def reproduce_far_object_admitted_as_held():
    candidate = make_candidate(5, [75, 45, 85, 55])
    engine = make_engine(candidate)
    engine.apply_command({"action": "track_object", "target": "object",
                          "query": "cup", "reference": "held_by_hand"})
    for frame_id in range(1, 4):
        gesture = make_gesture([[.05, .45, .15, .55]], frame_id)
        result = engine.process(packet(frame_id), gesture)
    hand_box = hand_bbox_norm(gesture.hands[0].raw["landmarks"])
    score = held_candidate_score(hand_box, candidate, frame_size=(100, 100))
    assert score == 0
    assert result.target is not None and result.target["track_id"] == 5
    assert result.target["held_reference_hand_track_id"] == 1
    return {"candidate_hand_contact_score": score,
            "wrong_target_track_id": result.target["track_id"],
            "wrong_target_bbox_norm": result.target["bbox_norm"],
            "confirmation_frames": 3}


def reproduce_two_hand_union_false_reference():
    candidate = make_candidate(6, [45, 45, 55, 55])
    engine = make_engine(candidate)
    engine.apply_command({"action": "track_object", "target": "object",
                          "intent": "identify_object", "reference": "held_by_hand"})
    gesture = make_gesture([[.05, .45, .15, .55], [.85, .45, .95, .55]], 1)
    separate_scores = [held_candidate_score(hand_bbox_norm(hand.raw["landmarks"]),
        candidate, frame_size=(100, 100)) for hand in gesture.hands]
    result = engine.process(packet(1), gesture)
    assert separate_scores == [0, 0]
    assert result.target is not None and result.target["track_id"] == 6
    assert result.perception["identification"]["candidate"]["held_reference_score"] == .55
    return {"separate_hand_contact_scores": separate_scores,
            "wrong_target_track_id": result.target["track_id"],
            "union_contact_score": result.perception["identification"]["candidate"]["held_reference_score"],
            "semantic_state": result.perception["identification"]["state"],
            "semantic_reason": result.perception["identification"]["reason"]}


def reproduce_held_identity_conflicts_with_fresh_link():
    people = [{"track_id": 10, "label": "person", "bbox_norm": [0, 0, .45, 1], "fresh": True},
              {"track_id": 20, "label": "person", "bbox_norm": [.55, 0, 1, 1], "fresh": True}]
    def face(box):
        return {"track_id": 7, "bbox_norm": box, "name": "Alice", "fresh": True, "state": "tracked"}
    fuser = PersonFaceFusion()
    fuser.update(packet(1), [face([.15, .1, .25, .25])], people)
    faces = [face([.7, .1, .8, .25])]
    result = fuser.update(packet(2), faces, people)
    assert [(entity["person_track_id"], entity["face_track_id"], entity["identity_state"])
            for entity in result.entities] == [(10, "7", "held"), (20, "7", "identified")]
    context = InteractionContext()
    context.observe(entities=result.entities, face_tracks=faces, person_tracks=people, at_ms=1200)
    decision = context.prepare_command({"action": "track_object", "target": "object",
        "reference": "held_by_hand", "speaker_face_track_id": 7}, at_ms=1210)
    assert decision.accepted and decision.command["actor_person_track_id"] == 10
    return {"entities": [{key: item[key] for key in
            ("person_track_id", "face_track_id", "identity_state", "name")} for item in result.entities],
            "fresh_face_owner": result.face_links["7"]["person_track_id"],
            "wrong_command_actor": decision.command["actor_person_track_id"]}


if __name__ == "__main__":
    print(json.dumps({
        "held_roi_fallback_admits_far_object": reproduce_far_object_admitted_as_held(),
        "two_hand_union_admits_middle_object": reproduce_two_hand_union_false_reference(),
        "fresh_face_link_does_not_revoke_old_owner": reproduce_held_identity_conflicts_with_fresh_link(),
    }, ensure_ascii=False, indent=2))
