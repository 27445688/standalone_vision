"""Object inference engine without camera, window, room or gesture ownership."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.frame_packet import FramePacket
from gesture_runtime.fusion import (
    PointingConfirmation,
    clip_pointing_ray,
    hand_bbox_norm,
    ray_target_intersection,
)
from object_runtime.class_catalog import load_class_catalog
from object_runtime.command_state import ObjectCommandState
from object_runtime.detector import (
    OpenVocabularyTargetManager,
    ResidentObjectDetector,
    resolve_inference_device,
)
from object_runtime.identification import held_reference_candidates, resolve_reference_candidate
from object_runtime.perception_builder import (
    build_avoidance_event,
    build_object_perception_event,
    build_pointing_event,
    build_target_track_payload,
    candidate_track_payload,
)
from object_runtime.reference_resolver import ResidentQueryFallbackPolicy
from object_runtime.target_selector import TargetSelector, ray_mask_weighted_score
from unified_runtime.gesture_pipeline import GestureFrame


@dataclass(slots=True)
class ObjectEngineResult:
    perception: dict[str, Any]
    tracks: list[dict[str, Any]]
    target: dict[str, Any] | None
    management: list[dict[str, Any]]
    detections: list[dict[str, Any]]
    preview_tracks: list[dict[str, Any]] | None = None


class ObjectEngine:
    def __init__(
        self,
        config: dict[str, Any],
        *,
        runtime_root: Path,
        avoidance_config: dict[str, Any],
        disable_open_vocab: bool = False,
    ) -> None:
        import torch
        from ultralytics import YOLO

        self.config = config
        self.runtime_root = runtime_root
        tracking = dict(config.get("tracking", {}))
        model_config = dict(config.get("model", {}))
        self.device = resolve_inference_device(
            model_config.get("device", "auto"),
            bool(torch.cuda.is_available()),
        )
        if self.device.startswith("cuda"):
            torch.backends.cudnn.benchmark = True
        model_path = Path(str(model_config.get("path") or "model/yolo26n.pt"))
        if not model_path.is_absolute():
            model_path = runtime_root / model_path
        model_ref = str(model_path) if model_path.exists() else str(
            model_config.get("download_name") or model_path.name
        )
        self.model = YOLO(model_ref, verbose=False)
        try:
            self.model.to(self.device)
        except Exception:
            if not self.device.startswith("cuda"):
                raise
            self.device = "cpu"
            self.model.to(self.device)
        names = self.model.names
        name_sequence = [
            str(name).strip().lower()
            for name in (
                [names[index] for index in sorted(names)] if isinstance(names, dict) else names
            )
        ]
        supported_classes = {name for name in name_sequence if name}
        dataset_path = Path(str(config.get("dataset", {}).get("path") or "datasets/coco80.json"))
        if not dataset_path.is_absolute():
            dataset_path = runtime_root / dataset_path
        catalog = load_class_catalog(dataset_path)
        catalog.validate_model_names(name_sequence)
        aliases = dict(catalog.chinese_aliases)
        aliases.update(
            {
                str(alias).strip().lower(): str(value).strip().lower()
                for alias, value in tracking.get("class_aliases", {}).items()
                if str(alias).strip() and str(value).strip()
            }
        )
        allowed = {
            str(name).strip().lower()
            for name in tracking.get("allowed_classes", [])
            if str(name).strip()
        }
        self.active_classes = allowed or supported_classes
        self.resident_detector = ResidentObjectDetector(
            self.model,
            {**tracking, "_preserve_motion_center": True},
            self.active_classes,
            self.device,
        )
        open_config = dict(config.get("open_vocab", {}))
        if disable_open_vocab:
            open_config["enabled"] = False
        self.open_config = open_config
        self.open_vocab = OpenVocabularyTargetManager(
            open_config,
            (1, 1),
            self.device,
        )
        reference_config = dict(tracking.get("reference_resolution", {}))
        configured_target = str(tracking.get("target_class") or "").strip().lower() or None
        self.command_state = ObjectCommandState(
            supported_classes=supported_classes,
            class_aliases=aliases,
            force_open_vocab=bool(open_config.get("force_for_asr", False)),
            configured_target=configured_target,
            auto_motion_default=bool(tracking.get("auto_motion_enabled", False)),
            fuzzy_match_enabled=bool(reference_config.get("fuzzy_enabled", True)),
            fuzzy_min_score=float(reference_config.get("fuzzy_min_score", 0.9)),
            fuzzy_min_margin=float(reference_config.get("fuzzy_min_margin", 0.08)),
        )
        self.selector = TargetSelector(tracking)
        self.fallback = ResidentQueryFallbackPolicy(
            open_config,
            float(tracking.get("confidence", 0.3)),
        )
        self.fallback.reset(
            self.command_state.requested_target_class,
            self.command_state.requested_query or self.command_state.requested_target_class,
            now=time.monotonic(),
        )
        pointing = dict(config.get("_shared_gesture_pointing", {}))
        self.pointing_confirmation = PointingConfirmation(
            int(pointing.get("confirm_frames", 3)),
            float(pointing.get("min_ray_score", 0.42)),
            float(pointing.get("min_score_margin", 0.08)),
        )
        self.auto_pointing = bool(pointing.get("auto_enable", False))
        self.track_cache: dict[str, dict[str, Any]] = {}
        self.track_hold_s = float(tracking.get("track_hold_s", 1.5))
        self.minimum_area_ratio = float(tracking.get("minimum_area_ratio", 0.002))
        self.ttl_ms = max(100, int(config.get("output", {}).get("ttl_ms", 500)))
        self.avoidance_threshold = max(
            0.0, min(1.0, float(avoidance_config.get("area_ratio_threshold", 0.7)))
        )
        self.avoidance_excluded = {
            str(name).strip().lower()
            for name in avoidance_config.get("excluded_classes", ["person"])
            if str(name).strip()
        }
        self.held_reference_min_score = max(
            0.0, min(1.0, float(open_config.get("held_reference_min_score", 0.15)))
        )
        self.fallback_diagnostics = self.fallback.last_diagnostics

    @property
    def pointing_required(self) -> bool:
        return bool(self.command_state.pointing_mode or self.auto_pointing)

    def apply_command(self, command: dict[str, Any]) -> list[dict[str, Any]]:
        decision = self.command_state.apply(command)
        event = {
            "action": decision.action,
            "state": "command_accepted" if decision.accepted else "command_ignored",
            "request_id": decision.request_id,
            "mode": decision.mode,
            "reason": decision.reason,
            **decision.status_fields,
        }
        if not decision.accepted:
            return [event]
        self.fallback.reset(
            self.command_state.requested_target_class,
            self.command_state.requested_query or self.command_state.requested_target_class,
            now=time.monotonic(),
        )
        self.fallback_diagnostics = self.fallback.last_diagnostics
        if decision.reset_tracking:
            self.selector.reset()
            self.pointing_confirmation.reset()
        if decision.clear_open_vocab:
            self.open_vocab.clear()
        if decision.open_vocab_query:
            self.open_vocab.set_query(decision.open_vocab_query)
        return [event]

    def process(self, packet: FramePacket, gesture: GestureFrame) -> ObjectEngineResult:
        now = time.monotonic()
        management: list[dict[str, Any]] = []
        expired = self.command_state.expire_tracking(packet.captured_at_ms)
        if expired is not None:
            self.selector.reset()
            self.pointing_confirmation.reset()
            self.open_vocab.clear()
            self.fallback.reset(None, None, now=now)
            management.append({"action": "track_object", "state": "tracking_expired",
                               "request_id": expired.request_id, "reason": "tracking_duration_elapsed"})
        display, current = self.resident_detector.detect(
            packet.frame,
            frame_index=packet.frame_id,
            now=now,
            track_cache=self.track_cache,
        )
        preview_detections = list(getattr(self.resident_detector, "preview_detections", display))
        for key, cached in list(self.track_cache.items()):
            if int(cached.get("last_seen_frame", -1)) == packet.frame_id:
                continue
            if now - float(cached.get("last_seen", now)) > self.track_hold_s:
                self.track_cache.pop(key, None)

        fallback_decision = self.fallback.observe(current, now=now)
        self.fallback_diagnostics = fallback_decision.diagnostics
        if (
            fallback_decision.should_escalate
            and self.command_state.requested_model_query is None
            and self.command_state.activate_open_vocab_fallback(fallback_decision.model_prompt)
        ):
            self.open_vocab.set_query(self.command_state.requested_model_query)
        requested_class = self.command_state.requested_target_class
        requested_query = self.command_state.requested_query
        requested_model_query = self.command_state.requested_model_query
        reference = self.command_state.reference
        self.open_vocab.frame_size = (packet.width, packet.height)
        hand_boxes: list[tuple[Any, list[float]]] = []
        for hand in gesture.hands:
            if not hand.detected or not hand.is_fresh(packet.captured_at_ms):
                continue
            box = hand_bbox_norm(hand.raw.get("landmarks", []))
            if box is not None:
                hand_boxes.append((hand.hand_track_id, box))
        if not gesture.hands and gesture.is_fresh(packet.captured_at_ms):
            legacy_hand_box = hand_bbox_norm(gesture.raw.get("landmarks", []))
            if legacy_hand_box is not None:
                hand_boxes.append(("primary", legacy_hand_box))
        held_waiting = reference == "held_by_hand" and not hand_boxes
        open_candidate = self.open_vocab.update(
            packet.frame,
            packet.frame_id,
            reference_bbox=(self.selector.previous_target or {}).get("bbox"),
            hand_references=hand_boxes if reference == "held_by_hand" else None,
            held_reference_required=reference == "held_by_hand",
        )
        if open_candidate is not None:
            open_candidate["last_seen"] = now
            open_candidate["last_seen_frame"] = packet.frame_id
            open_candidate["cache_key"] = f"id:{open_candidate.get('track_id')}"
            display.append(open_candidate)
            current.append(open_candidate)
            preview_detections.append(open_candidate)
            self.track_cache[open_candidate["cache_key"]] = dict(open_candidate)

        pointing_mode = self.command_state.pointing_mode
        pointing_candidate: dict[str, Any] | None = None
        pointing_hand_track_id: Any = None
        selected_pointing_ray: dict[str, Any] | None = None
        ranked: list[tuple[Any, float]] = []
        ranked_details: list[dict[str, Any]] = []
        pointing_hands = [
            (hand.hand_track_id, hand.pointing_ray)
            for hand in gesture.hands
            if hand.pointing_pose_valid and hand.pointing_ray is not None
            and hand.is_fresh(packet.captured_at_ms)
        ]
        hand_evidence = {
            hand.hand_track_id: hand.evidence_token or (hand.hand_track_id, packet.frame_id, packet.captured_at_ms)
            for hand in gesture.hands
            if hand.is_fresh(packet.captured_at_ms)
        }
        if not gesture.hands and gesture.is_fresh(packet.captured_at_ms) and gesture.pointing_pose_valid and gesture.pointing_ray is not None:
            pointing_hands = [("primary", gesture.pointing_ray)]
            hand_evidence["primary"] = gesture.evidence_token or ("primary", packet.frame_id, packet.captured_at_ms)
        if (pointing_mode or self.auto_pointing) and pointing_hands:
            candidates = [
                item
                for item in current
                if str(item.get("class") or "").lower() not in {"person", "hand"}
            ]
            if requested_model_query:
                candidates = [item for item in candidates if str(item.get("source") or "").startswith("yoloe")]
            elif requested_class:
                candidates = [item for item in candidates if str(item.get("class") or "").lower() == requested_class]
            best_by_target: dict[Any, dict[str, Any]] = {}
            for hand_track_id, hand_ray in pointing_hands:
                for candidate in candidates:
                    hit = ray_target_intersection(
                        hand_ray,
                        candidate,
                        (packet.width, packet.height),
                    )
                    if hit is None:
                        continue
                    score, mask_hit = ray_mask_weighted_score(
                        hand_ray,
                        candidate,
                        (packet.width, packet.height),
                    )
                    track_id = candidate.get("track_id")
                    previous = best_by_target.get(track_id)
                    if previous is not None and score <= float(previous["ray_score"]):
                        continue
                    best_by_target[track_id] = {
                        "track_id": track_id,
                        "hand_track_id": hand_track_id,
                        "ray_score": score,
                        "ray": hand_ray,
                        "candidate": candidate,
                        "hit": hit,
                        "mask_hit": mask_hit,
                    }
            ranked_details = sorted(
                best_by_target.values(),
                key=lambda item: (
                    float(item["ray_score"]),
                    float(
                        item["candidate"].get(
                            "stable_confidence",
                            item["candidate"].get("confidence", 0.0),
                        )
                    ),
                ),
                reverse=True,
            )
            ranked = [
                (item["track_id"], float(item["ray_score"]))
                for item in ranked_details
            ]
            evidence = hand_evidence.get(ranked_details[0]["hand_track_id"]) if ranked_details else (
                tuple(hand_evidence[hand_id] for hand_id, _ray in pointing_hands)
            )
            if self.pointing_confirmation.update_ranked(ranked, evidence_token=evidence):
                selected_detail = next(
                    (
                        item
                        for item in ranked_details
                        if item["track_id"]
                        == self.pointing_confirmation.candidate_id
                    ),
                    None,
                )
                if selected_detail is not None:
                    pointing_candidate = selected_detail["candidate"]
                    pointing_hand_track_id = selected_detail["hand_track_id"]
                    selected_pointing_ray = selected_detail["ray"]
                    pointing_candidate["ray_score"] = selected_detail["ray_score"]
                    pointing_candidate["ray_hit"] = True
                    pointing_candidate["ray_hit_source"] = selected_detail["hit"].get("source")
                    pointing_candidate["pointing_hand_track_id"] = pointing_hand_track_id
                    if selected_detail["mask_hit"] is not None:
                        pointing_candidate["ray_mask_hit"] = selected_detail["mask_hit"]
        else:
            self.pointing_confirmation.reset("waiting_for_point" if pointing_mode else "idle")

        pointing_ray = clip_pointing_ray(
            selected_pointing_ray,
            pointing_candidate,
            (packet.width, packet.height),
        ) if pointing_candidate is not None else (
            pointing_hands[0][1] if len(pointing_hands) == 1 else None
        )
        selection_detections = current
        selection_open = open_candidate
        if reference == "held_by_hand":
            if held_waiting:
                selection_detections = []
                selection_open = None
                self.selector.reset()
            else:
                selection_detections = held_reference_candidates(current,
                    hand_references=hand_boxes, minimum_score=self.held_reference_min_score,
                    frame_size=(packet.width, packet.height))
                selection_open = next((item for item in selection_detections
                    if open_candidate is not None and item.get("track_id") == open_candidate.get("track_id")), None)
                if self.selector.active_track_id is not None and not any(
                    item.get("track_id") == self.selector.active_track_id for item in selection_detections
                ):
                    # Cached scene geometry cannot prolong a lost hand relation.
                    self.selector.reset()
            if pointing_candidate is not None:
                pointing_candidate = next((item for item in selection_detections
                    if item.get("track_id") == pointing_candidate.get("track_id")), None)
                if pointing_candidate is None:
                    self.pointing_confirmation.reset("no_held_candidate")

        identification: dict[str, Any] | None = None
        if self.command_state.identification_requested:
            resolution = resolve_reference_candidate(
                reference,
                current,
                hand_references=hand_boxes,
                minimum_held_score=self.held_reference_min_score if reference == "held_by_hand" else 0.0,
                current_track_id=(
                    self.command_state.reference_track_id
                    if self.command_state.reference_track_id is not None
                    else self.selector.active_track_id
                ),
                pointing_candidate=pointing_candidate,
                frame_size=(packet.width, packet.height),
            )
            identification = resolution.to_dict()
            if resolution.state == "resolved":
                identification.update({"state": "unknown", "reason": "identifier_unavailable", "request_id": self.command_state.active_request_id})
            identification_candidate = (
                resolution.candidate
                if resolution.state == "resolved"
                and resolution.candidate is not None
                and resolution.candidate.get("track_id") is not None
                else None
            )
        else:
            identification_candidate = None

        selection = self.selector.select(
            current_detections=selection_detections,
            track_cache=self.track_cache,
            frame_size=(packet.width, packet.height),
            now=now,
            minimum_area=packet.width * packet.height * self.minimum_area_ratio,
            requested_target_class=requested_class,
            requested_model_query=requested_model_query,
            pointing_mode=pointing_mode,
            auto_motion_enabled=self.command_state.auto_motion_enabled,
            open_candidate=selection_open,
            pointing_candidate=pointing_candidate,
        )
        target = selection.target
        if pointing_mode and pointing_candidate is None:
            target = None
            self.selector.reset()
            selection.diagnostics.update({"state": self.pointing_confirmation.status, "reason": "pointing_target_not_confirmed"})
        if held_waiting:
            selection.diagnostics.update({"state": "waiting_for_hand", "reason": "hand_reference_missing"})
        if self.command_state.identification_requested:
            # A semantic backend is deliberately optional, but a resolved
            # current/pointed/held track is still the object being attended.
            # Its stable detector label and live bbox may be projected while
            # the richer identification state remains internal.
            target = identification_candidate
        self.selector.record_output(target)

        avoidance, _candidate, _bbox_value = build_avoidance_event(
            display,
            packet.width,
            packet.height,
            self.avoidance_excluded,
            self.avoidance_threshold,
        )
        pointing = build_pointing_event(
            requested=pointing_mode,
            requested_query=requested_query,
            requested_target_class=requested_class,
            requested_model_query=requested_model_query,
            confirm_frames=self.pointing_confirmation.confirm_frames,
            required_frames=self.pointing_confirmation.required_frames,
            pose_valid=bool(pointing_hands),
            ray=pointing_ray,
            candidate=pointing_candidate,
        )
        pointing.update(
            {
                "state": self.pointing_confirmation.status,
                "hand_track_id": pointing_hand_track_id,
                "rays": [
                    {"hand_track_id": hand_track_id, "ray": hand_ray}
                    for hand_track_id, hand_ray in pointing_hands
                ],
                "candidates": [
                    {
                        "track_id": item["track_id"],
                        "hand_track_id": item["hand_track_id"],
                        "ray_score": round(float(item["ray_score"]), 4),
                    }
                    for item in ranked_details[:5]
                ],
            }
        )
        tracks: list[dict[str, Any]] = []
        for candidate in current:
            if candidate.get("track_id") is None:
                continue
            payload = candidate_track_payload(candidate, packet.width, packet.height,
                                              include_motion_center=True)
            for key in ("raw_class", "query_label", "grounded_label"):
                if candidate.get(key) is not None:
                    payload[key] = candidate[key]
            tracks.append(payload)
        target_payload = None
        if target is not None:
            target_payload = build_target_track_payload(
                target,
                packet.width,
                packet.height,
                request_id=self.command_state.active_request_id,
                requested_query=requested_query,
                requested_target_class=requested_class,
                requested_model_query=requested_model_query,
                pointing_mode=pointing_mode,
                pointing_candidate=pointing_candidate,
            )
        ambiguous = selection.diagnostics.get("state") == "ambiguous" or self.pointing_confirmation.status == "ambiguous"
        state = "tracking" if target is not None else (
            str((identification or {}).get("state"))
            if self.command_state.identification_requested and identification
            else ("ambiguous" if ambiguous else ("locating" if requested_class or requested_model_query else ("waiting_for_point" if pointing_mode else "idle")))
        )
        perception = build_object_perception_event(
            camera_id=packet.camera_id,
            frame_id=packet.frame_id,
            tracks=tracks,
            target=target_payload,
            state=state,
            query=requested_query or requested_class,
            model_prompt=requested_model_query or requested_class,
            gesture=gesture.event,
            pointing=pointing,
            avoidance=avoidance,
            identification=identification,
            reference=reference,
            captured_at_ms=packet.captured_at_ms,
            ttl_ms=self.ttl_ms,
            model_error=self.open_vocab.last_error if requested_model_query else None,
        )
        perception["selection"] = selection.diagnostics
        perception["resident_fallback"] = self.fallback_diagnostics
        if requested_model_query:
            perception["open_vocab"] = self.open_vocab.last_diagnostics
        preview_tracks = [
            candidate_track_payload(candidate, packet.width, packet.height)
            for candidate in preview_detections
        ]
        return ObjectEngineResult(perception, tracks, target_payload, management, current, preview_tracks)

    def close(self) -> None:
        return None
