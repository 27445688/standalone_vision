from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import attention_gaze_arbiter
from .attention_gaze_arbiter import (
    AttentionGazeArbiter,
    load_attention_runtime_config,
)
from .attention_policy import (
    AmbientFacePolicy,
    AttentionCandidate,
    AttentionPolicyConfig,
    LossHoldPolicy,
)
from .vision_protocol import COMMAND_MESSAGE_TYPE, make_perception_event


class AttentionRuntimeConfigTests(unittest.TestCase):
    @staticmethod
    def _write(payload: object, directory: str) -> Path:
        path = Path(directory) / "config.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @staticmethod
    def _policy() -> dict:
        return {
            "ambient_face_enabled": True,
            "ambient_face_stable_ms": 500,
            "ambient_face_stable_frames": 3,
            "ambient_face_target_hold_ms": 1200,
            "ambient_face_switch_margin": 0.15,
            "ambient_face_switch_confirm_frames": 5,
            "ambient_face_memory_ms": 2500,
            "execution_coordinate_max_age_ms": 350,
            "lost_hold_ms": 600,
            "target_reacquire_memory_ms": 2500,
        }

    def test_dedicated_config_loads_enabled_and_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                {"enabled": True, "policy": self._policy()},
                directory,
            )
            enabled, policy = load_attention_runtime_config(path)
        self.assertTrue(enabled)
        self.assertTrue(policy.ambient_face_enabled)
        self.assertEqual(policy.ambient_face_stable_frames, 3)
        self.assertEqual(policy.target_reacquire_memory_ms, 2500)

    def test_enabled_requires_a_json_boolean(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for invalid in ("true", "1", 1, 0, None):
                path = self._write(
                    {"enabled": invalid, "policy": self._policy()},
                    directory,
                )
                with self.subTest(invalid=invalid):
                    with self.assertRaisesRegex(
                        ValueError,
                        "enabled must be JSON true or false",
                    ):
                        load_attention_runtime_config(path)

    def test_policy_is_required_and_strictly_validated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = self._write({"enabled": True}, directory)
            with self.assertRaisesRegex(ValueError, "missing shared config value: policy"):
                load_attention_runtime_config(missing)

            invalid = self._write(
                {
                    "enabled": True,
                    "policy": {"ambient_face_enabled": "true"},
                },
                directory,
            )
            with self.assertRaisesRegex(
                ValueError,
                "ambient_face_enabled must be JSON true or false",
            ):
                load_attention_runtime_config(invalid)

    def test_disabled_config_never_starts_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                {"enabled": False, "policy": self._policy()},
                directory,
            )
            with patch.object(
                attention_gaze_arbiter.AttentionGazeArbiter,
                "run_forever",
            ) as run_forever:
                attention_gaze_arbiter.main(["--config", str(path)])
        run_forever.assert_not_called()

    def test_check_config_never_starts_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(
                {"enabled": True, "policy": self._policy()},
                directory,
            )
            with patch.object(
                attention_gaze_arbiter.AttentionGazeArbiter,
                "run_forever",
            ) as run_forever:
                attention_gaze_arbiter.main(
                    ["--config", str(path), "--check-config"]
                )
        run_forever.assert_not_called()


class _CapturePublisher:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    def publish_execution(self, payload: dict) -> None:
        self.messages.append(dict(payload))


class AttentionPolicyUnitTests(unittest.TestCase):
    def test_direct_defaults_preserve_command_only_behavior(self) -> None:
        config = AttentionPolicyConfig()
        self.assertFalse(config.ambient_face_enabled)
        self.assertEqual(config.lost_hold_ms, 0)

        product = AttentionPolicyConfig.from_product_config({})
        self.assertTrue(product.ambient_face_enabled)
        self.assertGreater(product.ambient_face_stable_ms, 0)
        self.assertEqual(product.ambient_face_stable_frames, 3)
        self.assertEqual(product.ambient_face_switch_confirm_frames, 5)
        self.assertEqual(product.target_reacquire_memory_ms, 2_500)
        self.assertGreater(product.lost_hold_ms, 0)

    def test_ambient_policy_requires_distinct_observation_frames(self) -> None:
        policy = AmbientFacePolicy(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=100,
                ambient_face_stable_frames=3,
            )
        )
        first = [AttentionCandidate("face:1", 0.8, observation_token=10)]
        self.assertIsNone(
            policy.choose(first, current_key=None, current_since_ms=0, at_ms=1_000).key
        )
        # Re-running the policy on the same frame must not count as another
        # detector confirmation.
        self.assertIsNone(
            policy.choose(first, current_key=None, current_since_ms=0, at_ms=1_100).key
        )
        self.assertIsNone(
            policy.choose(
                [AttentionCandidate("face:1", 0.8, observation_token=11)],
                current_key=None,
                current_since_ms=0,
                at_ms=1_150,
            ).key
        )
        selected = policy.choose(
            [AttentionCandidate("face:1", 0.8, observation_token=12)],
            current_key=None,
            current_since_ms=0,
            at_ms=1_200,
        )
        self.assertEqual(selected.key, "face:1")

    def test_ambient_switch_requires_consecutive_challenger_frames(self) -> None:
        policy = AmbientFacePolicy(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                ambient_face_stable_frames=1,
                ambient_face_target_hold_ms=0,
                ambient_face_switch_margin=0.1,
                ambient_face_switch_confirm_frames=3,
            )
        )
        current = "face:1"
        for frame_id in (20, 21):
            decision = policy.choose(
                [
                    AttentionCandidate(current, 0.5, observation_token=frame_id),
                    AttentionCandidate("face:2", 0.9, observation_token=frame_id),
                ],
                current_key=current,
                current_since_ms=1_000,
                at_ms=1_000 + frame_id,
            )
            self.assertEqual(decision.key, current)
            self.assertEqual(decision.reason, "ambient_face_switch_confirming")
        switched = policy.choose(
            [
                AttentionCandidate(current, 0.5, observation_token=22),
                AttentionCandidate("face:2", 0.9, observation_token=22),
            ],
            current_key=current,
            current_since_ms=1_000,
            at_ms=1_022,
        )
        self.assertEqual(switched.key, "face:2")

    def test_ambient_policy_requires_stability_and_can_pause(self) -> None:
        config = AttentionPolicyConfig(
            ambient_face_enabled=True,
            ambient_face_stable_ms=100,
            ambient_face_target_hold_ms=1_000,
            ambient_face_switch_margin=0.1,
        )
        policy = AmbientFacePolicy(config)
        candidate = [AttentionCandidate("face:reb_face:1", 0.8)]

        acquiring = policy.choose(
            candidate,
            current_key=None,
            current_since_ms=0,
            at_ms=1_000,
        )
        self.assertIsNone(acquiring.key)
        self.assertEqual(acquiring.reason, "ambient_face_acquiring")

        stable = policy.choose(
            candidate,
            current_key=None,
            current_since_ms=0,
            at_ms=1_100,
        )
        self.assertEqual(stable.key, "face:reb_face:1")
        self.assertEqual(stable.selected_by, "ambient_face")

        policy.pause()
        self.assertIsNone(
            policy.choose(
                candidate,
                current_key=stable.key,
                current_since_ms=1_100,
                at_ms=1_200,
            ).key
        )
        policy.resume()
        self.assertEqual(
            policy.choose(
                candidate,
                current_key=stable.key,
                current_since_ms=1_100,
                at_ms=1_200,
            ).key,
            stable.key,
        )

    def test_ambient_policy_holds_current_face_until_margin_is_clear(self) -> None:
        policy = AmbientFacePolicy(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                ambient_face_target_hold_ms=1_000,
                ambient_face_switch_margin=0.15,
            )
        )
        initial = policy.choose(
            [AttentionCandidate("face:1", 0.8), AttentionCandidate("face:2", 0.7)],
            current_key=None,
            current_since_ms=0,
            at_ms=1_000,
        )
        self.assertEqual(initial.key, "face:1")

        held = policy.choose(
            [AttentionCandidate("face:1", 0.75), AttentionCandidate("face:2", 0.8)],
            current_key="face:1",
            current_since_ms=1_000,
            at_ms=2_200,
        )
        self.assertEqual(held.key, "face:1")
        self.assertEqual(held.reason, "ambient_face_switch_margin")

        switched = policy.choose(
            [AttentionCandidate("face:1", 0.5), AttentionCandidate("face:2", 0.9)],
            current_key="face:1",
            current_since_ms=1_000,
            at_ms=2_300,
        )
        self.assertEqual(switched.key, "face:2")

    def test_face_returning_after_memory_window_must_stabilize_again(self) -> None:
        policy = AmbientFacePolicy(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=100,
                ambient_face_memory_ms=200,
            )
        )
        face = [AttentionCandidate("face:1", 0.8)]
        self.assertIsNone(
            policy.choose(
                face,
                current_key=None,
                current_since_ms=0,
                at_ms=1_000,
            ).key
        )
        self.assertEqual(
            policy.choose(
                face,
                current_key=None,
                current_since_ms=0,
                at_ms=1_100,
            ).key,
            "face:1",
        )
        policy.choose([], current_key=None, current_since_ms=0, at_ms=1_301)
        returning = policy.choose(
            face,
            current_key=None,
            current_since_ms=0,
            at_ms=1_302,
        )
        self.assertIsNone(returning.key)
        self.assertEqual(returning.reason, "ambient_face_acquiring")

    def test_loss_hold_has_deterministic_boundary(self) -> None:
        policy = LossHoldPolicy(600)
        policy.mark_lost("face:1", 1_000)
        self.assertEqual(policy.status(1_599), "hold")
        self.assertEqual(policy.remaining_ms(1_599), 1)
        self.assertEqual(policy.status(1_600), "expired")
        policy.clear()
        self.assertIsNone(policy.status(2_000))


class AttentionArbiterBehaviorTests(unittest.TestCase):
    @staticmethod
    def _arbiter(
        config: AttentionPolicyConfig,
        **kwargs,
    ) -> AttentionGazeArbiter:
        arbiter = AttentionGazeArbiter(
            "ws://test/reb_main",
            "ws://test/reb_visualdata",
            "ws://test/reb_visualdata",
            policy_config=config,
            **kwargs,
        )
        arbiter.publisher = _CapturePublisher()
        return arbiter

    @staticmethod
    def _face_event(now: int, tracks: list[dict]) -> dict:
        return make_perception_event(
            "face",
            camera_id="reb_face",
            timestamp_ms=now,
            tracks=tracks,
        )

    @staticmethod
    def _object_event(
        now: int,
        tracks: list[dict],
        *,
        target: dict | None = None,
        state: str = "tracking",
    ) -> dict:
        return make_perception_event(
            "object",
            camera_id="reb_object",
            timestamp_ms=now,
            tracks=tracks,
            target=target,
            state=state,
        )

    def test_idle_uses_slow_heartbeat_without_duplicate_flood(self) -> None:
        arbiter = self._arbiter(
            AttentionPolicyConfig(ambient_face_enabled=False),
            output_heartbeat_ms=100,
            idle_output_heartbeat_ms=1000,
            lost_output_heartbeat_ms=500,
        )
        arbiter.process_once(10_000)
        self.assertEqual(len(arbiter.publisher.messages), 1)
        arbiter.process_once(10_500)
        self.assertEqual(len(arbiter.publisher.messages), 1)
        arbiter.process_once(11_000)
        self.assertEqual(len(arbiter.publisher.messages), 2)

    def test_single_stable_face_becomes_ambient_target(self) -> None:
        now = 1_000_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=100,
                ambient_face_target_hold_ms=1_200,
                ambient_face_switch_margin=0.15,
                lost_hold_ms=600,
            )
        )
        arbiter.perception_queue.put_nowait(
            self._face_event(
                now,
                [
                    {
                        "track_id": 1,
                        "confidence": 0.9,
                        "bbox_norm": [0.2, 0.2, 0.4, 0.6],
                    }
                ],
            )
        )
        self.assertEqual(arbiter.process_once(now)["state"], "idle")

        result = arbiter.process_once(now + 100)
        self.assertEqual(result["state"], "tracking")
        self.assertEqual(result["target_id"], 1)
        self.assertEqual(result["entity_id"], "face:reb_face:1")
        self.assertEqual(result["selected_by"], "ambient_face")
        self.assertEqual(result["decision_reason"], "single_stable_face")
        self.assertEqual(result["center_norm"], {"x": 0.3, "y": 0.4})
        self.assertEqual(result["observed_center_norm"], result["center_norm"])

    def test_multiple_faces_keep_id_until_stronger_candidate_clears_margin(self) -> None:
        now = 2_000_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                ambient_face_target_hold_ms=1_200,
                ambient_face_switch_margin=0.15,
                lost_hold_ms=600,
            )
        )
        arbiter.perception_queue.put_nowait(
            self._face_event(
                now,
                [
                    {"track_id": 1, "confidence": 0.8, "bbox_norm": [0.1, 0.1, 0.3, 0.5]},
                    {"track_id": 2, "confidence": 0.7, "bbox_norm": [0.6, 0.1, 0.8, 0.5]},
                ],
            )
        )
        self.assertEqual(arbiter.process_once(now)["target_id"], 1)

        arbiter.perception_queue.put_nowait(
            self._face_event(
                now + 1_300,
                [
                    {"track_id": 1, "confidence": 0.7, "bbox_norm": [0.1, 0.1, 0.3, 0.5]},
                    {"track_id": 2, "confidence": 0.8, "bbox_norm": [0.6, 0.1, 0.8, 0.5]},
                ],
            )
        )
        held = arbiter.process_once(now + 1_300)
        self.assertEqual(held["target_id"], 1)
        self.assertEqual(held["entity_id"], "face:reb_face:1")
        self.assertIn(
            held["decision_reason"],
            {"ambient_face_continuity", "ambient_face_switch_margin"},
        )

        arbiter.perception_queue.put_nowait(
            self._face_event(
                now + 1_400,
                [
                    {"track_id": 1, "confidence": 0.3, "bbox_norm": [0.1, 0.1, 0.3, 0.5]},
                    {"track_id": 2, "confidence": 1.0, "bbox_norm": [0.6, 0.1, 0.8, 0.5]},
                ],
            )
        )
        switched = arbiter.process_once(now + 1_400)
        self.assertEqual(switched["target_id"], 2)
        self.assertEqual(switched["decision_reason"], "stronger_stable_face")

    def test_clear_pauses_ambient_and_track_command_resumes(self) -> None:
        now = 3_000_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                lost_hold_ms=600,
            )
        )
        arbiter.perception_queue.put_nowait(
            self._face_event(
                now,
                [{"track_id": 1, "confidence": 0.9, "bbox_norm": [0.2, 0.2, 0.4, 0.6]}],
            )
        )
        self.assertEqual(arbiter.process_once(now)["state"], "tracking")

        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "clear_tracking",
                "target": "visual",
                "request_id": "clear_ambient",
                "timestamp_ms": now + 1,
            }
        )
        cleared = arbiter.process_once(now + 1)
        self.assertEqual(cleared["state"], "idle")
        self.assertEqual(cleared["decision_reason"], "clear_tracking")
        self.assertEqual(arbiter.process_once(now + 2)["state"], "idle")

        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "target": "face",
                "request_id": "resume_face",
                "timestamp_ms": now + 3,
            }
        )
        resumed = arbiter.process_once(now + 3)
        self.assertEqual(resumed["state"], "tracking")
        self.assertEqual(resumed["target_id"], 1)
        self.assertEqual(resumed["selected_by"], "command")

    def test_short_loss_holds_without_old_coordinate_and_reacquires_same_id(self) -> None:
        now = 4_000_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                lost_hold_ms=600,
            )
        )
        face = {"track_id": 1, "confidence": 0.9, "bbox_norm": [0.2, 0.2, 0.4, 0.6]}
        arbiter.perception_queue.put_nowait(self._face_event(now, [face]))
        self.assertEqual(arbiter.process_once(now)["state"], "tracking")

        arbiter.perception_queue.put_nowait(self._face_event(now + 100, []))
        held = arbiter.process_once(now + 100)
        self.assertEqual(held["state"], "hold")
        self.assertEqual(held["target_id"], 1)
        self.assertIsNone(held["bbox_norm"])
        self.assertIsNone(held["center_norm"])
        self.assertIsNone(held["error_x_norm"])
        self.assertIsNone(held["observed_center_norm"])

        arbiter.perception_queue.put_nowait(self._face_event(now + 400, [face]))
        reacquired = arbiter.process_once(now + 400)
        self.assertEqual(reacquired["state"], "tracking")
        self.assertEqual(reacquired["target_id"], 1)
        self.assertEqual(reacquired["decision_reason"], "target_reacquired")

        arbiter.perception_queue.put_nowait(self._face_event(now + 500, []))
        self.assertEqual(arbiter.process_once(now + 500)["state"], "hold")
        timed_out = arbiter.process_once(now + 1_100)
        self.assertEqual(timed_out["state"], "idle")
        self.assertEqual(timed_out["decision_reason"], "target_lost_timeout")

    def test_explicit_command_loss_times_out_to_lost(self) -> None:
        now = 5_000_000
        arbiter = self._arbiter(AttentionPolicyConfig(lost_hold_ms=600))
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "target": "face",
                "request_id": "track_then_lose",
                "timestamp_ms": now,
            }
        )
        face = {"track_id": 1, "confidence": 0.9, "bbox_norm": [0.2, 0.2, 0.4, 0.6]}
        arbiter.perception_queue.put_nowait(self._face_event(now, [face]))
        self.assertEqual(arbiter.process_once(now)["state"], "tracking")

        arbiter.perception_queue.put_nowait(self._face_event(now + 1, []))
        self.assertEqual(arbiter.process_once(now + 1)["state"], "hold")
        timed_out = arbiter.process_once(now + 601)
        self.assertEqual(timed_out["state"], "lost")
        self.assertEqual(timed_out["decision_reason"], "target_lost_timeout")

    def test_identity_is_remembered_after_hold_for_reacquisition(self) -> None:
        now = 5_500_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                lost_hold_ms=600,
                target_reacquire_memory_ms=2_500,
            )
        )
        original = {
            "track_id": 1,
            "confidence": 0.9,
            "bbox_norm": [0.2, 0.2, 0.4, 0.6],
        }
        other = {
            "track_id": 2,
            "confidence": 1.0,
            "bbox_norm": [0.6, 0.2, 0.8, 0.6],
        }
        arbiter.perception_queue.put_nowait(self._face_event(now, [original]))
        self.assertEqual(arbiter.process_once(now)["target_id"], 1)
        arbiter.perception_queue.put_nowait(self._face_event(now + 10, []))
        self.assertEqual(arbiter.process_once(now + 10)["state"], "hold")

        # Hold has ended, but another person must not steal attention during
        # the same-target reacquisition memory window.
        arbiter.perception_queue.put_nowait(
            self._face_event(now + 700, [other])
        )
        waiting = arbiter.process_once(now + 700)
        self.assertEqual(waiting["state"], "idle")
        self.assertEqual(waiting["decision_reason"], "target_reacquiring")

        arbiter.perception_queue.put_nowait(
            self._face_event(now + 1_000, [original, other])
        )
        recovered = arbiter.process_once(now + 1_000)
        self.assertEqual(recovered["state"], "tracking")
        self.assertEqual(recovered["target_id"], 1)
        self.assertEqual(recovered["decision_reason"], "target_reacquired")

    def test_confirmed_face_name_can_rebind_a_new_track_id(self) -> None:
        now = 5_600_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                lost_hold_ms=600,
                target_reacquire_memory_ms=2_500,
            )
        )
        original = {
            "track_id": 1,
            "name": "李佳",
            "confidence": 0.9,
            "bbox_norm": [0.2, 0.2, 0.4, 0.6],
        }
        arbiter.perception_queue.put_nowait(self._face_event(now, [original]))
        self.assertEqual(arbiter.process_once(now)["target_id"], 1)
        arbiter.perception_queue.put_nowait(self._face_event(now + 10, []))
        self.assertEqual(arbiter.process_once(now + 10)["state"], "hold")

        reidentified = dict(original)
        reidentified["track_id"] = 7
        arbiter.perception_queue.put_nowait(
            self._face_event(now + 900, [reidentified])
        )
        recovered = arbiter.process_once(now + 900)
        self.assertEqual(recovered["state"], "tracking")
        self.assertEqual(recovered["target_id"], 7)
        self.assertEqual(recovered["decision_reason"], "target_reidentified")

    def test_object_tracks_cannot_bypass_runtime_ambiguity_selection(self) -> None:
        now = 5_700_000
        arbiter = self._arbiter(AttentionPolicyConfig())
        command = {
            "type": COMMAND_MESSAGE_TYPE,
            "action": "track_object",
            "target": "object",
            "query": "cup",
            "request_id": "two_cups",
            "timestamp_ms": now,
        }
        cups = [
            {
                "track_id": 1,
                "label": "cup",
                "confidence": 0.95,
                "bbox_norm": [0.1, 0.2, 0.3, 0.6],
            },
            {
                "track_id": 2,
                "label": "cup",
                "confidence": 0.9,
                "bbox_norm": [0.6, 0.2, 0.8, 0.6],
            },
        ]
        arbiter.command_queue.put_nowait(command)
        arbiter.perception_queue.put_nowait(
            self._object_event(now, cups, state="ambiguous")
        )
        ambiguous = arbiter.process_once(now)
        self.assertEqual(ambiguous["state"], "lost")
        self.assertIsNone(ambiguous["target_id"])
        self.assertIsNone(ambiguous["center_norm"])

        explicit_target = dict(cups[1])
        explicit_target["request_id"] = "two_cups"
        arbiter.perception_queue.put_nowait(
            self._object_event(
                now + 1,
                cups,
                target=explicit_target,
                state="tracking",
            )
        )
        selected = arbiter.process_once(now + 1)
        self.assertEqual(selected["state"], "tracking")
        self.assertEqual(selected["target_id"], 2)
        self.assertEqual(selected["center_norm"], {"x": 0.7, "y": 0.4})

    def test_explicit_face_track_id_cannot_be_overridden_by_confidence(self) -> None:
        now = 5_800_000
        arbiter = self._arbiter(AttentionPolicyConfig())
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "target": "face",
                "track_id": 2,
                "request_id": "face_id_2",
                "timestamp_ms": now,
            }
        )
        arbiter.perception_queue.put_nowait(
            self._face_event(
                now,
                [
                    {
                        "track_id": 1,
                        "confidence": 0.99,
                        "bbox_norm": [0.1, 0.2, 0.3, 0.6],
                    },
                    {
                        "track_id": 2,
                        "confidence": 0.7,
                        "bbox_norm": [0.6, 0.2, 0.8, 0.6],
                    },
                ],
            )
        )
        selected = arbiter.process_once(now)
        self.assertEqual(selected["state"], "tracking")
        self.assertEqual(selected["target_id"], 2)

    def test_generic_face_command_uses_multi_frame_switch_policy(self) -> None:
        now = 5_850_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                ambient_face_stable_frames=1,
                ambient_face_target_hold_ms=0,
                ambient_face_switch_margin=0.1,
                ambient_face_switch_confirm_frames=3,
            )
        )
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_face",
                "target": "face",
                "request_id": "generic_face",
                "timestamp_ms": now,
            }
        )
        first = [
            {"track_id": 1, "confidence": 0.8, "bbox_norm": [0.1, 0.2, 0.3, 0.6]},
            {"track_id": 2, "confidence": 0.5, "bbox_norm": [0.6, 0.2, 0.8, 0.6]},
        ]
        arbiter.perception_queue.put_nowait(self._face_event(now, first))
        self.assertEqual(arbiter.process_once(now)["target_id"], 1)

        for offset in (1, 2):
            challenger = [
                {"track_id": 1, "confidence": 0.5, "bbox_norm": [0.1, 0.2, 0.3, 0.6]},
                {"track_id": 2, "confidence": 0.9, "bbox_norm": [0.6, 0.2, 0.8, 0.6]},
            ]
            arbiter.perception_queue.put_nowait(
                self._face_event(now + offset, challenger)
            )
            self.assertEqual(arbiter.process_once(now + offset)["target_id"], 1)
        arbiter.perception_queue.put_nowait(
            self._face_event(
                now + 3,
                [
                    {"track_id": 1, "confidence": 0.5, "bbox_norm": [0.1, 0.2, 0.3, 0.6]},
                    {"track_id": 2, "confidence": 0.9, "bbox_norm": [0.6, 0.2, 0.8, 0.6]},
                ],
            )
        )
        self.assertEqual(arbiter.process_once(now + 3)["target_id"], 2)

    def test_object_visual_cache_starts_attention_hold_without_old_coordinate(self) -> None:
        now = 5_900_000
        arbiter = self._arbiter(AttentionPolicyConfig(lost_hold_ms=600))
        arbiter.command_queue.put_nowait(
            {
                "type": COMMAND_MESSAGE_TYPE,
                "action": "track_object",
                "target": "object",
                "query": "cup",
                "request_id": "held_cup",
                "timestamp_ms": now,
            }
        )
        live = {
            "track_id": 4,
            "label": "cup",
            "confidence": 0.9,
            "bbox_norm": [0.2, 0.2, 0.4, 0.6],
            "request_id": "held_cup",
            "fresh": True,
            "state": "tracking",
        }
        arbiter.perception_queue.put_nowait(
            self._object_event(now, [live], target=live)
        )
        self.assertEqual(arbiter.process_once(now)["state"], "tracking")

        cached = dict(live)
        cached["fresh"] = False
        cached["state"] = "hold"
        arbiter.perception_queue.put_nowait(
            self._object_event(
                now + 1,
                [],
                target=cached,
                state="hold",
            )
        )
        held = arbiter.process_once(now + 1)
        self.assertEqual(held["state"], "hold")
        self.assertIsNone(held["center_norm"])
        self.assertIsNone(held["bbox_norm"])

    def test_new_observation_publishes_immediately_but_empty_ticks_do_not(self) -> None:
        now = 6_000_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                execution_coordinate_max_age_ms=1_000,
            ),
            output_heartbeat_ms=1_000,
        )
        first = {"track_id": 1, "confidence": 0.9, "bbox_norm": [0.2, 0.2, 0.4, 0.6]}
        arbiter.perception_queue.put_nowait(self._face_event(now, [first]))
        first_result = arbiter.process_once(now)
        capture = arbiter.publisher
        self.assertEqual(len(capture.messages), 1)
        self.assertEqual(first_result["observation_timestamp_ms"], now)

        arbiter.process_once(now + 1)
        self.assertEqual(len(capture.messages), 1)

        moved = {"track_id": 1, "confidence": 0.9, "bbox_norm": [0.4, 0.2, 0.6, 0.6]}
        arbiter.perception_queue.put_nowait(self._face_event(now + 2, [moved]))
        moved_result = arbiter.process_once(now + 2)
        self.assertEqual(len(capture.messages), 2)
        self.assertEqual(moved_result["observation_timestamp_ms"], now + 2)
        self.assertEqual(moved_result["center_norm"], {"x": 0.5, "y": 0.4})

        arbiter.process_once(now + 3)
        self.assertEqual(len(capture.messages), 2)

    def test_stale_scene_track_cannot_refresh_execution_coordinate_ttl(self) -> None:
        now = 7_000_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                lost_hold_ms=600,
                execution_coordinate_max_age_ms=300,
            ),
            output_heartbeat_ms=1_000,
        )
        face = {"track_id": 1, "confidence": 0.9, "bbox_norm": [0.2, 0.2, 0.4, 0.6]}
        arbiter.perception_queue.put_nowait(self._face_event(now, [face]))
        self.assertEqual(arbiter.process_once(now)["state"], "tracking")

        still_fresh = arbiter.process_once(now + 300)
        self.assertEqual(still_fresh["state"], "tracking")
        self.assertEqual(still_fresh["observation_age_ms"], 300)
        self.assertEqual(still_fresh["expires_at_ms"], now + 300)
        self.assertEqual(still_fresh["ttl_ms"], 0)

        stale = arbiter.process_once(now + 301)
        self.assertEqual(stale["state"], "hold")
        self.assertIsNone(stale["bbox_norm"])
        self.assertIsNone(stale["center_norm"])
        self.assertEqual(stale["observation_timestamp_ms"], now)
        self.assertEqual(stale["observation_age_ms"], 301)

        timed_out = arbiter.process_once(now + 900)
        self.assertEqual(timed_out["state"], "idle")
        self.assertEqual(timed_out["decision_reason"], "target_lost_timeout")

    def test_processing_latency_counts_toward_coordinate_freshness(self) -> None:
        now = 8_000_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                execution_coordinate_max_age_ms=350,
            )
        )
        event = self._face_event(now + 10_000, [
            {
                "track_id": 1,
                "confidence": 0.9,
                "bbox_norm": [0.2, 0.2, 0.4, 0.6],
            }
        ])
        # Producer clock is deliberately offset; only its same-clock
        # publish-capture duration is projected onto local ingest time.
        event["captured_at_ms"] = now + 9_600
        arbiter.perception_queue.put_nowait(event)
        result = arbiter.process_once(now)
        self.assertEqual(result["state"], "idle")
        self.assertIsNone(result["center_norm"])

    def test_future_producer_clock_and_nan_timestamp_do_not_crash_or_delay(self) -> None:
        now = 8_100_000
        arbiter = self._arbiter(
            AttentionPolicyConfig(
                ambient_face_enabled=True,
                ambient_face_stable_ms=0,
                execution_coordinate_max_age_ms=350,
            )
        )
        future = self._face_event(now + 1_000, [
            {
                "track_id": 1,
                "confidence": 0.9,
                "bbox_norm": [0.2, 0.2, 0.4, 0.6],
            }
        ])
        future["timestamp_ms"] = "nan"
        arbiter.perception_queue.put_nowait(future)
        result = arbiter.process_once(now)
        self.assertEqual(result["state"], "tracking")
        self.assertEqual(result["target_id"], 1)
        self.assertEqual(result["observation_age_ms"], 0)


if __name__ == "__main__":
    unittest.main()
