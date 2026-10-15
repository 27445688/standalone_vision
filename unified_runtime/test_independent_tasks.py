"""Independent category tasks exercise real engine command state without models."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from common.vision_protocol import TrackingPriorityGate
from object_runtime.command_state import ObjectCommandState
from unified_runtime.face_engine import FaceEngine
from unified_runtime.gesture_pipeline import SharedGesturePipeline
from unified_runtime.interaction_context import InteractionContext
from unified_runtime.command_router import route_command, bind_task_owner, finish_timed_task


class IndependentTaskTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000
        clock = patch('common.vision_protocol.now_ms', side_effect=lambda: self.now)
        clock.start(); self.addCleanup(clock.stop)
        self.context = InteractionContext()
        self.face = FaceEngine.__new__(FaceEngine)
        self.face.library = SimpleNamespace(person_names=lambda: ['A', 'B'])
        self.face.gate = TrackingPriorityGate()
        self.face.pointing_confirmation = Mock()
        self.face.target_mode, self.face.target_name, self.face.target_track_id = 'auto', None, None
        self.state = ObjectCommandState(supported_classes={'cup', 'bottle'}, class_aliases={},
            force_open_vocab=False, configured_target=None, auto_motion_default=False)
        def apply(command):
            decision = self.state.apply(command, at_ms=self.now)
            return [{'state': 'completed' if decision.accepted else 'rejected', 'reason': decision.reason}]
        self.object = SimpleNamespace(command_state=self.state, apply_command=apply)
        self.face_attention, self.object_attention = Mock(), Mock()
        self.face_attention.prepare_command.side_effect = dict
        self.object_attention.prepare_command.side_effect = dict
        self.gesture = SharedGesturePipeline({}, model_root=Path('.'), disabled=True)
        bind_task_owner(self.context, face_engine=self.face, object_engine=self.object)

    def route(self, command, at_ms=1000):
        self.now = at_ms
        return route_command(command, context=self.context, face_engine=self.face,
            object_engine=self.object, face_attention=self.face_attention,
            object_attention=self.object_attention, gesture_pipeline=self.gesture,
            registration_api=Mock(), at_ms=at_ms)

    def test_face_command_keeps_object_query_and_does_not_compete_with_its_priority(self):
        self.assertTrue(self.route({'action':'track_object','target':'object','query':'cup','priority':90,'request_id':'O'}))
        self.assertTrue(self.route({'action':'track_face','target':'face','name':'A','priority':70,'request_id':'F'}, 1010))
        self.assertEqual(self.state.requested_target_class, 'cup')
        self.assertEqual(self.face.target_name, 'A')
        self.assertEqual(set(self.context.active_tasks), {'face','object'})
        self.assertEqual(self.context.object_request_id, 'O')
        self.assertEqual(self.context.active_task.kind, 'face')
        self.assertFalse(self.route({'action':'track_object','target':'object','query':'bottle','priority':70},1020))
        self.assertEqual(self.state.requested_target_class,'cup')

    def test_object_command_keeps_face_task_and_accepts_its_own_lower_priority(self):
        self.assertTrue(self.route({'action':'track_face','target':'face','name':'A','priority':90,'request_id':'F'}))
        self.assertTrue(self.route({'action':'track_object','target':'object','query':'cup','priority':70,'request_id':'O'},1010))
        self.assertEqual(self.face.target_name, 'A')
        self.assertEqual(self.context.task_for('face').command['request_id'], 'F')
        self.face_attention.finish_task.assert_not_called()

    def test_active_request_id_cannot_be_reused_by_a_different_kind(self):
        self.assertTrue(self.route({'action':'track_face','target':'face','name':'A','request_id':'shared'}))
        original_task = self.context.task_for('face')
        object_apply = Mock(wraps=self.object.apply_command)
        self.object.apply_command = object_apply
        self.assertFalse(self.route({'action':'track_object','target':'object','query':'cup','request_id':'shared'},1010))
        self.assertEqual(self.context.last_reason, 'request_id_conflict')
        self.assertIs(self.context.task_for('face'), original_task)
        self.assertIsNone(self.context.task_for('object'))
        self.assertIsNone(self.state.requested_target_class)
        object_apply.assert_not_called()

    def test_same_kind_retry_stays_idempotent_after_other_kind_was_started(self):
        face_command={'action':'track_face','target':'face','name':'A','priority':70,'request_id':'F','tracking_duration_ms':500}
        self.assertTrue(self.route(face_command))
        self.assertTrue(self.route({'action':'track_object','target':'object','query':'cup','priority':70,'request_id':'O'},1010))
        self.assertTrue(self.route(face_command,1100))
        self.assertEqual(self.state.requested_target_class,'cup')
        self.assertEqual(self.context.task_for('face').deadline_ms,1500)
        self.assertFalse(self.route({**face_command,'name':'B'},1110))
        self.assertEqual(self.face.target_name,'A')
        self.assertEqual(self.state.requested_target_class,'cup')

    def test_category_clear_leaves_other_query_and_global_clear_ends_everything(self):
        self.assertTrue(self.route({'action':'track_object','target':'object','query':'cup','request_id':'O'}))
        self.assertTrue(self.route({'action':'track_face','target':'face','name':'A','request_id':'F'}))
        self.assertEqual(self.state.requested_target_class,'cup')
        self.assertTrue(self.route({'action':'clear_tracking','target':'face'},1010))
        self.assertIsNone(self.context.task_for('face'))
        self.assertEqual(self.context.task_for('object').command['request_id'],'O')
        self.assertEqual(self.state.requested_target_class,'cup')
        self.assertTrue(self.route({'action':'clear_tracking','target':'all'},1020))
        self.assertEqual(dict(self.context.active_tasks),{})
        self.assertIsNone(self.state.requested_target_class)
        self.assertEqual(self.context.mode,'paused')
        self.assertIsNone(self.face.gate.priority)
        self.assertIsNone(self.state.tracking_gate.priority)

    def test_each_due_task_is_popped_once_and_cleanup_does_not_touch_sibling(self):
        self.route({'action':'track_face','target':'face','name':'A','request_id':'F','tracking_duration_ms':100})
        self.route({'action':'track_object','target':'object','query':'cup','request_id':'O','tracking_duration_ms':200})
        self.assertTrue(self.context.tick(at_ms=1100))
        self.assertEqual(self.context.expired_kind,'face')
        self.assertEqual(self.context.expired_task.command['request_id'],'F')
        finish_timed_task('face', face_engine=self.face,object_engine=self.object,
            face_attention=self.face_attention,object_attention=self.object_attention,gesture_pipeline=self.gesture)
        self.assertEqual(self.state.requested_target_class,'cup')
        self.assertIsNotNone(self.state.tracking_gate.priority)
        self.assertFalse(self.context.tick(at_ms=1100))
        self.assertTrue(self.context.tick(at_ms=1200))
        self.assertEqual(self.context.expired_kind,'object')
        self.assertFalse(self.context.tick(at_ms=1200))

    def test_object_actor_does_not_override_a_running_face_task_selection(self):
        a = {'track_id': 1, 'state': 'tracked', 'fresh': True}
        b = {'track_id': 2, 'state': 'tracked', 'fresh': True}
        self.context.observe(entities=[{'entity_id':'A','face_track_id':1,'person_track_id':10},
            {'entity_id':'B','face_track_id':2,'person_track_id':20}], face_tracks=[a,b], at_ms=1000)
        self.route({'action':'track_face','target':'face','name':'A','speaker_entity_id':'A','request_id':'F'})
        self.route({'action':'track_object','target':'object','query':'cup','speaker_entity_id':'B','request_id':'O'},1010)
        self.assertEqual(self.context.dialogue_partner['entity_id'], 'B')
        self.assertEqual(self.context.select_face(a, face_tracks=[a,b], at_ms=1020)['track_id'], 1)

    def test_multiple_tasks_due_together_are_drained_and_snapshot_is_read_only(self):
        self.route({'action':'track_face','target':'face','name':'A','request_id':'F','tracking_duration_ms':100})
        snapshot = self.context.active_tasks
        self.route({'action':'track_object','target':'object','query':'cup','request_id':'O','tracking_duration_ms':100})
        self.assertEqual(set(snapshot), {'face'})
        with self.assertRaises(TypeError):
            snapshot['object'] = self.context.task_for('object')
        expired = []
        while self.context.tick(at_ms=1100):
            expired.append((self.context.expired_kind, self.context.expired_task.command['request_id']))
        self.assertEqual(expired, [('face','F'), ('object','O')])
        self.assertEqual(dict(self.context.active_tasks), {})
        self.assertIsNone(self.context.expired_task)

    def test_engine_view_cannot_commit_or_clear_owner_reservation(self):
        gate = self.context.engine_gate('face')
        self.assertTrue(gate.try_acquire({'action':'track_face','priority':100})[0])
        self.assertIsNone(gate.priority)
        self.route({'action':'track_face','target':'face','name':'A','request_id':'F','priority':70})
        gate.clear()
        self.assertEqual(gate.priority, 70)
        self.assertEqual(self.context.task_for('face').command['request_id'], 'F')
        self.assertIsNone(self.context.engine_gate('object').priority)

    def test_partial_object_failure_cleans_only_object(self):
        self.route({'action':'track_face','target':'face','name':'A','priority':70,'request_id':'F'})
        original=self.object.apply_command
        def failing(command):
            result=original(command)
            if command.get('action')=='track_object':
                raise RuntimeError('query failed after mutation')
            return result
        self.object.apply_command=failing
        self.assertFalse(self.route({'action':'track_object','target':'object','query':'cup','priority':70,'request_id':'O'},1010))
        self.assertEqual(self.face.target_name,'A')
        self.assertIsNotNone(self.context.task_for('face'))
        self.assertIsNone(self.context.task_for('object'))
        self.assertIsNone(self.state.requested_target_class)
        self.assertEqual(self.context.failed_kind,'object')

    def test_failure_cleanup_is_not_rejected_when_original_transport_ttl_elapsed(self):
        self.route({'action':'track_face','target':'face','name':'A','request_id':'F'})
        original = self.object.apply_command
        def failing(command):
            result = original(command)
            if command.get('action') == 'track_object':
                self.now = 9000
                raise RuntimeError('late failure after query mutation')
            return result
        self.object.apply_command = failing
        self.assertFalse(self.route({'action':'track_object','target':'object','query':'cup',
            'request_id':'O','issued_at_ms':1000,'ttl_ms':100},1000))
        self.assertIsNone(self.state.requested_target_class)
        self.assertEqual(self.face.target_name,'A')
        self.assertEqual(self.context.failed_kind,'object')

    def test_gesture_and_object_commands_coexist_until_gesture_clear(self):
        self.route({'action':'track_gesture','target':'gesture','request_id':'G'})
        self.route({'action':'track_object','target':'object','query':'cup','request_id':'O'})
        self.assertEqual(self.gesture.request_id,'G')
        self.assertTrue(self.route({'action':'clear_tracking','target':'gesture'},1010))
        self.assertIsNone(self.gesture.request_id)
        self.assertEqual(self.state.requested_target_class,'cup')
        self.assertIsNotNone(self.context.task_for('object'))


if __name__=='__main__': unittest.main()
