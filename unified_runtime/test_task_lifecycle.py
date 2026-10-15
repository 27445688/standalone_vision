"""Business regressions for category task ownership and explicit actor binding."""
import unittest
from unified_runtime.interaction_context import InteractionContext


class TaskLifecycleTests(unittest.TestCase):
    def commit(self, context, command, at_ms):
        decision = context.prepare_command(command, at_ms=at_ms)
        self.assertTrue(decision.accepted, decision.reason)
        self.assertTrue(context.commit_command(decision))

    def test_cancel_face_releases_priority_but_keeps_old_command_watermark(self):
        c = InteractionContext()
        self.commit(c, {'action':'track_face','target':'face','priority':90,'issued_at_ms':1000}, 1000)
        self.commit(c, {'action':'clear_tracking','target':'face','issued_at_ms':1100}, 1100)
        fresh = c.prepare_command({'action':'track_object','target':'object','priority':70,'issued_at_ms':1200}, at_ms=1200)
        self.assertTrue(fresh.accepted, fresh.reason)
        old = c.prepare_command({'action':'track_face','target':'face','priority':90,'issued_at_ms':1050}, at_ms=1200)
        self.assertFalse(old.accepted)

    def test_stopping_face_does_not_release_an_active_object_task(self):
        c = InteractionContext()
        self.commit(c, {'action':'track_object','target':'object','priority':90}, 1000)
        self.commit(c, {'action':'clear_tracking','target':'face'}, 1100)
        self.assertEqual(c.mode, 'object_task')
        self.assertTrue(c.prepare_command({'action':'track_face','priority':70},at_ms=1200).accepted)
        self.assertFalse(c.prepare_command({'action':'track_object','priority':70},at_ms=1200).accepted)

    def test_gesture_task_has_a_duration_and_cancel_releases_priority(self):
        c = InteractionContext()
        self.commit(c, {'action':'track_gesture','target':'gesture','priority':90,'tracking_duration_ms':100}, 1000)
        self.assertEqual(c.mode, 'gesture_task')
        self.assertTrue(c.tick(at_ms=1100))
        self.assertEqual(c.expired_kind, 'gesture')
        self.assertTrue(c.prepare_command({'action':'track_face','priority':70},at_ms=1200).accepted)
        self.commit(c, {'action':'track_gesture','target':'gesture','priority':90}, 1300)
        self.commit(c, {'action':'clear_tracking','target':'gesture'}, 1400)
        self.assertTrue(c.prepare_command({'action':'track_object','priority':70},at_ms=1500).accepted)

    def test_duplicate_or_contradictory_speaker_bindings_are_rejected(self):
        c = InteractionContext()
        entities=[{'entity_id':'A','face_track_id':7,'person_track_id':10},
                  {'entity_id':'B','face_track_id':7,'person_track_id':20}]
        c.observe(entities=entities,face_tracks=[{'track_id':7}],person_tracks=[],at_ms=1000)
        d=c.prepare_command({'action':'track_object','target':'object','reference':'held_by_hand','speaker_face_track_id':7},at_ms=1010)
        self.assertFalse(d.accepted)
        entities[1]['face_track_id']=8
        c.observe(entities=entities,at_ms=1020)
        d=c.prepare_command({'action':'track_face','speaker_entity_id':'A','speaker_face_track_id':8},at_ms=1030)
        self.assertFalse(d.accepted)

    def test_unrelated_asr_cannot_switch_the_active_task_actor(self):
        c=InteractionContext()
        entities=[{'entity_id':'A','face_track_id':1,'person_track_id':10},
                  {'entity_id':'B','face_track_id':2,'person_track_id':20}]
        c.observe(entities=entities,face_tracks=[{'track_id':1},{'track_id':2}],at_ms=1000)
        self.commit(c,{'action':'track_object','target':'object','reference':'held_by_hand','speaker_entity_id':'A'},1010)
        c.note_asr({'text':'hello','speaker_entity_id':'B'},at_ms=1020)
        self.assertEqual(c.dialogue_partner['entity_id'],'A')

    def test_real_engine_routes_use_category_owner_and_clear_only_scope(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from common.vision_protocol import TrackingPriorityGate
        from unified_runtime.face_engine import FaceEngine
        from object_runtime.command_state import ObjectCommandState
        from unified_runtime.command_router import route_command, bind_task_owner
        faces=FaceEngine.__new__(FaceEngine)
        faces.library=SimpleNamespace(person_names=lambda: ['A'])
        faces.gate=TrackingPriorityGate()
        faces.pointing_confirmation=Mock()
        state=ObjectCommandState(supported_classes={'cup'},class_aliases={},force_open_vocab=False,
                                 configured_target=None,auto_motion_default=False)
        def apply(command):
            decision=state.apply(command)
            return [{'state':'completed' if decision.accepted else 'rejected','reason':decision.reason}]
        objects=SimpleNamespace(command_state=state,apply_command=apply)
        c=InteractionContext();bind_task_owner(c,face_engine=faces,object_engine=objects)
        attention=Mock();attention.prepare_command.side_effect=dict
        deps=dict(context=c,face_engine=faces,object_engine=objects,face_attention=attention,
                  object_attention=attention,gesture_pipeline=Mock(),registration_api=Mock())
        self.assertTrue(route_command({'action':'track_face','target':'face','name':'A','priority':90},**deps))
        self.assertEqual(c.active_task.kind,'face')
        self.assertTrue(route_command({'action':'clear_tracking','target':'face'},**deps))
        self.assertIsNone(faces.gate.priority)
        self.assertIsNone(state.tracking_gate.priority)
        self.assertTrue(route_command({'action':'track_object','target':'object','query':'cup','priority':70},**deps))
        self.assertEqual(c.active_task.kind,'object')
        self.assertEqual(state.requested_target_class,'cup')
        self.assertEqual(faces.target_mode,'idle')


    def test_active_request_retry_is_idempotent_and_conflict_does_not_replace(self):
        from unittest.mock import Mock
        from unified_runtime.command_router import route_command
        c=InteractionContext();faces=Mock();objects=Mock();attention=Mock()
        faces.apply_command.return_value=objects.apply_command.return_value=[]
        attention.prepare_command.side_effect=dict
        deps=dict(context=c,face_engine=faces,object_engine=objects,face_attention=attention,
                  object_attention=attention,gesture_pipeline=Mock(),registration_api=Mock())
        cmd={'action':'track_object','target':'object','query':'cup','request_id':'A','tracking_duration_ms':500}
        self.assertTrue(route_command(cmd,at_ms=1000,**deps))
        original=c.active_task; calls=objects.apply_command.call_count
        self.assertTrue(route_command(cmd,at_ms=1100,**deps))
        self.assertIs(c.active_task,original)
        self.assertEqual(c.active_task.deadline_ms,1500)
        self.assertEqual(objects.apply_command.call_count,calls)
        self.assertFalse(route_command({**cmd,'query':'bottle'},at_ms=1200,**deps))
        self.assertIs(c.active_task,original)
        self.assertFalse(route_command({**cmd,'model_prompt':'red cup'},at_ms=1250,**deps))
        self.assertIs(c.active_task,original)

    def test_starting_object_does_not_replace_gesture_task(self):
        from unittest.mock import Mock
        from pathlib import Path
        from unified_runtime.command_router import route_command
        from unified_runtime.gesture_pipeline import SharedGesturePipeline
        c=InteractionContext();faces=Mock();objects=Mock();attention=Mock()
        faces.apply_command.return_value=objects.apply_command.return_value=[]
        attention.prepare_command.side_effect=dict
        gesture=SharedGesturePipeline({},model_root=Path('.'),disabled=True)
        deps=dict(context=c,face_engine=faces,object_engine=objects,face_attention=attention,
                  object_attention=attention,gesture_pipeline=gesture,registration_api=Mock())
        self.assertTrue(route_command({'action':'track_gesture','target':'gesture','request_id':'G'},**deps))
        self.assertEqual(gesture.request_id,'G')
        self.assertTrue(route_command({'action':'track_object','target':'object','query':'cup','request_id':'O'},**deps))
        self.assertEqual(gesture.request_id,'G')
        self.assertTrue(route_command({'action':'clear_tracking','target':'gesture'},**deps))
        self.assertIsNone(gesture.request_id)
        self.assertEqual(c.task_for('object').command['request_id'],'O')


    def test_management_command_has_no_visual_task_or_standby_side_effects(self):
        from unittest.mock import Mock
        from unified_runtime.command_router import route_command
        c=InteractionContext()
        self.commit(c,{'action':'track_object','target':'object','request_id':'look','priority':90},1000)
        original=c.active_task
        faces=Mock();faces.apply_command.return_value=[{'action':'register_face','state':'started'}]
        objects=Mock();objects.apply_command.return_value=[{'state':'rejected','reason':'unsupported object command'}]
        attention=Mock();attention.prepare_command.side_effect=dict
        accepted=route_command({'action':'register_face','target':'visual','name':'Alice','request_id':'register'},
            context=c,face_engine=faces,object_engine=objects,face_attention=attention,object_attention=attention,
            gesture_pipeline=Mock(),registration_api=Mock(),at_ms=1100)
        self.assertTrue(accepted)
        self.assertIs(c.active_task,original)
        objects.apply_command.assert_not_called()
        attention.apply_command.assert_not_called()


if __name__ == '__main__': unittest.main()
