"""Filtered/no-hand observations must remain empty through serialization."""
from pathlib import Path
import unittest
import numpy as np

from common.frame_packet import FramePacket
from gesture_runtime.fusion import empty_gesture, GestureCommandStep
from object_runtime.perception_builder import build_gesture_event, build_gesture_perception
from unified_runtime.gesture_pipeline import SharedGesturePipeline
from unified_runtime.interaction_context import InteractionContext
from unified_runtime.output_projection import compact_gesture


class FilteredGesturePerceptionTests(unittest.TestCase):
    def pipeline_frame(self):
        class NoHandEngine:
            def infer(self, frame): return empty_gesture()
            def close(self): pass
        pipeline=SharedGesturePipeline({'enabled':False},model_root=Path('.'))
        pipeline.engine=NoHandEngine()
        self.addCleanup(pipeline.close)
        packet=FramePacket('audit',1,1000,np.zeros((32,48,3),np.uint8))
        gesture=pipeline.process(packet,pointing_required=False,run_inference=True)
        self.assertTrue(gesture.updated)
        return pipeline,packet,gesture

    def serialize(self,pipeline,packet,gesture):
        try:
            payload=pipeline.perception(packet,gesture)
        except KeyError as exc:
            self.fail(f'Filtered empty hands must not require a hand observation metric: {exc}')
        self.assertIsNotNone(payload)
        return payload

    def test_paused_frame_serializes_stop_without_inventing_a_hand(self):
        pipeline,packet,gesture=self.pipeline_frame()
        context=InteractionContext();context.mode='paused'
        filtered=context.filter_gesture(gesture,at_ms=1000)
        payload=self.serialize(pipeline,packet,filtered)
        self.assertEqual(payload['tracks'],[])
        self.assertEqual(payload['hands'],[])
        self.assertIsNone(payload.get('target'))
        self.assertEqual(compact_gesture(payload),{'type':'vision.perception','kind':'gesture',
            'gesture':{'state':'stop','active_finger_length_ratio':0.0}})

    def test_unbound_multi_person_frame_serializes_stop(self):
        pipeline,packet,gesture=self.pipeline_frame()
        context=InteractionContext()
        context.observe(face_tracks=[{'track_id':1},{'track_id':2}],at_ms=1000)
        filtered=context.filter_gesture(gesture,at_ms=1000)
        payload=self.serialize(pipeline,packet,filtered)
        self.assertEqual(payload['hands'],[])
        self.assertEqual(payload['state'],'stop')

    def test_bound_actor_with_no_eligible_hand_serializes_stop(self):
        pipeline,packet,gesture=self.pipeline_frame()
        context=InteractionContext()
        context.observe(entities=[{'entity_id':'A','face_track_id':1,'person_track_id':10}],
                        face_tracks=[{'track_id':1}],
                        person_tracks=[{'label':'person','track_id':10,'bbox_norm':[0,0,1,1]}],at_ms=1000)
        decision=context.prepare_command({'action':'track_object','target':'object',
            'reference':'held_by_hand','speaker_entity_id':'A'},at_ms=1000)
        self.assertTrue(context.commit_command(decision))
        payload=self.serialize(pipeline,packet,context.filter_gesture(gesture,at_ms=1000))
        self.assertEqual(payload['hands'],[])
        self.assertEqual(payload['state'],'stop')

    def test_normal_no_hand_frame_has_no_synthetic_hand_record(self):
        pipeline,packet,gesture=self.pipeline_frame()
        payload=self.serialize(pipeline,packet,gesture)
        self.assertEqual(payload['tracks'],[])
        self.assertEqual(payload['hands'],[])

    def test_explicit_empty_hands_cannot_resurrect_stale_primary_landmarks(self):
        raw={'hand_track_id':7,'landmarks':[{'x':.2,'y':.2},{'x':.4,'y':.4}]}
        try:
            payload=build_gesture_perception('audit',1,raw,{'state':'stop','active_finger_length_ratio':0.0},
                                            'CROSS_EYES',0,None,hands=[])
        except KeyError as exc:
            self.fail(f'Explicit empty hand list must be authoritative: {exc}')
        self.assertEqual(payload['hands'],[])
        self.assertEqual(payload['tracks'],[])

    def test_omitted_hand_list_keeps_legacy_single_hand_metrics(self):
        raw={'hand_track_id':7,'landmarks':[{'x':.2,'y':.2},{'x':.4,'y':.4}]}
        event=build_gesture_event(raw,gesture_name='Open_Palm',gesture_score=.9,command='CROSS_EYES',
            detector_active=False,detector_finger=None,lifecycle_step=GestureCommandStep(None,None,False,False,False),
            suppressed_by_pointing=False,pointing_pose_valid=False,pointing_ray=None,frame_size=(100,100))
        payload=build_gesture_perception('audit',1,raw,event,'CROSS_EYES',.9,None)
        self.assertEqual(len(payload['hands']),1)
        self.assertEqual(payload['hands'][0]['hand_track_id'],7)
        self.assertEqual(payload['hands'][0]['hand_area_ratio'],event['hand_area_ratio'])


if __name__=='__main__':unittest.main()
