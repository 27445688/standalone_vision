"""The visible face, room payload and status must agree on the largest face."""
import time
import copy
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

from unified_runtime import main as entrypoint
from unified_runtime.face_engine import FaceEngineResult
from unified_runtime.object_engine import ObjectEngineResult
from unified_runtime.gesture_pipeline import SharedGesturePipeline
from unified_runtime.runtime_status import RuntimeStatus
from unified_runtime.interaction_context import InteractionContext
from common.room_event_publisher import RoomEventPublisher


class LargestFaceIntegrationTests(unittest.TestCase):
    def test_dialogue_owner_cannot_replace_selected_largest_face(self):
        context=InteractionContext()
        small={'track_id':1,'name':'A','state':'tracked','fresh':True,
               'bbox':{'x1':5,'y1':5,'x2':25,'y2':25}}
        large={'track_id':2,'name':'B','state':'tracked','fresh':True,
               'bbox':{'x1':40,'y1':10,'x2':80,'y2':70}}
        context.observe(entities=[{'entity_id':'A','face_track_id':1,'person_track_id':10}],
                        face_tracks=[small,large],at_ms=1000)
        context.note_asr({'text':'hello','speaker_entity_id':'A'},at_ms=1010)
        self.assertEqual(context.mode,'dialogue')
        self.assertEqual(context.select_face(large,face_tracks=[small,large],at_ms=1020)['track_id'],2)
        for mode in ('object_task','gesture_task'):
            context.mode=mode
            self.assertEqual(context.select_face(large,face_tracks=[small,large],at_ms=1030)['track_id'],2)
        context.mode='paused'
        self.assertIsNone(context.select_face(large,face_tracks=[small,large],at_ms=1030))
        context.mode='idle';context.face_paused=True
        self.assertIsNone(context.select_face(large,face_tracks=[small,large],at_ms=1040))

    def test_real_main_publishes_largest_unknown_face_and_does_not_reuse_other_identity(self):
        now=int(time.time()*1000)
        small={'track_id':1,'name':'A','state':'tracked','fresh':True,'confidence':.99,
               'bbox':{'x1':5,'y1':5,'x2':25,'y2':25},'bbox_norm':[.05,.05,.25,.25], 'area_ratio':.04}
        large={'track_id':2,'name':None,'state':'tracked','fresh':True,'confidence':.65,
               'bbox':{'x1':40,'y1':10,'x2':80,'y2':70},'bbox_norm':[.4,.1,.8,.7], 'area_ratio':.24}
        faces,objects,capture,expression,api=[MagicMock() for _ in range(5)]
        faces.library.person_names.return_value=['A']
        faces.apply_command.return_value=objects.apply_command.return_value=[]
        faces.pointing_required=objects.pointing_required=False
        faces.registration=None;faces.poll_background.return_value=[]
        perception={'tracks':[small,large],'target':small,'state':'tracking','expires_at_ms':now+500,
                    'identification':{'state':'identified','name':'A','track_id':1,'request_id':'identify',
                                      'reference':'current','reason':'current_attention_reference'}}
        faces.process.return_value=FaceEngineResult(perception,[small,large],small,[],[])
        objects.process.return_value=ObjectEngineResult({'tracks':[],'target':None,'expires_at_ms':now+500},[],None,[],[])
        capture.last_frame_sequence=1;capture.last_frame_received_at_ms=now
        capture.read.return_value=(True,np.zeros((100,100,3),np.uint8))
        capture.metrics_snapshot.return_value={'source_fps':15}
        expression.observe.side_effect=lambda **kwargs: kwargs['selected_track']
        publisher=RoomEventPublisher('ws://offline.invalid','vision.perception','unified',exact_payloads=True)
        publisher.start=lambda:None
        class ObservedStatus(RuntimeStatus):
            observations=[]
            snapshots=[]
            def observe(self, **kwargs):
                super().observe(**kwargs)
                if kwargs.get('face_perception') is not None:
                    self.observations.append(copy.deepcopy(kwargs['face_perception']))
                    self.snapshots.append(self.snapshot(at_ms=kwargs['at_ms']))
        status=ObservedStatus()
        received_preview=[]
        class Preview:
            enabled=True
            def show(self, frame):return -1
            def hide(self):pass
            def close(self):pass
        class Renderer:
            def render(self, frame, **kwargs):
                received_preview.append(kwargs['selected_face_track_id'])
                return frame
        def subscriber(*args,**kwargs):
            channel=MagicMock(enabled=False)
            channel.start.side_effect=lambda: kwargs['command_queue'].put({
                'action':'track_face','target':'face','intent':'identify_face','reference':'current',
                'name':'A','request_id':'identify'})
            return channel
        scheduler=MagicMock()
        scheduler.plan.return_value=frozenset({'face','object','gesture'})
        with (patch.object(entrypoint,'FaceEngine',return_value=faces),
              patch.object(entrypoint,'ObjectEngine',return_value=objects),
              patch.object(entrypoint,'SharedGesturePipeline',return_value=SharedGesturePipeline({},model_root=Path('.'),disabled=True)),
              patch.object(entrypoint,'FaceExpressionRuntime',return_value=expression),
              patch.object(entrypoint,'FaceRegistrationHttpApi',return_value=api),
              patch.object(entrypoint,'RoomCommandSubscriber',side_effect=subscriber),
              patch.object(entrypoint,'RoomEventPublisher',return_value=publisher),
              patch.object(entrypoint,'RuntimeStatus',return_value=status),
              patch.object(entrypoint,'LiveKitVideoSource',return_value=capture),
              patch.object(entrypoint,'StreamPreview',return_value=Preview()),
              patch.object(entrypoint,'UnifiedRenderer',return_value=Renderer()),
              patch.object(entrypoint,'GlobalInferenceScheduler',return_value=scheduler),
              patch.object(entrypoint.signal,'signal')):
            entrypoint.main(['--max-frames','1'])
        wire=publisher._wire_payload(publisher._coordinates['face'].payload)
        self.assertEqual(wire,{'type':'vision.perception','kind':'face','tracks':[{
            'name':None,'bbox':large['bbox'],'expression':None,'area_ratio':.24}]})
        self.assertEqual(received_preview,[2])
        self.assertEqual(expression.observe.call_args.kwargs['selected_track']['track_id'],2)
        observed=status.observations[-1]
        self.assertIsNone(observed['target']['name'])
        self.assertEqual(observed['identification']['track_id'],2)
        self.assertEqual(observed['identification']['state'],'unknown')
        self.assertEqual(status.snapshots[-1]['commands'][-1]['state'],'searching')
        # Engine command/register evidence remains independent of final gaze.
        self.assertEqual(perception['target']['name'],'A')

    def test_unknown_face_identity_is_not_reported_as_identity_success(self):
        context=InteractionContext()
        cmd={'action':'track_face','target':'face','intent':'identify_face','request_id':'identity'}
        context.commit_command(context.prepare_command(cmd,at_ms=1000))
        status=RuntimeStatus()
        status.record_command(cmd,'accepted','accepted',at_ms=1000)
        status.observe(context=context,face_perception={'target':{'track_id':2,'name':None},
            'identification':{'state':'unknown','reason':'identity_unconfirmed'}},at_ms=1010)
        self.assertEqual(status.snapshot(at_ms=1020)['commands'][-1]['state'],'searching')

    def test_known_largest_face_does_not_inherit_other_persons_pointing_confirmation(self):
        original={'target':{'track_id':1,'name':'A'},
                  'identification':{'state':'identified','name':'A','track_id':1,
                                    'reference':'pointing','request_id':'who'},
                  'pointing':{'track_id':1,'confirmed':True}}
        projected=entrypoint._face_focus_perception(original,{'track_id':2,'name':'B'})
        self.assertEqual(projected['target']['name'],'B')
        self.assertEqual(projected['identification']['name'],'B')
        self.assertEqual(projected['identification']['state'],'ambiguous')
        self.assertFalse(projected['identification']['reference_confirmed'])
        self.assertFalse(projected['pointing']['confirmed'])
        self.assertEqual(original['identification']['name'],'A')
        self.assertTrue(original['pointing']['confirmed'])

    def test_no_face_output_revokes_engine_target_and_old_identity(self):
        projected=entrypoint._face_focus_perception({'target':{'track_id':1,'name':'A'},
            'identification':{'state':'identified','name':'A','track_id':1,'reference':'current'}},None)
        self.assertIsNone(projected['target'])
        self.assertIsNone(projected['identification']['name'])
        self.assertIsNone(projected['identification']['track_id'])
        self.assertEqual(projected['identification']['state'],'unknown')


if __name__=='__main__':unittest.main()
