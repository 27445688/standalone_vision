"""Query results must explain accepted work and never expose stale entity IDs."""
import unittest
from types import SimpleNamespace
from unified_runtime.interaction_context import InteractionContext
from unified_runtime import output_projection


class RuntimeStatusTests(unittest.TestCase):
    def status(self):
        import importlib.util
        self.assertIsNotNone(importlib.util.find_spec("unified_runtime.runtime_status"), "queryable runtime status is missing")
        from unified_runtime.runtime_status import RuntimeStatus
        return RuntimeStatus(max_entries=3, max_age_ms=500)

    def test_identity_list_expires_and_snapshots_do_not_mutate_owner(self):
        status=self.status()
        status.observe(entities=[{'entity_id':'A','face_track_id':7}], at_ms=1000)
        snapshot=status.snapshot(at_ms=1200)
        snapshot['entities'][0]['entity_id']='changed'
        self.assertEqual(status.snapshot(at_ms=1201)['entities'][0]['entity_id'],'A')
        self.assertEqual(status.snapshot(at_ms=1600)['entities'],[])

    def test_identifier_failure_is_visible_separately_from_coordinate_target(self):
        status=self.status(); context=InteractionContext()
        cmd={'action':'track_object','target':'object','intent':'identify_object','request_id':'what'}
        context.commit_command(context.prepare_command(cmd,at_ms=1000))
        status.record_command(cmd,'accepted','accepted',at_ms=1000)
        status.observe(context=context,object_perception={'target':{'track_id':7,'label':'cup'},'identification':{'state':'unknown','reason':'identifier_unavailable'}},at_ms=1010)
        result=status.snapshot(at_ms=1020)['commands'][-1]
        self.assertEqual(result['state'],'unavailable')
        self.assertEqual(result['reason'],'identifier_unavailable')
        self.assertEqual(result['request_id'],'what')

    def test_rejected_command_and_expired_task_have_distinct_results(self):
        status=self.status()
        status.record_command({'request_id':'bad'},'rejected','unknown_person',at_ms=1000)
        status.record_command({'request_id':'active','action':'track_face'},'accepted','accepted',at_ms=1010)
        status.finish_task('active','completed','tracking_duration_elapsed',at_ms=1100)
        states={r['request_id']:r['state'] for r in status.snapshot(at_ms=1100)['commands']}
        self.assertEqual(states,{'bad':'rejected','active':'completed'})

    def test_found_observation_expires_but_completed_outcome_does_not(self):
        status=self.status();context=InteractionContext()
        cmd={'action':'track_face','target':'face','request_id':'A'}
        context.commit_command(context.prepare_command(cmd,at_ms=1000))
        status.record_command(cmd,'accepted','accepted',at_ms=1000)
        status.observe(context=context,face_perception={'target':{'track_id':7},'expires_at_ms':1500},at_ms=1000)
        stale=status.snapshot(at_ms=1501)['commands'][-1]
        self.assertEqual(stale['state'],'searching')
        self.assertEqual(stale['reason'],'observation_stale')
        status.finish_task('A','completed','tracking_duration_elapsed',at_ms=1600)
        self.assertEqual(status.snapshot(at_ms=9999)['commands'][-1]['state'],'completed')

    def test_engine_exception_marks_observation_unavailable(self):
        from unified_runtime.main import _process_engine
        from unified_runtime.runtime_health import RuntimeHealth
        from common.frame_packet import FramePacket
        from unittest.mock import Mock
        import numpy as np
        engine=Mock();engine.process.side_effect=RuntimeError('backend offline')
        packet=FramePacket('audit',1,1000,np.zeros((20,20,3),np.uint8))
        result,failed=_process_engine('object',engine,packet,None,RuntimeHealth())
        self.assertTrue(failed)
        self.assertEqual(result.perception.get('inference_source'),'error')

    def test_delivery_rejections_do_not_replace_owned_execution_or_terminal_result(self):
        status=self.status()
        self.assertTrue(callable(getattr(status, 'record_admission', None)))
        command={'request_id':'active','action':'track_object','target':'object'}
        status.record_admission(command,'queued','accepted_to_queue',at_ms=1000)
        status.record_command(command,'found','target_visible',at_ms=1010)
        status.record_admission(command,'rejected','command_expired',at_ms=1100)
        result=status.snapshot(at_ms=1100)['commands'][-1]
        self.assertEqual((result['state'],result['reason'],result['updated_at_ms']),('found','target_visible',1010))
        self.assertEqual(result['last_delivery_error'],'command_expired')
        status.finish_task('active','completed','tracking_duration_elapsed',at_ms=1200)
        status.record_admission(command,'rejected','queue_full',at_ms=1300)
        self.assertEqual(status.snapshot(at_ms=1300)['commands'][-1]['state'],'completed')

    def test_admission_before_owner_and_late_enqueue_notification(self):
        status=self.status()
        self.assertTrue(callable(getattr(status, 'record_admission', None)))
        command={'request_id':'retry','action':'track_face','target':'face'}
        status.record_admission(command,'rejected','queue_full',at_ms=1000)
        status.record_admission(command,'queued','accepted_to_queue',at_ms=1010)
        self.assertEqual(status.snapshot(at_ms=1010)['commands'][-1]['state'],'queued')
        status.record_command(command,'accepted','accepted',at_ms=1020)
        status.record_admission(command,'queued','accepted_to_queue',at_ms=1030)
        self.assertEqual(status.snapshot(at_ms=1030)['commands'][-1]['state'],'accepted')

    def test_request_id_conflict_and_duplicate_accept_keep_owned_observation(self):
        status=self.status()
        command={'request_id':'same','action':'track_face','target':'face'}
        status.record_command(command,'found','target_visible',at_ms=1000)
        status.record_command({**command,'action':'track_object','target':'object'},'rejected','request_id_conflict',at_ms=1010)
        status.record_command(command,'accepted','accepted',at_ms=1020)
        result=status.snapshot(at_ms=1030)['commands'][-1]
        self.assertEqual((result['state'],result['action']),('found','track_face'))
        self.assertEqual(result['last_delivery_error'],'request_id_conflict')

    def test_management_lifecycle_is_not_reported_as_a_completed_visual_task(self):
        status=self.status()
        for action in ('register_face','delete_face','cancel_register_face','train_face','reload_face','refresh_face','audit_face'):
            status.record_command({'request_id':'person1','action':action,'target':'face'},'completed','applied',at_ms=1000)
        self.assertEqual(status.snapshot(at_ms=1000)['commands'],[])

    def test_old_identification_or_target_request_cannot_report_new_task_found(self):
        for field in ('request_id','identification','target'):
            with self.subTest(field=field):
                status=self.status();context=InteractionContext()
                command={'request_id':'new','action':'track_object','target':'object'}
                context.commit_command(context.prepare_command(command,at_ms=1000))
                status.record_command(command,'accepted','accepted',at_ms=1000)
                perception={'target':{'track_id':7},'expires_at_ms':1500}
                if field == 'request_id':
                    perception[field]='old'
                else:
                    perception[field]={**perception.get(field,{}),'request_id':'old'}
                status.observe(context=context,object_perception=perception,at_ms=1010)
                self.assertEqual(status.snapshot(at_ms=1020)['commands'][-1]['state'],'accepted')

    def test_owner_can_accept_retry_after_a_previous_terminal_failure(self):
        status=self.status()
        command={'request_id':'retry','action':'track_object','target':'object'}
        status.record_command(command,'failed','backend_unavailable',at_ms=1000)
        status.record_command(command,'accepted','accepted',at_ms=2000)
        self.assertEqual(status.snapshot(at_ms=2001)['commands'][-1]['state'],'accepted')


if __name__ == '__main__': unittest.main()
