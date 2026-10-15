"""Each perception channel updates its own accepted task status."""
import unittest
from types import SimpleNamespace
from unified_runtime.interaction_context import VisualTask
from unified_runtime.runtime_status import RuntimeStatus


class IndependentRuntimeStatusTests(unittest.TestCase):
    def test_older_face_task_keeps_receiving_results_after_object_task_started(self):
        face=VisualTask('face',{'action':'track_face','target':'face','request_id':'face-A'},None)
        obj=VisualTask('object',{'action':'track_object','target':'object','request_id':'cup'},None)
        tasks={'face':face,'object':obj}
        context=SimpleNamespace(active_task=obj,task_for=tasks.get,mode='object_task',last_reason='accepted')
        status=RuntimeStatus()
        for task in tasks.values():status.record_command(task.command,'accepted','accepted',at_ms=1000)
        status.observe(context=context,face_perception={'target':{'track_id':1,'request_id':'face-A'}},at_ms=1010)
        results={r['request_id']:r for r in status.snapshot(at_ms=1020)['commands']}
        self.assertEqual(results['face-A']['state'],'found')
        self.assertEqual(results['cup']['state'],'accepted')
        status.observe(context=context,object_perception={'target':{'track_id':2,'request_id':'cup'}},at_ms=1030)
        results={r['request_id']:r for r in status.snapshot(at_ms=1040)['commands']}
        self.assertEqual(results['face-A']['state'],'found')
        self.assertEqual(results['cup']['state'],'found')

    def test_one_call_can_update_both_channels_without_crossing_request_ids(self):
        tasks={kind:VisualTask(kind,{'action':'track_'+kind,'target':kind,'request_id':kind},None)
               for kind in ['face','object']}
        context=SimpleNamespace(active_task=tasks['object'],task_for=tasks.get,mode='object_task',last_reason='accepted')
        status=RuntimeStatus()
        for task in tasks.values():status.record_command(task.command,'accepted','accepted',at_ms=1000)
        status.observe(context=context,face_perception={'target':{'track_id':1,'request_id':'face'}},
                       object_perception={'target':{'track_id':2,'request_id':'object'}},at_ms=1010)
        self.assertEqual({r['request_id']:r['state'] for r in status.snapshot(at_ms=1020)['commands']},
                         {'face':'found','object':'found'})


if __name__=='__main__':unittest.main()
