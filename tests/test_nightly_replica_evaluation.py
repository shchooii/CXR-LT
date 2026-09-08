import datetime as dt
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from scripts import run_nightly_seed42_tests as nightly
from scripts import evaluation_schedule as policy


class NightlyReplicaTests(unittest.TestCase):
    def test_both_splits_include_replicas_and_exclude_seed42(self):
        with patch.object(nightly, '_frozen_sources', return_value=['seed42.json']), \
                patch.object(nightly.training, '_completed_replica_states',
                             return_value=[Path('seed43.json'), Path('seed44.json')]):
            sources, _, count = nightly._eligible_sources({})
        self.assertEqual(count, 2)
        self.assertEqual(sources, {'development': ['seed43.json', 'seed44.json'],
                                  'test': ['seed43.json', 'seed44.json']})

    def test_test_requires_development_and_skips_completed_test(self):
        completed = {('a', 'development'), ('b', 'development'), ('b', 'test')}
        with patch.object(nightly, '_all_sources_evaluated',
                          side_effect=lambda sources, split: (sources[0], split) in completed):
            self.assertEqual(nightly._pending_sources(['a','b','c'], 'test'), ['a'])

    def test_window_boundaries(self):
        for hour, minute, expected in [(0,0,True),(4,59,True),(5,0,False),(20,0,False)]:
            now = dt.datetime(2026,9,6,hour,minute,tzinfo=nightly.KST)
            self.assertEqual(nightly._inside_launch_window(now,5), expected)

    def _one_cycle(self, times, gpu_free, priority=False):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            stack.enter_context(patch.object(nightly, 'EVALUATION_STATE_DIRS',
                {'development': root/'dev', 'test': root/'test'}))
            for name in ['LOG','LOCK','STATUS']:
                stack.enter_context(patch.object(nightly, name, root/name))
            stack.enter_context(patch.object(nightly, '_load', return_value={}))
            stack.enter_context(patch.object(nightly, '_eligible_sources', return_value=(
                {'development':['seed43-a','seed44-b','seed43-c'],
                 'test':['seed43-a','seed44-b','seed43-c']},11,3)))
            stack.enter_context(patch.object(nightly, '_all_sources_evaluated', return_value=False))
            stack.enter_context(patch.object(nightly, '_evaluation_runner_alive', return_value=False))
            stack.enter_context(patch.object(nightly, '_analysis_priority_active', return_value=priority))
            gpu = stack.enter_context(patch.object(nightly, '_gpu_free', side_effect=gpu_free))
            clock = Mock()
            stack.enter_context(patch.object(nightly, 'dt', SimpleNamespace(datetime=clock)))
            clock.now.side_effect = times
            run = stack.enter_context(patch.object(nightly.subprocess, 'run'))
            stack.enter_context(patch.object(nightly.time, 'sleep', side_effect=StopIteration))
            with self.assertRaises(StopIteration):
                nightly.run(SimpleNamespace(poll_seconds=30,latest_start_hour=5,gpu_memory_threshold_mib=1024))
            return run.call_args_list, gpu.call_count

    def test_daytime_never_probes_or_launches_gpu(self):
        calls, probes = self._one_cycle([dt.datetime(2026,9,6,20,tzinfo=nightly.KST)],lambda _:True)
        self.assertEqual(calls,[])
        self.assertEqual(probes,0)

    def test_user_priority_defers_nightly_launch_even_on_idle_gpus(self):
        now = dt.datetime(2026,9,6,1,tzinfo=nightly.KST)
        calls, probes = self._one_cycle([now], lambda gpu,threshold:True, priority=True)
        self.assertEqual(calls,[])
        self.assertEqual(probes,0)

    def test_busy_gpus_never_launch_evaluation(self):
        now = dt.datetime(2026,9,6,1,tzinfo=nightly.KST)
        calls, probes = self._one_cycle([now,now],lambda gpu,threshold:False)
        self.assertEqual(calls,[])
        self.assertEqual(probes,2)

    def test_batch_uses_only_free_gpu_and_rechecks_cutoff(self):
        times = [dt.datetime(2026,9,6,4,58,tzinfo=nightly.KST),
                 dt.datetime(2026,9,6,4,59,tzinfo=nightly.KST),
                 dt.datetime(2026,9,6,5,1,tzinfo=nightly.KST)]
        calls, _ = self._one_cycle(times,lambda gpu,threshold:gpu=='2')
        self.assertEqual(len(calls),1)
        args = calls[0].args[0]
        self.assertEqual(args[2:args.index('--gpus')],['seed43-a'])
        self.assertEqual(args[args.index('--gpus')+1],'2')
        self.assertEqual(args[args.index('--evaluation-split')+1],'development')
        self.assertIn('--wandb',args)
        self.assertEqual(args[args.index('--wandb-mode')+1],'online')

    def test_restored_nightly_paths_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker=Path(tmp)/'disabled.json';marker.write_text('{}')
            with patch.object(policy,'DISABLED_MARKER',marker):
                for state_dir in nightly.EVALUATION_STATE_DIRS.values():
                    self.assertFalse(policy.legacy_evaluation_disabled(state_dir))


if __name__=='__main__':
    unittest.main()
