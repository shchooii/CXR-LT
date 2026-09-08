"""Sequence safeguards; mock evaluations never load data or initialize CUDA."""
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import run_basic_v7_dev_test_gpu0 as sequence


class DevTestSequenceTests(unittest.TestCase):
    def test_development_precedes_test_and_both_use_gpu_zero(self):
        with patch.object(sequence.evaluation, 'main', return_value=0) as run:
            sequence.run_wave([Path('/frozen.json')], Path('/state'))
        self.assertEqual(run.call_count, 2)
        calls = [call.args[0] for call in run.call_args_list]
        self.assertEqual([args[args.index('--evaluation-split')+1] for args in calls],
                         ['development', 'test'])
        for args in calls:
            self.assertEqual(args[args.index('--gpus')+1], '0')
            self.assertEqual(args[0], '/frozen.json')
            self.assertNotIn('--retry-failed', args)
            self.assertIn('--wandb', args)
            self.assertEqual(args[args.index('--wandb-mode')+1], 'online')

    def test_development_failure_never_opens_test(self):
        with patch.object(sequence.evaluation, 'main', return_value=1) as run:
            with self.assertRaisesRegex(RuntimeError, 'development'):
                sequence.run_wave([Path('/frozen.json')], Path('/state'))
        self.assertEqual(run.call_count, 1)

    def test_missing_pgl_keeps_queue_gated(self):
        winners = {loss: {'source_state': f'/{loss}.json'}
                   for loss in sequence.campaign_runner.LOSSES if loss != 'pgl'}
        with patch.object(sequence.campaign_runner, '_completed_replica_states') as replicas:
            self.assertEqual(sequence.ready_sources({'frozen_winners': winners}), [])
        replicas.assert_not_called()

    def test_completed_replicas_follow_all_eleven_winners(self):
        winners = {loss: {'source_state': f'/{loss}.json'}
                   for loss in sequence.campaign_runner.LOSSES}
        with patch.object(sequence.campaign_runner, '_completed_replica_states',
                          return_value=[Path('/bce43.json')]):
            sources = sequence.ready_sources({'frozen_winners': winners})
        self.assertEqual(len(sources), 12)
        self.assertEqual(sources[-1], Path('/bce43.json'))


if __name__ == '__main__':
    unittest.main()
