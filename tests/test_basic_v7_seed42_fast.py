import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import run_basic_v7_seed42_fast as fast


class FastSeed42Tests(unittest.TestCase):
    def test_each_loss_has_one_lane(self):
        losses = [loss for lane in fast.LANES.values() for loss in lane]
        self.assertEqual(len(losses), len(set(losses)))
        self.assertEqual(set(losses), set(fast.sequence.campaign_runner.LOSSES))
        self.assertEqual(set(fast.LANES), {'0', '2', '3'})

    def test_pgl_dev_precedes_test_on_gpu_two(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(fast, 'HERE', Path(tmp)), \
                patch.object(fast, 'gpu_idle', return_value=True), \
                patch.object(fast.evaluation, 'main', return_value=0) as run:
            fast.run_lane('2', [Path('/pgl.json')])
        calls = [call.args[0] for call in run.call_args_list]
        self.assertEqual([args[args.index('--evaluation-split')+1] for args in calls],
                         ['development', 'test'])
        self.assertTrue(all(args[args.index('--gpus')+1]=='2' for args in calls))
        for args in calls:
            self.assertIn('--wandb', args)
            self.assertEqual(args[args.index('--wandb-mode')+1], 'online')

    def test_failed_development_does_not_open_test(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(fast, 'HERE', Path(tmp)), \
                patch.object(fast, 'gpu_idle', return_value=True), \
                patch.object(fast.evaluation, 'main', return_value=1) as run:
            with self.assertRaises(RuntimeError):
                fast.run_lane('2', [Path('/pgl.json')])
        self.assertEqual(run.call_count, 1)


if __name__ == '__main__':
    unittest.main()
