import unittest
from unittest.mock import patch
from scripts import run_analysis_prediction_exports as queue


class ScheduleTests(unittest.TestCase):
    def test_shared_queue_assigns_only_unfinished_unassigned_models(self):
        active={'0':{'loss':'bce','pid':1},'2':{'loss':'hill','pid':2},'3':{'loss':'focal','pid':3}}
        pending=queue.pending_losses({'cb'},active,{})
        self.assertEqual(set(pending),set(queue.LOSSES)-{'bce','hill','focal','cb'})
        self.assertEqual(len(pending),len(set(pending)))
        # When GPU 2 finishes, it can take the same next task as any other GPU.
        del active['2']
        self.assertEqual(queue.pending_losses({'hill','cb'},active,{})[0],pending[0])

    def test_completed_models_never_reenter_queue(self):
        self.assertEqual(queue.pending_losses(set(queue.LOSSES),{},{}),[])

    def test_failed_work_retries_once_without_infinite_loop(self):
        self.assertIn('bce',queue.pending_losses(set(),{},{'bce':1}))
        self.assertNotIn('bce',queue.pending_losses(set(),{},{'bce':2}))

    def test_adoption_requires_exact_process_role_loss_and_gpu(self):
        command=b'python\x00/scripts/export_analysis_predictions.py\x00--loss\x00bce\x00--gpu\x000\x00'
        with patch('pathlib.Path.read_text',return_value='1 (python) S 0'),patch('pathlib.Path.read_bytes',return_value=command):
            self.assertTrue(queue.owns_live_export(1,'bce','0'))
            self.assertFalse(queue.owns_live_export(1,'focal','0'))
            self.assertFalse(queue.owns_live_export(1,'bce','2'))
        with patch('pathlib.Path.read_text',return_value='1 (python) Z 0'):
            self.assertFalse(queue.owns_live_export(1,'bce','0'))


if __name__=='__main__':unittest.main()
