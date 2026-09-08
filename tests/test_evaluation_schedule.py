import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import evaluation_schedule as policy
from scripts import run_tuned_tests as evaluation


class LegacyEvaluationOptOutTests(unittest.TestCase):
    def test_disabled_queues_return_before_discovery_or_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'disabled.json'
            marker.write_text('{}')
            with patch.object(policy, 'DISABLED_MARKER', marker), \
                    patch.object(evaluation, 'discover_tuned_jobs') as discover, \
                    patch.object(evaluation, '_run_jobs') as run:
                for state in policy.LEGACY_STATE_DIRS:
                    self.assertEqual(evaluation.main([
                        '/not-opened.json', '--gpus', '2,3', '--state-dir', str(state)
                    ]), 0)
            discover.assert_not_called()
            run.assert_not_called()

    def test_current_single_queue_is_not_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'disabled.json'
            marker.write_text('{}')
            with patch.object(policy, 'DISABLED_MARKER', marker):
                self.assertTrue(policy.legacy_evaluation_disabled())
                for name in ('basic-v7-dev-test-gpu0-20260905/development',
                             'basic-v7-dev-test-gpu0-20260905/test',
                             'basic-v7-seed42-gpu023-20260905/gpu2/test'):
                    self.assertFalse(policy.legacy_evaluation_disabled(
                        policy.ROOT / 'save/orchestration/evaluations' / name))

    def test_absent_marker_preserves_previous_behavior(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(policy, 'DISABLED_MARKER', Path(tmp) / 'absent.json'):
            self.assertFalse(policy.legacy_evaluation_disabled())
            for state in policy.LEGACY_STATE_DIRS:
                self.assertFalse(policy.legacy_evaluation_disabled(state))


if __name__ == '__main__':
    unittest.main()
