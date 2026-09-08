import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scripts.analyze_threshold_predictions import load_bundle, error_changes, candidate_rows, compare_existing
from scripts.eval_frozen_predictions import _atomic_json, _atomic_npz, _sha256_file
from scripts.threshold_analysis import f1_metrics


class PredictionAuditTests(unittest.TestCase):
    def test_corrupted_bundle_and_wrong_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'development.npz'
            _atomic_npz(path,dict(labels=np.array([[1],[0]]), scores=np.array([[.8],[.2]]),
                class_names=np.array(['A']),dicom_id=np.array(['x','y']),subject_id=np.array([1,2]),
                image_path=np.array(['x.jpg','y.jpg']),checkpoint_thresholds=np.array([.5])))
            manifest=dict(status='completed',split='development',seed=42,loss='bce',checkpoint_sha256='abc',
                          bundle_sha256=_sha256_file(path),samples=2,classes=['A'],evaluation_batch_size=20)
            _atomic_json(path.with_suffix('.json'),manifest)
            job=SimpleNamespace(loss='bce',checkpoint_sha256='abc',evaluation_batch_size=20)
            load_bundle(path,job,'development')
            with self.assertRaises(AssertionError):
                load_bundle(path,SimpleNamespace(loss='bce',checkpoint_sha256='different',evaluation_batch_size=20),'development')
            with path.open('ab') as stream:stream.write(b'corruption')
            with self.assertRaises(AssertionError):load_bundle(path,job,'development')

    def test_error_categories_include_false_positive_tradeoffs(self):
        masks=error_changes(np.array([[1],[1],[0],[0],[1]]),
                            np.array([[0],[1],[0],[1],[0]],dtype=bool),
                            np.array([[1],[0],[1],[0],[0]],dtype=bool))
        for row,event in enumerate(('fn_recovered','tp_lost','fp_added','fp_removed','fn_persistent')):
            self.assertEqual(np.flatnonzero(masks[event]).tolist(),[row])

    def test_candidates_preserve_multiple_positive_labels_and_stable_selection(self):
        y=np.zeros((4,26),dtype=np.uint8);y[:,[0,7]]=1
        bundle=dict(labels=y,class_names=np.array([f'C{i}' for i in range(26)]),
                    dicom_id=np.array(['d','b','a','c']),subject_id=np.arange(4),
                    image_path=np.array(['d.jpg','b.jpg','a.jpg','c.jpg']))
        scores=np.full((4,26),.4)
        counts,rows=candidate_rows(bundle,scores,scores,np.full(26,.5),np.full(26,.3),
                                  'fixed','global','development','global_macro',limit=2)
        recovered=[r for r in rows if r['finding']=='C7' and r['event']=='fn_recovered']
        self.assertEqual(len(recovered),2)
        self.assertTrue(all(r['all_positive_labels']=='C0|C7' and r['target']==1 for r in recovered))
        order=np.array([3,2,1,0])
        permuted={k:v[order] if k!='class_names' else v for k,v in bundle.items()}
        _,rows2=candidate_rows(permuted,scores,scores,np.full(26,.5),np.full(26,.3),
                              'fixed','global','development','global_macro',limit=2)
        self.assertEqual(rows,rows2)

    def test_original_metric_mismatch_fails_audit(self):
        labels=np.zeros((4,26),dtype=np.uint8);labels[:2]=1
        scores=np.full((4,26),.6,dtype=np.float32)
        policies={'fixed_0p5':np.full(26,.5),'per_class':np.full(26,.3)}
        saved={}
        for policy,suffix in [('fixed_0p5','0p5'),('per_class','valopt')]:
            for group,metrics in f1_metrics(labels,scores,policies[policy]).items():
                prefix='test_' if group=='all' else f'test_{group}_'
                for average in ('macro','micro'):saved[f'{prefix}f1_{average}_{suffix}']=metrics[average+'_f1']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'metrics.json';_atomic_json(path,{'metrics':saved})
            job=SimpleNamespace(metrics_path=path)
            with patch('scripts.analyze_threshold_predictions.evaluation._validated_test_metrics',return_value={'metrics':saved}):
                self.assertTrue(compare_existing(dict(labels=labels,scores=scores),policies,job)['passed'])
                saved['test_f1_macro_0p5']+=.01
                self.assertFalse(compare_existing(dict(labels=labels,scores=scores),policies,job)['passed'])


if __name__=='__main__':unittest.main()
