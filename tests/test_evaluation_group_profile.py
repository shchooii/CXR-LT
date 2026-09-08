"""Scientific regression: eval group change preserves all/class metrics and thresholds."""
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from model import cxr_base
from callbacks.metrics_json_callback import write_evaluation_metrics
from scripts.evaluation_entrypoint import evaluation_context, resolve_profile, PROFILE, LEGACY
from scripts.cxr_group_profiles import OVERVIEW_9_11_6
from scripts.run_tuned_tests import _write_seed_aggregate_tables


class EvaluationGroupTests(unittest.TestCase):
    def test_scope_and_invalid_profiles(self):
        self.assertEqual(resolve_profile('test','development')[0],PROFILE)
        self.assertEqual(resolve_profile('test','test')[0],PROFILE)
        self.assertEqual(resolve_profile('validate','validate')[0],LEGACY)
        for args in [('fit','test'),('test','validate'),('validate','test'),('test','test','typo')]:
            with self.assertRaises(ValueError):resolve_profile(*args)
        entry=SimpleNamespace(write_evaluation_metrics=write_evaluation_metrics)
        original=cxr_base.SHOT_GROUPS
        with evaluation_context(entry,cxr_base,'validate','validate'):
            self.assertIs(cxr_base.SHOT_GROUPS,original)
        with self.assertRaises(RuntimeError):
            with evaluation_context(entry,cxr_base,'test','test'):
                raise RuntimeError('test restore')
        self.assertIs(cxr_base.SHOT_GROUPS,original)

    def test_actual_metrics_only_change_group_summaries(self):
        generator=torch.Generator().manual_seed(923)
        scores=torch.rand(64,26,generator=generator)
        targets=torch.rand(64,26,generator=generator)>.65
        model=cxr_base.CxrLightningBase(lr=1e-4,classes=[f'c{i}' for i in range(26)])
        model._trainer=SimpleNamespace(is_global_zero=False,sanity_checking=False)
        model.decision_thresholds.copy_(torch.linspace(.1,.8,26));model.thresholds_fitted.fill_(True)
        original_thresholds=model.decision_thresholds.clone()
        results=[]
        model.log_dict=lambda value,**kwargs:results.append(value)
        entry=SimpleNamespace(write_evaluation_metrics=write_evaluation_metrics)
        original=cxr_base.SHOT_GROUPS
        with patch.object(model,'_gather_outputs',return_value=(scores,targets)):
            model._log_epoch_metrics([None],'test')
            with evaluation_context(entry,cxr_base,'test','development'):
                model._log_epoch_metrics([None],'test')
                for group,indices in OVERVIEW_9_11_6.items():
                    ap=torch.stack([results[1][f'test_class/c{i}_ap'] for i in indices]).mean()
                    torch.testing.assert_close(results[1][f'test_{group}_ap'],ap,rtol=0,atol=0)
                    tp,fp,fn,_=model._classification_counts(scores,targets,list(indices),model.decision_thresholds)
                    expected=cxr_base._safe_divide(2*tp.sum(),2*tp.sum()+fp.sum()+fn.sum())
                    torch.testing.assert_close(results[1][f'test_{group}_f1_micro_valopt'],expected)
        self.assertIs(cxr_base.SHOT_GROUPS,original)
        self.assertEqual(set(results[0]),set(results[1]))
        for key in results[0]:
            if key.startswith(('test_head_','test_medium_','test_tail_')) or key=='test_shot_avg_ap':continue
            torch.testing.assert_close(results[0][key],results[1][key],rtol=0,atol=0)
        self.assertNotEqual(float(results[0]['test_tail_ap']),float(results[1]['test_tail_ap']))
        torch.testing.assert_close(model.decision_thresholds,original_thresholds,rtol=0,atol=0)

    def test_output_provenance_and_restoration(self):
        entry=SimpleNamespace(write_evaluation_metrics=write_evaluation_metrics)
        with tempfile.TemporaryDirectory() as tmp:
            trainer=SimpleNamespace(is_global_zero=True,default_root_dir=tmp,callback_metrics={'test_ap':.4},
                datamodule=SimpleNamespace(dataloader_init_args={'batch_size':20}),logger=None)
            with patch.dict(os.environ,{'CXR_EVALUATION_SPLIT':'development','CXR_EVALUATION_BATCH_SIZE':'20'}):
                with evaluation_context(entry,cxr_base,'test','development'):
                    path=entry.write_evaluation_metrics(trainer,'test')
            payload=json.loads(path.read_text())
            self.assertEqual(payload['evaluation_group_profile'],PROFILE)
            self.assertEqual(payload['evaluation_group_sizes'],{'head':9,'medium':11,'tail':6})
            self.assertEqual(payload['metrics'],{'test_ap':.4})
            self.assertIs(entry.write_evaluation_metrics,write_evaluation_metrics)

    def test_mixed_profiles_never_averaged(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=[dict(model='basic',loss='bce',seed=43,status='completed',test_tail_map=.1,evaluation_group_profile=LEGACY),
                  dict(model='basic',loss='bce',seed=44,status='completed',test_tail_map=.7,evaluation_group_profile=PROFILE)]
            _write_seed_aggregate_tables(rows,Path(tmp),evaluation_split='test')
            with (Path(tmp)/'results_aggregate.csv').open() as f:result=list(csv.DictReader(f))
            self.assertEqual(len(result),2)
            self.assertEqual({float(r['test_tail_map_mean']) for r in result},{.1,.7})
            self.assertTrue(all(r['n_completed']=='1' for r in result))


if __name__=='__main__':unittest.main()
