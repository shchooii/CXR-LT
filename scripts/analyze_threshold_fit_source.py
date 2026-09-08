"""Post-hoc threshold-source sensitivity with frozen seed-42 checkpoints.

Fit the same six policies on internal validation or development, then evaluate
both on the unchanged test scores. Does not refit HPO/checkpoints, modify primary
results, run inference or create figures. Raw identities remain local.
"""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.threshold_analysis import fit_policies, f1_metrics, GROUPS

LOSSES=('bce','hill','focal','cb','db','asl','apl','ral','mfm','pgl','dr')
POLICIES=('fixed_0p5','global_micro','global_macro','group_micro','group_macro','per_class')
PRIMARY=ROOT/'reports/ml4h_findings/visualizations/01_threshold/six_policies'
OUT=ROOT/'reports/ml4h_findings/analyses/threshold_fit_source'


def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def load(loss,split,checkpoint):
    path=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{checkpoint}/batch_20/{split}.npz'
    manifest=json.loads(path.with_suffix('.json').read_text())
    assert manifest['status']=='completed' and manifest['loss']==loss and manifest['split']==split
    assert manifest['evaluation_batch_size']==20 and manifest['seed']==42
    assert manifest['checkpoint_sha256']==checkpoint
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['bundle_sha256']
    with np.load(path,allow_pickle=False) as z:
        bundle={k:z[k] for k in ('labels','scores','class_names','subject_id','dicom_id')}
    assert bundle['labels'].shape==bundle['scores'].shape==(manifest['samples'],26)
    return bundle,dict(loss=loss,split=split,checkpoint_sha256=checkpoint,bundle_sha256=manifest['bundle_sha256'])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    primary_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in PRIMARY.rglob('*') if p.is_file()}
    old=list(csv.DictReader((PRIMARY/'metrics.csv').open()))
    old={(r['loss'],r['policy'],r['group'],r['metric']):float(r['value']) for r in old if r['split']=='test'}
    rows=[];threshold_rows=[];supports=[];sources=[];cohorts={}
    group_for={i:g for g,idx in GROUPS.items() for i in idx}
    for loss in LOSSES:
        audit=json.loads((PRIMARY/loss/'audit.json').read_text())
        checkpoint=audit['checkpoint_sha256']
        bundles={}
        for split in ('internal_validation','development','test'):
            bundle,source=load(loss,split,checkpoint);bundles[split]=bundle;sources.append(source)
            if loss=='bce':
                cohorts[split]={k:bundle[k].copy() for k in ('labels','dicom_id','subject_id','class_names')}
                for c,finding in enumerate(bundle['class_names']):
                    positive=bundle['labels'][:,c].astype(bool)
                    supports.append(dict(split=split,finding=str(finding),group=group_for[c],
                        images=len(positive),subjects=len(np.unique(bundle['subject_id'])),
                        positive_images=int(positive.sum()),negative_images=int((~positive).sum()),
                        positive_subjects=len(np.unique(bundle['subject_id'][positive])),
                        prevalence=float(positive.mean())))
            else:
                for key,expected in cohorts[split].items():np.testing.assert_array_equal(bundle[key],expected)
        for a,b in [('internal_validation','development'),('internal_validation','test'),('development','test')]:
            assert not set(bundles[a]['subject_id'])&set(bundles[b]['subject_id'])
        test=bundles['test'];grid=np.asarray(audit['threshold_grid'],dtype=np.float32)
        for fit_source in ('internal_validation','development'):
            fit=bundles[fit_source]
            policies,_=fit_policies(fit['labels'],fit['scores'],grid)
            for policy in POLICIES:
                thresholds=policies[policy]
                if fit_source=='internal_validation':
                    np.testing.assert_allclose(thresholds,audit['thresholds'][policy],atol=1e-6,rtol=0)
                    # Reuse the exact primary vector after auditing the independent refit.
                    thresholds=np.asarray(audit['thresholds'][policy],dtype=np.float32)
                for c,finding in enumerate(test['class_names']):
                    threshold_rows.append(dict(loss=loss,fit_source=fit_source,policy=policy,
                        finding=str(finding),group=group_for[c],threshold=float(thresholds[c])))
                result=f1_metrics(test['labels'],test['scores'],thresholds)
                for group,metrics in result.items():
                    for metric in ('macro_f1','micro_f1'):
                        value=metrics[metric]
                        if fit_source=='internal_validation':
                            assert abs(value-old[(loss,policy,group,metric)])<1e-12
                        rows.append(dict(loss=loss,seed=42,evaluation_batch=20,fit_source=fit_source,
                            evaluation_split='test',policy=policy,group=group,metric=metric,value=value,
                            tp=metrics['tp'],fp=metrics['fp'],fn=metrics['fn'],checkpoint_sha256=checkpoint))
        print(f'[COMPLETE] {loss}: internal-validation and dev fitting -> frozen test',flush=True)
    lookup={(r['loss'],r['fit_source'],r['policy'],r['group'],r['metric']):r['value'] for r in rows}
    deltas=[]
    for r in rows:
        if r['fit_source']!='internal_validation':continue
        loss,policy,group,metric=(r[k] for k in ('loss','policy','group','metric'))
        val=r['value'];dev=lookup[(loss,'development',policy,group,metric)]
        bval=lookup[('bce','internal_validation',policy,group,metric)]
        bdev=lookup[('bce','development',policy,group,metric)]
        if policy=='fixed_0p5':assert val==dev
        deltas.append(dict(loss=loss,policy=policy,group=group,metric=metric,
            test_internal_fit=val,test_dev_fit=dev,delta_dev_minus_internal=dev-val,
            advantage_vs_bce_internal=val-bval,advantage_vs_bce_dev=dev-bdev,
            advantage_direction_flipped=(val-bval)*(dev-bdev)<-1e-24))
    assert len(rows)==1056 and len(deltas)==528 and len(threshold_rows)==3432 and len(supports)==78
    assert primary_hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in PRIMARY.rglob('*') if p.is_file()}
    write_csv('test_metrics.csv',rows);write_csv('paired_differences.csv',deltas)
    write_csv('thresholds.csv',threshold_rows);write_csv('split_label_support.csv',supports)
    status=dict(status='completed',created_at_utc=datetime.now(timezone.utc).isoformat(),losses=list(LOSSES),
        seed=42,evaluation_batch=20,fit_sources=['internal_validation','development'],evaluation_split='test',
        policies=list(POLICIES),metric_rows=len(rows),paired_rows=len(deltas),threshold_rows=len(threshold_rows),
        split_label_support_rows=len(supports),sources=sources,primary_results_unchanged=True,
        primary_test_f1_reproduced=528,internal_thresholds_reproduced=True,patient_overlap=0,
        fixed_0p5_source_invariance=True,model_or_hpo_reselected=False,inference_run=False,figures_created=False,
        interpretation='Post-hoc threshold-fitting-source sensitivity only; not a challenge replay, untouched-test confirmation, or dev-based HPO/checkpoint comparison. Existing test results had already been inspected. AP/AUROC unchanged because the same test scores are reused.')
    (OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps({k:status[k] for k in ('status','metric_rows','paired_rows','primary_results_unchanged')}))


if __name__=='__main__':main()
