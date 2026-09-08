"""Read-only seed42 split/threshold audit and descriptive score/ranking diagnostics.

No test fitting, new checkpoints, calibration, figure selection, or inference.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import average_precision_score, roc_auc_score
from dataset.cxr_datamodule import split_train_validation_by_group
from scripts.analyze_threshold_fit_source import load, LOSSES, PRIMARY
from scripts.threshold_analysis import fit_policies, GROUPS

OUT=ROOT/'reports/ml4h_findings/analyses/loss_ranking_diagnosis'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources=[];rows=[];checks=[];reference={};expected={};audit_paths=list(PRIMARY.glob('*/audit.json'))
    unchanged={str(p):sha(p) for p in audit_paths}
    group_for={c:g for g,ids in GROUPS.items() for c in ids}
    for loss in LOSSES:
        a=json.loads((PRIMARY/loss/'audit.json').read_text())
        bundles={}
        for split in ('internal_validation','development','test'):
            b,source=load(loss,split,a['checkpoint_sha256']);sources.append(source);bundles[split]=b
            if loss=='bce':
                reference[split]=b
                if split=='internal_validation':
                    train=pd.read_csv(ROOT/'data/cxr-lt-2023/train.csv')
                    internal_train,val=split_train_validation_by_group(train,list(b['class_names']),
                        group_column='subject_id',val_split=.1,seed=42)
                    expected[split]=val
                else:expected[split]=pd.read_csv(ROOT/f'data/cxr-lt-2023/{split}.csv')
            frame=expected[split]
            assert len(set(b['dicom_id']))==len(b['dicom_id'])==len(frame)
            assert set(b['dicom_id'])==set(frame['dicom_id'])
            aligned=frame.set_index('dicom_id').loc[b['dicom_id']]
            np.testing.assert_array_equal(b['labels'],aligned[list(b['class_names'])].to_numpy())
            np.testing.assert_array_equal(b['subject_id'].astype(str),aligned['subject_id'].astype(str).to_numpy())
            for key in ('dicom_id','subject_id','labels','class_names'):
                np.testing.assert_array_equal(b[key],reference[split][key])
            checks.append(dict(loss=loss,split=split,images=len(frame),patients=int(frame.subject_id.nunique()),
                csv_membership_and_labels_match=True,checkpoint_sha256=a['checkpoint_sha256']))
        for x,y in [('internal_validation','development'),('internal_validation','test'),('development','test')]:
            assert not set(bundles[x]['subject_id'])&set(bundles[y]['subject_id'])
        policies,_=fit_policies(bundles['internal_validation']['labels'],bundles['internal_validation']['scores'],a['threshold_grid'])
        for name,thresholds in policies.items():
            np.testing.assert_allclose(thresholds,a['thresholds'][name],rtol=0,atol=1e-6)
        for split in ('development','test'):
            b=bundles[split];base=reference[split]
            for c,finding in enumerate(b['class_names']):
                y=b['labels'][:,c].astype(bool);p=b['scores'][:,c].astype(np.float64);q=base['scores'][:,c].astype(np.float64)
                threshold=float(a['thresholds']['per_class'][c]);pred=p>=np.float32(threshold)
                ap=float(average_precision_score(y,p));base_ap=float(average_precision_score(y,q))
                order=np.argsort(q,kind='stable');left=order[:-100];right=order[100:]
                eligible=q[right]-q[left]>1e-4
                inversions=eligible&(p[left]-p[right]>1e-4)
                tp=int((y&pred).sum());fp=int((~y&pred).sum());fn=int((y&~pred).sum())
                row=dict(loss=loss,split=split,finding=str(finding),group=group_for[c],
                    images=len(y),positives=int(y.sum()),prevalence=float(y.mean()),
                    internal_train_positives=int(internal_train[str(finding)].sum()),
                    internal_validation_positives=int(expected['internal_validation'][str(finding)].sum()),
                    ap=ap,delta_ap_vs_bce=ap-base_ap,auroc=float(roc_auc_score(y,p)),
                    spearman_vs_bce=float(spearmanr(q,p).statistic),kendall_tau_b_vs_bce=float(kendalltau(q,p).statistic),
                    checked_rank_offset=100,score_difference_tolerance=1e-4,
                    checked_distinct_pairs=int(eligible.sum()),strict_order_reversals=int(inversions.sum()),
                    threshold_internal_per_class=threshold,tp=tp,fp=fp,fn=fn,
                    recall=tp/int(y.sum()),fpr=fp/int((~y).sum()),
                    precision=tp/(tp+fp) if tp+fp else 0.,f1=2*tp/(2*tp+fp+fn))
                for label,mask in [('positive',y),('negative',~y)]:
                    for quantile in (.1,.5,.9):row[f'{label}_score_q{int(quantile*100)}']=float(np.quantile(p[mask],quantile))
                rows.append(row)
        print(f'[AUDITED] {loss}: all three CSV cohorts, six internal-fit policies, all26 dev/test findings',flush=True)
    train_subjects=set(train.subject_id.astype(str));itrain=set(internal_train.subject_id.astype(str))
    overlaps={'internal_train/internal_validation':len(itrain&set(expected['internal_validation'].subject_id.astype(str)))}
    for split in ('development','test'):
        overlaps['train/'+split]=len(train_subjects&set(expected[split].subject_id.astype(str)))
    overlaps['development/test']=len(set(expected['development'].subject_id)&set(expected['test'].subject_id))
    assert not any(overlaps.values())
    assert all(sha(Path(p))==h for p,h in unchanged.items())
    assert len(rows)==572 and len(checks)==33
    write_csv('class_diagnostics.csv',rows);write_csv('split_audit.csv',checks)
    summary=[]
    for loss in LOSSES:
        for split in ('development','test'):
            for group in GROUPS:
                selected=[r for r in rows if (r['loss'],r['split'],r['group'])==(loss,split,group)]
                summary.append(dict(loss=loss,split=split,group=group,
                    map=float(np.mean([r['ap'] for r in selected])),
                    delta_map_vs_bce=float(np.mean([r['delta_ap_vs_bce'] for r in selected])),
                    mean_spearman=float(np.mean([r['spearman_vs_bce'] for r in selected])),
                    mean_kendall_tau_b=float(np.mean([r['kendall_tau_b_vs_bce'] for r in selected])),
                    classes_with_order_reversals=sum(r['strict_order_reversals']>0 for r in selected)))
    write_csv('group_summary.csv',summary)
    status=dict(status='completed',seed=42,batch_size=20,diagnostic_rows=len(rows),bundle_checks=len(checks),
        threshold_policies_reproduced=66,patient_overlaps=overlaps,test_fitting=False,
        primary_audit_files_unchanged=True,sources=sources,
        interpretation='Descriptive rankings and scores, not causal attribution or equivalence testing. '
        'Order reversals are a deterministic subset, not the rate of all discordant pairs. '
        'No clinical operating point selected. No raw predictions or images uploaded.')
    (OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n')

if __name__=='__main__':main()
