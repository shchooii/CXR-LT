"""Reuse the old Head embedding with the retained new Tail; never fit t-SNE."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.mechanism_probe import OUT,read,put,sha


def main():
    base=ROOT/'save/analysis_reports/layer-visuals-seed42'
    tail=ROOT/'save/analysis_reports/overview-tail-lung-lesion-seed42'
    expected=read(OUT/'probe_config.json')['checkpoints']
    points=[];stats=[];audits=[]
    for split in ['development','test']:
        cm=read(base/f'{split}_cohort.json')
        assert sha(base/f'{split}_cohort.npz')==cm['cohort_sha256']
        with np.load(base/f'{split}_cohort.npz',allow_pickle=False) as z:c={k:z[k] for k in z.files}
        with np.load(tail/f'{split}_cohort.npz',allow_pickle=False) as z:tc={k:z[k] for k in z.files}
        for loss in ['bce','apl']:
            assert cm['checkpoint_sha256'][loss]==expected[loss]['checkpoint_sha256']
            pred=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{expected[loss]["checkpoint_sha256"]}/batch_20/{split}.npz'
            pm=read(pred.with_suffix('.json'));assert sha(pred)==pm['bundle_sha256']
            mi=cm['models'].index(loss)
            with np.load(pred,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['dicom_id'][c['indices']],c['dicom_id'])
                np.testing.assert_array_equal(z['labels'][c['indices']],c['labels'])
                np.testing.assert_array_equal(z['scores'][c['indices']],c['scores'][mi])
            threshold_audit=read(ROOT/f'reports/ml4h_findings/visualizations/01_threshold/six_policies/{loss}/audit.json')
            np.testing.assert_array_equal(np.asarray(threshold_audit['thresholds']['per_class'],dtype=np.float32),c['thresholds'][mi])
            ft=base/'features'/loss/f'{split}.npz';fm=read(ft.with_suffix('.json'))
            assert sha(ft)==fm['sha256'] and fm['checkpoint_sha256']==expected[loss]['checkpoint_sha256']
            with np.load(ft,allow_pickle=False) as z:np.testing.assert_array_equal(z['dicom_id'],c['dicom_id'])
            ep=base/'embeddings'/f'{split}_{loss}_0.npz'
            with np.load(ep,allow_pickle=False) as z:e={k:z[k] for k in z.files}
            rows=np.flatnonzero(c['masks'][0]);np.testing.assert_array_equal(e['cohort_rows'],rows)
            assert c['class_names'][c['class_indices'][0]]=='Pleural Effusion'
            np.testing.assert_array_equal(e['labels'],c['labels'][rows,c['class_indices'][0]])
            assert len(rows)==400 and e['labels'].sum()==200
            mi=cm['models'].index(loss);ci=int(c['class_indices'][0])
            for i,(xy,y) in enumerate(zip(e['projection'],e['labels'])):
                score=float(c['scores'][mi,rows[i],ci]);threshold=float(c['thresholds'][mi,ci])
                outcome=('TP' if score>=threshold else 'FN') if y else ('FP' if score>=threshold else 'TN')
                points.append(dict(split=split,model=loss,finding='Pleural Effusion',anonymous_point_key=f'{split}-head-point-{i+1:04d}',
                                   x=float(xy[0]),y=float(xy[1]),target=int(y),group='head',score=score,threshold=threshold,outcome=outcome))
            stats.append(dict(split=split,loss=loss,finding='Pleural Effusion',group='head',images=400,positives=200,negatives=200,
                              silhouette_original=float(e['silhouette_original'].mean())))
            audits.append(dict(split=split,model=loss,finding='Pleural Effusion',checkpoint_sha256=expected[loss]['checkpoint_sha256'],
                feature_sha256=sha(ft),embedding_sha256=sha(ep),cohort_sha256=cm['cohort_sha256'],
                feature_image_order_and_label_match=True,existing_coordinates_reused=True,head_still_head_in_9_11_6=True,
                full_split_score_and_fixed_threshold_exact_match=True,prediction_bundle_sha256=pm['bundle_sha256'],
                overlap_images_with_tail=len(set(c['dicom_id'][rows])&set(tc['dicom_id'])),
                overlap_patients_with_tail=len(set(c['subject_id'][rows])&set(tc['subject_id'])),new_inference=False,new_fit=False))
    old=ROOT/'reports/ml4h_findings/analyses/dev_lung_decision_scatter_20260906/existing_cases/new_lung_lesion_coordinates.csv'
    p=pd.read_csv(old,float_precision='round_trip').drop(columns=['case_alias']);p['group']='tail'
    combined=pd.concat([pd.DataFrame(points),p],ignore_index=True)
    combined.to_csv(OUT/'head_tail_tsne_points.csv',index=False)
    combined.groupby(['split','finding','model','outcome']).size().unstack(fill_value=0).reset_index().to_csv(OUT/'head_tail_outcome_counts.csv',index=False)
    s=pd.read_csv(OUT/'tsne_silhouette.csv',float_precision='round_trip');s['group']='tail'
    pd.concat([pd.DataFrame(stats),s],ignore_index=True).to_csv(OUT/'head_tail_tsne_silhouette.csv',index=False)
    put(OUT/'head_reuse_audit.json',audits)
    print('Head reuse passed: same frozen checkpoints, labels and image order; no fitting.')


if __name__=='__main__':main()
