"""Match test A/B projection within the already frozen cohort, without fitting."""
import json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.overview_tail_features import PRIVATE, PUBLIC
from scripts.linked_visual_analysis import bundle, digest, write_json

VERSION='overview_lung_lesion_viewmatched_v2'

def main():
    split='test'
    b,_,ba=bundle('bce',split);a,_,aa=bundle('apl',split)
    for k in ['dicom_id','subject_id','labels','class_names']:
        np.testing.assert_array_equal(b[k],a[k])
    frame=pd.read_csv('data/cxr-lt-2023/test.csv')
    np.testing.assert_array_equal(frame.dicom_id.astype(str).to_numpy(),b['dicom_id'])
    p=PRIVATE/'test_cohort.json';cm=json.loads(p.read_text())
    with np.load(PRIVATE/'test_cohort.npz',allow_pickle=False) as z:
        ids=z['indices'];ci=int(z['class_indices'][0])
    anchors={q['alias'][-1]:q for q in cm['cases']}
    aidx=int(ids[anchors['A']['row']]);view=str(frame.iloc[aidx].ViewPosition)
    assert view=='AP'
    mask=(b['labels'][:,ci]==1)&(b['scores'][:,ci]>=np.float32(ba['thresholds']['per_class'][ci]))&(a['scores'][:,ci]<np.float32(aa['thresholds']['per_class'][ci]))&(frame.ViewPosition.to_numpy()==view)&(b['subject_id']!=b['subject_id'][aidx])
    candidates=[int(i) for i in ids if mask[i]]
    assert len(candidates)==1, 'Report nonunique candidates; do not silently create another selection rule.'
    chosen=candidates[0]
    history=PRIVATE/'test_cohort_before_view_match.json'
    if not history.exists():shutil.copyfile(p,history)
    before=json.loads(history.read_text());previous=next(q for q in before['cases'] if q['alias']=='TEST-B')
    original=int(ids[previous['row']]);assert frame.iloc[original].ViewPosition=='LL'
    anchors['B']['row']=int(np.flatnonzero(ids==chosen)[0])
    anchors['B']['selection_revision']='unique existing-cohort AP image with label1, BCE TP/APL FN, patient distinct from TEST-A'
    cm['alias_version']=VERSION
    cm['view_revision']='only TEST-B annotation; cohort NPZ, all features and all embeddings unchanged'
    write_json(p,cm)
    protected={}
    for pattern in ['*_cohort.npz','features/*/*.npz','embeddings/*.npz']:
        for path in PRIVATE.glob(pattern):protected[str(path.relative_to(PRIVATE))]=digest(path)
    write_json(PRIVATE/'view_revision_protected_hashes.json',protected)
    rule='Within the existing frozen test cohort, require Lung Lesion label1, BCE TP/APL FN, same official AP view as unchanged TEST-A, and a different patient. Exactly one image satisfies all conditions; no score-margin, embedding-position or image-appearance ranking.'
    audit=dict(alias_version=VERSION,revised_case='TEST-B',previous_view='LL',new_view='AP',same_view_full_split_candidates=int(mask.sum()),same_view_existing_cohort_candidates=len(candidates),selection_rule=rule,post_hoc=True,new_training=False,new_threshold_fitting=False,new_feature_extraction=False,new_tsne_fitting=False,cohort_unchanged=True,all22_evaluation_metrics_unchanged=True,old_case_kept_only_as_unlabelled_cohort_point=True,new_BCE_score=float(b['scores'][chosen,ci]),new_APL_score=float(a['scores'][chosen,ci]),BCE_threshold=float(np.float32(ba['thresholds']['per_class'][ci])),APL_threshold=float(np.float32(aa['thresholds']['per_class'][ci])))
    write_json(PUBLIC/'view_match_revision.json',audit)
    protocol=json.loads((PUBLIC/'selection_protocol.json').read_text());protocol['original_alias_version']=protocol['alias_version'];protocol['alias_version']=VERSION;protocol['subsequent_view_match_revision']=audit
    write_json(PUBLIC/'selection_protocol.json',protocol)
    print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
