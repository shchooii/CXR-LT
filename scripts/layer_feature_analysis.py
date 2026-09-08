"""Complete layer-representative features on the previously fixed patient cohorts.

Use prepare once, then export only the missing Focal/CB/MFM features. Existing
BCE/APL features and embeddings are reused after exact cohort alignment checks.
"""
import argparse,json,shutil
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import scripts.linked_visual_analysis as core

MODELS=('bce','focal','cb','apl','mfm')
PRIVATE=ROOT/'save/analysis_reports/layer-visuals-seed42'
PUBLIC=ROOT/'reports/ml4h_findings/visualizations/05_layer_representatives/features'
OLD_PRIVATE=core.PRIVATE

def prepare():
    PUBLIC.mkdir(parents=True,exist_ok=True);PRIVATE.mkdir(parents=True,exist_ok=True)
    selection=json.loads((PUBLIC.parent/'selection.json').read_text())
    assert tuple(selection['representatives'].values())==MODELS
    counts=[]
    for split in core.SPLITS:
        old=OLD_PRIVATE/f'{split}_cohort.npz';cm=json.loads(old.with_suffix('.json').read_text())
        assert core.digest(old)==cm['cohort_sha256']
        with np.load(old,allow_pickle=False) as z:c={k:z[k] for k in z.files}
        scores=[];thresholds=[];hashes={}
        for loss in MODELS:
            b,meta,a=core.bundle(loss,split)
            for key in ('dicom_id','subject_id','labels','image_path'):
                np.testing.assert_array_equal(b[key][c['indices']],c[key])
            np.testing.assert_array_equal(b['class_names'],c['class_names'])
            scores.append(b['scores'][c['indices']]);thresholds.append(a['thresholds']['per_class']);hashes[loss]=a['checkpoint_sha256']
        c['scores']=np.asarray(scores);c['thresholds']=np.asarray(thresholds,dtype=np.float32)
        new=PRIVATE/f'{split}_cohort.npz'
        if new.exists():
            with np.load(new,allow_pickle=False) as z:
                for k in c:np.testing.assert_array_equal(c[k],z[k])
        else:np.savez_compressed(new,**c)
        updated={**cm,'models':MODELS,'checkpoint_sha256':hashes,'cohort_sha256':core.digest(new),
            'original_cohort_sha256':cm['cohort_sha256'],
            'cases_selected_using':'Original BCE/Hill/APL error categories; retained unchanged across layer models',
            'case_selection_changed':False}
        core.write_json(new.with_suffix('.json'),updated)
        for fi,name in enumerate(core.FINDINGS):
            y=c['labels'][c['masks'][fi],c['class_indices'][fi]]
            counts.append(dict(split=split,finding=name,positives=int(y.sum()),negatives=int(len(y)-y.sum())))
        for loss in ('bce','apl'):
            source=OLD_PRIVATE/'features'/loss/f'{split}.npz';fm=json.loads(source.with_suffix('.json').read_text())
            assert fm['sha256']==core.digest(source) and fm['cohort_sha256']==cm['cohort_sha256']
            assert fm['checkpoint_sha256']==hashes[loss]
            with np.load(source,allow_pickle=False) as z:np.testing.assert_array_equal(z['dicom_id'],c['dicom_id'])
            target=PRIVATE/'features'/loss/f'{split}.npz';target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
            core.write_json(target.with_suffix('.json'),{**fm,'cohort_sha256':updated['cohort_sha256'],
                'reused_from':str(source),'original_cohort_sha256':cm['cohort_sha256'],'exact_image_order_verified':True})
            for fi in range(2):
                source=OLD_PRIVATE/'embeddings'/f'{split}_{loss}_{fi}.npz'
                with np.load(source,allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['cohort_rows'],np.flatnonzero(c['masks'][fi]))
                    np.testing.assert_array_equal(z['labels'],c['labels'][c['masks'][fi],c['class_indices'][fi]])
                target=PRIVATE/'embeddings'/source.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    original=json.loads((core.PUBLIC/'protocol.json').read_text())
    core.write_json(PUBLIC/'protocol.json',{**original,'models':MODELS,'cohort_counts':counts,
        'model_selection':'Approved adapted L0-L4; highest internal-validation macro-mAP per layer',
        'cohort_selection':'Exact same patient/image/finding cohorts as previous feature review; no reselection',
        'case_selection':'Same A/B anchors as original BCE/Hill/APL review; not selected by layer representative errors',
        'reused_models':['bce','apl'],'new_feature_models':['focal','cb','mfm'],
        'final_paper_cases_selected':False})
    print('Prepared unchanged cohorts; reused BCE/APL. Missing feature models: Focal, CB, MFM.',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','export']);p.add_argument('--loss',choices=MODELS);p.add_argument('--gpu',choices=['0','2','3']);args=p.parse_args()
    if args.stage=='prepare':prepare()
    else:
        assert args.loss and args.gpu
        core.MODELS=MODELS;core.PRIVATE=PRIVATE;core.PUBLIC=PUBLIC
        core.export(args.loss,args.gpu)

if __name__=='__main__':main()
