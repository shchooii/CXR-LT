"""Paired, finding-conditioned feature diagnostics and linked real CXR cases.

The same deterministic patient-level cohorts and frozen scores are reused across
models. Private manifests/features/images are never uploaded to W&B. Public
metadata contain aggregate diagnostics only. These are exploratory review figures.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODELS=('bce','hill','apl','pgl','dr')
FINDINGS=('Pleural Effusion','Pleural Thickening')
SPLITS=('development','test')
PRIVATE=ROOT/'save/analysis_reports/linked-visuals-seed42'
PUBLIC=ROOT/'reports/ml4h_findings/visualizations/03_linked_review'
AUDITS=ROOT/'reports/ml4h_findings/visualizations/01_threshold/six_policies'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


def bundle(loss,split):
    import numpy as np
    a=json.loads((AUDITS/loss/'audit.json').read_text())
    path=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{a["checkpoint_sha256"]}/batch_20/{split}.npz'
    meta=json.loads(path.with_suffix('.json').read_text())
    assert meta['evaluation_batch_size']==20 and meta['status']=='completed'
    assert meta['bundle_sha256']==digest(path)
    with np.load(path,allow_pickle=False) as z:b={key:z[key] for key in z.files}
    return b,meta,a


def prepare():
    import numpy as np
    PRIVATE.mkdir(parents=True,exist_ok=True);PUBLIC.mkdir(parents=True,exist_ok=True)
    counts=[]
    for split in SPLITS:
        b,meta,a=bundle('bce',split)
        order=sorted(range(len(b['labels'])),key=lambda i:hashlib.sha256(('42:'+str(b['dicom_id'][i])).encode()).hexdigest())
        seen=set();representatives=[]
        for i in order:
            subject=int(b['subject_id'][i])
            if subject not in seen:representatives.append(i);seen.add(subject)
        cohorts=[];class_indices=[b['class_names'].tolist().index(name) for name in FINDINGS]
        for c,name in zip(class_indices,FINDINGS):
            pos=[i for i in representatives if b['labels'][i,c]==1]
            neg=[i for i in representatives if b['labels'][i,c]==0]
            n=min(200,len(pos),len(neg));assert n>=10
            cohorts.append(set(pos[:n]+neg[:n]))
            counts.append(dict(split=split,finding=name,positive=n,negative=n,
                eligible_positive_patients=len(pos),eligible_negative_patients=len(neg)))
        indices=[i for i in representatives if any(i in cohort for cohort in cohorts)]
        masks=np.asarray([[i in cohort for i in indices] for cohort in cohorts])
        scores=[];thresholds=[];hashes={}
        for loss in MODELS:
            other,om,oa=bundle(loss,split)
            for key in ('labels','dicom_id','subject_id','class_names'):np.testing.assert_array_equal(other[key],b[key])
            scores.append(other['scores'][indices]);thresholds.append(oa['thresholds']['per_class'])
            hashes[loss]=oa['checkpoint_sha256']
        scores=np.asarray(scores);thresholds=np.asarray(thresholds,dtype=np.float32)
        labels=b['labels'][indices];pred=scores>=thresholds[:,None,:]
        cases=[];used_subjects=set()
        for fi,c in enumerate(class_indices):
            positive=labels[:,c].astype(bool);ref=pred[0,:,c];alts=pred[1:3,:,c]
            events={'recovered':positive&~ref&alts.any(0),
                    'lost':positive&ref&(~alts).any(0),
                    'persistent':positive&~pred[:3,:,c].any(0),
                    'retained':positive&pred[:3,:,c].all(0)}
            for event,mask in events.items():
                eligible=np.flatnonzero(mask&masks[fi])
                chosen=next((int(i) for i in eligible if int(b['subject_id'][indices[i]]) not in used_subjects),None)
                if chosen is not None:used_subjects.add(int(b['subject_id'][indices[chosen]]))
                cases.append(dict(finding=FINDINGS[fi],finding_index=fi,event=event,
                    cohort_eligible_count=len(eligible),row=chosen))
        np.savez_compressed(PRIVATE/f'{split}_cohort.npz',indices=np.asarray(indices),masks=masks,
            labels=labels,scores=scores,thresholds=thresholds,class_indices=np.asarray(class_indices),
            class_names=b['class_names'],dicom_id=b['dicom_id'][indices],subject_id=b['subject_id'][indices],
            image_path=b['image_path'][indices])
        manifest=dict(split=split,seed=42,models=MODELS,findings=FINDINGS,checkpoint_sha256=hashes,
            cohort_sha256=digest(PRIVATE/f'{split}_cohort.npz'),data_dir=meta['data_dir'],cases=cases,
            patient_count=len(indices),sampling='hash(seed42:dicom_id); one image per patient before stratification; up to 200 positive and 200 negative per finding',
            score_source='original full-split batch20 frozen predictions; internal-validation per-class thresholds',
            inference_feature='class-specific MLDecoder query before class projection; pooled query also retained')
        write_json(PRIVATE/f'{split}_cohort.json',manifest)
    write_json(PUBLIC/'protocol.json',dict(models=MODELS,findings=FINDINGS,splits=SPLITS,seed=42,
        cohort_counts=counts,feature='class-specific 768-dimensional MLDecoder query before projection',
        feature_normalization='per-image L2 normalization',silhouette_distance='euclidean in normalized original feature space',
        tsne={'perplexity':30,'init':'pca','learning_rate':'auto','max_iter':1000,'random_state':42},
        sampling='one deterministic image per patient; balanced finding-specific cohorts; not prevalence estimates',
        model_selection='BCE/Hill/APL for main review; BCE/PGL/DR additional; full11 quantitative audit retained',
        finding_selection='chosen from all-class dev error counts before embedding; both recovery and loss events observed',
        final_paper_cases_selected=False,interpretation='Exploratory; no effect-equivalence or causal claim from t-SNE/silhouette.'))
    print(json.dumps(counts,indent=2),flush=True)


def export(loss,gpu):
    os.environ['CUDA_VISIBLE_DEVICES']=gpu;os.environ['CXR_DISABLE_PRETRAINED']='1'
    import numpy as np
    import pandas as pd
    import torch
    import wandb
    import yaml
    from torch.utils.data import DataLoader
    from dataset.cxr_dataset import CxrDataset
    from dataset.transforms import get_transforms
    from model.cxr_model import CxrModel
    from scripts import run_basic_v7_completion as campaign, run_tuned_tests as evaluation
    from scripts.export_analysis_predictions import evaluation_args
    from scripts.run_nightly_seed42_tests import _gpu_free
    if not _gpu_free(gpu,1024):raise RuntimeError(f'GPU {gpu} is occupied; no feature job started')
    frozen=json.loads(campaign.CAMPAIGN_STATE.read_text())['frozen_winners'][loss]
    job=evaluation.discover_tuned_job(Path(frozen['source_state']),evaluation_root=campaign.EVALUATION_OUTPUT_ROOT,evaluation_split='test')
    assert job.seed==42 and job.evaluation_batch_size==20
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text());model_cfg=copy.deepcopy(cfg['model'])
    model_cfg['loss_type']=loss;model_cfg['loss_kwargs']=evaluation_args(job)[0]
    for key,value in job.parameters.items():
        if key.startswith('model.') and '.' not in key[6:]:model_cfg[key[6:]]=value
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    model=CxrModel.load_from_checkpoint(str(job.checkpoint),map_location='cpu',strict=True,**model_cfg).cuda().eval()
    assert model.backbone.head.decoder.duplicate_factor==1
    data_cfg=copy.deepcopy(cfg['data']['datamodule_cfg']);data_cfg['data_dir']=str(job.data_dir)
    if data_cfg.get('resized_cache_dir'):data_cfg['resized_cache_dir']=str((ROOT/data_cfg['resized_cache_dir']).resolve())
    _,transform=get_transforms(data_cfg['size'])
    dest=PRIVATE/'features'/loss;dest.mkdir(parents=True,exist_ok=True)
    with wandb.init(entity='hoonwin02-seoul-national-university-ofscience-and-technology',project='CXR-LT',
        mode='online',id=f'linked-features-s42-{loss}-{job.checkpoint_sha256[:10]}',resume='allow',
        name=f'linked-features__{loss}__seed42',group='cxrlt-v2__linked-visual-review',job_type='feature-export',
        dir=str(dest),save_code=False,config={'loss':loss,'seed':42,'batch_size':20,
            'checkpoint_sha256':job.checkpoint_sha256,'findings':list(FINDINGS),'loss_parameters':job.parameters,
            'feature':'class-specific MLDecoder preprojection query','raw_data_upload':False},
        settings=wandb.Settings(quiet=True,disable_git=True)) as run:
        for split in SPLITS:
            cm=json.loads((PRIVATE/f'{split}_cohort.json').read_text());path=dest/f'{split}.npz'
            if path.exists() and path.with_suffix('.json').exists():
                old=json.loads(path.with_suffix('.json').read_text())
                assert old['checkpoint_sha256']==job.checkpoint_sha256 and old['cohort_sha256']==cm['cohort_sha256']
                assert old['sha256']==digest(path)
                print(f'[REUSE] {loss} {split}',flush=True);continue
            assert cm['checkpoint_sha256'][loss]==job.checkpoint_sha256
            with np.load(PRIVATE/f'{split}_cohort.npz',allow_pickle=False) as z:c={k:z[k] for k in z.files}
            frame=pd.read_csv(ROOT/f'data/cxr-lt-2023/{split}.csv').iloc[c['indices']].reset_index(drop=True)
            np.testing.assert_array_equal(frame.dicom_id.astype(str).to_numpy(),c['dicom_id'])
            np.testing.assert_array_equal(frame[list(model.classes)].to_numpy(),c['labels'])
            loader=DataLoader(CxrDataset(data_cfg,frame,transform),batch_size=20,num_workers=4,pin_memory=True,shuffle=False)
            features=[];pooled=[];new_scores=[];buffer=[];started=time.time()
            def hook(module,args,output):
                assert output.shape[0]==26 and output.shape[2]==768
                buffer.append((output.transpose(0,1)[:,c['class_indices'],:].float().cpu().numpy(),output.mean(0).float().cpu().numpy()))
            handle=model.backbone.head.decoder.register_forward_hook(hook)
            with torch.inference_mode():
                for step,(images,labels) in enumerate(loader):
                    with torch.autocast('cuda',dtype=torch.bfloat16):logits=model.inference_logits(images.cuda(non_blocking=True))
                    assert len(buffer)==1
                    ft,pool=buffer.pop();features.append(ft);pooled.append(pool)
                    new_scores.append(torch.sigmoid(logits.float()).cpu().numpy())
                    if step%10==0:print(f'[FEATURE] {loss} {split} {min((step+1)*20,len(frame))}/{len(frame)} {time.time()-started:.1f}s',flush=True)
            handle.remove();features=np.concatenate(features);new_scores=np.concatenate(new_scores)
            reference=c['scores'][MODELS.index(loss)];thresholds=c['thresholds'][MODELS.index(loss)]
            assert features.shape==(len(frame),2,768) and np.isfinite(features).all()
            np.savez_compressed(path,class_features=features,pooled_features=np.concatenate(pooled),
                dicom_id=c['dicom_id'],new_scores=new_scores)
            audit=dict(status='completed',loss=loss,split=split,checkpoint_sha256=job.checkpoint_sha256,
                cohort_sha256=cm['cohort_sha256'],sha256=digest(path),images=len(frame),batch_size=20,
                new_vs_saved_score_max_abs=float(np.abs(new_scores-reference).max()),
                new_vs_saved_decisions_changed=int(((new_scores>=thresholds)!=(reference>=thresholds)).sum()),
                plotted_decisions='original full-split saved scores; new scores used for numerical audit only',wandb_url=run.url)
            write_json(path.with_suffix('.json'),audit)
            run.log({f'{split}/images':len(frame),f'{split}/score_replay_max_abs':audit['new_vs_saved_score_max_abs'],
                f'{split}/decision_replay_changes':audit['new_vs_saved_decisions_changed']})
            print(f'[DONE] {loss} {split}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','export'])
    parser.add_argument('--loss',choices=MODELS);parser.add_argument('--gpu',choices=['0','2','3'])
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:
        assert args.loss and args.gpu
        export(args.loss,args.gpu)


if __name__=='__main__':main()
