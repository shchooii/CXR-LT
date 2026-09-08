"""New user-approved actual-Tail Lung Lesion cohort; old A/B are not reused."""
import os,argparse,copy,time,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import scripts.linked_visual_analysis as core
MODELS=('bce','apl');FINDINGS=('Lung Lesion',);SPLITS=('development','test')
PRIVATE=ROOT/'save/analysis_reports/overview-tail-lung-lesion-seed42'
PUBLIC=ROOT/'reports/ml4h_findings/analyses/overview_group_revision_20260906/tail_cases'
digest=core.digest;write_json=core.write_json

def prepare():
 import numpy as np,pandas as pd
 PRIVATE.mkdir(parents=True,exist_ok=True);PUBLIC.mkdir(parents=True,exist_ok=True)
 candidate=pd.read_csv(ROOT/'reports/ml4h_findings/analyses/overview_group_revision_20260906/paired/class_transitions.csv')
 candidate=candidate[(candidate.split=='development')&(candidate.loss=='apl')&(candidate.policy=='per_class')&(candidate.group=='tail')].copy()
 candidate['eligible_pattern']=(candidate.delta_ap<0)&(candidate.delta_f1>0)
 selected=candidate[candidate.eligible_pattern].sort_values(['positive_support','class_index'],ascending=[False,True]).iloc[0]
 assert selected.finding=='Lung Lesion'
 candidate[['finding','positive_support','delta_ap','delta_f1','fn_to_tp','tp_to_fn','eligible_pattern']].to_csv(PUBLIC/'dev_finding_selection_all6.csv',index=False)
 write_json(PUBLIC/'selection_protocol.json',dict(finding='Lung Lesion',group='tail',group_profile='overview_train_prevalence_9_11_6',models=MODELS,selection_rule='among overview Tail6 with dev APL-minus-BCE AP<0 and per-label F1>0, choose greatest dev positive image support; tie class index',selected_before_new_embeddings=True,post_hoc=True,user_approved=True,case_aliases={'A':'dataset positive: BCE FN -> APL TP','B':'dataset positive: BCE TP -> APL FN'},alias_version='overview_lung_lesion_v1; replaces former Effusion/Thickening A/B only in active delivery',cohort_rule='full-split A then B selected by event and hash42:dicom with distinct patients, then include anchors in patient-distinct balanced max200+/200- cohort; not natural prevalence; dev/test independently',sampling_revision_reason='initial patient-first cohort had no development recovered anchor despite15 full-split recoveries; no feature/tSNE result was inspected; this revised rule reported before extraction',threshold='raw stored full-split fixed internal-validation per-label; replay scores never replace them',preprocessing='same1024 square evaluation inputs',no_new_training=True,only_new_features='BCE/APL single label, development/test'))
 counts=[]
 for split in SPLITS:
  b,meta,a=core.bundle('bce',split);cidx=b['class_names'].tolist().index('Lung Lesion');order=sorted(range(len(b['labels'])),key=lambda i:hashlib.sha256(('42:'+str(b['dicom_id'][i])).encode()).hexdigest());seen=set();reps=[]
  for i in order:
   s=int(b['subject_id'][i])
   if s not in seen:seen.add(s);reps.append(i)
  other,om,oa=core.bundle('apl',split)
  for key in ['dicom_id','subject_id','labels','class_names']:np.testing.assert_array_equal(other[key],b[key])
  cy=b['labels'][:,cidx].astype(bool);bp=b['scores'][:,cidx]>=np.float32(a['thresholds']['per_class'][cidx]);ap=other['scores'][:,cidx]>=np.float32(oa['thresholds']['per_class'][cidx])
  events={'A':cy&~bp&ap,'B':cy&bp&~ap};anchors=[];used=set();event_counts={}
  for alias,mask in events.items():
   event_counts[alias]=int(mask.sum());idx=next((i for i in order if mask[i] and int(b['subject_id'][i]) not in used),None)
   if idx is None:raise RuntimeError(f'{split}: no full-split {alias}')
   used.add(int(b['subject_id'][idx]));anchors.append((alias,idx))
  remaining=[i for i in reps if int(b['subject_id'][i]) not in used]
  pos=[i for i in remaining if b['labels'][i,cidx]==1];neg=[i for i in remaining if b['labels'][i,cidx]==0];n=min(200,len(pos)+2,len(neg));chosen=set([i for _,i in anchors]+pos[:n-2]+neg[:n]);indices=np.asarray([i for i in order if i in chosen]);assert len(set(b['subject_id'][indices]))==len(indices)
  scores=np.asarray([b['scores'][indices],other['scores'][indices]]);thresholds=np.asarray([a['thresholds']['per_class'],oa['thresholds']['per_class']],dtype=np.float32);hashes={'bce':a['checkpoint_sha256'],'apl':oa['checkpoint_sha256']}
  cases=[]
  for alias,idx in anchors:cases.append(dict(alias=('DEV' if split=='development' else 'TEST')+'-'+alias,row=int(np.flatnonzero(indices==idx)[0]),event='recovered' if alias=='A' else 'lost',full_split_eligible_count=event_counts[alias]))
  path=PRIVATE/f'{split}_cohort.npz';np.savez_compressed(path,indices=indices,masks=np.ones((1,len(indices)),dtype=bool),labels=b['labels'][indices],scores=scores,thresholds=thresholds,class_indices=np.asarray([cidx]),class_names=b['class_names'],dicom_id=b['dicom_id'][indices],subject_id=b['subject_id'][indices],image_path=b['image_path'][indices])
  write_json(path.with_suffix('.json'),dict(split=split,seed=42,models=MODELS,findings=FINDINGS,checkpoint_sha256=hashes,cohort_sha256=digest(path),data_dir=meta['data_dir'],cases=cases,images=len(indices),positives=n,negatives=n))
  counts.append(dict(split=split,images=len(indices),positives=n,negatives=n,case_A_candidates=cases[0]['full_split_eligible_count'],case_B_candidates=cases[1]['full_split_eligible_count']))
 write_json(PUBLIC/'cohort_counts.json',counts);print(json.dumps(counts,indent=2),flush=True)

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
        mode='online',id=f'overview-tail-features-s42-{loss}-{job.checkpoint_sha256[:10]}',resume='allow',
        name=f'overview-tail-features__{loss}__seed42',group='cxrlt-v2__overview-tail-lung-lesion',job_type='feature-export',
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
            assert features.shape==(len(frame),1,768) and np.isfinite(features).all()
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


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','export']);p.add_argument('--loss',choices=MODELS);p.add_argument('--gpu',choices=['2','3']);a=p.parse_args()
 if a.stage=='prepare':prepare()
 else:export(a.loss,a.gpu)
