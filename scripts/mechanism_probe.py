"""Post-hoc fixed-sample logit-gradient probe; never updates a model."""
import argparse
import copy
import hashlib
import inspect
import json
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'reports/ml4h_findings/analyses/mechanism_diagnosis_20260907'
PRIVATE = ROOT / 'save/analysis_reports/mechanism_diagnosis_20260907'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def read(path):
    return json.loads(Path(path).read_text())


def prepare():
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from dataset.cxr_datamodule import split_train_validation_by_group
    from scripts.cxr_group_profiles import OVERVIEW_9_11_6, PROFILE
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    registry = dict(created_utc=datetime.now(timezone.utc).isoformat(), posthoc=True,
        primary='seed42/batch20/11 losses/26 labels; frozen internal-val selection unchanged',
        group_profile=PROFILE, representative='APL is frozen L3 representative; BCE/APL is a post-hoc explanatory comparison, not an all-loss best/worst pair',
        history=dict(losses='all11 frozen winning HPO runs', epoch_set='all recorded validation epochs within the winning run only',
                     missing='NA; no interpolation; old group metrics retain legacy identity',
                     selection='strict greater-than; first exact tied maximum in epoch order, matching callback and top-1 checkpoint rule',
                     dev='only if saved predictions of both exact checkpoints exist; ranking only; no new inference'),
        hypotheses=[
            dict(id='H1', question='Does observed internal-val Tail AP rise then fall?', endpoint='first, maximum and last available 9/11/6 Tail AP; full curve'),
            dict(id='H2', question='Does All-best differ from Tail-best within the same winning HPO run?', endpoint='epoch difference and All/Head/Medium/Tail AP at both epochs', limitation='selection sensitivity, not generalization'),
            dict(id='H3', question='How does the frozen APL objective change positive/negative local logit gradients?', endpoint='all26 class sign/support/mean and total abs-gradient; both checkpoint logit states; all four objectives', limitation='not backbone gradients, optimizer updates, gradient conflicts or historical training causation')],
        replay=dict(seed=42, sampling='np.random.RandomState(42).choice(internal_train_rows,5120,replace=False); retain chosen order; no prediction-dependent selection',
                    images=5120, physical_batch_size=20, batches_per_checkpoint=256, checkpoints=['bce','apl'],
                    pilot='first batch counted within each 256, never an extra batch', device_preference='GPU0 only if idle; no seed jobs touched',
                    transform='existing deterministic evaluation resize1024 and normalization', model_mode='eval', forward='bf16 autocast; true pre-sigmoid logits stored as float32',
                    backward='float32 actual model/loss.py autograd; B*C mean; no optimizer step', unsupported_positive='NA, no resampling'),
        controlled_training=dict(status='prepare only; not launched', epochs=10, arms=['bce','polynomial_only','asymmetric_only','full_apl'],
            primary_endpoint='last epoch internal-val class AP and All/Head/Medium/Tail mAP', secondary='internal-val All-best selection sensitivity',
            contrasts={'polynomial': '((Y10-Y00)+(Y11-Y01))/2', 'asymmetric_bundle': '((Y01-Y00)+(Y11-Y10))/2', 'interaction': 'Y11-Y10-Y01+Y00'},
            no_early_stopping=True, no_hpo=True, dev_test='later, only after all arms; already-seen test is posthoc, not confirmatory'))
    # Lock before loading epoch results or computing probe outcomes.
    reg = OUT/'hypothesis_registry.json'
    if reg.exists():
        assert read(reg)['replay'] == registry['replay']
    else:
        put(reg, registry)
    campaign=read(ROOT/'save/orchestration/training/basic-v7-completion/campaign.json')
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text())
    jobs={}; public={}
    for loss in ['bce','apl']:
        w=campaign['frozen_winners'][loss];s=read(w['source_state'])
        cp=Path(s['best']['early_stopping_details']['best_checkpoint']);manifest=read(cp.parent.parent/'manifest.json')
        ck=torch.load(cp,map_location='cpu',weights_only=False,mmap=True)
        hp=ck['hyper_parameters'];resolved=hp['resolved_loss']
        jobs[loss]=dict(checkpoint=str(cp),data_dir=manifest['data_dir'],model_hparams=hp,
                        checkpoint_sha256=sha(cp),manifest_sha256=sha(cp.parent.parent/'manifest.json'))
        public[loss]=dict(checkpoint_sha256=jobs[loss]['checkpoint_sha256'],manifest_sha256=jobs[loss]['manifest_sha256'],
                          resolved_loss=resolved,checkpoint_epoch=int(ck['epoch']),global_step=int(ck['global_step']))
        del ck
    frozen=public['apl']['resolved_loss']
    put(PRIVATE/'jobs.json',jobs)
    frame=pd.read_csv(ROOT/'data/cxr-lt-2023/train.csv')
    classes=cfg['model']['classes'];train,val=split_train_validation_by_group(frame,classes,group_column='subject_id',val_split=.1,seed=42)
    assert len(train)==238006 and set(train.subject_id).isdisjoint(val.subject_id)
    chosen=np.random.RandomState(42).choice(len(train),5120,replace=False)
    sample=train.iloc[chosen].reset_index(drop=True)
    p=PRIVATE/'sample.csv'
    if p.exists():
        old=pd.read_csv(p);np.testing.assert_array_equal(old.dicom_id.to_numpy(),sample.dicom_id.to_numpy())
    else:sample.to_csv(p,index=False)
    # Separate public random aliases from the private image IDs and paths.
    alias_path=OUT/'probe_sample_aliases.csv'
    if not alias_path.exists():
        maps={k:{} for k in ['image','patient','study']};rows=[]
        def alias(k,v):
            if v not in maps[k]:maps[k][v]=k[0].upper()+'-'+secrets.token_hex(8)
            return maps[k][v]
        for i,r in sample.iterrows():
            rows.append(dict(row=i,batch=i//20,anonymous_image_key=alias('image',r.dicom_id),
                anonymous_patient_key=alias('patient',int(r.subject_id)),anonymous_study_key=alias('study',int(r.study_id))))
        pd.DataFrame(rows).to_csv(alias_path,index=False)
    supports=[]
    for c,name in enumerate(classes):
        group=next(g for g,idx in OVERVIEW_9_11_6.items() if c in idx)
        n=int(sample[name].sum());supports.append(dict(class_index=c,finding=name,group=group,positive=n,negative=5120-n))
    pd.DataFrame(supports).to_csv(OUT/'probe_support.csv',index=False)
    put(OUT/'probe_config.json',dict(registry_sha256=sha(reg),group_profile=PROFILE,seed=42,images=5120,
        unique_patients=int(sample.subject_id.nunique()),unique_studies=int(sample.study_id.nunique()),batches=256,batch_size=20,classes=classes,
        checkpoints=public,private_sample_sha256=sha(p),training_csv_sha256=sha(ROOT/'data/cxr-lt-2023/train.csv'),
        sample_label_sha256=hashlib.sha256(sample[classes].to_numpy(dtype=np.float32).tobytes()).hexdigest(),
        code_sha256={x:sha(ROOT/x) for x in ['model/loss.py','model/cxr_model.py','model/layers.py','dataset/cxr_datamodule.py','dataset/cxr_dataset.py','dataset/transforms.py']},
        reduction='mean over 20*26; export raw g and 520*g',objective_comparisons='same logits/4 objectives; same objective/2 checkpoints',
        historical_fullsplit_scores='not used or overwritten; this is new small inference'))
    print(json.dumps(dict(status='locked and sampled',patients=int(sample.subject_id.nunique()),apl_resolved=frozen)),flush=True)


def replay(gpu):
    import subprocess
    query=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
    if int(query.strip())>1024:raise RuntimeError('Requested GPU occupied; no replay started')
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu);os.environ['CXR_DISABLE_PRETRAINED']='1'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from dataset.cxr_dataset import CxrDataset
    from dataset.transforms import get_transforms
    from model.cxr_model import CxrModel
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text());protocol=read(OUT/'probe_config.json');jobs=read(PRIVATE/'jobs.json')
    sample=pd.read_csv(PRIVATE/'sample.csv');assert sha(PRIVATE/'sample.csv')==protocol['private_sample_sha256']
    runtime=[]
    for loss in ['bce','apl']:
        dest=PRIVATE/f'{loss}_logits.npz';rpath=OUT/f'replay_{loss}.json'
        if dest.exists() and rpath.exists():
            prior=read(rpath);assert sha(dest)==prior['private_logits_sha256'];runtime.append(prior);continue
        job=jobs[loss];assert sha(job['checkpoint'])==job['checkpoint_sha256']
        hp=job['model_hparams'];kwargs={k:v for k,v in hp.items() if k in inspect.signature(CxrModel.__init__).parameters}
        kwargs['classes']=protocol['classes']
        model=CxrModel.load_from_checkpoint(job['checkpoint'],map_location='cpu',strict=True,**kwargs).cuda().eval()
        data=copy.deepcopy(cfg['data']['datamodule_cfg']);data['data_dir']=job['data_dir'];data['resized_cache_dir']=str(ROOT/'save/resized_cache')
        _,transform=get_transforms(data['size'])
        loader=DataLoader(CxrDataset(data,sample,transform),batch_size=20,num_workers=4,pin_memory=True,shuffle=False,
                          generator=torch.Generator().manual_seed(42))
        values=[];targets=[];times=[];torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
        for step,(x,y) in enumerate(loader):
            before=time.perf_counter()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model.inference_logits(x.cuda(non_blocking=True))
            z=logits.float().cpu().numpy();torch.cuda.synchronize();times.append(time.perf_counter()-before)
            assert z.shape==(20,26) and np.isfinite(z).all();values.append(z);targets.append(y.numpy())
            if step==0:
                put(OUT/f'pilot_{loss}.json',dict(batch_images=20,first_batch_forward_seconds=times[0],
                    elapsed_including_first_load=time.perf_counter()-started,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    maximum_batches=256,included_in_full_replay=True,gpu=gpu))
                print(f'PILOT {loss}: {times[0]:.3f}s, peak {torch.cuda.max_memory_allocated()/2**30:.2f}GiB',flush=True)
            if step%32==0:print(f'REPLAY {loss} {step+1}/256 {time.perf_counter()-started:.1f}s',flush=True)
        z=np.concatenate(values);y=np.concatenate(targets);assert z.shape==(5120,26)
        np.testing.assert_array_equal(y,sample[protocol['classes']].to_numpy(dtype=np.float32))
        np.savez_compressed(dest,logits=z,labels=y)
        record=dict(status='completed',checkpoint=loss,checkpoint_sha256=job['checkpoint_sha256'],
            private_logits_sha256=sha(dest),probe_config_sha256=sha(OUT/'probe_config.json'),images=5120,batches=256,
            optimizer_steps=0,true_pre_sigmoid_logits=True,model_mode='eval',forward_precision='bf16 autocast, float32 output',
            loss_gradient_precision='float32',total_seconds=time.perf_counter()-started,
            median_forward_batch_seconds=float(np.median(times)),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,gpu=gpu,torch_version=torch.__version__)
        put(rpath,record);runtime.append(record)
        del model;torch.cuda.empty_cache()
    put(OUT/'replay_runtime.json',runtime)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','replay']);p.add_argument('--gpu',default='0');a=p.parse_args()
    prepare() if a.mode=='prepare' else replay(a.gpu)
