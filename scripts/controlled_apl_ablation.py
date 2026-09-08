"""Prepared 2x2 intervention. No training runs unless --mode train is explicit.

This is a new namespace with a shared serialized initialization, not a reuse of
the historical HPO BCE/APL training runs. Validation is ranking-only.
"""
import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader,Dataset

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.mechanism_probe import OUT,PRIVATE,sha,put,read
from scripts.summarize_mechanism_probe import objectives
from scripts.cxr_group_profiles import OVERVIEW_9_11_6,PROFILE
BASE=PRIVATE/'controlled_2x2'


@contextlib.contextmanager
def preserve_rng(include_cuda=True):
    py=random.getstate();npstate=np.random.get_state();cpu=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state_all() if include_cuda and torch.cuda.is_initialized() else None
    try:yield
    finally:
        random.setstate(py);np.random.set_state(npstate);torch.set_rng_state(cpu)
        if gpu is not None:torch.cuda.set_rng_state_all(gpu)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_initialized():torch.cuda.manual_seed_all(seed)


def item_seed(epoch,index):
    return int.from_bytes(hashlib.sha256(f'42:{epoch}:{index}'.encode()).digest()[:4],'little')


class FixedAugmentation(Dataset):
    def __init__(self,base,epoch):self.base=base;self.epoch=epoch
    def __len__(self):return len(self.base)
    def __getitem__(self,index):
        # albumentations 1.3.1 consumes Python/NumPy RNG; isolate every image.
        with preserve_rng(include_cuda=False):
            seed=item_seed(self.epoch,index)
            random.seed(seed);np.random.seed(seed);torch.random.default_generator.manual_seed(seed)
            return self.base[index]


def split():
    from dataset.cxr_datamodule import split_train_validation_by_group
    config=yaml.safe_load((ROOT/'config.yaml').read_text())
    df=pd.read_csv(ROOT/'data/cxr-lt-2023/train.csv');classes=config['model']['classes']
    tr,va=split_train_validation_by_group(df,classes,group_column='subject_id',val_split=.1,seed=42)
    assert len(tr)==238006 and len(set(tr.subject_id)&set(va.subject_id))==0
    return config,tr.reset_index(drop=True),va.reset_index(drop=True)


def setup():
    from model.cxr_model import CxrModel
    BASE.mkdir(parents=True,exist_ok=True);(OUT/'controlled_configs').mkdir(exist_ok=True)
    cfg,tr,va=split();frozen=read(OUT/'probe_config.json')['checkpoints']['apl']['resolved_loss']
    arms=objectives(frozen);modelcfg=copy.deepcopy(cfg['model'])
    modelcfg.update(loss_type='bce',loss_kwargs={},total_steps=math.ceil(len(tr)/20)*10,tune_thresholds=False)
    initial=BASE/'initial_state.pt'
    if not initial.exists():
        jobs=read(PRIVATE/'jobs.json');m=read(Path(jobs['bce']['checkpoint']).parent.parent/'manifest.json')
        os.environ['CXR_BACKBONE_CHECKPOINT']=m['backbone']['path'];os.environ['CXR_DISABLE_PRETRAINED']='0'
        assert sha(Path(m['backbone']['path']))==m['backbone']['sha256']
        with preserve_rng():
            seed_all(42);model=CxrModel(**modelcfg)
            torch.save({'state_dict':model.state_dict(),'model_config':modelcfg},initial)
        del model
    initial_hash=sha(initial)
    common=dict(namespace='posthoc_apl_2x2_seed42_10ep',seed=42,epochs=10,batch_size=20,accumulate_grad_batches=1,
        initial_state_sha256=initial_hash,group_profile=PROFILE,train_images=len(tr),val_images=len(va),
        train_csv_sha256=sha(ROOT/'data/cxr-lt-2023/train.csv'),model_config=modelcfg,
        optimizer=dict(name='AdamW',lr=3e-5,weight_decay=1e-4,betas=[.9,.999],eps=1e-8),
        scheduler=dict(name='cosine_with_warmup',steps=math.ceil(len(tr)/20)*10,warmup_steps=round(math.ceil(len(tr)/20)*10*.03)),
        precision='bf16-mixed',early_stopping=False,hpo=False,workers=4,drop_last=False,
        training_order='torch.randperm(N,generator.manual_seed(42+epoch)); same every arm',
        augmentation_rng='per-item SHA256(42:epoch:row) Python/NumPy/Torch seed; preserved caller RNG',
        dropout_rng='seed42 at arm start; training global RNG restored after all validation',
        primary_endpoint='last epoch internal-val AP by class and 9/11/6 group',
        secondary_endpoint='strict > All-best checkpoint; no Tail-best endpoint switching',
        dev_test='not run by this script; later after all4 arms, post-hoc supplemental evaluation',
        f1='not computed; if later requested each arm/checkpoint must fit the existing grid and six policies on internal validation first',
        contrasts={'polynomial':'((Y10-Y00)+(Y11-Y01))/2','asymmetric_bundle':'((Y01-Y00)+(Y11-Y10))/2','interaction':'Y11-Y10-Y01+Y00'})
    for arm in arms:
        doc=dict(common,arm=arm,objective=read(OUT/'objective_definitions.json')[arm])
        (OUT/'controlled_configs'/f'{arm}.yaml').write_text(yaml.safe_dump(doc,sort_keys=False))
    put(OUT/'controlled_initialization.json',dict(status='initialized only; training not started',initial_state_sha256=initial_hash,
        bytes=initial.stat().st_size,identical_source_for_all_arms=True,training_images=len(tr),validation_images=len(va),
        patient_overlap=0,train_label_sha256=hashlib.sha256(tr[cfg['model']['classes']].to_numpy(dtype=np.float32).tobytes()).hexdigest(),
        validation_label_sha256=hashlib.sha256(va[cfg['model']['classes']].to_numpy(dtype=np.float32).tobytes()).hexdigest(),
        model_parameters=None,private_weight_file_excluded_from_packet=True))
    validate()


def validate():
    configs=[yaml.safe_load(p.read_text()) for p in sorted((OUT/'controlled_configs').glob('*.yaml'))]
    assert len(configs)==4
    reference={k:v for k,v in configs[0].items() if k not in ['arm','objective']}
    assert all({k:v for k,v in c.items() if k not in ['arm','objective']}==reference for c in configs)
    assert sha(BASE/'initial_state.pt')==reference['initial_state_sha256']
    seed_all(42);before=torch.get_rng_state().clone()
    with preserve_rng():
        random.random();np.random.random(100);torch.rand(100)
    assert torch.equal(before,torch.get_rng_state())
    streams=[]
    for _ in configs:
        seed_all(42);x=torch.ones(10)
        first=torch.nn.functional.dropout(x,p=.5,training=True)
        with preserve_rng():torch.rand(123);np.random.rand(5);random.random()
        second=torch.nn.functional.dropout(x,p=.5,training=True)
        streams.append(torch.cat([first,second]))
    assert all(torch.equal(streams[0],s) for s in streams)
    orders=[torch.randperm(reference['train_images'],generator=torch.Generator().manual_seed(42)).numpy() for _ in configs]
    assert all(np.array_equal(orders[0],o) for o in orders)
    put(OUT/'controlled_validation.json',dict(status='configuration and synthetic RNG checks passed',training_steps_executed=0,
        all_arm_common_config_identical=True,initial_bytes_hash_verified=True,isolated_validation_rng=True,
        dropout_stream_equal_in_synthetic_check=True,epoch0_order_equal=True,
        epoch0_order_sha256=hashlib.sha256(orders[0].tobytes()).hexdigest(),
        limitation='No full training, training-memory benchmark or end-to-end epoch has been executed.'))
    print('CONTROLLED READY: 4 configs, shared initialization, data/RNG checks; zero training steps',flush=True)


def evaluate(model,loader,classes):
    from sklearn.metrics import average_precision_score
    with preserve_rng():
        model.eval();scores=[];ys=[]
        with torch.inference_mode():
            for x,y in loader:
                with torch.autocast('cuda',dtype=torch.bfloat16):z=model.inference_logits(x.cuda(non_blocking=True))
                scores.append(z.float().sigmoid().cpu().numpy());ys.append(y.numpy())
        p=np.concatenate(scores);y=np.concatenate(ys)
        ap=np.asarray([average_precision_score(y[:,i],p[:,i]) if y[:,i].sum() else np.nan for i in range(26)])
        result={'all':float(np.nanmean(ap)),**{g:float(np.nanmean(ap[list(ix)])) for g,ix in OVERVIEW_9_11_6.items()},
                'class_ap':dict(zip(classes,ap.tolist()))}
        model.train()
    return result


def train(arm,gpu):
    # Deliberately not called during preparation. Requires a future explicit run.
    import subprocess
    used=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
    if used>1024:raise RuntimeError('GPU is occupied; existing work is never preempted')
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu);os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['CXR_DISABLE_PRETRAINED']='1'
    from dataset.cxr_dataset import CxrDataset
    from dataset.transforms import get_transforms
    from model.cxr_model import CxrModel
    from transformers import get_cosine_schedule_with_warmup
    validate();c=yaml.safe_load((OUT/'controlled_configs'/f'{arm}.yaml').read_text())
    assert c['epochs']==10 and c['batch_size']==20
    dest=BASE/arm
    if dest.exists():raise RuntimeError('Arm namespace exists; no automatic overwrite/resume')
    dest.mkdir();cfg,tr,va=split();dc=copy.deepcopy(cfg['data']['datamodule_cfg'])
    dc['data_dir']=os.environ['CXR_DATA_DIR'];dc['resized_cache_dir']=str(ROOT/'save/resized_cache')
    train_tf,val_tf=get_transforms(1024);trainset=CxrDataset(dc,tr,train_tf);valset=CxrDataset(dc,va,val_tf)
    assert sha(ROOT/'data/cxr-lt-2023/train.csv')==c['train_csv_sha256']
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    initial=torch.load(BASE/'initial_state.pt',map_location='cpu',weights_only=False)
    model=CxrModel(**initial['model_config']);model.load_state_dict(initial['state_dict'],strict=True)
    model.criterion=objectives(read(OUT/'probe_config.json')['checkpoints']['apl']['resolved_loss'])[arm]
    model.cuda();seed_all(42)
    opt=torch.optim.AdamW(model.parameters(),lr=c['optimizer']['lr'],weight_decay=c['optimizer']['weight_decay'],
                         betas=tuple(c['optimizer']['betas']),eps=c['optimizer']['eps'])
    schedule=get_cosine_schedule_with_warmup(opt,c['scheduler']['warmup_steps'],c['scheduler']['steps'])
    best=-float('inf');rows=[];order_hashes=[]
    for epoch in range(10):
        order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(42+epoch)).tolist()
        order_hashes.append(hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest())
        loader=DataLoader(FixedAugmentation(trainset,epoch),batch_size=20,sampler=order,num_workers=4,pin_memory=True,
                          generator=torch.Generator().manual_seed(10042+epoch))
        model.train()
        for x,y in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=model.inference_logits(x.cuda(non_blocking=True))
            value=model.criterion(z.float(),y.cuda(non_blocking=True).float())
            if not torch.isfinite(value):raise RuntimeError('Nonfinite arm loss; no substitution')
            value.backward();opt.step();schedule.step()
        val_loader=DataLoader(valset,batch_size=20,shuffle=False,num_workers=4,pin_memory=True,
                              generator=torch.Generator().manual_seed(20042))
        result=evaluate(model,val_loader,cfg['model']['classes']);rows.append(dict(epoch=epoch,**result))
        snapshot=dict(state_dict=model.state_dict(),arm=arm,epoch=epoch,metrics=result,
                      initial_state_sha256=c['initial_state_sha256'],config_sha256=sha(OUT/'controlled_configs'/f'{arm}.yaml'))
        torch.save(snapshot,dest/'last.pt')
        if result['all']>best:
            best=result['all'];torch.save(snapshot,dest/'all_best.pt')
        put(dest/'history.json',rows);put(dest/'training_order_hashes.json',order_hashes)
    put(dest/'completed.json',dict(status='completed',epochs=10,primary_endpoint=rows[-1],best_all_map=best,
                                  initial_state_sha256=c['initial_state_sha256']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['prepare','validate','train'],default='validate')
    p.add_argument('--arm',choices=['bce','polynomial_only','asymmetric_only','full_apl']);p.add_argument('--gpu',default='0');a=p.parse_args()
    if a.mode=='prepare':setup()
    elif a.mode=='validate':validate()
    else:
        if not a.arm:p.error('--arm is required for training')
        train(a.arm,a.gpu)
