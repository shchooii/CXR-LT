"""Frozen natural-sample replay and actual-criterion logit diagnosis; no training."""
import argparse
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OLD=ROOT/'reports/ml4h_findings/analyses/mechanism_diagnosis_20260907'
OLD_PRIVATE=ROOT/'save/analysis_reports/mechanism_diagnosis_20260907'
OUT=ROOT/'reports/ml4h_findings/analyses/all_loss_diagnostic_20260907'
PRIVATE=ROOT/'save/analysis_reports/all_loss_diagnostic_20260907'
from scripts.mechanism_probe import sha,read,put
LOSSES=('bce','hill','focal','cb','db','asl','apl','ral','mfm','pgl','dr')


def prepare():
    import numpy as np
    import pandas as pd
    import torch
    from model.loss import get_loss
    OUT.mkdir(parents=True,exist_ok=True);PRIVATE.mkdir(parents=True,exist_ok=True)
    cfg=read(OLD/'probe_config.json')
    assert sha(OLD_PRIVATE/'sample.csv')==cfg['private_sample_sha256']
    assert sha(ROOT/'model/loss.py')==cfg['code_sha256']['model/loss.py']
    locked=OUT/'protocol.json'
    if not locked.exists():
        put(locked,dict(locked_at=datetime.now(timezone.utc).isoformat(),primary='seed42/batch20/11loss/26labels/9_11_6 unchanged',
            sample='exact previous5120 internal-train rows, original order and256batches of20; no resampling',
            probe_config_sha256=sha(OLD/'probe_config.json'),private_sample_sha256=cfg['private_sample_sha256'],
            alias_file_sha256=sha(OLD/'probe_sample_aliases.csv'),sample_label_sha256=cfg['sample_label_sha256'],
            common='11 actual objectives on BCE logits; BCE reference at those same logits',
            own='11 own states, own objective and BCE at same own logits; no11x11',
            gradient='detached float32 logits only; native scalar reduction; DR mean over26classes, all others20x26 mean',
            aggregation='class-equal mean primary; pooled separately; ratio of means vs mean class ratios separate',
            allocation='sum abs gradient in stratum / sum abs gradient across all5120x26 entries for this state/objective',
            opposite_sign='positive target: g>0; negative target: g<0; zero is neither direction',
            nonfinite='record and mark summaries NA; no zero replacement or discarded batches',
            zero_reference='ratio NA if denominator zero; share NA if total mass zero',
            missing_state='retain all requested own rows with NA/status, never pseudo-logits',
            reuse='cached BCE/APL logits and cached matching gradients; overlap checks not new independent observations',
            evaluation_join='stored primary per_class dev/test separately, no fitting',
            gpu='only idleGPU; additionalseed jobs have priority; stop own replay if another process appears',
            new_training=False,new_threshold_fitting=False,new_representative_selection=False))
    sample=pd.read_csv(OLD_PRIVATE/'sample.csv')
    labels=sample[cfg['classes']].to_numpy(dtype=np.float32)
    assert hashlib.sha256(labels.tobytes()).hexdigest()==cfg['sample_label_sha256']
    campaign=read(ROOT/'save/orchestration/training/basic-v7-completion/campaign.json')
    history=read(OLD/'winning_run_configs.json');jobs={};definitions={};audit=[]
    for loss in LOSSES:
        state=read(campaign['frozen_winners'][loss]['source_state'])
        cp=Path(state['best']['early_stopping_details']['best_checkpoint'])
        frozen=read(ROOT/f'reports/ml4h_findings/visualizations/01_threshold/six_policies/{loss}/audit.json')
        h=sha(cp);assert h==frozen['checkpoint_sha256']
        ck=torch.load(cp,map_location='cpu',weights_only=False,mmap=True)
        hp=ck['hyper_parameters'];resolved=hp['resolved_loss']
        assert resolved==history[loss]['resolved_loss']
        obj=get_loss(**{k:v for k,v in resolved.items() if k!='class'})
        assert obj.resolved_config==resolved
        native={k[len('criterion.'):]:v for k,v in ck['state_dict'].items() if k.startswith('criterion.')}
        for k,v in obj.state_dict().items():
            assert k in native and torch.equal(v,native[k]),(loss,k)
        obj.load_state_dict(native,strict=True)
        buffers={k:dict(shape=list(v.shape),sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest()) for k,v in native.items()}
        detach={'bce':'none','focal':'focal modifier differentiable','hill':'focal/hill modifier differentiable',
            'asl':'focal modifier no_grad','apl':'focal modifier no_grad; polynomial terms differentiable',
            'ral':'focal/polynomial/hill modifiers differentiable','mfm':'focal modifier no_grad; frequency class weight buffer',
            'cb':'static frequency class weight buffer','db':'frequency/bias buffers, differentiable focal modifier',
            'pgl':'class confidence no_grad; confidence-ratio clamp; differentiable focal modifier',
            'dr':'within-label batch logsumexp positive-negative ranking and negative robust term; no detach'}[loss]
        definitions[loss]=dict(resolved_loss=resolved,checkpoint_sha256=h,code_sha256=sha(ROOT/'model/loss.py'),
            native_reduction='class mean over26' if loss=='dr' else 'image-label mean over520',
            detach=detach,buffer_checks=buffers,
            probability_groups=[list(x) for x in obj._probability_groups] if loss=='pgl' else None)
        manifest=read(cp.parent.parent/'manifest.json')
        jobs[loss]=dict(checkpoint=str(cp),checkpoint_sha256=h,model_hparams=hp,data_dir=manifest['data_dir'])
        cache=OLD_PRIVATE/f'{loss}_logits.npz' if loss in ['bce','apl'] else PRIVATE/f'{loss}_logits.npz'
        exists=cache.exists()
        if loss in ['bce','apl']:
            assert exists and sha(cache)==read(OLD/f'replay_{loss}.json')['private_logits_sha256']
        audit.append(dict(loss=loss,checkpoint_sha256=h,resolved_config_matches_saved_history=True,
            criterion_buffers_match_checkpoint=True,existing_true_logits=exists,
            cache_sha256=sha(cache) if exists else None))
        del ck,obj
        print('PREPARED',loss,flush=True)
    put(PRIVATE/'jobs.json',jobs);put(OUT/'objective_definitions.json',definitions)
    put(OUT/'sample_and_checkpoint_audit.json',dict(sample_config_sha256=sha(OLD/'probe_config.json'),
        private_sample_sha256=cfg['private_sample_sha256'],alias_sha256=sha(OLD/'probe_sample_aliases.csv'),
        sample_label_sha256=cfg['sample_label_sha256'],images=5120,patients=cfg['unique_patients'],
        studies=cfg['unique_studies'],batches=256,batch_size=20,checkpoints=audit,
        transform='same deterministic evaluation resize1024/normalization',precision='bf16 forward, detached float32 logits',
        optimizer_steps=0,primary_scores_untouched=True))


def replay(gpu):
    memory=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
    if memory>1024:raise RuntimeError('GPU occupied; seed jobs take priority')
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu);os.environ['CXR_DISABLE_PRETRAINED']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from dataset.cxr_dataset import CxrDataset
    from dataset.transforms import get_transforms
    from model.cxr_model import CxrModel
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    cfg=read(OLD/'probe_config.json');jobs=read(PRIVATE/'jobs.json');base=yaml.safe_load((ROOT/'config.yaml').read_text())
    assert sha(OLD_PRIVATE/'sample.csv')==cfg['private_sample_sha256']
    for name,h in cfg['code_sha256'].items():assert sha(ROOT/name)==h,name
    sample=pd.read_csv(OLD_PRIVATE/'sample.csv')
    def check_priority():
        text=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        pids={int(x.strip()) for x in text.splitlines() if x.strip().isdigit()}
        if pids-{os.getpid()}:raise RuntimeError('Another GPU process appeared; stopping diagnostic for seed priority')
    for loss in LOSSES:
        if loss in ['bce','apl']:continue
        path=PRIVATE/f'{loss}_logits.npz';audit=OUT/f'replay_{loss}.json'
        if path.exists() and audit.exists():
            assert sha(path)==read(audit)['private_logits_sha256'];continue
        check_priority();torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        job=jobs[loss];assert sha(job['checkpoint'])==job['checkpoint_sha256']
        hp=job['model_hparams'];kwargs={k:v for k,v in hp.items() if k in inspect.signature(CxrModel.__init__).parameters}
        kwargs['classes']=cfg['classes']
        model=CxrModel.load_from_checkpoint(job['checkpoint'],map_location='cpu',strict=True,**kwargs).cuda().eval()
        assert all(p.grad is None for p in model.parameters())
        data=copy.deepcopy(base['data']['datamodule_cfg']);data['data_dir']=job['data_dir'];data['resized_cache_dir']=str(ROOT/'save/resized_cache')
        _,transform=get_transforms(data['size'])
        loader=DataLoader(CxrDataset(data,sample,transform),batch_size=20,num_workers=4,pin_memory=True,
            shuffle=False,generator=torch.Generator().manual_seed(42))
        values=[];targets=[];start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for step,(x,y) in enumerate(loader):
            if step%16==0:check_priority()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                z=model.inference_logits(x.cuda(non_blocking=True))
            values.append(z.float().cpu().numpy());targets.append(y.numpy())
            if step%64==0:print('REPLAY',loss,step+1,'/256',round(time.perf_counter()-start,1),'s',flush=True)
        z=np.concatenate(values);y=np.concatenate(targets)
        assert z.shape==(5120,26) and np.isfinite(z).all()
        assert np.array_equal(y,sample[cfg['classes']].to_numpy(dtype=np.float32))
        assert all(p.grad is None for p in model.parameters())
        np.savez_compressed(path,logits=z,labels=y)
        put(audit,dict(status='completed',checkpoint=loss,checkpoint_sha256=job['checkpoint_sha256'],
            private_logits_sha256=sha(path),probe_config_sha256=sha(OLD/'probe_config.json'),
            images=5120,batches=256,optimizer_steps=0,model_parameter_gradients_accumulated=False,
            true_pre_sigmoid_logits=True,model_mode='eval',forward_precision='bf16 autocast; float32 saved output',
            total_seconds=time.perf_counter()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,gpu=gpu))
        print('REPLAY COMPLETE',loss,flush=True);del model;torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','replay']);p.add_argument('--gpu',default='0');a=p.parse_args()
    prepare() if a.mode=='prepare' else replay(a.gpu)
