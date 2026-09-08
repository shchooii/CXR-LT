"""Actual float32 autograd at saved true replay logits, with stop-gradient intact."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.mechanism_probe import OUT,PRIVATE,read,put,sha
from scripts.cxr_group_profiles import OVERVIEW_9_11_6,PROFILE
from model.loss import BinaryCrossEntropyLoss,AsymmetricPolynomialLoss


def objectives(config):
    kw={k:v for k,v in config.items() if k not in ['type','class']}
    expected=dict(gamma_neg=4.,gamma_pos=0.,clip=.05,eps=1e-8,epsilon_pos=1.,epsilon_neg=0.,epsilon_pos_pow=-2.5,reduction='mean')
    assert kw==expected, 'Frozen APL differs from specified snapshot; do not silently align it.'
    poly=dict(kw,gamma_pos=0.,gamma_neg=0.,clip=0.)
    asym=dict(kw,epsilon_pos=0.,epsilon_pos_pow=0.,epsilon_neg=0.)
    return {'bce':BinaryCrossEntropyLoss(), 'polynomial_only':AsymmetricPolynomialLoss(**poly),
            'asymmetric_only':AsymmetricPolynomialLoss(**asym),'full_apl':AsymmetricPolynomialLoss(**kw)}


def grad(obj,z,y):
    z=z.detach().float().requires_grad_(True)
    value=obj(z,y.float());g,=torch.autograd.grad(value,z)
    return float(value.detach()),g.detach()


def main():
    torch.set_num_threads(2)
    cfg=read(OUT/'probe_config.json');objs=objectives(cfg['checkpoints']['apl']['resolved_loss'])
    rows=[];group_rows=[];validation=[];forwards=[]
    # Synthetic checks inspect actual backward, not scalar finite differences.
    p=torch.linspace(.0001,.9999,260).reshape(20,13).repeat(1,2)
    y=torch.cat([torch.ones(20,13),torch.zeros(20,13)],dim=1)
    z=torch.logit(p);_,gb=grad(objs['bce'],z,y);_,ga=grad(objs['full_apl'],z,y)
    pp=torch.sigmoid(z);ratio=torch.where(y.bool(),(1-pp)*(1+2.5*pp),torch.where(pp<=.05,0.,((1-pp)/(1-pp+.05))*(pp-.05)**4))
    err=(ga-gb*ratio).abs().max().item();assert err<1e-7
    validation.append(dict(check='synthetic_actual_backward_vs_detach_aware_formula',max_abs_raw_gradient_error=err,passed=True))
    zero=AsymmetricPolynomialLoss(gamma_neg=0,gamma_pos=0,clip=0,epsilon_pos=0,epsilon_pos_pow=0,epsilon_neg=0)
    vb,gb=grad(objs['bce'],z,y);vz,gz=grad(zero,z,y)
    assert abs(vb-vz)<1e-5 and torch.allclose(gb,gz,atol=1e-7,rtol=1e-5)
    validation.append(dict(check='zero_components_APL_vs_actual_BCE_away_from_clamps',forward_error=abs(vb-vz),max_abs_raw_gradient_error=float((gb-gz).abs().max()),passed=True))
    for state in ['bce','apl']:
        audit=read(OUT/f'replay_{state}.json');path=PRIVATE/f'{state}_logits.npz';assert sha(path)==audit['private_logits_sha256']
        with np.load(path,allow_pickle=False) as data:z=torch.from_numpy(data['logits']);y=torch.from_numpy(data['labels'])
        assert z.shape==(5120,26) and y.shape==z.shape and np.isfinite(z.numpy()).all()
        results={}
        for name,obj in objs.items():
            gs=[];fs=[]
            for start in range(0,5120,20):
                f,g=grad(obj,z[start:start+20],y[start:start+20]);gs.append(g);fs.append(f)
            g=torch.cat(gs).numpy().astype(np.float64);assert np.isfinite(g).all();results[name]=g
            total=float(np.abs(g).sum())
            forwards.append(dict(logit_checkpoint=state,objective=name,mean_batch_scalar_loss=float(np.mean(fs)),
                                 comparison='forward audit only; not a cross-loss convergence metric'))
            for ci,finding in enumerate(cfg['classes']):
                group=next(k for k,ids in OVERVIEW_9_11_6.items() if ci in ids)
                for sign in ['positive','negative']:
                    mask=y[:,ci].numpy()==(1 if sign=='positive' else 0);v=g[mask,ci];n=len(v)
                    rows.append(dict(logit_checkpoint=state,objective=name,class_index=ci,finding=finding,group=group,label_sign=sign,
                        support=n,mean_abs_g=float(np.abs(v).mean()) if n else np.nan,sum_abs_g=float(np.abs(v).sum()),
                        mean_abs_scaled_g=float(np.abs(v).mean()*520) if n else np.nan,sum_abs_scaled_g=float(np.abs(v).sum()*520),
                        zero_gradient_ratio=float((v==0).mean()) if n else np.nan,negative_gradient_ratio=float((v<0).mean()) if n else np.nan,
                        positive_gradient_ratio=float((v>0).mean()) if n else np.nan,
                        whole_objective_mass_fraction=float(np.abs(v).sum()/total) if total else np.nan,
                        group_profile=PROFILE,reduction_elements=520))
            current=pd.DataFrame([r for r in rows if r['logit_checkpoint']==state and r['objective']==name])
            for group,ids in {'all':tuple(range(26)),**OVERVIEW_9_11_6}.items():
                for sign in ['positive','negative']:
                    q=current[(current.class_index.isin(ids))&(current.label_sign==sign)]
                    support=int(q.support.sum());pooled=float(q.sum_abs_g.sum())
                    group_rows.append(dict(logit_checkpoint=state,objective=name,group=group,label_sign=sign,
                        classes=len(q),supported_classes=int((q.support>0).sum()),support=support,
                        class_mean_abs_g=float(q.mean_abs_g.mean()) if (q.support>0).any() else np.nan,
                        class_mean_abs_scaled_g=float(q.mean_abs_scaled_g.mean()) if (q.support>0).any() else np.nan,
                        pooled_sum_abs_g=pooled,pooled_sum_abs_scaled_g=pooled*520,
                        pooled_mean_abs_g=pooled/support if support else np.nan,
                        class_mean_zero_gradient_ratio=float(q.zero_gradient_ratio.mean()) if support else np.nan,
                        pooled_zero_gradient_ratio=float((q.zero_gradient_ratio*q.support).sum()/support) if support else np.nan,
                        whole_objective_mass_fraction=pooled/total if total else np.nan,group_profile=PROFILE))
        pp=torch.sigmoid(z).numpy();yy=y.numpy().astype(bool)
        ratio=np.where(yy,(1-pp)*(1+2.5*pp),np.where(pp<=.05,0.,((1-pp)/(1-pp+.05))*np.maximum(pp-.05,0)**4))
        valid=(pp>1e-8)&(pp<1-1e-7)&(np.abs(pp-.05)>1e-7)
        diff=np.abs(results['full_apl']-results['bce']*ratio)
        error=float(diff[valid].max());assert error<1e-7
        validation.append(dict(check=f'{state}_actual_replay_backward_vs_formula',max_abs_raw_gradient_error=error,
                               entries=int(valid.sum()),excluded_clamp_boundary_entries=int((~valid).sum()),passed=True))
        np.savez_compressed(PRIVATE/f'{state}_gradients.npz',**results)
    pd.DataFrame(rows).to_csv(OUT/'probe_class_gradients.csv',index=False)
    pd.DataFrame(group_rows).to_csv(OUT/'probe_group_gradients.csv',index=False)
    pd.DataFrame(forwards).to_csv(OUT/'probe_forward_audit.csv',index=False)
    put(OUT/'gradient_validation.json',validation)
    put(OUT/'objective_definitions.json',{name:{'class':obj.__class__.__name__,**{k:v for k,v in obj.__dict__.items() if isinstance(v,(int,float,str,bool)) and k!='training'}} for name,obj in objs.items()})
    print('GRADIENT PROBE PASSED:',len(rows),'class rows;',len(group_rows),'group rows',flush=True)


if __name__=='__main__':main()
