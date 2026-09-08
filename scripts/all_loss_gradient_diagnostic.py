"""Actual objective gradients, same-state references, and frozen endpoint joins."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from all_loss_probe import ROOT,OUT,PRIVATE,OLD,OLD_PRIVATE,LOSSES,read,put,sha
from scripts.cxr_group_profiles import OVERVIEW_9_11_6,PROFILE
from model.loss import get_loss

GROUPS={'all':tuple(range(26)),**OVERVIEW_9_11_6}


def writecsv(name,rows):
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(OUT/name,index=False,float_format='%.17g',na_rep='NA');return d


def criterion(name):
    return get_loss(**{k:v for k,v in read(OUT/'objective_definitions.json')[name]['resolved_loss'].items() if k!='class'})


def cache(state):
    old=state in ['bce','apl']
    path=(OLD_PRIVATE if old else PRIVATE)/f'{state}_logits.npz'
    audit=(OLD if old else OUT)/f'replay_{state}.json'
    if not path.exists() or not audit.exists():return None
    a=read(audit);assert sha(path)==a['private_logits_sha256']
    assert a['checkpoint_sha256']==read(OUT/'objective_definitions.json')[state]['checkpoint_sha256']
    with np.load(path,allow_pickle=False) as z:logits=z['logits'];labels=z['labels']
    assert logits.shape==labels.shape==(5120,26) and logits.dtype==np.float32
    assert np.isfinite(logits).all() and np.isin(labels,[0,1]).all()
    cfg=read(OLD/'probe_config.json')
    assert hashlib.sha256(labels.tobytes()).hexdigest()==cfg['sample_label_sha256']
    return logits,labels


def actual_grad(obj,z,y):
    x=torch.from_numpy(z.copy()).detach().float().requires_grad_(True)
    target=torch.from_numpy(y.copy()).float()
    value=obj(x,target);g,=torch.autograd.grad(value,x)
    return float(value.detach()),g.detach().numpy().astype(np.float64)


def gradients(state,objective,z,y):
    obj=criterion(objective)
    old_key={'bce':'bce','apl':'full_apl'}.get(objective)
    oldfile=OLD_PRIVATE/f'{state}_gradients.npz'
    dest=PRIVATE/f'gradient_{state}_{objective}.npz';meta=OUT/f'gradient_{state}_{objective}.json'
    if dest.exists() and meta.exists():
        a=read(meta);assert sha(dest)==a['sha256']
        with np.load(dest) as q:return q['gradient'],a
    if state in ['bce','apl'] and old_key:
        with np.load(oldfile) as q:g=q[old_key].copy()
        value,fresh=actual_grad(obj,z[:20],y[:20]);err=float(np.max(np.abs(fresh-g[:20])))
        assert err<1e-12
        a=dict(checkpoint_state=state,objective=objective,gradient_source='reused_existing_gradient_cache',
               new_full_sample_backward_batches=0,validation_backward_batches=1,first_batch_max_abs_error=err,
               old_gradient_file_sha256=sha(oldfile),new_diagnostic=False,nonfinite_gradient_entries=int((~np.isfinite(g)).sum()))
    else:
        pieces=[];scalars=[];bad=[]
        for i in range(256):
            value,g=actual_grad(obj,z[i*20:(i+1)*20],y[i*20:(i+1)*20]);pieces.append(g);scalars.append(value)
            if not np.isfinite(value) or not np.isfinite(g).all():
                bad.append(dict(batch=i,loss_finite=bool(np.isfinite(value)),nonfinite_gradient_entries=int((~np.isfinite(g)).sum())))
        g=np.concatenate(pieces)
        a=dict(checkpoint_state=state,objective=objective,gradient_source='new_actual_criterion_backward',
               new_full_sample_backward_batches=256,validation_backward_batches=0,new_diagnostic=True,
               nonfinite_gradient_entries=int((~np.isfinite(g)).sum()),nonfinite_batches=bad,
               mean_scalar_loss=float(np.mean(scalars)) if np.isfinite(scalars).all() else None)
    np.savez_compressed(dest,gradient=g);a['sha256']=sha(dest);put(meta,a)
    print('GRADIENT',state,objective,a['gradient_source'],flush=True)
    return g,a


def ratio(a,b):return float(a/b) if np.isfinite(a) and np.isfinite(b) and b!=0 else np.nan


def support_audit(y):
    cfg=read(OLD/'probe_config.json');counts=y.reshape(256,20,26).sum(1)
    obj=criterion('pgl');groups=obj._probability_groups
    rows=[]
    for c,finding in enumerate(cfg['classes']):
        group_index=next(i for i,ids in enumerate(groups) if c in ids);ids=list(groups[group_index])
        posvalid=counts[:,ids]>0;negvalid=counts[:,ids]<20
        missingp=counts[:,c]==0;missingn=counts[:,c]==20
        rows.append(dict(class_index=c,finding=finding,group=next(g for g,idx in OVERVIEW_9_11_6.items() if c in idx),
            positive_support=int(counts[:,c].sum()),negative_support=int(5120-counts[:,c].sum()),
            batches=256,positive_present_batches=int((counts[:,c]>0).sum()),
            no_positive_batches=int(missingp.sum()),no_negative_batches=int(missingn.sum()),
            dr_positive_negative_coexist_batches=int(((counts[:,c]>0)&(counts[:,c]<20)).sum()),
            dr_robust_negative_present_batches=int((counts[:,c]<20).sum()),
            pgl_probability_group=group_index,pgl_probability_group_size=len(ids),
            pgl_positive_group_mean_fallback_batches=int((missingp&posvalid.any(1)).sum()),
            pgl_positive_own_negative_fallback_batches=int((missingp&~posvalid.any(1)&~missingn).sum()),
            pgl_positive_half_fallback_batches=int((missingp&~posvalid.any(1)&missingn).sum()),
            pgl_negative_group_mean_fallback_batches=int((missingn&negvalid.any(1)).sum()),
            pgl_negative_group_positive_fallback_batches=int((missingn&~negvalid.any(1)&posvalid.any(1)).sum()),
            pgl_negative_half_fallback_batches=int((missingn&~negvalid.any(1)&~posvalid.any(1)).sum())))
    writecsv('batch_support_and_fallback.csv',rows)
    return rows


def pgl_clamp_audit(z,y,state):
    obj=criterion('pgl');rows=[]
    for i in range(256):
        x=torch.from_numpy(z[i*20:(i+1)*20]);target=torch.from_numpy(y[i*20:(i+1)*20])
        pos,neg=obj._class_confidence(x,target)
        assert not pos.requires_grad and not neg.requires_grad
        r=(neg/pos).numpy()
        for c in range(26):rows.append(dict(checkpoint_state=state,batch=i,class_index=c,
            ratio_before_clamp=float(r[c]),at_or_below_min=bool(r[c]<=obj.adaptive_min),at_or_above_max=bool(r[c]>=obj.adaptive_max),
            below_min=bool(r[c]<obj.adaptive_min),above_max=bool(r[c]>obj.adaptive_max)))
    return pd.DataFrame(rows).groupby(['checkpoint_state','class_index']).agg(
        below_min_batches=('below_min','sum'),above_max_batches=('above_max','sum'),
        at_or_below_min_batches=('at_or_below_min','sum'),at_or_above_max_batches=('at_or_above_max','sum'),
        min_confidence_ratio=('ratio_before_clamp','min'),max_confidence_ratio=('ratio_before_clamp','max')).reset_index()


def class_rows(comparison,state,name,g,b,y,origin,reforigin):
    cfg=read(OLD/'probe_config.json');objhash=read(OUT/'objective_definitions.json')[name]['checkpoint_sha256']
    statehash=read(OUT/'objective_definitions.json')[state]['checkpoint_sha256']
    total=np.abs(g).sum();btot=np.abs(b).sum();rows=[]
    for c,finding in enumerate(cfg['classes']):
        for sign,value in [('positive',1),('negative',0)]:
            mask=y[:,c]==value;v=g[mask,c];r=b[mask,c];n=len(v)
            finite=bool(np.isfinite(v).all());nref=bool(np.isfinite(r).all())
            mean=float(np.abs(v).mean()) if n and finite else np.nan
            bmean=float(np.abs(r).mean()) if n and nref else np.nan
            mass=float(np.abs(v).sum()) if finite else np.nan
            share=ratio(mass,total);bshare=ratio(np.abs(r).sum(),btot)
            rows.append(dict(comparison=comparison,checkpoint_state=state,objective=name,reference='bce_on_same_state',
                checkpoint_sha256=statehash,objective_config_checkpoint_sha256=objhash,
                normalization='native_scalar_gradient; allocation_separate',split='internal_train_fixed_probe',policy='none',
                class_index=c,finding=finding,group=next(k for k,ids in OVERVIEW_9_11_6.items() if c in ids),
                group_profile=PROFILE,label_sign=sign,support=n,nonfinite_entries=int((~np.isfinite(v)).sum()),
                signed_mean_g=float(v.mean()) if n and finite else np.nan,mean_abs_g=mean,sum_abs_g=mass,
                zero_gradient_fraction=float((v==0).mean()) if n and finite else np.nan,
                opposite_monotone_sign_fraction=float(((v>0) if value else (v<0)).mean()) if n and finite else np.nan,
                expected_monotone_direction='nonpositive' if value else 'nonnegative',
                bce_mean_abs_g_same_state=bmean,native_ratio_to_bce=ratio(mean,bmean),
                total_objective_abs_gradient_mass=float(total),allocation_share=share,
                bce_allocation_share_same_state=bshare,allocation_share_ratio_to_bce=ratio(share,bshare),
                allocation_share_difference=share-bshare,
                native_reduction='class_mean26' if name=='dr' else 'image_label_mean520',
                gradient_source=origin['gradient_source'],reference_gradient_source=reforigin['gradient_source'],
                unique_gradient_id=state+'/'+name,status='completed' if finite else 'nonfinite_preserved'))
    return rows


def group_rows(frame):
    rows=[]
    for key,q in frame.groupby(['comparison','checkpoint_state','objective','label_sign'],sort=False):
        comparison,state,name,sign=key
        for group,ids in GROUPS.items():
            p=q[q.class_index.isin(ids)];r=dict(comparison=comparison,checkpoint_state=state,objective=name,
                reference='bce_on_same_state',normalization='native_scalar_gradient; allocation_separate',
                split='internal_train_fixed_probe',policy='none',group=group,group_profile=PROFILE,label_sign=sign,
                label_count=len(p),supported_labels=int((p.support>0).sum()),support=int(p.support.sum()),
                nonfinite_entries=int(p.nonfinite_entries.sum()),status='completed' if not p.nonfinite_entries.sum() else 'nonfinite_preserved',
                unique_gradient_id=state+'/'+name,native_reduction=p.iloc[0].native_reduction)
            for field in ['signed_mean_g','mean_abs_g','zero_gradient_fraction','opposite_monotone_sign_fraction']:
                r['class_mean_'+field]=float(p[field].mean(skipna=False))
                r['pooled_'+field]=float((p[field]*p.support).sum(skipna=False)/p.support.sum()) if p.support.sum() else np.nan
            r['ratio_of_class_mean_abs_to_bce']=ratio(p.mean_abs_g.mean(skipna=False),p.bce_mean_abs_g_same_state.mean(skipna=False))
            r['mean_of_class_abs_ratios']=float(p.native_ratio_to_bce.mean(skipna=False))
            r['pooled_sum_abs_g']=float(p.sum_abs_g.sum(skipna=False))
            r['pooled_abs_ratio_to_bce']=ratio(r['pooled_sum_abs_g'],(p.bce_mean_abs_g_same_state*p.support).sum(skipna=False))
            r['allocation_share']=float(p.allocation_share.sum(skipna=False))
            r['bce_allocation_share_same_state']=float(p.bce_allocation_share_same_state.sum(skipna=False))
            r['allocation_share_ratio_to_bce']=ratio(r['allocation_share'],r['bce_allocation_share_same_state'])
            r['class_mean_allocation_share']=float(p.allocation_share.mean(skipna=False))
            r['allocation_share_difference']=r['allocation_share']-r['bce_allocation_share_same_state']
            rows.append(r)
    return rows


def endpoint_joins(frame,groups):
    path=ROOT/'reports/ml4h_findings/analyses/overview_group_revision_20260906/paired'
    c=pd.read_csv(path/'class_transitions.csv',float_precision='round_trip');c=c[c.policy=='per_class'].copy()
    # Explicit zero-delta BCE rows from the existing comparator counts.
    b=c[c.loss=='apl'].copy();b['loss']='bce'
    for col in b:
        if col.startswith('delta_') or col in ['fn_to_tp','tp_to_fn','tn_to_fp','fp_to_tn',
            'recovery_rate_positive','new_miss_rate_positive','new_alarm_rate_negative','resolved_alarm_rate_negative']:b[col]=0
    c=pd.concat([c,b],ignore_index=True)
    names=['split','loss','class_index','policy','delta_ap','delta_f1','delta_recall','delta_precision',
           'positive_support','negative_support','fn_to_tp','tp_to_fn','tn_to_fp','fp_to_tn',
           'recovery_rate_positive','new_miss_rate_positive','new_alarm_rate_negative','resolved_alarm_rate_negative']
    c=c[names].rename(columns={'split':'endpoint_split','policy':'endpoint_policy','positive_support':'endpoint_positive_support','negative_support':'endpoint_negative_support'})
    j=frame.merge(c,left_on=['objective','class_index'],right_on=['loss','class_index'],validate='many_to_many').drop(columns='loss')
    j['endpoint_source']='reused_frozen_primary_metrics';j['split']=j.endpoint_split;j['policy']=j.endpoint_policy
    j['gradient_split']='internal_train_fixed_probe'
    writecsv('outcome_gradient_join.csv',j)
    gg=pd.read_csv(path/'group_transitions.csv',float_precision='round_trip');gg=gg[gg.policy=='per_class'].copy()
    bb=gg[gg.loss=='apl'].copy();bb['loss']='bce'
    for col in bb:
        if col.startswith('delta_') or col.endswith('_label_macro') or col in ['fn_to_tp_sum','tp_to_fn_sum','tn_to_fp_sum','fp_to_tn_sum']:bb[col]=0
    gg=pd.concat([gg,bb],ignore_index=True)
    fields=['split','loss','policy','group','delta_ap_label_macro','delta_f1_label_macro','delta_recall_label_macro',
            'delta_precision_label_macro','recovery_rate_positive_label_macro','new_miss_rate_positive_label_macro',
            'new_alarm_rate_negative_label_macro','resolved_alarm_rate_negative_label_macro']
    gg=gg[fields].rename(columns={'split':'endpoint_split','policy':'endpoint_policy'})
    jg=groups.merge(gg,left_on=['objective','group'],right_on=['loss','group'],validate='many_to_many').drop(columns='loss')
    jg['split']=jg.endpoint_split;jg['policy']=jg.endpoint_policy;jg['gradient_split']='internal_train_fixed_probe'
    jg['endpoint_source']='reused_frozen_primary_metrics';writecsv('outcome_gradient_group_join.csv',jg)


def main(common_only=False):
    torch.set_num_threads(2);rows=[];available={};combinations={};pgl=[]
    for state in LOSSES:
        if common_only and state!='bce':continue
        data=cache(state)
        if data is None:continue
        available[state]=data
    assert 'bce' in available
    support_audit(available['bce'][1])
    needed=[('common_bce_state','bce',name) for name in LOSSES]
    if not common_only:needed += [('own_state',name,name) for name in LOSSES if name in available]
    for comparison,state,name in needed:
        z,y=available[state]
        for obj in {name,'bce'}:
            key=(state,obj)
            if key not in combinations:combinations[key]=gradients(state,obj,z,y)
        g,a=combinations[(state,name)];b,ba=combinations[(state,'bce')]
        rows+=class_rows(comparison,state,name,g,b,y,a,ba)
    frame=writecsv('gradient_class.csv',rows);groups=writecsv('gradient_group.csv',group_rows(frame))
    for state in ['bce','pgl']:
        if state in available:pgl.append(pgl_clamp_audit(*available[state],state))
    if pgl:writecsv('pgl_confidence_clamp_summary.csv',pd.concat(pgl))
    endpoint_joins(frame,groups)
    # Reproduce previously reported BCE/APL means and ratios; no new independent probe.
    old=pd.read_csv(OLD/'probe_class_gradients.csv',float_precision='round_trip');check=[]
    for state in ['bce','apl']:
        for name,oldname in [('bce','bce'),('apl','full_apl')]:
            if (state,name) not in combinations:continue
            g,_=combinations[(state,name)];y=available[state][1]
            for c in range(26):
                for sign,val in [('positive',1),('negative',0)]:
                    q=old[(old.logit_checkpoint==state)&(old.objective==oldname)&(old.class_index==c)&(old.label_sign==sign)].iloc[0]
                    actual=np.abs(g[y[:,c]==val,c]).mean();err=abs(actual-q.mean_abs_g);assert err<1e-12
                    check.append(dict(checkpoint_state=state,objective=name,class_index=c,label_sign=sign,max_abs_difference=float(err)))
    writecsv('old_probe_numerical_checks.csv',check)
    masses=frame.groupby(['comparison','checkpoint_state','objective']).allocation_share.sum()
    finite=frame.nonfinite_entries.sum()==0
    if finite:assert np.allclose(masses,1,atol=1e-12)
    common=groups[(groups.comparison=='common_bce_state')&(groups.objective=='bce')]
    assert np.allclose(common.ratio_of_class_mean_abs_to_bce,1)
    audits=[a for g,a in combinations.values()]
    put(OUT/'validation.json',dict(status='passed' if finite else 'nonfinite_reported',
        available_states=list(available),missing_states=[x for x in LOSSES if x not in available],
        unique_state_objective_pairs=len(combinations),new_backward_batches=sum(a['new_full_sample_backward_batches'] for a in audits),
        overlap_validation_backward_batches=sum(a['validation_backward_batches'] for a in audits),
        reused_full_gradient_combinations=sum(a['gradient_source']=='reused_existing_gradient_cache' for a in audits),
        class_rows=len(frame),group_rows=len(groups),old_probe_mean_checks=len(check),
        old_probe_max_abs_difference=max(x['max_abs_difference'] for x in check),
        nonfinite_gradient_entries=int(frame.nonfinite_entries.sum()),
        allocation_sums_to_one=bool(np.allclose(masses,1,atol=1e-12)),optimizer_steps=0,
        model_parameter_backward_steps=0,normalization='native scalar gradient; no520xDR rescale',
        repeated_common_BCE_and_own_BCE='same unique_gradient_id; do not aggregate as independent observations'))
    print('SUMMARY',len(frame),'class rows',len(groups),'group rows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--common-only',action='store_true');a=p.parse_args();main(a.common_only)
