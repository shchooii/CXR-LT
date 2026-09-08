"""Reuse primary Tail errors and fit supplementary internal-val BCE FPR caps.

CPU only. No model inference, training, primary threshold changes or case selection.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import paired_label_recall_ap as base

ROOT=base.ROOT
OUT=ROOT/'reports/ml4h_findings/analyses/tail_consistency_fpr_20260907'
TAIL=[7,11,17,19,21,23]
LOSSES=base.LOSSES


def save(name,rows):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(p,index=False,float_format='%.17g',na_rep='NA')
    return d


def direction(recall,fpr):
    def sign(x):return 'up' if x>0 else 'down' if x<0 else 'equal'
    return 'recall_'+sign(recall)+'__fpr_'+sign(fpr)


def reuse():
    path=base.PRIOR/'paired/class_transitions.csv'
    d=pd.read_csv(path,float_precision='round_trip')
    d=d[(d.policy=='per_class')&d.class_index.isin(TAIL)].copy()
    assert len(d)==120
    d['delta_fpr']=(d.alternative_fp-d.bce_fp)/d.negative_support
    assert np.allclose(d.delta_recall,(d.alternative_tp-d.bce_tp)/d.positive_support,atol=1e-14)
    assert np.allclose(d.delta_fpr,d.new_alarm_rate_negative-d.resolved_alarm_rate_negative,atol=1e-14)
    d['direction']=[direction(x,y) for x,y in zip(d.delta_recall,d.delta_fpr)]
    d['strict_recall_up_fpr_down']=(d.delta_recall>0)&(d.delta_fpr<0)
    d['weak_pareto_improvement']=(d.delta_recall>=0)&(d.delta_fpr<=0)&((d.delta_recall>0)|(d.delta_fpr<0))
    save('primary/tail_class_changes.csv',d)
    old=pd.read_csv(base.PRIOR/'paired/group_transitions.csv',float_precision='round_trip')
    summaries=[]
    for (split,loss),q in d.groupby(['split','loss'],sort=False):
        r=dict(split=split,loss=loss,policy='per_class',group='tail',group_profile=base.PROFILE,label_count=6)
        for m in ['recall','fpr','f1','ap']:
            r['delta_'+m+'_class_mean']=float(q['delta_'+m].mean())
            for name,mask in [('increased',q['delta_'+m]>0),('decreased',q['delta_'+m]<0),('unchanged',q['delta_'+m]==0)]:
                r[m+'_'+name+'_labels']=int(mask.sum())
        r['strict_joint_improved_labels']=int(q.strict_recall_up_fpr_down.sum())
        r['weak_pareto_improved_labels']=int(q.weak_pareto_improvement.sum())
        r['mean_direction']=direction(r['delta_recall_class_mean'],r['delta_fpr_class_mean'])
        r['strict_joint_improved_mean']=r['delta_recall_class_mean']>0 and r['delta_fpr_class_mean']<0
        r['weak_pareto_improved_mean']=r['delta_recall_class_mean']>=0 and r['delta_fpr_class_mean']<=0 and (r['delta_recall_class_mean']>0 or r['delta_fpr_class_mean']<0)
        r['class_direction_counts']=json.dumps(q.direction.value_counts().sort_index().to_dict())
        prev=old[(old.split==split)&(old.loss==loss)&(old.policy=='per_class')&(old.group=='tail')].iloc[0]
        for m in ['recall','f1','ap']:assert abs(r['delta_'+m+'_class_mean']-prev['delta_'+m+'_label_macro'])<1e-14
        assert abs(r['delta_fpr_class_mean']-(prev.new_alarm_rate_negative_label_macro-prev.resolved_alarm_rate_negative_label_macro))<1e-14
        summaries.append(r)
    save('primary/tail_consistency_summary.csv',summaries)
    for split in ['development','test']:
        for metric in ['recall','fpr','f1','ap']:
            q=d[d.split==split].pivot(index='finding',columns='loss',values='delta_'+metric)
            q=q.loc[[d[d.class_index==c].iloc[0].finding for c in TAIL],list(LOSSES[1:])]
            save(f'primary/{split}_delta_{metric}_pp_matrix.csv',(100*q).reset_index())
    print('Primary consistency reuse complete',flush=True)


def cap_threshold(y,s,fp_cap):
    """Lowest score boundary including a whole tie block without exceeding cap."""
    order=np.argsort(-s,kind='stable');ss=s[order];neg=(y[order]==0)
    ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
    fps=np.cumsum(neg,dtype=np.int64)[ends]
    valid=np.flatnonzero(fps<=fp_cap)
    if len(valid):
        k=int(valid[-1]);threshold=ss[ends[k]]
        lower=float(ss[ends[k+1]]) if k+1<len(ends) else np.nan
        lower_fp=int(fps[k+1]) if k+1<len(ends) else np.nan
    else:
        threshold=np.nextafter(ss[0],np.float32(np.inf),dtype=np.float32)
        lower=float(ss[0]);lower_fp=int(fps[0])
    assert int(((s>=threshold)&(y==0)).sum())<=fp_cap
    assert np.isnan(lower_fp) or lower_fp>fp_cap
    return threshold,lower,lower_fp


def fit_apply():
    ref,ra=base.read_bundle('bce','internal_validation')
    frozen=np.asarray(ra['thresholds']['per_class'],dtype=np.float32)
    caps={c:base.binary(ref['labels'][:,c],ref['scores'][:,c],frozen[c]) for c in TAIL}
    rows=[]
    for loss in LOSSES:
        b,a=(ref,ra) if loss=='bce' else base.read_bundle(loss,'internal_validation')
        base.match(b,ref)
        for c in TAIL:
            y,s=b['labels'][:,c],b['scores'][:,c];cap=caps[c]
            n=cap['negative_support'];fp=cap['fp']
            if not n: th,lower,lowerfp=np.nan,np.nan,np.nan
            elif loss=='bce': th,lower,lowerfp=frozen[c],np.nan,np.nan
            else: th,lower,lowerfp=cap_threshold(y,s,fp)
            metric=base.binary(y,s,th)
            r=dict(loss=loss,class_index=c,finding=str(b['class_names'][c]),group='tail',
                   threshold=float(th),policy='supplement_internal_val_bce_fpr_cap',fit_split='internal_validation',
                   checkpoint_sha256=a['checkpoint_sha256'],bce_primary_threshold=float(frozen[c]),
                   bce_validation_fp=fp,bce_validation_negative_support=n,bce_validation_fpr=fp/n if n else np.nan,
                   next_lower_threshold=lower,next_lower_fp=lowerfp,tie_all_count=int((s==th).sum()),
                   tie_negative_count=int(((s==th)&(y==0)).sum()),
                   selection='unchanged_primary_reference' if loss=='bce' else 'lowest_feasible_unique_score_or_above_max_sentinel')
            r.update({'validation_'+k:v for k,v in metric.items()})
            r['validation_fpr']=metric['fp']/n if n else np.nan
            r['validation_fpr_gap_to_bce']=r['validation_fpr']-r['bce_validation_fpr']
            r['validation_recall_gap_to_bce']=metric['recall']-cap['recall']
            assert not n or metric['fp']<=fp
            rows.append(r)
        print('FPR fit',loss,flush=True)
    save('fpr_cap/thresholds.csv',rows)
    base.put(OUT/'fpr_cap/freeze.json',dict(frozen_at=datetime.now(timezone.utc).isoformat(),
        sha256=base.sha(OUT/'fpr_cap/thresholds.csv'),dev_test_application_started=False,
        primary_BCE_reference='unchanged',exact_FPR_matching_not_assumed=True))
    policies=pd.read_csv(OUT/'fpr_cap/thresholds.csv',float_precision='round_trip')
    results=[]
    for split in ['development','test']:
        ref,ra=base.read_bundle('bce',split)
        for loss in LOSSES:
            b,a=(ref,ra) if loss=='bce' else base.read_bundle(loss,split);base.match(b,ref)
            for p in policies[policies.loss==loss].itertuples():
                c=p.class_index;th=np.float32(p.threshold);assert float(th)==p.threshold or np.isnan(th)
                m=base.binary(b['labels'][:,c],b['scores'][:,c],th)
                m.update(split=split,loss=loss,class_index=c,finding=p.finding,group='tail',threshold=float(th),
                         policy=p.policy,fpr=m['fp']/m['negative_support'])
                results.append(m)
            print('FPR apply',split,loss,flush=True)
    d=base.with_bce_deltas(pd.DataFrame(results),['split','class_index'],
        ['recall','fpr','precision','f1','tp','fp','fn','tn','fp_per_1000_negatives'])
    save('fpr_cap/dev_test_class_metrics.csv',d)
    sums=[]
    for (split,loss),q in d.groupby(['split','loss'],sort=False):
        r=dict(split=split,loss=loss,group='tail',group_profile=base.PROFILE,label_count=6)
        for metric in ['recall','fpr','precision','f1','fp_per_1000_negatives','predicted_positive_fraction']:
            r[metric+'_class_mean']=float(q[metric].mean())
        for count in ['tp','fp','fn','tn','positive_support','negative_support']:
            r[count+'_pooled']=int(q[count].sum())
        tp,fp,fn,tn=(r[x+'_pooled'] for x in ['tp','fp','fn','tn'])
        r.update(recall_pooled=base.divide(tp,tp+fn),fpr_pooled=base.divide(fp,fp+tn),
                 precision_pooled=base.divide(tp,tp+fp),f1_pooled=base.divide(2*tp,2*tp+fp+fn),
                 fp_per_1000_negatives_pooled=1000*base.divide(fp,fp+tn))
        r['strict_joint_improved_labels']=int(((q.delta_vs_bce_recall>0)&(q.delta_vs_bce_fpr<0)).sum())
        sums.append(r)
    g=base.with_bce_deltas(pd.DataFrame(sums),['split'],['recall_class_mean','fpr_class_mean','f1_class_mean',
        'precision_class_mean','recall_pooled','fpr_pooled','f1_pooled','fp_per_1000_negatives_class_mean'])
    g['strict_joint_improved_mean']=(g.delta_vs_bce_recall_class_mean>0)&(g.delta_vs_bce_fpr_class_mean<0)
    save('fpr_cap/dev_test_group_metrics.csv',g)


def validate():
    # Synthetic ties: cap zero requires sentinel; full negative tie cannot split.
    y=np.array([0,1,0,1]);s=np.array([.9,.9,.5,.4],dtype=np.float32)
    th,_,_=cap_threshold(y,s,0);assert th>s.max()
    th,_,_=cap_threshold(y,s,1);assert th==np.float32(.9)
    y=np.array([1,0,0,1]);s=np.array([.9,.8,.8,.7],dtype=np.float32)
    th,_,_=cap_threshold(y,s,1);assert th==np.float32(.9)
    t=pd.read_csv(OUT/'fpr_cap/thresholds.csv',float_precision='round_trip')
    d=pd.read_csv(OUT/'fpr_cap/dev_test_class_metrics.csv',float_precision='round_trip')
    assert len(t)==66 and len(d)==132
    assert (t.validation_fp<=t.bce_validation_fp).all()
    assert (t.validation_fpr_gap_to_bce<=0).all()
    j=d.merge(t[['loss','class_index','threshold']],on=['loss','class_index'],suffixes=('','_fitted'),validate='many_to_one')
    assert np.array_equal(j.threshold,j.threshold_fitted)
    assert (d.tp+d.fn==d.positive_support).all() and (d.fp+d.tn==d.negative_support).all()
    # Unchanged BCE reference must equal existing primary confusion counts.
    prior=pd.read_csv(OUT/'primary/tail_class_changes.csv',float_precision='round_trip')
    for r in d[d.loss=='bce'].itertuples():
        old=prior[(prior.split==r.split)&(prior.class_index==r.class_index)].iloc[0]
        assert r.tp==old.bce_tp and r.fp==old.bce_fp and r.fn==old.bce_fn
    result=dict(status='passed',primary_class_rows=120,primary_group_rows=20,threshold_rows=66,
                dev_test_class_rows=132,dev_test_group_rows=22,
                alternative_exact_validation_fpr_matches=int((t[t.loss!='bce'].validation_fpr_gap_to_bce==0).sum()),
                alternative_below_validation_cap=int((t[t.loss!='bce'].validation_fpr_gap_to_bce<0).sum()),
                no_negative_support=int(t.bce_validation_negative_support.eq(0).sum()),
                primary_BCE_count_checks=12,synthetic_tie_checks=3)
    base.put(OUT/'validation.json',result)


def main():
    started=datetime.now(timezone.utc).isoformat()
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert base.sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().split()[0]
    for source in protocol['sources']:
        if source['logical_source'].startswith('existing_primary/'):
            assert base.sha(base.PRIOR/'paired'/source['logical_source'].split('/')[-1])==source['sha256']
    reuse();fit_apply();validate()
    base.put(OUT/'input_provenance.json',list({r['logical_source']:r for r in base.INPUTS}.values()))
    base.put(OUT/'execution.json',dict(status='completed',started=started,finished=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=base.sha(OUT/'protocol.json'),source_sha256=base.sha(__file__),device='CPU',
        new_threshold_fit='supplement_internal_val_bce_fpr_cap',primary_thresholds_changed=False,new_inference=False,new_training=False))
    print('Completed',flush=True)


if __name__=='__main__':main()
