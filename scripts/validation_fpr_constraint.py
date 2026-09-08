"""Symmetric 11x26 validation FP-budget policy; CPU, frozen scores only."""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import paired_label_recall_ap as b

OUT=b.ROOT/'reports/ml4h_findings/analyses/validation_fpr_constraint_20260907'
POLICY='validation_fpr_constrained_all26_symmetric'
ANCHOR='primary_bce_per_label_anchor'
AP=b.PRIOR/'figures/class_ap_evidence_all26.csv'
PRIMARY=b.PRIOR/'thresholds/class_metrics_six_policies.csv'
LONG=b.PRIOR/'evaluations/all22_metrics_long.csv'


def write(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    d=data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    d.to_csv(p,index=False,float_format='%.17g',na_rep='NA');return d


def source_paths():
    paths={}
    for loss in b.LOSSES:
        p=b.AUDITS/loss/'audit.json';a=json.loads(p.read_text())
        paths[f'frozen_audit/{loss}']=p
        for split in ['internal_validation','development','test']:
            q=b.ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{a["checkpoint_sha256"]}/batch_20/{split}.npz'
            paths[f'frozen_scores/{loss}/{split}']=q
            paths[f'frozen_metadata/{loss}/{split}']=q.with_suffix('.json')
    paths.update(existing_class_ap=AP,existing_primary=PRIMARY,existing_metric_payloads=LONG,
                 group_code=b.ROOT/'scripts/cxr_group_profiles.py',script=Path(__file__),
                 existing_ABC_protocol=b.OUT/'protocol.json')
    return paths


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'protocol.json').exists(), 'Do not overwrite locked protocol'
    sources={k:b.sha(v) for k,v in source_paths().items()}
    b.put(OUT/'protocol.json',dict(locked_at=datetime.now(timezone.utc).isoformat(),
        new_policy_results_inspected_before_lock=False,prior_tail_asymmetric_results_known=True,
        seed=42,evaluation_batch_size=20,losses=b.LOSSES,groups=b.GROUPS,group_profile=b.PROFILE,
        policy=POLICY,anchor='FP count under original BCE internal-validation per-label F1 threshold; not clinical optimality',
        selection=['maximum TP (same positive support => maximum recall)','minimum integer FP','maximum numeric threshold'],
        candidates='all observed unique float32 validation scores, plus nextafter(max_score,+inf) predict-none; score>=threshold; whole ties',
        budget='integer BCE-anchor FP count per label after exact image-order/all-label alignment',
        missing_support='zero positives or zero negatives => threshold NA with reason; alpha=0 otherwise means zero FP',
        zero_recall='report; same objective, prefer min FP then maximum threshold (predict-none if all TP=0)',
        zero_prediction_precision='0 for compatibility with existing metrics; missing label support remains NA',
        freeze='write and SHA256-lock all286 items before dev/test application',
        primary_reference='reselected constrained BCE; also report unchanged primary BCE anchor separately',
        aggregation='class-equal means and pooled image-label counts separate; AP and pooled AP reused from prior frozen results',
        new_threshold_fits=286,new_training=0,new_inference=0,new_calibration=0,new_hpo=0,
        source_sha256=sources))
    (OUT/'protocol.sha256').write_text(b.sha(OUT/'protocol.json')+'  protocol.json\n')
    print('Protocol locked before new-policy fitting',flush=True)


def choose(y,s,cap):
    order=np.argsort(-s,kind='stable');ss=s[order];ys=y[order]
    ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
    thresholds=np.r_[np.nextafter(ss[0],np.float32(np.inf),dtype=np.float32),ss[ends]]
    tp=np.r_[0,np.cumsum(ys==1,dtype=np.int64)[ends]]
    fp=np.r_[0,np.cumsum(ys==0,dtype=np.int64)[ends]]
    assert np.all(np.diff(thresholds)<0) and np.all(np.diff(tp)>=0) and np.all(np.diff(fp)>=0)
    feasible=np.flatnonzero(fp<=cap);maximum=tp[feasible].max()
    optimal=feasible[tp[feasible]==maximum];minimum=fp[optimal].min()
    best=int(optimal[fp[optimal]==minimum][0])
    assert not ((fp<=cap)&((tp>tp[best])|((tp==tp[best])&(fp<fp[best]))|((tp==tp[best])&(fp==fp[best])&(thresholds>thresholds[best])))).any()
    return thresholds[best],dict(candidate_count=len(thresholds),feasible_candidate_count=len(feasible),
        selected_candidate_index=best,optimal_tp=int(tp[best]),optimal_fp=int(fp[best]),
        predict_none=best==0,all_feasible_recall_zero=bool(maximum==0),
        threshold_tie_size=int((s==thresholds[best]).sum()),
        threshold_tie_positive=int(((s==thresholds[best])&(y==1)).sum()),
        threshold_tie_negative=int(((s==thresholds[best])&(y==0)).sum()),
        monotonic_pass=True,budget_pass=True,lexicographic_optimality_pass=True)


def binary(y,s,t):
    r=b.binary(y,s,t);n=r['negative_support'];p=r['positive_support']
    r['fpr']=r['fp']/n if n else np.nan
    if not p:r['recall']=np.nan
    return r


def fit():
    ref,ra=b.read_bundle('bce','internal_validation')
    primary=np.asarray(ra['thresholds']['per_class'],dtype=np.float32)
    anchors=[]
    for c in range(26):
        r=binary(ref['labels'][:,c],ref['scores'][:,c],primary[c])
        anchors.append(dict(class_index=c,finding=str(ref['class_names'][c]),group=b.group(c),
            anchor_policy=ANCHOR,fit_source='internal_validation',threshold=float(primary[c]),
            fp_budget=r['fp'],alpha=r['fpr'],checkpoint_sha256=ra['checkpoint_sha256'],**r))
    write('validation_fpr_anchors.csv',anchors)
    rows=[]
    for loss in b.LOSSES:
        data,a=(ref,ra) if loss=='bce' else b.read_bundle(loss,'internal_validation');b.match(data,ref)
        for c,anchor in enumerate(anchors):
            y,s=data['labels'][:,c],data['scores'][:,c]
            missing=[]
            if not anchor['positive_support']:missing.append('no_positive_validation_support')
            if not anchor['negative_support']:missing.append('no_negative_validation_support')
            if missing:t,checks=np.nan,{}
            else:t,checks=choose(y,s,int(anchor['fp_budget']))
            r=binary(y,s,t)
            if not missing:
                assert r['tp']==checks['optimal_tp'] and r['fp']==checks['optimal_fp']
            row=dict(loss=loss,class_index=c,finding=anchor['finding'],group=b.group(c),policy=POLICY,
                threshold=float(t),status='NA' if missing else 'valid',na_reason=';'.join(missing),
                fit_source='internal_validation',target='BCE_primary_validation_integer_FP_budget',
                fp_budget=anchor['fp_budget'],alpha=anchor['alpha'],anchor_threshold=anchor['threshold'],
                checkpoint_sha256=a['checkpoint_sha256'],**checks)
            row.update({'validation_'+k:v for k,v in r.items()})
            row.update(validation_fp_slack=anchor['fp_budget']-r['fp'],validation_fpr_slack=anchor['alpha']-r['fpr'])
            rows.append(row)
        print('Fitted all26',loss,flush=True)
    frame=write('fpr_constrained_thresholds.csv',rows)
    assert len(frame)==286
    b.put(OUT/'threshold_freeze.json',dict(frozen_at=datetime.now(timezone.utc).isoformat(),
        threshold_sha256=b.sha(OUT/'fpr_constrained_thresholds.csv'),protocol_sha256=b.sha(OUT/'protocol.json'),
        anchor_sha256=b.sha(OUT/'validation_fpr_anchors.csv'),items=286,valid=int(frame.status.eq('valid').sum()),
        na=int(frame.status.eq('NA').sum()),dev_test_application_started=False,
        new_threshold_fit_items=286,previous_recall_target_items=1430,
        existing_six_policies_unchanged=True,includes_symmetric_BCE_reselection=True))


def deltas(d,keys,metrics):
    for policy,name in [(POLICY,'constrained_bce'),(ANCHOR,'primary_bce_anchor')]:
        ref=d[(d.loss=='bce')&(d.policy==policy)][keys+metrics].rename(columns={m:f'{name}_{m}' for m in metrics})
        d=d.merge(ref,on=keys,validate='many_to_one')
        for m in metrics:d[f'delta_vs_{name}_{m}']=d[m]-d[f'{name}_{m}']
    return d.copy()


def apply():
    freeze=json.loads((OUT/'threshold_freeze.json').read_text());assert b.sha(OUT/'fpr_constrained_thresholds.csv')==freeze['threshold_sha256']
    policies=pd.read_csv(OUT/'fpr_constrained_thresholds.csv',float_precision='round_trip',keep_default_na=False,na_values=['NA'])
    aps=pd.read_csv(AP,float_precision='round_trip').set_index(['split','loss','class_index'])
    old=pd.read_csv(PRIMARY,float_precision='round_trip');old=old[old.policy=='per_class'].set_index(['split','loss','class_index'])
    rows=[];alignment=[]
    for split in ['development','test']:
        ref,ra=b.read_bundle('bce',split)
        for loss in b.LOSSES:
            data,a=(ref,ra) if loss=='bce' else b.read_bundle(loss,split);b.match(data,ref)
            alignment.append(dict(split=split,loss=loss,images=len(data['labels']),image_order_labels_class_names_match=True))
            for p in policies[policies.loss==loss].to_dict('records'):
                c=p['class_index'];t=np.float32(p['threshold']);assert float(t)==p['threshold'] or np.isnan(t)
                m=binary(data['labels'][:,c],data['scores'][:,c],t)
                ap=aps.loc[(split,loss,c)];assert ap.positives==m['positive_support'] and ap.images==len(data['labels'])
                row=dict(split=split,loss=loss,policy=POLICY,class_index=c,finding=p['finding'],group=p['group'],
                    group_profile=b.PROFILE,seed=42,evaluation_batch_size=20,threshold=float(t),
                    checkpoint_sha256=a['checkpoint_sha256'],ap=ap.ap,ap_source='existing_class_ap',**m)
                for k in ['fit_source','target','status','na_reason','fp_budget','alpha','validation_fpr','validation_recall','validation_fp_slack','validation_fpr_slack','validation_positive_support','validation_negative_support']:
                    row[k]=p[k]
                rows.append(row)
                if loss=='bce':
                    t=np.float32(p['anchor_threshold']);m=binary(data['labels'][:,c],data['scores'][:,c],t)
                    prev=old.loc[(split,loss,c)]
                    for count in ['tp','fp','fn','tn']:assert m[count]==prev[count]
                    r={**row,**m,'policy':ANCHOR,'threshold':float(t),'target':'original_primary_BCE_per_label_F1',
                       'validation_fpr':p['alpha'],'validation_fp_slack':0,'validation_fpr_slack':0,
                       'validation_recall':float(pd.read_csv(OUT/'validation_fpr_anchors.csv',float_precision='round_trip').iloc[c].recall)}
                    rows.append(r)
            print('Applied frozen policy',split,loss,flush=True)
    metrics=['ap','precision','recall','f1','fpr','fp_per_1000_negatives','tp','fp','fn','tn']
    d=deltas(pd.DataFrame(rows),['split','class_index'],metrics)
    write('frozen_fpr_class_metrics.csv',d);write('split_alignment_checks.csv',alignment)
    long=pd.read_csv(LONG,float_precision='round_trip').set_index(['split','loss','metric'])
    summaries=[]
    for (split,loss,policy),q in d.groupby(['split','loss','policy'],sort=False):
        for group,indices in b.GROUPS.items():
            a=q[q.class_index.isin(indices)]
            r=dict(split=split,loss=loss,policy=policy,group=group,group_profile=b.PROFILE,
                label_count=len(a),valid_threshold_labels=int(a.threshold.notna().sum()),seed=42,evaluation_batch_size=20)
            for metric in ['ap','precision','recall','f1','fpr','fp_per_1000_negatives']:
                r[metric+'_class_mean']=a[metric].mean();r[metric+'_valid_labels']=int(a[metric].notna().sum())
            for metric in ['tp','fp','fn','tn','positive_support','negative_support']:
                r[metric+'_pooled']=a[metric].sum(min_count=1)
            tp,fp,fn,tn=(r[x+'_pooled'] for x in ['tp','fp','fn','tn'])
            r.update(precision_pooled=b.divide(tp,tp+fp),recall_pooled=b.divide(tp,tp+fn),f1_pooled=b.divide(2*tp,2*tp+fp+fn),
                fpr_pooled=b.divide(fp,fp+tn),fp_per_1000_negatives_pooled=1000*b.divide(fp,fp+tn))
            key='test_micro_ap' if group=='all' else f'test_{group}_micro_ap'
            r['ap_pooled']=float(long.loc[(split,loss,key),'value'])
            for metric in ['validation_fpr','validation_recall','validation_fp_slack','validation_fpr_slack']:
                r[metric+'_class_mean']=a[metric].mean()
            r['strict_joint_labels_vs_constrained_bce']=int(((a.delta_vs_constrained_bce_recall>0)&(a.delta_vs_constrained_bce_fpr<0)).sum())
            summaries.append(r)
    g=pd.DataFrame(summaries)
    metrics=[m+'_'+s for m in ['ap','precision','recall','f1','fpr','fp_per_1000_negatives'] for s in ['class_mean','pooled']]
    metrics+=['tp_pooled','fp_pooled','fn_pooled','tn_pooled']
    g=deltas(g,['split','group'],metrics)
    g['strict_joint_mean_vs_constrained_bce']=(g.delta_vs_constrained_bce_recall_class_mean>0)&(g.delta_vs_constrained_bce_fpr_class_mean<0)
    write('frozen_fpr_group_metrics.csv',g)


def validate():
    # Independent brute-force enumeration checks tie and secondary/tertiary priorities.
    rng=np.random.default_rng(42);checks=0
    examples=[(np.array([1,0,0,1]),np.array([.9,.8,.8,.7],dtype=np.float32)),
              (np.array([0,1,0,1]),np.array([.9,.9,.5,.4],dtype=np.float32))]
    for _ in range(80): examples.append((rng.integers(0,2,16),rng.integers(0,7,16).astype(np.float32)/8))
    for y,s in examples:
        for cap in range(int((y==0).sum())+1):
            t,_=choose(y,s,cap)
            candidates=np.r_[np.unique(s),np.nextafter(s.max(),np.float32(np.inf),dtype=np.float32)]
            feasible=[]
            for candidate in candidates:
                pred=s>=candidate;fp=int((pred&(y==0)).sum());tp=int((pred&(y==1)).sum())
                if fp<=cap:feasible.append((tp,-fp,float(candidate)))
            assert float(t)==max(feasible)[2];checks+=1
    t=pd.read_csv(OUT/'fpr_constrained_thresholds.csv',float_precision='round_trip')
    d=pd.read_csv(OUT/'frozen_fpr_class_metrics.csv',float_precision='round_trip')
    g=pd.read_csv(OUT/'frozen_fpr_group_metrics.csv',float_precision='round_trip')
    new=d[d.policy==POLICY];valid=t[t.status=='valid']
    assert len(t)==286 and len(new)==572 and len(d)==624 and len(g)==96
    assert (valid.validation_fp<=valid.fp_budget).all()
    joined=new.merge(t[['loss','class_index','threshold']],on=['loss','class_index'],suffixes=('','_fit'),validate='many_to_one')
    assert np.array_equal(joined.threshold,joined.threshold_fit,equal_nan=True)
    assert (new.tp+new.fn==new.positive_support).all() and (new.fp+new.tn==new.negative_support).all()
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert b.sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().split()[0]
    for key,p in source_paths().items():assert b.sha(p)==protocol['source_sha256'][key],key
    assert b.sha(OUT/'fpr_constrained_thresholds.csv')==json.loads((OUT/'threshold_freeze.json').read_text())['threshold_sha256']
    result=dict(status='passed',threshold_items=286,valid_items=len(valid),na_items=286-len(valid),
        dev_test_new_class_rows=len(new),anchor_class_rows=52,group_rows=len(g),
        brute_force_synthetic_budget_checks=checks,monotonic_tie_optimality_checks=len(valid),
        exact_validation_fp_budget=int((valid.validation_fp_slack==0).sum()),below_budget=int((valid.validation_fp_slack>0).sum()),
        zero_fp_budgets=int((valid.fp_budget==0).sum()),all_feasible_recall_zero=int(valid.all_feasible_recall_zero.sum()),
        primary_bce_confusion_count_checks=208,all_source_files_unchanged=True,
        dev_test_thresholds_identical_to_freeze=True,new_training=0,new_inference=0,new_hpo=0,new_calibration=0,
        new_threshold_fit_items=286,previous_recall_target_fit_items=1430,existing_six_policies_unchanged=True,
        finished_at=datetime.now(timezone.utc).isoformat())
    b.put(OUT/'validation.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[-1]=='prepare':prepare()
    else:fit();apply();validate()
