"""CPU-only 9/11/6 regrouping and internal-validation refit of group thresholds only."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
import sys,json,hashlib,time
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scripts.cxr_group_profiles import OVERVIEW_9_11_6 as GROUPS,PROFILE
from scripts.threshold_analysis import confusion,divide,best_threshold
OLD=ROOT/'reports/ml4h_findings/analyses/objective_effect_decomposition_20260906'
OUT=ROOT/'reports/ml4h_findings/analyses/overview_group_revision_20260906'
V=ROOT/'reports/ml4h_findings/visualizations'
LOSSES=('bce','hill','focal','cb','db','asl','apl','ral','mfm','pgl','dr')
POLICIES=('fixed_0p5','global_micro','global_macro','group_micro','group_macro','per_class')
GROUP_OF={c:g for g,ids in GROUPS.items() for c in ids}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return pd.read_csv(p,float_precision='round_trip')
def csv(name,data):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(data).to_csv(p,index=False)
def js(name,data):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
def regroup(d):
 d=d.copy()
 if 'group' in d:d['legacy_group']=d['group'];d['group']=d.class_index.map(GROUP_OF)
 d['group_profile']=PROFILE
 return d

def main():
 OUT.mkdir(parents=True,exist_ok=True);start=time.time()
 protected={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'model/cxr_base.py',ROOT/'model/loss.py',ROOT/'scripts/threshold_analysis.py',ROOT/'config.yaml',V/'01_threshold/six_policies/metrics.csv',V/'01_threshold/six_policies/thresholds.csv',V/'05_layer_representatives/selection.json']}
 mapping=read(OLD/'audit/cxr_group_definition_comparison.csv');assert tuple(mapping.groupby('overview_cutoff_group').size().reindex(['head','medium','tail']))==(9,11,6)
 for group,ids in GROUPS.items():assert set(mapping[mapping.overview_cutoff_group==group].class_index)==set(ids)
 csv('group_definitions.csv',mapping)
 js('protocol.json',dict(started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),group_profile=PROFILE,groups=GROUPS,seed=42,batch=20,definition='positive images / all 264849 official training images: >10%, 1-10%, <1%',selection_reason='alignment with overview definition, fixed before revised performance comparison; post-hoc revision',fit_split='internal_validation',evaluate=['development','test'],refit_only=['group_micro','group_macro'],preserve=['checkpoint','HPO','scores','fixed_0p5','global_micro','global_macro','per_class','label_calibrator','case_alias','features','tsne'],dev_fit_sensitivity='legacy results preserved separately; no new dev-fitted policy is mixed into primary results',training_queue_unchanged=True))
 met=regroup(read(OLD/'calibration/class_metrics.csv'));fr=regroup(read(OLD/'calibration/f1_class_metrics.csv'))
 csv('calibration/class_metrics.csv',met);csv('calibration/f1_class_metrics.csv',fr)
 # Reuse all classwise quantities and parameters exactly, change group metadata only.
 for name in ['calibrator_parameters.csv','reliability_bins.csv','mapped_thresholds.csv','invariance_checks.csv']:
  csv('calibration/'+name,regroup(read(OLD/'calibration'/name)))
 metcols=['ap','auroc','brier','brier_positive','brier_negative','brier_balanced','ece','binary_nll'];groups=[];fgroups=[]
 for split in ['development','test']:
  for loss in LOSSES:
   for group,ids in {'all':tuple(range(26)),**GROUPS}.items():
    for stage in ['raw','calibrated']:
     d=met[(met.split==split)&(met.loss==loss)&met.class_index.isin(ids)&(met.stage==stage)]
     groups.append(dict(split=split,loss=loss,group=group,group_profile=PROFILE,stage=stage,labels=len(d),positive_label_occurrences_sum=int(d.positive_count.sum()),**{c:float(d[c].mean()) for c in metcols}))
    for policy in fr.policy.unique():
     d=fr[(fr.split==split)&(fr.loss==loss)&fr.class_index.isin(ids)&(fr.policy==policy)]
     fgroups.append(dict(split=split,loss=loss,group=group,group_profile=PROFILE,policy=policy,labels=len(d),macro_f1=float(d.f1.mean()),micro_f1=float(divide(2*d.tp.sum(),2*d.tp.sum()+d.fp.sum()+d.fn.sum())),tp_sum=int(d.tp.sum()),fp_sum=int(d.fp.sum()),fn_sum=int(d.fn.sum())))
 gm=pd.DataFrame(groups);gf=pd.DataFrame(fgroups)
 for col in metcols:
  bc=gm[gm.loss=='bce'].set_index(['split','group','stage']);raw=gm[gm.stage=='raw'].set_index(['split','loss','group'])
  gm['delta_'+col+'_vs_bce_same_stage']=[r[col]-bc.loc[(r.split,r.group,r.stage),col] for _,r in gm.iterrows()]
  gm['delta_'+col+'_vs_own_raw']=[r[col]-raw.loc[(r.split,r.loss,r.group),col] for _,r in gm.iterrows()]
 bc=gf[gf.loss=='bce'].set_index(['split','group','policy']);raw=gf.set_index(['split','loss','group','policy'])
 gf['delta_macro_f1_vs_bce_same_policy']=[r.macro_f1-bc.loc[(r.split,r.group,r.policy),'macro_f1'] for _,r in gf.iterrows()]
 gf['delta_macro_f1_vs_own_raw_policy']=[r.macro_f1-raw.loc[(r.split,r.loss,r.group,'raw_fixed_0p5' if '0p5' in r.policy else 'raw_per_label'),'macro_f1'] for _,r in gf.iterrows()]
 for split in ['development','test']:
  csv(f'calibration/{split}_group_metrics.csv',gm[gm.split==split]);csv(f'calibration/{split}_f1_group_metrics.csv',gf[gf.split==split])
 print('[REGROUP] Existing classwise AP/calibration/F1 regrouped; no calibration or ranking recomputation.',flush=True)
 # Existing fixed/global/per-label confusion counts remain authoritative.
 oldcm=read(V/'02_class_review/class_metrics.csv');base=oldcm[~oldcm.policy.isin(['group_micro','group_macro'])].copy();base=regroup(base)
 prior={(r['loss'],r['split']):r for r in json.loads((OLD/'source_integrity.json').read_text())['checks']}
 newrows=[];ths=[];curves=[];sourcechecks=[];thresholdchanges=[]
 for loss in LOSSES:
  audit=json.loads((V/f'01_threshold/six_policies/{loss}/audit.json').read_text());cp=audit['checkpoint_sha256'];grid=np.asarray(audit['threshold_grid'],dtype=np.float32)
  def load(split):
   p=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{cp}/batch_20/{split}.npz';j=json.loads(p.with_suffix('.json').read_text());h=sha(p)
   assert h==prior[(loss,split)]['sha256']==j['bundle_sha256'] and j['checkpoint_sha256']==cp and j['evaluation_batch_size']==20 and j['seed']==42
   sourcechecks.append(dict(loss=loss,split=split,bundle_sha256=h,checkpoint_sha256=cp,unchanged_from_previous_audit=True))
   with np.load(p,allow_pickle=False) as z:return z['labels'].astype(bool),z['scores'],z['class_names'].tolist()
  y,p,names=load('internal_validation');counts=np.asarray([confusion(y,p>=t) for t in grid]);tp,fp,fn=counts[:,0],counts[:,1],counts[:,2];cf1=divide(2*tp,2*tp+fp+fn)
  policies={k:np.asarray(v,dtype=np.float32) for k,v in audit['thresholds'].items() if k in POLICIES}
  for average in ['micro','macro']:
   pol='group_'+average;vector=np.zeros(26,dtype=np.float32)
   for group,ids in GROUPS.items():
    ids=list(ids);objective=cf1[:,ids].mean(1) if average=='macro' else divide(2*tp[:,ids].sum(1),(2*tp[:,ids]+fp[:,ids]+fn[:,ids]).sum(1))
    selected=best_threshold(objective,grid);vector[ids]=selected
    for t,value in zip(grid,objective):curves.append(dict(loss=loss,group=group,policy=pol,threshold=float(t),validation_f1=float(value),selected=bool(t==selected),fit_split='internal_validation'))
   old=np.asarray(audit['thresholds'][pol],dtype=np.float32)
   thresholdchanges.append(dict(loss=loss,policy=pol,changed_labels=int((vector!=old).sum()),old_profile='chexfusion_8_10_8',new_profile=PROFILE))
   policies[pol]=vector
  for pol in POLICIES:
   if pol not in ['group_micro','group_macro']:np.testing.assert_array_equal(policies[pol],np.asarray(audit['thresholds'][pol],dtype=np.float32))
   for c,t in enumerate(policies[pol]):ths.append(dict(loss=loss,class_index=c,finding=names[c],group=GROUP_OF[c],policy=pol,threshold=float(t),fit_source='fixed' if pol=='fixed_0p5' else 'internal_validation',group_profile=PROFILE,operation='refit_group_only' if pol.startswith('group_') else 'unchanged_frozen_vector',checkpoint_sha256=cp))
  for split in ['development','test']:
   y,p,names=load(split);support=y.sum(0);negative=(~y).sum(0)
   for policy in ['group_micro','group_macro']:
    t=policies[policy];pred=p>=t;tp,fp,fn=confusion(y,pred);tn=negative-fp;f1=divide(2*tp,2*tp+fp+fn);precision=divide(tp,tp+fp);recall=divide(tp,support)
    for c,name in enumerate(names):newrows.append(dict(split=split,loss=loss,seed=42,evaluation_batch=20,policy=policy,class_index=c,finding=name,group=GROUP_OF[c],group_profile=PROFILE,legacy_group=oldcm[oldcm.class_index==c].group.iloc[0],threshold=float(t[c]),positive_support=int(support[c]),negative_support=int(negative[c]),tp=int(tp[c]),fp=int(fp[c]),fn=int(fn[c]),tn=int(tn[c]),f1=float(f1[c]),precision=float(precision[c]),recall=float(recall[c]),fn_rate=float(divide(fn[c],support[c])),fp_rate=float(divide(fp[c],negative[c]))))
  print(f'[GROUP FIT] {loss}: 2 internal-val group policies; frozen dev/test evaluation done',flush=True)
 cm=pd.concat([base,pd.DataFrame(newrows)],ignore_index=True);assert len(cm)==3432 and len(newrows)==1144
 csv('thresholds/class_metrics_six_policies.csv',cm);csv('thresholds/thresholds.csv',ths);csv('thresholds/validation_group_curves.csv',curves);csv('thresholds/changed_group_thresholds.csv',thresholdchanges)
 groupmetrics=[]
 for (split,loss,policy),d in cm.groupby(['split','loss','policy'],sort=False):
  for group,ids in {'all':tuple(range(26)),**GROUPS}.items():
   x=d[d.class_index.isin(ids)];tp=x.tp.sum();fp=x.fp.sum();fn=x.fn.sum();tn=x.tn.sum()
   values={'macro_f1':x.f1.mean(),'micro_f1':float(divide(2*tp,2*tp+fp+fn)),'macro_recall':x.recall.mean(),'macro_precision':x.precision.mean()}
   for metric,value in values.items():groupmetrics.append(dict(split=split,loss=loss,seed=42,evaluation_batch=20,group=group,group_profile=PROFILE,labels=len(x),policy=policy,metric=metric,value=float(value),tp_sum=int(tp),fp_sum=int(fp),fn_sum=int(fn),tn_sum=int(tn),positive_label_occurrences_sum=int(x.positive_support.sum()),threshold_source='fixed' if policy=='fixed_0p5' else 'internal_validation'))
 mt=pd.DataFrame(groupmetrics);bc=mt[mt.loss=='bce'].set_index(['split','group','policy','metric']);mt['delta_vs_bce']=[r.value-bc.loc[(r.split,r.group,r.policy,r.metric),'value'] for _,r in mt.iterrows()];csv('thresholds/metrics.csv',mt)
 # Audit unchanged overall fixed/global/per-label F1, and compare profile impact explicitly.
 prior_mt=read(V/'01_threshold/six_policies/metrics.csv').set_index(['split','loss','group','policy','metric']);diff=[]
 for _,r in mt[mt.metric.isin(['macro_f1','micro_f1'])].iterrows():
  old=float(prior_mt.loc[(r.split,r.loss,r.group,r.policy,r.metric),'value']);diff.append(dict(split=r.split,loss=r.loss,group=r.group,policy=r.policy,metric=r.metric,legacy_8_10_8=old,overview_9_11_6=r.value,delta=r.value-old))
  if r.group=='all' and not r.policy.startswith('group_'):assert abs(r.value-old)<1e-12
 csv('audit/group_definition_metric_changes.csv',diff)
 # Same paired class quantities; only membership/group averages change.
 pp=regroup(read(OLD/'paired/class_transitions.csv'));csv('paired/class_transitions.csv',pp);pg=[]
 keys=['fn_to_tp','tp_to_fn','tp_to_tp','fn_to_fn','tn_to_fp','fp_to_tn','tn_to_tn','fp_to_fp']
 for (split,loss,policy),d in pp.groupby(['split','loss','policy'],sort=False):
  for group,ids in {'all':tuple(range(26)),**GROUPS}.items():
   x=d[d.class_index.isin(ids)];pg.append(dict(split=split,loss=loss,policy=policy,group=group,group_profile=PROFILE,label_count=len(x),positive_label_occurrences_sum=int(x.positive_support.sum()),negative_label_occurrences_sum=int(x.negative_support.sum()),**{k+'_sum':int(x[k].sum()) for k in keys},**{k+'_label_macro':float(x[k].mean()) for k in ['delta_ap','delta_f1','delta_recall','delta_precision','recovery_rate_positive','new_miss_rate_positive','new_alarm_rate_negative','resolved_alarm_rate_negative']},ap_gain_contribution_to_group_mean=float(x.delta_ap.clip(lower=0).sum()/len(x)),ap_loss_contribution_to_group_mean=float(x.delta_ap.clip(upper=0).sum()/len(x)),ap_net_mean=float(x.delta_ap.mean()),ap_improved_labels=int((x.delta_ap>0).sum()),ap_worsened_labels=int((x.delta_ap<0).sum())))
 csv('paired/group_transitions.csv',pg)
 # Class-level evidence for refreshed plots: all26 AP; existing PR/CDF are per-finding unchanged.
 diag=read(ROOT/'reports/ml4h_findings/analyses/loss_ranking_diagnosis/class_diagnostics.csv');diag['class_index']=diag.finding.map(dict(zip(mapping.finding,mapping.class_index)));diag=regroup(diag);csv('figures/class_ap_evidence_all26.csv',diag)
 tailnames=set(mapping[mapping.overview_cutoff_group=='tail'].finding)
 for name in ['pr_curve_points.csv','conditional_score_cdf.csv','operating_points.csv']:
  q=read(V/'04_tail_mechanisms'/name);q['group']=q.finding.map(dict(zip(mapping.finding,mapping.overview_cutoff_group)));q['group_profile']=PROFILE
  # Keep all8 existing findings, now explicitly6 Tail +2 Medium, with no point changes.
  csv('figures/'+name,q)
 assert all(sha(ROOT/p)==h for p,h in protected.items())
 js('audit/protected_legacy_files.json',protected);js('audit/source_bundles.json',sourcechecks)
 js('status.json',dict(status='completed',group_profile=PROFILE,losses=11,labels=26,group_sizes={k:len(v) for k,v in GROUPS.items()},group_policy_fits=22,new_group_class_rows=len(newrows),all_policy_class_rows=len(cm),threshold_rows=len(ths),paired_class_rows=len(pp),bundle_hash_checks=len(sourcechecks),old_primary_files_unchanged=True,all26_fixed_global_perlabel_f1_unchanged=True,calibrator_refits=0,new_inference=0,new_tsne_fits=0,new_cases=0,seconds=time.time()-start,completed_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()))
 print((OUT/'status.json').read_text(),flush=True)
if __name__=='__main__':main()
