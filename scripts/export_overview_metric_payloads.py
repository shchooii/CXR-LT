"""Full22 dev/test metric payloads: preserve class/global values, revise every group metric."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from scripts.revise_overview_groups import OUT,V,GROUPS,LOSSES,read,csv,js,sha
from scripts.cxr_group_profiles import PROFILE
cm=read(OUT/'thresholds/class_metrics_six_policies.csv');gm=pd.concat([read(OUT/f'calibration/{s}_group_metrics.csv') for s in ['development','test']]);auditrows=[];long=[]
for loss in LOSSES:
 au=json.loads((V/f'01_threshold/six_policies/{loss}/audit.json').read_text());cp=au['checkpoint_sha256']
 for split in ['development','test']:
  src=Path(au['original_evaluation_checks'][split]['metrics_path']);old=json.loads(src.read_text());metrics=dict(old['metrics']);updated=set()
  bp=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{cp}/batch_20/{split}.npz';manifest=json.loads(bp.with_suffix('.json').read_text());assert manifest['bundle_sha256']==old['prediction_bundle_sha256']
  with np.load(bp,allow_pickle=False) as z:y=z['labels'].astype(bool);p=z['scores']
  def assign(key,val):metrics[key]=float(val);updated.add(key)
  for group,ids in GROUPS.items():
   x=cm[(cm.split==split)&(cm.loss==loss)&(cm.group==group)&(cm.policy=='fixed_0p5')];c=gm[(gm.split==split)&(gm.loss==loss)&(gm.group==group)&(gm.stage=='raw')].iloc[0];tp=x.tp.sum();fp=x.fp.sum();fn=x.fn.sum();tn=x.tn.sum();cpv=x.precision.mean();cr=x.recall.mean();op=tp/(tp+fp) if tp+fp else 0.;orr=tp/(tp+fn);spec=x.tn/(x.tn+x.fp)
   vals=dict(ap=c.ap,auroc=c.auroc,cp=cpv,cr=cr,cf1=2*cpv*cr/(cpv+cr) if cpv+cr else 0.,macro_f1=x.f1.mean(),balanced_accuracy=.5*(x.recall+spec).mean(),micro_ap=average_precision_score(y[:,ids].reshape(-1),p[:,ids].reshape(-1)),micro_auroc=roc_auc_score(y[:,ids].reshape(-1),p[:,ids].reshape(-1)),op=op,**{'or':orr},of1=2*tp/(2*tp+fp+fn),valid_ap_classes=len(ids),valid_auc_classes=len(ids),map=c.ap,mauroc=c.auroc,f1_macro_0p5=x.f1.mean(),f1_micro_0p5=2*tp/(2*tp+fp+fn))
   f=cm[(cm.split==split)&(cm.loss==loss)&(cm.group==group)&(cm.policy=='per_class')];t=f.tp.sum();b=f.fp.sum();n=f.fn.sum();vals.update(f1_macro_valopt=f.f1.mean(),f1_micro_valopt=2*t/(2*t+b+n))
   for key in ['brier','brier_positive','brier_negative','brier_balanced','ece']:vals[key]=c[key]
   for key,val in vals.items():assign(f'test_{group}_{key}',val)
  groups=gm[(gm.split==split)&(gm.loss==loss)&(gm.stage=='raw')].set_index('group');assign('test_shot_avg_ap',groups.loc[['head','medium','tail'],'ap'].mean());assign('test_head_tail_ap_gap',groups.loc['head','ap']-groups.loc['tail','ap'])
  expected={k for k in old['metrics'] if any(k.startswith('test_'+g+'_') for g in GROUPS)}|{'test_shot_avg_ap','test_head_tail_ap_gap'}
  assert expected<=updated,expected-updated
  for k,v in old['metrics'].items():
   if k not in expected:assert metrics[k]==v or (np.isnan(metrics[k]) and np.isnan(v)),k
  payload=dict(status='completed',evaluation_split=split,seed=42,evaluation_batch_size=20,checkpoint_sha256=cp,group_profile=PROFILE,source_metrics_sha256=sha(src),prediction_bundle_sha256=manifest['bundle_sha256'],metrics=metrics,revision='group metrics revised from frozen predictions; class and nongroup values retained; legacy key prefix test_ denotes Lightning test loop for both evaluation splits; use evaluation_split',all_six_threshold_policies='../../thresholds/metrics.csv')
  js(f'evaluations/{split}/{loss}.json',payload);auditrows.append(dict(split=split,loss=loss,original_group_keys=len(expected),updated_group_keys=len(updated),non_group_metrics_exactly_unchanged=True,source_metrics_sha256=sha(src)))
  for k,v in metrics.items():long.append(dict(split=split,loss=loss,seed=42,evaluation_batch=20,group_profile=PROFILE,metric=k,value=v))
 print('[FULL METRICS]',loss,'dev/test group AP/AUC/calibration/F1 complete',flush=True)
csv('evaluations/all22_metrics_long.csv',long);csv('audit/full_metric_payload_checks.csv',auditrows)
