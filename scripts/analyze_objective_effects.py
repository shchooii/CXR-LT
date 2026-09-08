"""Post-hoc CPU sigmoid calibration and paired transitions on frozen seed42 scores."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
import sys,json,hashlib,re,time
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score
from scripts.threshold_analysis import GROUPS
V=ROOT/'reports/ml4h_findings/visualizations';A=ROOT/'reports/ml4h_findings/analyses'
OUT=A/'objective_effect_decomposition_20260906'
LOSSES=('bce','hill','focal','cb','db','asl','apl','ral','mfm','pgl','dr')
EPS=1e-12;AMIN=1e-8
OPTIONS=dict(maxiter=2000,maxls=50,ftol=1e-12,gtol=1e-8)
GROUP_OF={i:k for k,v in GROUPS.items() for i in v}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(name,data):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
def csv(name,rows):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(p,index=False)
def logit(p):
 p=np.clip(np.asarray(p,dtype=np.float64),EPS,1-EPS);return np.log(p)-np.log1p(-p)
def load(loss,split,prior,checks):
 audit=json.loads((V/f'01_threshold/six_policies/{loss}/audit.json').read_text());cp=audit['checkpoint_sha256']
 p=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{cp}/batch_20/{split}.npz';m=json.loads(p.with_suffix('.json').read_text())
 # Only hashes are checked; completed CSV membership/patient/66-policy audits are reused.
 h=sha(p);q=prior[(loss,split)]
 if h!=q['bundle_sha256'] or cp!=q['checkpoint_sha256']:raise RuntimeError(f'Changed bundle {loss}/{split}; targeted re-audit required before use')
 assert m['bundle_sha256']==h
 checks.append(dict(loss=loss,split=split,sha256=h,unchanged_since_completed_audit=True,membership_audit_reused=True,threshold_audit_reused=True))
 with np.load(p,allow_pickle=False) as z:
  assert 'logits' not in z.files
  y=z['labels'].astype(bool);s=z['scores'].astype(np.float64);t=z['checkpoint_thresholds'].astype(np.float64);classes=z['class_names'].tolist()
 metrics=None
 if split!='internal_validation':
  mp=Path(audit['original_evaluation_checks'][split]['metrics_path']);payload=json.loads(mp.read_text());assert payload['checkpoint_sha256']==cp
  metrics=payload['metrics']
 return y,s,t,classes,metrics

def fit(z,y):
 def fg(theta):
  a,b=theta;l=a*z+b;res=expit(l)-y
  return float(np.mean(np.logaddexp(0,l)-y*l)),np.array([np.mean(res*z),np.mean(res)])
 x=minimize(fg,np.array([1.,0.]),jac=True,method='L-BFGS-B',bounds=[(AMIN,None),(None,None)],options=OPTIONS)
 value,grad=fg(x.x);projected=grad.copy()
 if x.x[0]<=AMIN*(1+1e-6) and grad[0]>0:projected[0]=0
 return x,value,float(np.max(np.abs(projected)))
def f1(y,pred):
 tp=int(np.sum(y&pred));fp=int(np.sum(~y&pred));fn=int(np.sum(y&~pred));tn=int(np.sum(~y&~pred))
 return dict(tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,recall=tp/(tp+fn) if tp+fn else 0.,precision=tp/(tp+fp) if tp+fp else 0.)
def reliability(y,p):
 edges=np.linspace(0,1,16);bid=np.searchsorted(edges[1:],p,side='left').clip(0,14);rows=[];ece=0.
 for k in range(15):
  sel=bid==k;n=int(sel.sum());pos=int(y[sel].sum());score=float(p[sel].mean()) if n else np.nan;freq=pos/n if n else np.nan
  rows.append(dict(bin_index=k,lower=edges[k],upper=edges[k+1],lower_inclusive=k==0,upper_inclusive=True,image_count=n,positive_count=pos,mean_score=score,observed_positive_fraction=freq))
  if n:ece+=n/len(y)*abs(score-freq)
 return rows,float(ece)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 protocol=dict(started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),seed=42,batch_size=20,losses=LOSSES,groups=GROUPS,
  fit_split='internal_validation',evaluation_splits=['development','test'],post_hoc=True,optimizer='scipy.optimize.minimize L-BFGS-B analytic gradient',options=OPTIONS,
  start=[1.,0.],slope_bound=[AMIN,None],intercept_bound=[None,None],objective='unweighted mean binary NLL per label; no regularization',
  input='stored probabilities; no logits in audited bundles',logit_dtype='float64',clip_epsilon=EPS,
  zero_support_rule='flag and retain identity; no alternate fit',failed_fit_rule='flag optimizer result; no alternative method or dev/test tuning',
  ECE='15 equal-width bins per binary label then label-macro average; first [0,1/15], others (lower,upper]; empty bin means missing',
  no_new_threshold_optimization=True,no_gpu=True,no_primary_result_overwrite=True)
 js('protocol.json',protocol)
 prior={(r['loss'],r['split']):r for r in json.loads((A/'loss_ranking_diagnosis/status.json').read_text())['sources']}
 params=[];metricsrows=[];frows=[];bins=[];invariants=[];checks=[];mapped=[];fitissues=[]
 for loss in LOSSES:
  y,s,t,classes,_=load(loss,'internal_validation',prior,checks);z=logit(s);pars=[]
  for c,name in enumerate(classes):
   yc=y[:,c].astype(float);zc=z[:,c];npos=int(yc.sum());nneg=len(yc)-npos
   complete_sep=bool(npos and nneg and zc[yc==1].min()>zc[yc==0].max())
   quasi_sep=bool(npos and nneg and zc[yc==1].min()>=zc[yc==0].max())
   if npos and nneg:
    opt,nll,pg=fit(zc,yc);a,b=opt.x;success=bool(opt.success);message=str(opt.message);nit=opt.nit
   else:a,b=1.,0.;success=False;message='single-label support absent: identity retained';nit=0;pg=np.nan;nll=float(np.mean(np.logaddexp(0,zc)-yc*zc))
   row=dict(loss=loss,class_index=c,finding=name,group=GROUP_OF[c],a=float(a),b=float(b),validation_images=len(yc),validation_positive=npos,validation_negative=nneg,
    validation_raw_nll=float(np.mean(np.logaddexp(0,zc)-yc*zc)),validation_calibrated_nll=nll,optimizer_success=success,iterations=int(nit),message=message,
    projected_gradient_inf=pg,slope_at_lower_bound=bool(a<=AMIN*(1+1e-6)),complete_separation=complete_sep,quasi_separation=quasi_sep,
    validation_clipped_low=int((s[:,c]<EPS).sum()),validation_clipped_high=int((s[:,c]>1-EPS).sum()))
   params.append(row);pars.append((a,b))
   if not success or complete_sep or quasi_sep or row['slope_at_lower_bound']:fitissues.append(row)
  csv('calibration/calibrator_parameters.csv',params)
  print(f'[FIT] {loss}: 26 labels; success={sum(r["optimizer_success"] for r in params if r["loss"]==loss)}/26',flush=True)
  for split in ('development','test'):
   y,s,t,classes,raw=load(loss,split,prior,checks);z=logit(s)
   for c,name in enumerate(classes):
    a,b=pars[c];yc=y[:,c];p=s[:,c];zc=z[:,c];l=a*zc+b;q=expit(l);tc=float(t[c]);tl=float(a*logit(tc)+b);tq=float(expit(tl))
    prefix='test_class/'+re.sub(r'[^a-zA-Z0-9_-]+','_',name).strip('_')+'_'
    base={k:loss if k=='loss' else split if k=='split' else c if k=='class_index' else name if k=='finding' else GROUP_OF[c] for k in ['loss','split','class_index','finding','group']}
    rawap=raw[prefix+'ap'];rawauc=raw[prefix+'auroc'];calap=float(average_precision_score(yc,q));calauc=float(roc_auc_score(yc,q))
    order=np.argsort(p,kind='stable');dp=np.diff(p[order]);dq=np.diff(q[order]);rawpred=p>=tc;mappedpred=q>=tq
    invariants.append(dict(**base,raw_ap=rawap,calibrated_ap=calap,delta_ap=calap-rawap,raw_auroc=rawauc,calibrated_auroc=calauc,delta_auroc=calauc-rawauc,
      strict_rank_reversals=int((dq<0).sum()),new_adjacent_ties=int(((dp>0)&(dq==0)).sum()),ties_split=int(((dp==0)&(dq!=0)).sum()),
      mapped_decisions_changed=int((rawpred!=mappedpred).sum()),mapped_latent_decisions_changed=int((rawpred!=(l>=tl)).sum()),clipped_low=int((p<EPS).sum()),clipped_high=int((p>1-EPS).sum()),
      calibrated_exact_zero=int((q==0).sum()),calibrated_exact_one=int((q==1).sum())))
    mapped.append(dict(**base,raw_per_label_threshold=tc,mapped_probability_threshold=tq,mapped_linear_threshold=tl))
    for stage,pp,ll in [('raw',p,zc),('calibrated',q,l)]:
     rel,ece=reliability(yc,pp)
     bins.extend(dict(**base,stage=stage,**r) for r in rel)
     if stage=='raw':
      # Existing ECE/Brier/AP values remain authoritative; only NLL/bin summaries are newly formed.
      vals={k:raw[prefix+k] for k in ('brier','brier_positive','brier_negative','brier_balanced','ece')}
      assert abs(ece-vals['ece'])<1e-12
      vals.update(ap=rawap,auroc=rawauc)
     else:
      sq=(pp-yc)**2;bp=float(sq[yc].mean());bn=float(sq[~yc].mean())
      vals=dict(brier=float(sq.mean()),brier_positive=bp,brier_negative=bn,brier_balanced=.5*(bp+bn),ece=ece,ap=calap,auroc=calauc)
     vals['binary_nll']=float(np.mean(np.logaddexp(0,ll)-yc*ll))
     metricsrows.append(dict(**base,stage=stage,images=len(yc),positive_count=int(yc.sum()),negative_count=int((~yc).sum()),**vals))
    for policy,pred in [('raw_fixed_0p5',p>=.5),('raw_per_label',rawpred),('calibrated_fixed_0p5',q>=.5),('calibrated_mapped_per_label',mappedpred)]:
     vals=f1(yc,pred)
     if policy=='raw_fixed_0p5':assert abs(vals['f1']-raw[prefix+'f1_0p5'])<1e-12
     if policy=='raw_per_label':assert abs(vals['f1']-raw[prefix+'f1_valopt'])<1e-12
     frows.append(dict(**base,policy=policy,images=len(yc),positive_count=int(yc.sum()),**vals))
  csv('calibration/invariance_checks.csv',invariants)
  print(f'[EVAL] {loss}: dev/test calibrated metrics and bins complete',flush=True)
 met=pd.DataFrame(metricsrows);fr=pd.DataFrame(frows)
 metcols=['ap','auroc','brier','brier_positive','brier_negative','brier_balanced','ece','binary_nll']
 mbase=met[met.loss=='bce'].set_index(['split','class_index','stage'])
 rbase=met[met.stage=='raw'].set_index(['loss','split','class_index'])
 for col in metcols:
  met['delta_'+col+'_vs_bce_same_stage']=[r[col]-mbase.loc[(r.split,r.class_index,r.stage),col] for _,r in met.iterrows()]
  met['delta_'+col+'_vs_own_raw']=[r[col]-rbase.loc[(r.loss,r.split,r.class_index),col] for _,r in met.iterrows()]
 csv('calibration/class_metrics.csv',met)
 csv('calibration/f1_class_metrics.csv',fr)
 csv('calibration/reliability_bins.csv',bins);csv('calibration/mapped_thresholds.csv',mapped)
 groups=[];fgroups=[]
 for split in ('development','test'):
  for loss in LOSSES:
   for group,ids in {'all':tuple(range(26)),**GROUPS}.items():
    for stage in ('raw','calibrated'):
     d=met[(met.loss==loss)&(met.split==split)&(met.class_index.isin(ids))&(met.stage==stage)]
     groups.append(dict(loss=loss,split=split,group=group,stage=stage,labels=len(d),label_positive_occurrences=int(d.positive_count.sum()),**{k:float(d[k].mean()) for k in metcols}))
    for policy in fr.policy.unique():
     d=fr[(fr.loss==loss)&(fr.split==split)&(fr.class_index.isin(ids))&(fr.policy==policy)]
     fgroups.append(dict(loss=loss,split=split,group=group,policy=policy,macro_f1=float(d.f1.mean()),micro_tp_sum=int(d.tp.sum()),micro_fp_sum=int(d.fp.sum()),micro_fn_sum=int(d.fn.sum()),label_positive_occurrences=int(d.positive_count.sum())))
 gm=pd.DataFrame(groups);gf=pd.DataFrame(fgroups)
 for c in metcols:
  base=gm[gm.loss=='bce'].set_index(['split','group','stage']);rawbase=gm[gm.stage=='raw'].set_index(['loss','split','group'])
  gm['delta_'+c+'_vs_bce_same_stage']=[r[c]-base.loc[(r.split,r.group,r.stage),c] for _,r in gm.iterrows()]
  gm['delta_'+c+'_vs_own_raw']=[r[c]-rawbase.loc[(r.loss,r.split,r.group),c] for _,r in gm.iterrows()]
 base=gf[gf.loss=='bce'].set_index(['split','group','policy'])
 gf['delta_macro_f1_vs_bce_same_policy']=[r.macro_f1-base.loc[(r.split,r.group,r.policy),'macro_f1'] for _,r in gf.iterrows()]
 for split in ('development','test'):
  csv(f'calibration/{split}_group_metrics.csv',gm[gm.split==split]);csv(f'calibration/{split}_f1_group_metrics.csv',gf[gf.split==split])
 # Reuse completed paired error counts; reconstruct remaining transitions algebraically.
 olderr=pd.read_csv(V/'02_class_review/error_changes_vs_bce.csv');oldcm=pd.read_csv(V/'02_class_review/class_metrics.csv');diag=pd.read_csv(A/'loss_ranking_diagnosis/class_diagnostics.csv')
 paired=[]
 for _,r in olderr[(olderr.loss!='bce')&olderr.policy.isin(['fixed_0p5','per_class'])].iterrows():
  def get(loss):return oldcm[(oldcm.loss==loss)&(oldcm.split==r.split)&(oldcm.policy==r.policy)&(oldcm.class_index==r.class_index)].iloc[0]
  b=get('bce');d=get(r.loss);dr=diag[(diag.loss==r.loss)&(diag.split==r.split)&(diag.finding==r.finding)].iloc[0]
  counts=dict(fn_to_tp=int(r.fn_recovered),tp_to_fn=int(r.tp_lost),tp_to_tp=int(b.tp-r.tp_lost),fn_to_fn=int(r.fn_persistent),tn_to_fp=int(r.fp_added),fp_to_tn=int(r.fp_removed),tn_to_tn=int(b.tn-r.fp_added),fp_to_fp=int(b.fp-r.fp_removed))
  assert min(counts.values())>=0
  assert counts['fn_to_tp']+counts['tp_to_tp']==d.tp and counts['tp_to_fn']+counts['fn_to_fn']==d.fn
  assert counts['tn_to_fp']+counts['fp_to_fp']==d.fp and counts['fp_to_tn']+counts['tn_to_tn']==d.tn
  assert counts['fn_to_tp']+counts['fn_to_fn']==b.fn and counts['tp_to_fn']+counts['tp_to_tp']==b.tp
  assert counts['tn_to_fp']+counts['tn_to_tn']==b.tn and counts['fp_to_tn']+counts['fp_to_fp']==b.fp
  paired.append(dict(split=r.split,loss=r.loss,policy=r.policy,class_index=r.class_index,finding=r.finding,group=r.group,positive_support=int(r.positive_support),negative_support=int(r.negative_support),
    bce_tp=int(b.tp),alternative_tp=int(d.tp),bce_fp=int(b.fp),alternative_fp=int(d.fp),bce_fn=int(b.fn),alternative_fn=int(d.fn),
    **counts,delta_ap=float(dr.delta_ap_vs_bce),delta_f1=float(d.f1-b.f1),delta_recall=float(d.recall-b.recall),delta_precision=float(d.precision-b.precision),
    recovery_rate_positive=counts['fn_to_tp']/r.positive_support,new_miss_rate_positive=counts['tp_to_fn']/r.positive_support,new_alarm_rate_negative=counts['tn_to_fp']/r.negative_support,resolved_alarm_rate_negative=counts['fp_to_tn']/r.negative_support,
    existing_paired_source='02_class_review/error_changes_vs_bce.csv; no cases selected',confusion_sum_checks_passed=True))
 pp=pd.DataFrame(paired);csv('paired/class_transitions.csv',pp);pg=[]
 for (split,loss,policy),dd in pp.groupby(['split','loss','policy'],sort=False):
  for group,ids in {'all':tuple(range(26)),**GROUPS}.items():
   d=dd[dd.class_index.isin(ids)];gains=d.delta_ap.clip(lower=0).sum()/len(d);losses=d.delta_ap.clip(upper=0).sum()/len(d)
   pg.append(dict(split=split,loss=loss,policy=policy,group=group,label_count=len(d),positive_label_occurrences_sum=int(d.positive_support.sum()),negative_label_occurrences_sum=int(d.negative_support.sum()),positive_support_mean=float(d.positive_support.mean()),
    **{k+'_sum':int(d[k].sum()) for k in counts},**{k+'_label_macro':float(d[k].mean()) for k in ['delta_ap','delta_f1','delta_recall','delta_precision','recovery_rate_positive','new_miss_rate_positive','new_alarm_rate_negative','resolved_alarm_rate_negative']},
    ap_gain_contribution_to_group_mean=float(gains),ap_loss_contribution_to_group_mean=float(losses),ap_net_mean=float(d.delta_ap.mean()),ap_improved_labels=int((d.delta_ap>0).sum()),ap_worsened_labels=int((d.delta_ap<0).sum())))
 csv('paired/group_transitions.csv',pg)
 inv=pd.DataFrame(invariants)
 js('source_integrity.json',dict(reused_prior_audit=str(A/'loss_ranking_diagnosis/status.json'),checks=checks,changed_files=[],repeated_membership_or_threshold_fits=False))
 js('calibration/fit_issues.json',fitissues)
 js('status.json',dict(status='completed',parameters=len(params),optimizer_successes=sum(r['optimizer_success'] for r in params),fit_issues=len(fitissues),class_stage_metrics=len(met),reliability_bin_rows=len(bins),paired_rows=len(pp),source_checks=len(checks),
  rank_reversals=int(inv.strict_rank_reversals.sum()),new_adjacent_ties=int(inv.new_adjacent_ties.sum()),mapped_decisions_changed=int(inv.mapped_decisions_changed.sum()),max_absolute_ap_change=float(inv.delta_ap.abs().max()),max_absolute_auc_change=float(inv.delta_auroc.abs().max()),finished_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()))
 print((OUT/'status.json').read_text(),flush=True)
if __name__=='__main__':main()
