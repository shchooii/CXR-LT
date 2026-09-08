"""Audit existing seed42 outputs and export anonymous dev-positive decision evidence."""
from pathlib import Path
import sys,json,secrets,shutil,hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scripts.linked_visual_analysis import bundle,digest,write_json
from scripts.overview_tail_features import PRIVATE,PUBLIC
from scripts.revise_overview_groups import OUT as PRIOR,LOSSES,read
OUT=ROOT/'reports/ml4h_findings/analyses/dev_lung_decision_scatter_20260906'
PROFILE='overview_train_prevalence_9_11_6'

def put(name,value):write_json(OUT/name,value)
def csv(name,data):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(data).to_csv(p,index=False)
def copy(source,name):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,p)

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 b,bmeta,ba=bundle('bce','development');a,ameta,aa=bundle('apl','development')
 for k in ['dicom_id','subject_id','labels','class_names']:np.testing.assert_array_equal(b[k],a[k])
 frame=pd.read_csv(ROOT/'data/cxr-lt-2023/development.csv');np.testing.assert_array_equal(frame.dicom_id.astype(str).to_numpy(),b['dicom_id'])
 np.testing.assert_array_equal(frame[list(b['class_names'])].to_numpy(),b['labels'])
 ci=list(b['class_names']).index('Lung Lesion');y=b['labels'][:,ci].astype(bool)
 t=[np.float32(v['thresholds']['per_class'][ci]) for v in [ba,aa]]
 bs=b['scores'][:,ci];aps=a['scores'][:,ci];bp=bs>=t[0];ap=aps>=t[1]
 transitions=np.where(bp,np.where(ap,'TP_to_TP','TP_to_FN'),np.where(ap,'FN_to_TP','FN_to_FN'))
 counts=pd.Series(transitions[y]).value_counts().to_dict();expected={'TP_to_TP':30,'FN_to_TP':15,'TP_to_FN':31,'FN_to_FN':294}
 assert counts==expected,(counts,expected)
 assert len(y)==36769 and int(y.sum())==370 and int((~y).sum())==36399
 neg_new=int((~y&~bp&ap).sum());neg_resolved=int((~y&bp&~ap).sum())
 assert neg_new==161 and neg_resolved==461
 paired=read(PRIOR/'paired/class_transitions.csv');pr=paired[(paired.split=='development')&(paired.loss=='apl')&(paired.finding=='Lung Lesion')&(paired.policy=='per_class')].iloc[0]
 for key,val in [('tp_to_tp',30),('fn_to_tp',15),('tp_to_fn',31),('fn_to_fn',294),('tn_to_fp',161),('fp_to_tn',461)]:assert pr[key]==val
 with np.load(PRIVATE/'development_cohort.npz',allow_pickle=False) as z:
  cohort_ids=z['indices'];np.testing.assert_array_equal(b['dicom_id'][cohort_ids],z['dicom_id']);assert len(cohort_ids)==86
 cm=json.loads((PRIVATE/'development_cohort.json').read_text());case_indices={int(cohort_ids[c['row']]):c['alias'] for c in cm['cases']}
 coords=read(PUBLIC/'new_lung_lesion_coordinates.csv');cd=coords[(coords.split=='development')&(coords.model=='bce')].reset_index(drop=True)
 assert len(cd)==len(cohort_ids)
 point_keys={int(idx):cd.iloc[i].anonymous_point_key for i,idx in enumerate(cohort_ids)}
 mapping_path=PRIVATE/'dev_positive_random_key_mapping_private.json'
 if mapping_path.exists():mapping=json.loads(mapping_path.read_text())
 else:mapping={k:{} for k in ['image','patient','study']}
 def key(kind,value):
  value=str(value)
  if value not in mapping[kind]:mapping[kind][value]=kind[0].upper()+'-'+secrets.token_hex(8)
  return mapping[kind][value]
 rows=[]
 for i in np.flatnonzero(y):
  row=frame.iloc[i]
  rows.append(dict(anonymous_image_key=key('image',row.dicom_id),anonymous_patient_key=key('patient',int(row.subject_id)),anonymous_study_key=key('study',int(row.study_id)),dataset_label=1,bce_score=float(bs[i]),apl_score=float(aps[i]),bce_threshold=float(t[0]),apl_threshold=float(t[1]),bce_prediction=int(bp[i]),apl_prediction=int(ap[i]),transition=transitions[i],case_alias=case_indices.get(int(i),''),in_existing_tsne_cohort=bool(i in point_keys),view_position=str(row.ViewPosition) if pd.notna(row.ViewPosition) else 'UNKNOWN',existing_tsne_point_key=point_keys.get(int(i),'')))
 write_json(mapping_path,mapping)
 rows=pd.DataFrame(rows).sort_values('anonymous_image_key').reset_index(drop=True);assert len(rows)==370 and rows.anonymous_image_key.nunique()==370 and rows.in_existing_tsne_cohort.sum()==43
 csv('dev_lung_lesion_positive_scores.csv',rows)
 original=read(PUBLIC/'all11_new_AB_decisions.csv');identity=[]
 for alias in ['DEV-A','DEV-B']:
  r=rows[rows.case_alias==alias].iloc[0]
  for loss,score,threshold,pred in [('bce',r.bce_score,r.bce_threshold,r.bce_prediction),('apl',r.apl_score,r.apl_threshold,r.apl_prediction)]:
   old=original[(original.case_alias==alias)&(original.loss==loss)].iloc[0]
   assert score==old.full_split_score and threshold==old.internal_validation_per_label_threshold and bool(pred)==(old.outcome=='TP')
   identity.append(dict(case_alias=alias,alias_version='overview_lung_lesion_viewmatched_v2',loss=loss,anonymous_image_key=r.anonymous_image_key,anonymous_patient_key=r.anonymous_patient_key,anonymous_study_key=r.anonymous_study_key,existing_tsne_point_key=r.existing_tsne_point_key,stored_score=score,threshold=threshold,outcome=old.outcome,source_score_threshold_exact_match=True,view_position=r.view_position))
 csv('audit/AB_identity_score_checks.csv',identity)
 met=read(PRIOR/'calibration/class_metrics.csv');fc=read(PRIOR/'thresholds/class_metrics_six_policies.csv');full=[]
 for loss,pred in [('bce',bp),('apl',ap)]:
  f=fc[(fc.split=='development')&(fc.loss==loss)&(fc.finding=='Lung Lesion')&(fc.policy=='per_class')].iloc[0];m=met[(met.split=='development')&(met.loss==loss)&(met.finding=='Lung Lesion')&(met.stage=='raw')].iloc[0]
  computed={'tp':int((y&pred).sum()),'fp':int((~y&pred).sum()),'fn':int((y&~pred).sum()),'tn':int((~y&~pred).sum())}
  for k,v in computed.items():assert v==f[k]
  full.append(dict(split='development',seed=42,evaluation_batch=20,group_profile=PROFILE,finding='Lung Lesion',loss=loss,policy='per_class',images=len(y),positives=int(y.sum()),negatives=int((~y).sum()),**computed,precision=f.precision,recall=f.recall,F1=f.f1,AP=m.ap,AUROC=m.auroc))
 assert full[0]['tp']==61 and full[1]['tp']==45 and full[0]['fp']==654 and full[1]['fp']==354
 csv('full_split_metrics.csv',full);put('transition_counts.json',dict(positive=counts,positive_total=370,negative_total=36399,new_FP=neg_new,resolved_FP=neg_resolved,negative_transition_source='full saved dev split; not positive scatter',operator='score >= float32 stored threshold'))
 views=read(PUBLIC/'new_AB_view_input_label.csv');csv('audit/AB_view_input_label.csv',views[views.case_alias.isin(['DEV-A','DEV-B'])])
 for alias in ['DEV-A','DEV-B','TEST-A','TEST-B']:
  p=PUBLIC/'images'/f'{alias}.png';row=views[views.case_alias==alias].iloc[0];assert digest(p)==row.png_sha256;copy(p,f'images/{alias}.png')
 for name in ['all11_new_AB_decisions.csv','new_AB_view_input_label.csv','new_lung_lesion_coordinates.csv','new_lung_lesion_silhouette.csv','feature_provenance.json','development_cases.pdf','test_cases.pdf']:
  copy(PUBLIC/name,'existing_cases/'+name)
 put('audit/source_provenance.json',dict(seed=42,evaluation_batch=20,group_profile=PROFILE,split='development',finding='Lung Lesion',class_index=ci,labels=26,source_csv_sha256=digest(ROOT/'data/cxr-lt-2023/development.csv'),models={loss:dict(checkpoint_sha256=audit['checkpoint_sha256'],prediction_bundle_sha256=meta['bundle_sha256'],internal_validation_per_label_threshold=float(th),threshold_fit_source='frozen internal validation; source audits preserved separately') for loss,audit,meta,th in [('bce',ba,bmeta,t[0]),('apl',aa,ameta,t[1])]},alias_version='overview_lung_lesion_viewmatched_v2',random_key_mapping='private server-only persistent cryptographic random mapping; no raw identifiers or reversible mapping shared',tsne_positive_images=43,tsne_total_images=86,positive_scatter_images=370,new_inference=False,new_fits=False))
 # Existing seed42 evidence for the nonblocking multi-seed follow-up.
 seedrows=[]
 for split in ['development','test']:
  table=read(PRIOR/f'tables/{split}_11_loss_main.csv')
  for _,r in table.iterrows():
   for group in ['all','head','medium','tail']:
    for metric,col in [('mAP','mAP'),('Macro-F1','MacroF1')]:seedrows.append(dict(seed=42,loss=r.loss.lower(),split=split,group=group,metric=metric,value=r[group+'_'+col],group_profile=PROFILE,threshold_policy='per_class' if metric=='Macro-F1' else 'not_applicable',evaluation_batch=20))
 assert len(seedrows)==176;csv('results/seed42_metrics.csv',seedrows)
 for source,name in [('group_definitions.csv','group_manifest.csv'),('thresholds/metrics.csv','policies/seed42_group_metrics.csv'),('thresholds/class_metrics_six_policies.csv','policies/seed42_class_metrics.csv'),('thresholds/thresholds.csv','policies/seed42_thresholds.csv'),('audit/source_bundles.json','audit/seed42_bundle_hashes.json')]:copy(PRIOR/source,name)
 seed_snapshot()
 release_audit()
 put('audit/prepare_status.json',dict(status='passed',positive_rows=370,positive_transition_counts=counts,negative_transition_counts_match=True,AB_score_checks=4,unique_patients=int(rows.anonymous_patient_key.nunique()),existing_tsne_positive_rows=43,seed42_primary_rows=176,new_inference=0,new_fits=0))
 print(json.dumps(dict(output=str(OUT),positive_counts=counts,full_split=full),indent=2))

def seed_snapshot():
 from scripts import run_basic_v7_completion as campaign
 d=json.loads(campaign.CAMPAIGN_STATE.read_text());completed={str(p.resolve()) for p in campaign._completed_replica_states(d)};rows=[]
 for seed in [43,44]:
  for loss in LOSSES:
   win=dict(d['frozen_winners'][loss]);win.setdefault('state',win.get('source_state'));job=campaign.seed_job(loss,seed,win);path=Path(job['state']);state=json.loads(path.read_text()) if path.exists() else {};statuses=[v.get('status','unknown') for rung in state.get('rungs',{}).values() for v in rung.get('trials',{}).values()]
   done=str(path.resolve()) in completed
   rows.append(dict(seed=seed,loss=loss,training_complete=done,training_status='completed' if done else ','.join(statuses) or 'not_started',development_complete=False,test_complete=False,state_sha256=digest(path) if path.exists() else ''))
 for split in ['development','test']:
  p=ROOT/f'save/orchestration/evaluations/basic-v7-replicas-nightly/{split}/state.json'
  if p.exists():
   runs=json.loads(p.read_text()).get('runs',{})
   done_sources={str(Path(v['source_state']).resolve()) for v in runs.values() if v.get('status')=='completed' and v.get('source_state')}
   for r in rows:
    win=dict(d['frozen_winners'][r['loss']]);win.setdefault('state',win.get('source_state'));path=campaign.seed_job(r['loss'],r['seed'],win)['state'];r[split+'_complete']=str(path.resolve()) in done_sources
 csv('followup/seed43_44_status.csv',rows)
 put('followup/status.json',dict(checked_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),seeds={str(s):dict(training_complete=sum(r['training_complete'] for r in rows if r['seed']==s),dev_complete=sum(r['development_complete'] for r in rows if r['seed']==s),test_complete=sum(r['test_complete'] for r in rows if r['seed']==s),target=11) for s in [43,44]},training_or_queue_modified=False,three_seed_mean_SD_available=False,reason='all requested seed results not yet complete; do not fabricate missing rows or partial three-seed statistics'))

def release_audit():
 cxr=Path('/mnt/zvrs202/mixlab/mixlab/tabular/shchoi/data/physionet.org/files/cxr-lt-iccv-workshop-cvamd/2.0.0');jpg=Path('/mnt/zvrs202/mixlab/mixlab/tabular/shchoi/data/mimic-cxr-2.0.0/mimic-cxr-jpg-2.0.0.physionet.org')
 sums={line.split()[1]:line.split()[0] for line in (cxr/'SHA256SUMS.txt').read_text().splitlines() if line.strip()};rows=[]
 for split in ['train','development','test']:
  p=ROOT/f'data/cxr-lt-2023/{split}.csv';h=digest(p);assert h==sums[f'cxr-lt-2023/{split}.csv'];rows.append(dict(dataset='CXR-LT',release='2.0.0',subset='cxr-lt-2023',file=split+'.csv',sha256=h,download_manifest_sha256=sums[f'cxr-lt-2023/{split}.csv'],matches=True))
 jsums={line.split()[1]:line.split()[0] for line in (jpg/'SHA256SUMS.txt').read_text().splitlines() if line.strip()}
 for basename in ['README','mimic-cxr-2.0.0-metadata.csv.gz','mimic-cxr-2.0.0-split.csv.gz','mimic-cxr-2.0.0-chexpert.csv.gz','mimic-cxr-2.0.0-negbio.csv.gz']:
  p=jpg/basename
  if not p.exists():p=jpg/(basename+'_.gstmp')
  h=digest(p);assert h==jsums[basename];rows.append(dict(dataset='MIMIC-CXR-JPG',release='2.0.0',subset='image source and metadata',file=basename,sha256=h,download_manifest_sha256=jsums[basename],matches=True))
 csv('release/verified_release_files.csv',rows)
 copy(cxr/'SHA256SUMS.txt','release/CXR_LT_download_SHA256SUMS.txt');copy(cxr/'index.html','release/CXR_LT_download_index.html');copy(ROOT/'data/cxr-lt-2023/index.html','release/CXR_LT_2023_local_index.html');copy(jpg/'SHA256SUMS.txt','release/MIMIC_JPG_download_SHA256SUMS.txt')
 # Do not copy README's example raw IDs into the handoff; retain just its identifying header.
 (OUT/'release/MIMIC_JPG_README_header.txt').write_text((jpg/'README').read_text().splitlines()[0]+'\n')
 put('release/provenance.json',dict(CXR_LT_release='2.0.0',used_subset='cxr-lt-2023',MIMIC_CXR_JPG_release='2.0.0',evidence='local downloaded directory indices and manifest checksum matches; not inferred from current web version',all_8_checks_passed=True,limitation='release verification of split/metadata files, not a checksum audit of every image in the dataset'))

if __name__=='__main__':main()
