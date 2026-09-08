from pathlib import Path
import ast,json,hashlib,sys
import numpy as np,pandas as pd
from PIL import Image
R=Path('/mnt/zvrs202/cshoon/CheXFusion');sys.path.insert(0,str(R))
from scripts.analyze_objective_effects import OUT
OLD=R/'reports/web_gpt_handoff/ml4h_ab_publication_20260906_181511'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
checks=[]
for name,h in json.loads((OLD/'VALIDATION.json').read_text())['protected_files_unchanged'].items():
 assert sha(R/name)==h,name
 checks.append(dict(source=name,sha256=h,verification='unchanged from completed publication audit'))
for f,h in json.loads((OLD/'FILE_SHA256.json').read_text()).items():
 assert sha(OLD/f)==h,f
checks.append(dict(source='previous publication packet',verification='all manifest entries unchanged'))
meta=json.loads((OLD/'audit/METADATA_PROVENANCE.json').read_text())
for split,h in meta['source_csv_sha256'].items():
 assert sha(R/f'data/cxr-lt-2023/{split}.csv')==h
checks.append(dict(source='development/test split CSV',verification='unchanged from metadata audit'))
def literal(p,var):
 for x in ast.parse(p.read_text()).body:
  if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id==var for t in x.targets):return ast.literal_eval(x.value)
a=literal(R/'model/cxr_base.py','SHOT_GROUPS');b=literal(R/'scripts/threshold_analysis.py','GROUPS')
assert {k:tuple(v) for k,v in a.items()}==b and list(map(len,a.values()))==[8,10,8]
# Use existing private identity map strictly locally; export only anonymous verdicts.
private=json.loads((R/'save/analysis_reports/ab-input-audit/source_audit_private.json').read_text())
casechecks=[]
for d in private:
 alias=d['alias'];png=OLD/f'images/{alias}.png'
 with Image.open(d['displayed_path']) as im:src=np.asarray(im.convert('RGB'))
 with Image.open(png) as im:shown=np.asarray(im.convert('RGB'))
 assert np.array_equal(src,shown)
 assert d['official_view']==d['metadata_view'] and d['metadata_id_match']
 casechecks.append(dict(alias=alias,view=d['official_view'],displayed_source_pixels_unchanged=True,metadata_identity_view_match=True,original_available=d['original_available'],historical_tensor_hash_available=False))
# Verify exported selected coordinates/decisions against existing authoritative case table.
coords=pd.read_csv(OUT/'figure2/existing_coordinates.csv',float_precision='round_trip');cases=pd.read_csv(OLD/'tables/original_44_rows_unchanged.csv',float_precision='round_trip')
for _,c in coords[coords.A_B_alias.notna()].iterrows():
 q=cases[(cases.case_alias==c.A_B_alias)&(cases.loss==c.model)].iloc[0]
 assert c.score==q.full_split_score and c.threshold==q.internal_validation_per_label_threshold and c.outcome==q.outcome
# Hashes already checked for all 33 NPZ by the calibration run; do not re-read them.
si=json.loads((OUT/'source_integrity.json').read_text());assert len(si['checks'])==33 and not si['changed_files']
# Source aggregate hashes, frozen policies, metadata and code provenance.
for rel in ['scripts/analyze_objective_effects.py','scripts/render_objective_figure2.py','scripts/paper_plot_style.py','scripts/audit_loss_ranking_and_splits.py','scripts/audit_ab_input_metadata.py','dataset/cxr_datamodule.py','dataset/cxr_dataset.py','dataset/transforms.py','dataset/image_cache.py','reports/ml4h_findings/visualizations/02_class_review/error_changes_vs_bce.csv','reports/ml4h_findings/visualizations/02_class_review/class_metrics.csv','reports/ml4h_findings/analyses/loss_ranking_diagnosis/class_diagnostics.csv','reports/ml4h_findings/analyses/loss_ranking_diagnosis/status.json']:
 checks.append(dict(source=rel,sha256=sha(R/rel),verification='current read-only source provenance'))
for loss in ('bce','hill','focal','cb','db','asl','apl','ral','mfm','pgl','dr'):
 p=R/f'reports/ml4h_findings/visualizations/01_threshold/six_policies/{loss}/audit.json';a=json.loads(p.read_text());checks.append(dict(source=str(p.relative_to(R)),sha256=sha(p),verification='reused frozen internal-validation policies',checkpoint_sha256=a['checkpoint_sha256']))
 for split,v in a['original_evaluation_checks'].items():
  p=Path(v['metrics_path']);m=json.loads(p.read_text());assert m['checkpoint_sha256']==a['checkpoint_sha256']
  checks.append(dict(source=str(p.relative_to(R)),sha256=sha(p),verification='stored full-split metrics checkpoint match'))
# Cross-check all paired marginals against the current raw full-split F1 counts.
fr=pd.read_csv(OUT/'calibration/f1_class_metrics.csv').set_index(['split','loss','class_index','policy'])
paired=pd.read_csv(OUT/'paired/class_transitions.csv')
for _,r in paired.iterrows():
 pol='raw_fixed_0p5' if r.policy=='fixed_0p5' else 'raw_per_label'
 for loss,prefix in [('bce','bce'),(r.loss,'alternative')]:
  f=fr.loc[(r.split,loss,r.class_index,pol)]
  for key in ['tp','fp','fn']:assert int(r[prefix+'_'+key])==int(f[key])
checks.append(dict(source='paired/class_transitions.csv vs calibration/f1_class_metrics.csv',verification='all1040 rows: BCE and alternative TP/FP/FN equal stored-full-split raw policy counts'))
# All current bundle JSON manifests must retain batch20/seed42/split/checkpoint/config.
old_status=json.loads((R/'reports/ml4h_findings/analyses/loss_ranking_diagnosis/status.json').read_text())
config_hash=sha(R/'config.yaml')
for row in old_status['sources']:
 p=R/f"save/analysis_predictions/basic/{row['loss']}/seed_42/checkpoint_{row['checkpoint_sha256']}/batch_20/{row['split']}.json"
 m=json.loads(p.read_text());assert m['status']=='completed' and m['seed']==42 and m['evaluation_batch_size']==20 and m['split']==row['split'] and m['loss']==row['loss']
 assert m['bundle_sha256']==row['bundle_sha256'] and m['checkpoint_sha256']==row['checkpoint_sha256'] and m['config_sha256']==config_hash
checks.append(dict(source='33 current bundle JSON manifests',verification='completed, seed42, batch20, split/loss, bundle/checkpoint/config hashes match'))
paired_status=json.loads((R/'reports/ml4h_findings/visualizations/02_class_review/status.json').read_text())
prior={(r['loss'],r['split']):r for r in old_status['sources']}
for row in paired_status['sources']:
 assert row['bundle_sha256']==prior[(row['loss'],row['split'])]['bundle_sha256']
 assert row['checkpoint_sha256']==prior[(row['loss'],row['split'])]['checkpoint_sha256']
checks.append(dict(source='02_class_review/status.json',sha256=sha(R/'reports/ml4h_findings/visualizations/02_class_review/status.json'),verification='22 original paired-analysis bundle/checkpoint hashes match unchanged audited bundles'))
# Current original DICOM-derived metadata hash matches the completed identity/view audit.
import yaml
cfg=yaml.safe_load((R/'config.yaml').read_text())['data']['datamodule_cfg']
cohort_meta=json.loads((R/'save/analysis_reports/linked-visuals-seed42/development_cohort.json').read_text())
metadata=Path(cohort_meta['data_dir'])/meta['metadata_basename']
assert sha(metadata)==meta['metadata_sha256']
checks.append(dict(source=meta['metadata_basename'],sha256=meta['metadata_sha256'],verification='unchanged DICOM-derived metadata from completed 4-case identity/view audit'))
(OUT/'audit').mkdir(exist_ok=True)
(OUT/'audit/server_final_checks.json').write_text(json.dumps(dict(status='passed',groups=b,checks=checks,cases=casechecks,source_integrity_checks_reused=33,threshold_checks_reused=66,no_repeated_threshold_fitting=True,no_new_image_inference=True,no_seed_queue_mutation=True,scope='server evidence checks, not historical tensor reconstruction'),indent=2)+'\n')
print('Server checks passed',len(checks),'source records and',len(casechecks),'anonymous images')
