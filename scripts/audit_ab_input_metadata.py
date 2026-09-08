"""Read-only fixed-case metadata and preprocessing checks; private output stays local."""
from pathlib import Path
import json,sys,gzip,hashlib
import numpy as np,pandas as pd,yaml
from PIL import Image
sys.path.insert(0,'/mnt/zvrs202/cshoon/CheXFusion')
from dataset.image_cache import _cache_path,_resized_jpeg_path,_read_expected_image
R=Path('/mnt/zvrs202/cshoon/CheXFusion');cfg=yaml.safe_load((R/'config.yaml').read_text())['data']['datamodule_cfg'];cfg['resized_cache_dir']=str((R/cfg['resized_cache_dir']).resolve())
rows=[];ids={}
for split in ('development','test'):
 private=R/'save/analysis_reports/linked-visuals-seed42';cm=json.loads((private/f'{split}_cohort.json').read_text());c=np.load(private/f'{split}_cohort.npz',allow_pickle=False);df=pd.read_csv(R/f'data/cxr-lt-2023/{split}.csv');cfg['data_dir']=cm['data_dir']
 for letter,fi,event in [('A',1,'recovered'),('B',0,'lost')]:
  case=next(x for x in cm['cases'] if x['finding_index']==fi and x['event']==event);row=case['row'];alias=('DEV' if split=='development' else 'TEST')+'-'+letter
  d=df.iloc[int(c['indices'][row])];assert d.dicom_id==c['dicom_id'][row] and d.subject_id==c['subject_id'][row] and d.path==c['image_path'][row]
  np.testing.assert_array_equal(d[c['class_names']].to_numpy(dtype=int),c['labels'][row])
  original=Path(cm['data_dir'])/str(c['image_path'][row]);legacy=_resized_jpeg_path(original,1024);central=_cache_path(cfg,original)
  input_path=None;origin=None
  for p,kind in [(central,'central_cache'),(legacy,'source_side_1024_JPEG')]:
   if p.is_file():
    try: arr=_read_expected_image(p,(1024,1024,3));input_path=p;origin=kind;break
    except OSError:pass
  displayed=original if original.is_file() else next(p for p in [legacy,central] if p.is_file())
  with Image.open(displayed) as im:ds=im.size
  osize=None
  if original.is_file():
   with Image.open(original) as im:osize=im.size
  others=df[df.study_id==d.study_id];same=bool((others[list(c['class_names'])].to_numpy()==c['labels'][row]).all())
  r=dict(alias=alias,split=split,official_view=d.ViewPosition,view_code_meaning=d.ViewCodeSequence_CodeMeaning,original_size=osize,displayed_size=ds,current_input_kind=origin,input_size=[1024,1024],original_available=original.is_file(),displayed_is_current_input=displayed==input_path,same_decoded_pixels=(bool(np.array_equal(_read_expected_image(displayed,(1024,1024,3)),arr)) if ds==(1024,1024) and input_path else False),same_study_image_count=len(others),same_study_views=sorted(others.ViewPosition.astype(str).unique()),same_26_labels_for_all_study_views=same,subject_id=str(d.subject_id),dicom_id=str(d.dicom_id),study_id=str(d.study_id),original_path=str(original),displayed_path=str(displayed),input_path=str(input_path))
  rows.append(r);ids[d.dicom_id]=r
meta=Path(cfg['data_dir'])/'mimic-cxr-2.0.0-metadata.csv.gz_.gstmp'
print('metadata file bytes',meta.stat().st_size)
try:
 for chunk in pd.read_csv(meta,compression='gzip',chunksize=50000):
  for _,d in chunk[chunk.dicom_id.isin(ids)].iterrows():
   r=ids[d.dicom_id];r['metadata_view']=str(d.ViewPosition);r['metadata_original_size']=[int(d.Columns),int(d.Rows)];r['metadata_id_match']=str(d.subject_id)==r['subject_id'] and str(d.study_id)==r['study_id']
 print('metadata gzip full read successful')
except Exception as e:print('metadata read issue',type(e).__name__,str(e)[:100])
out=R/'save/analysis_reports/ab-input-audit/source_audit_private.json'
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(rows,indent=2))
for r in rows:print({k:v for k,v in r.items() if not any(x in k for x in ('path','_id'))})

# Reconstruct only preprocessing for available originals; never run a model.
import cv2
for r in rows:
 r['original_to_current_cache_replay']='not_checkable_original_JPEG_unavailable'
 if r['original_available']:
  src=cv2.imread(r['original_path'],cv2.IMREAD_COLOR)
  resized=cv2.resize(src,(1024,1024),interpolation=cv2.INTER_LANCZOS4)
  ok,encoded=cv2.imencode('.jpg',resized);assert ok
  expected=cv2.imdecode(encoded,cv2.IMREAD_COLOR)
  actual=cv2.imread(r['input_path'],cv2.IMREAD_COLOR)
  r['original_to_current_cache_replay']='exact_decoded_pixel_match' if np.array_equal(expected,actual) else 'mismatch'
  r['cache_replay_max_abs']=int(np.abs(expected.astype(int)-actual.astype(int)).max())
out.write_text(json.dumps(rows,indent=2))
