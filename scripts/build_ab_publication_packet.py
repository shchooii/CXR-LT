"""Re-layout fixed A/B images and package metadata checks; no model inference."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
from pathlib import Path
import sys,json,csv,hashlib,shutil,zipfile,ast
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import fitz
from scripts.paper_plot_style import apply_style
OLD=ROOT/'reports/web_gpt_handoff/ml4h_ab_cases_20260906_174240'
AUDIT=ROOT/'save/analysis_reports/ab-input-audit/source_audit_private.json'
NOW=datetime.now(ZoneInfo('Asia/Seoul'))
OUT=ROOT/'reports/web_gpt_handoff'/f'ml4h_ab_publication_{NOW:%Y%m%d_%H%M%S}'
V=ROOT/'reports/ml4h_findings/visualizations'
REPS=('bce','focal','cb','apl','mfm');DISPLAY=('bce','apl','mfm')
PROV=[];TYPO=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(name,text,sources=()):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
 PROV.append(dict(file=name,sha256=sha(p),operation='document or derived table',sources=list(sources)))
def cp(p,name):
 d=OUT/name;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d)
 PROV.append(dict(file=name,sha256=sha(d),operation='byte-identical copy',source=str(p.relative_to(ROOT))))
def csvout(name,rows,sources=()):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 PROV.append(dict(file=name,sha256=sha(p),operation='existing values plus requested audit fields',sources=list(sources)))
def save(fig,stem,aliases,source_rows,image_records=()):
 fig.canvas.draw();ren=fig.canvas.get_renderer();fw,fh=fig.canvas.get_width_height()
 sizes=[]
 for t in fig.findobj(plt.Text):
  if not t.get_visible() or not t.get_text():continue
  sizes.append(t.get_fontsize());bb=t.get_window_extent(ren)
  assert bb.x0>=-.5 and bb.y0>=-.5 and bb.x1<=fw+.5 and bb.y1<=fh+.5,(stem,t.get_text(),bb,fw,fh)
 assert min(sizes)>=8 and max(sizes)<=9
 for ext in ('pdf','png'):
  p=OUT/(stem+'.'+ext);p.parent.mkdir(parents=True,exist_ok=True)
  fig.savefig(p,dpi=300,bbox_inches=None,metadata={'Creator':'ML4H fixed A/B publication layout'} if ext=='pdf' else None)
  PROV.append(dict(file=str(p.relative_to(OUT)),sha256=sha(p),operation='layout only; unchanged displayed-image pixels and stored score/threshold',case_aliases=aliases,displayed_losses=source_rows,image_sources=list(image_records),source_case_table_sha256=sha(OLD/'02_case_tables/all_case_decisions.csv')))
 plt.close(fig)
 with fitz.open(OUT/(stem+'.pdf')) as doc:
  assert len(doc)==1 and abs(doc[0].rect.width-468)<.01
  spans=[s for b in doc[0].get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
  assert min(s['size'] for s in spans)>=7.99 and max(s['size'] for s in spans)<=9.01
  assert all(x[1]!='n/a' for x in doc[0].get_fonts())
  font_min=min(s['size'] for s in spans);text=doc[0].get_text()
 with Image.open(OUT/(stem+'.png')) as im:
  assert im.width==1950 and min(im.info.get('dpi',(0,0)))>=299.9
 TYPO.append(dict(file=stem+'.pdf',width_inches=6.5,min_font_pt=font_min,max_font_pt=max(sizes),vector_text=True,embedded_fonts=True,png_dpi=300,png_width_px=1950,all_text_in_canvas=True,case_aliases=aliases))
 return text

def main():
 OUT.mkdir(parents=True,exist_ok=False);apply_style(8)
 protected=[ROOT/'model/cxr_base.py',ROOT/'scripts/threshold_analysis.py',ROOT/'config.yaml',V/'01_threshold/six_policies/thresholds.csv',V/'01_threshold/six_policies/metrics.csv',V/'05_layer_representatives/selection.json']
 hashes={str(p.relative_to(ROOT)):sha(p) for p in protected}
 rows=list(csv.DictReader((OLD/'02_case_tables/all_case_decisions.csv').open()))
 data=json.loads(AUDIT.read_text());byalias={r['alias']:r for r in data}
 assert len(rows)==44 and len(byalias)==4
 for r in rows:
  r['score_minus_threshold']=format(float(r['full_split_score'])-float(r['internal_validation_per_label_threshold']),'.17g')
  outcome='TP' if float(r['full_split_score'])>=float(r['internal_validation_per_label_threshold']) else 'FN'
  assert r['outcome']==outcome and r['ground_truth_dataset_label']=='1'
 csvout('tables/all_11_loss_cases_with_margin.csv',rows)
 cp(OLD/'02_case_tables/all_case_decisions.csv','tables/original_44_rows_unchanged.csv')
 # Reconfirm frozen score/image/label correspondence from all 22 stored bundles.
 alignment=[]
 for loss in dict.fromkeys(r['loss'] for r in rows):
  a=json.loads((V/f'01_threshold/six_policies/{loss}/audit.json').read_text())
  for split in ('development','test'):
   p=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{a["checkpoint_sha256"]}/batch_20/{split}.npz';m=json.loads(p.with_suffix('.json').read_text())
   assert sha(p)==m['bundle_sha256'] and m['config_sha256']==hashes['config.yaml']
   with np.load(p,allow_pickle=False) as z:
    for alias,d in byalias.items():
     if d['split']!=split:continue
     matches=np.flatnonzero(z['dicom_id']==d['dicom_id']);assert len(matches)==1
     i=int(matches[0]);rr=next(x for x in rows if x['loss']==loss and x['case_alias']==alias)
     ci=z['class_names'].tolist().index(rr['finding'])
     assert str(z['subject_id'][i])==d['subject_id'] and Path(m['data_dir'])/str(z['image_path'][i])==Path(d['original_path'])
     assert int(z['labels'][i,ci])==1 and float(z['scores'][i,ci])==float(rr['full_split_score'])
     assert float(z['checkpoint_thresholds'][ci])==float(rr['internal_validation_per_label_threshold'])
     alignment.append(dict(case_alias=alias,loss=loss,split=split,image_id_subject_path_label_match=True,stored_score_exact_match=True,stored_threshold_exact_match=True,prediction_bundle_sha256=m['bundle_sha256'],checkpoint_sha256=m['checkpoint_sha256'],config_sha256_match=True))
 csvout('audit/full_split_alignment.csv',alignment)
 # Alias-only image/input metadata. Private paths and IDs are never copied.
 meta=[];imgprov={}
 for d in data:
  assert d['official_view']==d['metadata_view'] and d['metadata_id_match']
  if d['original_available']:assert d['original_size']==d['metadata_original_size'] and d['original_to_current_cache_replay']=='exact_decoded_pixel_match'
  source=Path(d['displayed_path']);dest=OUT/'images'/f'{d["alias"]}.png';dest.parent.mkdir(exist_ok=True)
  with Image.open(source) as im:
   arr=np.asarray(im).copy();mode=im.mode;clean=Image.fromarray(arr);clean.save(dest)
  with Image.open(dest) as im:np.testing.assert_array_equal(np.asarray(im),arr);assert not im.getexif()
  imgprov[d['alias']]=dict(case_alias=d['alias'],source_kind='original_JPEG' if d['original_available'] else 'existing_1024_evaluation_JPEG',source_JPEG_sha256=sha(source),decoded_pixel_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),width=arr.shape[1],height=arr.shape[0],mode=mode)
  PROV.append(dict(file=str(dest.relative_to(OUT)),sha256=sha(dest),operation='lossless PNG encoding of unchanged decoded JPEG pixels; no crop/resize/enhancement',**imgprov[d['alias']]))
  ow,oh=d['metadata_original_size'];dw,dh=d['displayed_size']
  meta.append(dict(case_alias=d['alias'],split=d['split'],official_ViewPosition=d['official_view'],official_ViewCodeSequence_CodeMeaning=d['view_code_meaning'],metadata_crosscheck='split CSV and MIMIC DICOM-derived metadata agree',original_width=ow,original_height=oh,original_size_source='metadata + original JPEG' if d['original_available'] else 'metadata only; original JPEG unavailable',displayed_width=dw,displayed_height=dh,displayed_source=imgprov[d['alias']]['source_kind'],evaluation_input_width=1024,evaluation_input_height=1024,evaluation_input_channels=3,feature_input_width=1024,feature_input_height=1024,resize='direct square resize; OpenCV INTER_LANCZOS4',pad='none',crop='none for evaluation/feature extraction',normalization='Albumentations Normalize defaults; RGB ImageNet mean/std; CHW',current_loader_source=d['current_input_kind'],same_image_all_11_prediction_bundles=True,same_label_all_11_prediction_bundles=True,displayed_equals_current_input_pixels=d['same_decoded_pixels'],original_to_current_cache_check=d['original_to_current_cache_replay'],past_input_tensor_hash_available=False,past_cache_identity='not recorded; exact historical tensor bytes not independently verifiable',study_images_in_split=d['same_study_image_count'],study_views=';'.join(d['same_study_views']),same_26_labels_across_available_study_images=d['same_26_labels_for_all_study_views'],cross_view_sharing_observed=d['same_study_image_count']>1,label_generation='study/report-derived labels delivered per image row',independent_image_adjudication='not available'))
 csvout('audit/alias_view_input_label.csv',meta)
 # Fixed 6.5-inch two-column panels: images and tables occupy disjoint regions.
 for split,prefix in [('test','TEST'),('development','DEV')]:
  fig=plt.figure(figsize=(6.5,4.7));aliases=[];ir=[]
  for j,letter in enumerate(('A','B')):
   alias=prefix+'-'+letter;aliases.append(alias);d=byalias[alias];ir.append(imgprov[alias]);x=.04+j*.50
   finding='Pleural Thickening (Tail)' if letter=='A' else 'Pleural Effusion (Head)'
   fig.text(x,.965,f'{alias} | {finding}',fontsize=9,va='top')
   fig.text(x,.92,f'Official view: {d["official_view"]} | Dataset label: 1',fontsize=8,va='top')
   ax=fig.add_axes([x,.32,.42,.56]);ax.set_axis_off()
   with Image.open(OUT/'images'/f'{alias}.png') as im:ax.imshow(np.asarray(im),cmap='gray',vmin=0,vmax=255,aspect='equal',interpolation='none')
   ta=fig.add_axes([x,.08,.42,.20]);ta.set_axis_off()
   # Right-aligned numeric columns prevent collision even near thresholds.
   for xpos,title,ha in [(0,'Loss','left'),(.48,'Score','right'),(.82,'Threshold','right'),(1,'Result','right')]:ta.text(xpos,.95,title,fontsize=8,ha=ha,va='top')
   for k,loss in enumerate(DISPLAY):
    r=next(r for r in rows if r['case_alias']==alias and r['loss']==loss);y=.70-k*.24
    for xpos,value,ha in [(0,loss.upper(),'left'),(.48,f'{float(r["full_split_score"]):.6f}','right'),(.82,f'{float(r["internal_validation_per_label_threshold"]):.6f}','right'),(1,r['outcome'],'right')]:ta.text(xpos,y,value,fontsize=8,ha=ha,va='top')
   assert ax.get_position().y0>ta.get_position().y1
  fig.text(.5,.025,'Fixed internal-validation thresholds | Whole images; no lesion localization',fontsize=8,ha='center')
  text=save(fig,f'panels/{split}_AB_6p5in',aliases,list(DISPLAY),ir)
  assert text.count('TP')+text.count('FN')==6
 # All 11 losses: two compact tables on each split page, 6 decimals + signed margin.
 for split,prefix in [('test','TEST'),('development','DEV')]:
  fig=plt.figure(figsize=(6.5,5.8));fig.text(.04,.974,f'{split.title()} | Retained A/B | All 11 frozen losses',fontsize=9,va='top')
  for j,letter in enumerate(('A','B')):
   alias=prefix+'-'+letter;d=byalias[alias];top=.92-j*.43
   fig.text(.04,top,f'{alias} | '+('Pleural Thickening' if letter=='A' else 'Pleural Effusion')+f' | {d["official_view"]} | Dataset label = 1',fontsize=9,va='top')
   pos=[.06,.35,.58,.83,.96];ha=['left','right','right','right','right'];titles=['Loss','Saved score','Fixed threshold','Score - threshold','Result']
   for x,t,h in zip(pos,titles,ha):fig.text(x,top-.044,t,fontsize=8,ha=h,va='top')
   for k,r in enumerate(r for r in rows if r['case_alias']==alias):
    y=top-.078-k*.0265
    vals=[r['loss'].upper(),f'{float(r["full_split_score"]):.6f}',f'{float(r["internal_validation_per_label_threshold"]):.6f}',f'{float(r["score_minus_threshold"]):+.6f}',r['outcome']]
    for x,t,h in zip(pos,vals,ha):fig.text(x,y,t,fontsize=8,ha=h,va='top')
  fig.text(.04,.025,'Displayed values rounded to 6 decimals; decisions retain full saved precision.',fontsize=8)
  save(fig,f'tables/{split}_11_loss_compact',[prefix+'-A',prefix+'-B'],list(dict.fromkeys(r['loss'] for r in rows)))
 cp(V/'05_layer_representatives/selection.json','audit/unchanged_layer_selection.json')
 tsne={}
 for p in (V/'05_layer_representatives/features/paper').glob('*_tsne_*.pdf'):
  cp(p,'unchanged_tsne/'+p.name);tsne[p.name]=sha(p)
 lines=['# 11-loss 고정 사례표','\nCSV는 기존 score/threshold 문자열을 그대로 유지하고 요청한 score−threshold만 추가했다. 판정은 저장 정밀도로 유지한다. 아래 표는 소수점6자리다.']
 for alias in byalias:
  lines+=['\n## '+alias,'\n|Loss|Score|Threshold|Score−threshold|Result|\n|---|---:|---:|---:|---|']
  for r in rows:
   if r['case_alias']==alias:lines.append(f'|{r["loss"].upper()}|{float(r["full_split_score"]):.6f}|{float(r["internal_validation_per_label_threshold"]):.6f}|{float(r["score_minus_threshold"]):+.6f}|{r["outcome"]}|')
 put('tables/CASE_TABLES.md','\n'.join(lines)+'\n')
 put('audit/VIEW_INPUT_LABEL.md','''# 촬영 방향·입력·label 대응 확인

네 alias 모두 split CSV의 dicom/subject/path/26개 label을 기존 cohort 및 11loss full-split bundle과 서버에서 대조했다. 저장 score와 checkpoint threshold도 44행 모두 정확히 일치한다. 원 ID와 경로는 전달물에 넣지 않았다. 다른 영상/view가 혼입된 불일치는 확인되지 않았다.

|Alias|공식 ViewPosition|원 크기 W×H|그림 크기|현재 평가 reader|
|---|---|---|---|---|
|DEV-A|LATERAL|2544×3056|2544×3056|central cache 1024×1024|
|DEV-B|AP|2544×3056|2544×3056|central cache 1024×1024|
|TEST-A|LATERAL|2544×3056 (metadata)|1024×1024|기존 source-side 1024 JPEG|
|TEST-B|AP|3056×2544 (metadata)|1024×1024|기존 source-side 1024 JPEG|

공식 view는 CXR-LT split CSV와 서버의 MIMIC DICOM-derived metadata 양쪽에서 일치한다. metadata 파일은 임시 확장자 이름이지만 gzip 전체 읽기에 성공했고 네 ID/subject/study 연결을 확인했다. Test 원 JPEG는 현재 서버에 없어 원 크기는 metadata Rows/Columns 근거다. ViewPosition과 Rows/Columns의 정의는 [MIMIC-CXR-JPG 공식 설명](https://physionet.org/content/mimic-cxr-jpg/2.0.0/)을 따른다.

## 평가·feature 전처리와 그림의 대응

`CxrDataset`은 해당 이미지 행의 path와 26개 label을 그대로 사용한다. Full-split export와 feature export 모두 CxrDataset + validation transform을 사용한다. CxrStudyIdDataset의 여러 view 묶음은 이번 Basic export 경로가 아니다. 현재 config hash는 22개 저장 full-split manifest와 모두 일치한다.

`_read_resized_image` 우선순위는 유효한 central cache → source-side resized JPEG → 원본을 직접 square resize하여 central cache 생성이다. 네 사례는 기존 유효 cache가 있어 이번 확인에서 cache를 생성·변경하지 않았다. Resize는 OpenCV INTER_LANCZOS4, 출력1024×1024×3 RGB. Evaluation/feature transform은 A.Resize(1024,1024, INTER_LANCZOS4) + A.Normalize; crop/pad/flip은 없다. 정규화 후 CHW이며 모델은 BF16 평가 설정이었다. 이 확인은 새 모델 inference가 아니다.

Dev 그림은 같은 원 JPEG를 표시한다. 원 JPEG를 기존 resize/JPEG encode/decode 절차로 CPU에서 대조한 결과 현재 central cache와 픽셀이 정확히 일치했다. Dev 원 그림 자체와 정규화된 모델 입력이 같은 픽셀이라는 뜻은 아니다. Test 그림은 현재 reader가 선택하는 기존1024 JPEG와 decoded pixels가 정확히 일치한다. Test 원 JPEG가 없어서 원본→legacy cache의 생성 이력/픽셀 변환은 소급 검증하지 못했다.

과거 full-split/feature export에는 입력 텐서나 이미지 파일 bytes의 해시가 저장되지 않았다. 따라서 ID·label·설정·현재 입력 경로는 확인됐으나 당시 cache bytes까지 독립적으로 완전 증명한 것으로 쓰지 않는다. 새 inference로 이 한계를 메우지 않았다.

그림에서는 표시 raster의 종횡비를 유지했다. Test1024 정사각 raster는 기존 평가용 resize 결과다. 원 영상의 종횡비를 보존한 모델 전처리였다고 쓰지 않으며, 이번에 원래 비율로 복원/왜곡/병변 crop을 하지 않았다. Enlarged는 전체 영상의 표시 확대다.

## Label 적용 단위

CXR-LT 2023의 추가12개 label은 study의 radiology report에서 추출한 것이다. Pleural Thickening이 그 추가 소견에 포함된다. 기존 MIMIC-CXR-JPG label 역시 report를 처리한 study 단위 구조화 label이다. 따라서 이 사례의 dataset-positive를 해당 view에 대한 독립 영상 판독으로 취급하면 안 된다. [CXR-LT v1.1.0](https://physionet.org/content/cxr-lt-iccv-workshop-cvamd/1.1.0/), [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.0.0/).

서버 CSV 확인: DEV-A study는 AP/LATERAL 2장, TEST-A는 PA/LATERAL 2장, TEST-B는 AP/LATERAL 2장이며 각 study의26개 label vector가 두 view에서 완전히 동일하다. DEV-B는 해당 split에서1장(AP)이므로 cross-view 공유를 직접 관찰할 수 없다. 로더는 이미 붙은 row label을 읽으며 개별 image 재판독/재labeling을 하지 않는다.

정확한 upstream label 생성 실행 이력, 네 사례의 원 보고서 문장, 개별 image에 대한 label visibility 검증은 확인하지 못했다. 이 repo의 loader만으로 annotation 생성 과정을 완전히 복원할 수 없다. 별도 전문의 재판독·병변 위치 주석은 없으며 새 임상 원인을 제시하지 않는다. 촬영 방향 차이가 feature 차이의 원인이라는 분석도 하지 않았다.
''')
 put('CAPTIONS.md','''# 배치 검토용 캡션 초안

**Test panel.** Matched radiographs link retained TEST-A (Pleural Thickening, Tail; LATERAL) and TEST-B (Pleural Effusion, Head; AP) to the corresponding t-SNE anchors. Both targets have dataset label 1. The adjacent BCE/APL/MFM table uses original full-split scores and per-label thresholds fixed on internal validation. TEST-A is FN for BCE and MFM and TP for APL; TEST-B is TP for BCE and FN for APL and MFM. Focal and CB remain members of the layer representatives and are included in the full table: both are FN for TEST-A and TP for TEST-B. These post-hoc cases illustrate model-specific operating-point changes, not a causal explanation of long-tail performance. Whole existing evaluation JPEGs are shown without lesion cropping. No independent radiologist adjudication or lesion localization is available.

**Development supplement.** Retained DEV-A (Pleural Thickening; LATERAL) and DEV-B (Pleural Effusion; AP) use the same fixed internal-validation thresholds. DEV-A is FN for all five current layer representatives; Hill is the model that satisfied the original recovery condition. DEV-B remains TP for BCE and APL but is FN for Focal, CB, and MFM. Images are the retained original JPEGs; preprocessing maps them to1024×1024 for evaluation. A/B are split-specific anchors, not universal recovered/lost model categories.

**Label/view limitation.** The labels originate at study/report level and are supplied on image rows; in the available multi-view studies, the26-label vectors are shared across views. A and B differ in projection, finding and image content. The label does not establish lesion visibility in a particular image. View-matched cases were not newly selected. Detailed sources and local checks: audit/VIEW_INPUT_LABEL.md.

**Near-threshold case.** TEST-A PGL remains TP at its stored score0.450204 and threshold0.450000 (both rounded to6 decimals). The compact table includes the signed margin; this small positive margin is not evidence of high confidence or stability under perturbations.

대표는 L0 BCE/L1 Focal/L2 CB/L3 APL/L4 MFM 그대로다. 본문용 요약 열을 BCE/APL/MFM으로 맞춘 것은 t-SNE 연결을 위한 표시 선택이며 대표 변경이나 best/worst 선정이 아니다. 최종 본문/appendix 배치는 검토 대상이다.
''')
 put('START_HERE.md',f'''# A/B 본문·supplement 패널 및 입력 대응 확인

생성 시각 {NOW.isoformat()}. 기존 TEST-A/B와 DEV-A/B를 유지한 배치 검토용 전달물이다.

- panels/test_AB_6p5in.pdf 및 PNG: 본문 후보. BCE/APL/MFM 순서, 두 영상 한 그림.
- panels/development_AB_6p5in.pdf 및 PNG: supplement 후보, 같은 요약 순서.
- tables: 전체11loss의 split별 compact PDF/PNG,44행 CSV/MD, 기존 CSV 원본. 소수점6자리와 score−threshold를 제공한다.
- audit/VIEW_INPUT_LABEL.md 및 alias_view_input_label.csv: 공식 view, 원/표시/입력 크기, resize/crop/pad, 동일 영상/label 대응과 검증 한계.
- images: 네 alias의 기존 표시 JPEG 픽셀을 손실 없이 PNG로 인코딩한 파일. 새 crop/resize/밝기 조정 없음. Test는 기존1024 JPEG이며 원본 해상도 이미지가 아니다.
- unchanged_tsne: 기존 layer t-SNE4개 PDF의 byte-identical 복사본. t-SNE fitting 없음.
- CAPTIONS.md, TYPOGRAPHY.json, PROVENANCE.json, VALIDATION.json, FILE_SHA256.json.

새 패널은6.5인치 폭, vector text, 최종8–9pt, PNG300dpi다. 이미지/표 영역은 분리했고 각 표시 영상의 종횡비를 유지했다. Test 평가용 square resize를 원래 종횡비로 임의 복원하지 않았다.

촬영 방향은 A=LATERAL, B=AP로 공식 메타데이터 대조 완료. 영상/label 연결 불일치는 없었다. 과거 입력 텐서 해시는 없어 당시 cache bytes 자체의 독립 검증은 미확인으로 남긴다. Study/report label과 개별 영상 재판독을 구분한다.

8/10/8 그룹,11loss·26소견 정량 근거,seed42 batch20,고정 내부 validation threshold,현재5개 대표와 기존4사례를 유지했다. 새 inference/HPO/threshold fitting/t-SNE fitting/사례 선정/seed 작업 변경은 하지 않았다. 네 target은 모두1이며 TP/FN만 표시한다. FP/TN 사례를 추가하지 않았다. 원 ID/경로·전체예측·feature·checkpoint는 포함하지 않았다.
''')
 for name in ['dataset/cxr_dataset.py','dataset/image_cache.py','dataset/transforms.py','scripts/export_analysis_predictions.py','scripts/linked_visual_analysis.py','scripts/build_ab_publication_packet.py','scripts/audit_ab_input_metadata.py']:
  cp(ROOT/name,'code/'+name)
 # Record source metadata by safe basename and hash, without an image/patient path.
 metadata_path=Path(data[0]['original_path']).parents[4]/'mimic-cxr-2.0.0-metadata.csv.gz_.gstmp'
 # The root is read from the original retained cohort manifest, never emitted.
 cm=json.loads((ROOT/'save/analysis_reports/linked-visuals-seed42/development_cohort.json').read_text())
 metadata_path=Path(cm['data_dir'])/'mimic-cxr-2.0.0-metadata.csv.gz_.gstmp'
 put('audit/METADATA_PROVENANCE.json',json.dumps(dict(metadata_basename=metadata_path.name,metadata_sha256=sha(metadata_path),gzip_full_read_succeeded=True,matched_cases=4,source_csv_sha256={s:sha(ROOT/f'data/cxr-lt-2023/{s}.csv') for s in ('development','test')},cache_checks='current cache matching only; not historical tensor hashes'),indent=2)+'\n')
 put('TYPOGRAPHY.json',json.dumps(TYPO,indent=2)+'\n')
 forbidden={str(d[k]) for d in data for k in ('subject_id','dicom_id','study_id','original_path','displayed_path','input_path')}
 for p in OUT.rglob('*'):
  if p.is_file() and p.suffix in ('.md','.csv','.json','.py'):assert not any(x in p.read_text() for x in forbidden),p
  if p.suffix=='.pdf':
   with fitz.open(p) as doc:
    text='\n'.join(pg.get_text() for pg in doc)+str(doc.metadata);assert not any(x in text for x in forbidden),p
 assert hashes=={k:sha(ROOT/k) for k in hashes}
 put('VALIDATION.json',json.dumps(dict(status='passed',original_case_rows=44,exact_full_split_checks=len(alignment),new_inference=False,new_fitting=False,new_case_selection=False,protected_files_unchanged=hashes,unchanged_tsne_sha256=tsne,anonymous_PNG_decoded_pixels_unchanged=True,private_identifiers_absent=True),indent=2)+'\n')
 put('PROVENANCE.json',json.dumps(PROV,ensure_ascii=False,indent=2)+'\n')
 checks={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}
 (OUT/'FILE_SHA256.json').write_text(json.dumps(checks,indent=2)+'\n')
 zp=OUT.with_suffix('.zip')
 with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(OUT.rglob('*')):
   if p.is_file():z.write(p,str(p.relative_to(OUT)))
 with zipfile.ZipFile(zp) as z:
  assert z.testzip() is None
  for n,h in checks.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 (OUT.parent/'latest_ab_publication_directory.txt').write_text(str(OUT)+'\n')
 print(json.dumps(dict(directory=str(OUT),zip=str(zp),bytes=zp.stat().st_size,sha256=sha(zp),files=len(checks)+1),indent=2))
if __name__=='__main__':main()
