"""Package existing fixed A/B figures and stored scores; no inference or selection."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
import ast,csv,hashlib,json,re,shutil,sys,zipfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import fitz
from scripts import linked_visual_analysis as old
from scripts import layer_feature_analysis as layer
LOSSES=('bce','hill','focal','cb','db','asl','apl','ral','mfm','pgl','dr')
V=ROOT/'reports/ml4h_findings/visualizations'
NOW=datetime.now(ZoneInfo('Asia/Seoul'))
OUT=ROOT/'reports/web_gpt_handoff'/f'ml4h_ab_cases_{NOW:%Y%m%d_%H%M%S}'
PROV=[];SOURCE_HASH={};PRIVATE_IDENTIFIERS=set()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return str(Path(p).relative_to(ROOT))
def track(p):SOURCE_HASH[rel(p)]=sha(p)
def write(name,s,sources=(),operation='documented existing evidence'):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
 PROV.append(dict(file=name,sha256=sha(p),operation=operation,sources=[dict(path=rel(x),sha256=sha(x)) for x in sources]))
def copy(p,name):
 d=OUT/name;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d)
 PROV.append(dict(file=name,sha256=sha(d),operation='byte-identical copy',sources=[dict(path=rel(p),sha256=sha(p))]))
def table(name,rows,sources=()):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 PROV.append(dict(file=name,sha256=sha(p),operation='subset of stored values; no fitting or inference',sources=[dict(path=rel(x),sha256=sha(x)) for x in sources]))
def constant(p,name):return next(ast.literal_eval(n.value) for n in ast.parse(p.read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
def main():
 OUT.mkdir(parents=True,exist_ok=False)
 protected=[ROOT/'model/cxr_base.py',ROOT/'scripts/threshold_analysis.py',V/'05_layer_representatives/selection.json',V/'01_threshold/six_policies/thresholds.csv',V/'01_threshold/six_policies/metrics.csv']
 for p in protected:track(p)
 g=constant(protected[0],'SHOT_GROUPS');assert {k:tuple(v) for k,v in g.items()}==constant(protected[1],'GROUPS')
 assert [len(x) for x in g.values()]==[8,10,8] and sorted(sum(g.values(),[]))==list(range(26))
 sel=json.loads(protected[2].read_text());assert tuple(sel['representatives'].values())==layer.MODELS
 case_rows=[];case_meta=[];bundles=[];cohorts=[]
 for split in old.SPLITS:
  cp=old.PRIVATE/f'{split}_cohort.npz';cm=json.loads(cp.with_suffix('.json').read_text());track(cp);track(cp.with_suffix('.json'))
  assert sha(cp)==cm['cohort_sha256']
  with np.load(cp,allow_pickle=False) as z:c={k:z[k] for k in z.files}
  with np.load(layer.PRIVATE/f'{split}_cohort.npz',allow_pickle=False) as z:lc={k:z[k] for k in z.files}
  for k in ('indices','masks','labels','dicom_id','subject_id','class_indices'):np.testing.assert_array_equal(c[k],lc[k])
  lcm=json.loads((layer.PRIVATE/f'{split}_cohort.json').read_text());assert cm['cases']==lcm['cases']
  cases=[]
  for letter,fi,event in [('A',1,'recovered'),('B',0,'lost')]:
   ca=next(x for x in cm['cases'] if x['finding_index']==fi and x['event']==event);row=ca['row'];ci=int(c['class_indices'][fi]);alias=f'{"DEV" if split=="development" else "TEST"}-{letter}'
   PRIVATE_IDENTIFIERS.update([str(c['dicom_id'][row]),str(c['subject_id'][row]),str(c['image_path'][row])])
   cases.append((alias,letter,ca,row,ci))
   case_meta.append(dict(case_alias=alias,split=split,point=letter,finding=old.FINDINGS[fi],group='tail' if fi else 'head',dataset_label=int(c['labels'][row,ci]),original_event=event,original_event_models='BCE vs Hill/APL',eligible_in_fixed_cohort=ca['cohort_eligible_count'],image_source='original JPEG' if split=='development' else 'existing 1024x1024 evaluation JPEG',independent_radiologist_review=False))
  for loss in LOSSES:
   b,bm,a=old.bundle(loss,split)
   bp=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{a["checkpoint_sha256"]}/batch_20/{split}.npz'
   ap=old.AUDITS/loss/'audit.json';bundles.append(bp);track(ap)
   np.testing.assert_array_equal(b['labels'][c['indices']],c['labels'])
   np.testing.assert_array_equal(b['dicom_id'][c['indices']],c['dicom_id'])
   t=np.asarray(a['thresholds']['per_class'],dtype=np.float32)
   if loss in old.MODELS:
    np.testing.assert_array_equal(b['scores'][c['indices']],c['scores'][old.MODELS.index(loss)])
    np.testing.assert_array_equal(t,c['thresholds'][old.MODELS.index(loss)])
   if loss in layer.MODELS:
    np.testing.assert_array_equal(b['scores'][lc['indices']],lc['scores'][layer.MODELS.index(loss)])
    np.testing.assert_array_equal(t,lc['thresholds'][layer.MODELS.index(loss)])
   for alias,letter,ca,row,ci in cases:
    score=float(b['scores'][c['indices'][row],ci]);threshold=float(t[ci]);y=int(c['labels'][row,ci]);pred=int(score>=threshold)
    result=('TP' if pred else 'FN') if y else ('FP' if pred else 'TN')
    case_rows.append(dict(case_alias=alias,split=split,point=letter,finding=old.FINDINGS[ca['finding_index']],group='tail' if letter=='A' else 'head',ground_truth_dataset_label=y,loss=loss,seed=42,evaluation_batch=20,full_split_score=score,internal_validation_per_label_threshold=threshold,predicted_label=pred,outcome=result,threshold_policy='per_class',threshold_source='fixed internal validation',score_source='original full-split batch20 bundle',checkpoint_sha256=a['checkpoint_sha256'],prediction_bundle_sha256=bm['bundle_sha256'],current_layer_representative=loss in layer.MODELS))
  cohorts.append(cp)
 assert len(case_rows)==44 and len({(x['case_alias'],x['loss']) for x in case_rows})==44
 for split in old.SPLITS:
  table(f'02_case_tables/{split}_case_decisions.csv',[r for r in case_rows if r['split']==split],bundles[0:11] if split=='development' else bundles[11:22])
 table('02_case_tables/all_case_decisions.csv',case_rows,bundles)
 table('02_case_tables/case_aliases.csv',case_meta,[p.with_suffix('.json') for p in cohorts])
 md='# A/B 판정표 — 저장된 full-split 점수\n\n4개 익명 영상 × 11개 loss = 44행이다. 모든 target dataset label은 1이므로 이 사례들에서는 TP/FN만 발생한다. FP/TN 사례를 새로 고르지 않았다. CSV에는 저장 정밀도를 보존했으며 아래 표시는 소수점 6자리로 반올림했다. 판정은 반올림 전 score ≥ threshold다.\n'
 for ca in case_meta:
  md+=f'\n## {ca["case_alias"]} — {ca["finding"]} ({ca["group"]})\n\nDataset label = {ca["dataset_label"]}; 기존 BCE/Hill/APL 조건 = {ca["original_event"]}. 새 layer 대표의 사건명으로 일반화하지 않는다.\n\n| Loss | Saved score | Fixed per-label threshold | Result |\n|---|---:|---:|---|\n'
  for r in case_rows:
   if r['case_alias']==ca['case_alias']:md+=f'| {r["loss"].upper()} | {r["full_split_score"]:.6f} | {r["internal_validation_per_label_threshold"]:.6f} | {r["outcome"]} |\n'
 write('02_case_tables/CASE_DECISIONS.md',md,bundles)
 # Existing aggregates, with original CSV line references. No new error calculation.
 err=V/'02_class_review/error_changes_vs_bce.csv';track(err)
 with err.open() as f: erows=[dict(source_csv_line=i,**r) for i,r in enumerate(csv.DictReader(f),2) if r['split']=='development']
 relevant=[r for r in erows if r['finding'] in old.FINDINGS]
 primary=[r for r in relevant if r['policy']=='per_class' and r['loss'] in ('hill','apl')]
 table('03_selection_evidence/all_class_dev_error_rows.csv',erows,[err])
 table('03_selection_evidence/two_findings_all_policies_dev.csv',relevant,[err])
 table('03_selection_evidence/per_class_hill_apl_dev.csv',primary,[err])
 cols=('finding','loss','positive_support','fn_recovered','tp_lost','fp_added','fp_removed','fn_persistent','source_csv_line')
 tab='| '+' | '.join(cols)+' |\n|'+'|'.join(['---']*len(cols))+'|\n'
 for r in primary:tab+='| '+' | '.join(r[k] if isinstance(r[k],str) else str(r[k]) for k in cols)+' |\n'
 selection='''# 既存 선택 근거 확인 — 새 선정 규칙 없음

## 소견 선택과 영상 선택은 구분해야 한다

`03_linked_review/README.md` 및 `protocol.json`에는 Pleural Effusion(Head), Pleural Thickening(Tail)을 all-class development 오류 집계 검토 후 embedding 전에 선택했다고 기록돼 있다. `scripts/linked_visual_analysis.py`의 FINDINGS에 두 소견이 고정돼 있다. 그러나 **소견을 자동으로 순위화하는 함수, top-k/최대 오류/최대 이득 cutoff, 당시 어떤 policy 행을 최종 근거로 삼았는지에 대한 별도 기록은 확인되지 않았다.** 따라서 “가장 많이 놓친 Tail”, “가장 큰 Head 손실”, “6정책 전체에서 top-ranked”였다고 쓰지 않는다. 아래 표는 기존 per-class A/B 조건과 맞는 저장 집계행을 이번에 발췌한 것이며, 그 행이 당시 소견 선택의 유일한 원인이었다는 증명이 아니다.

`00_layout_review/model_selection.md` 및 `record_visual_model_selection.py`는 이전 모델 선정 기록이고 소견/영상은 미정이라고 적었다. 해당 코드로 현재 두 소견의 순위 선정 근거를 만들어 낼 수 없다.

## A/B 영상 선택에서 확인되는 정확한 정책·조건

`linked_visual_analysis.py::prepare`는 원 full-split batch20 score와 audit의 `thresholds['per_class']`를 사용한다. threshold는 내부 validation에서 고정된 값이며 dev/test나 feature replay에서 refit하지 않는다. 그림의 per-class와 원고의 per-label은 같은 뜻이다.

- A: Pleural Thickening, dataset y=1, BCE prediction=0, Hill 또는 APL prediction=1. 즉 `positive & ~BCE & (Hill | APL)`.
- B: Pleural Effusion, dataset y=1, BCE prediction=1, Hill 또는 APL prediction=0. 즉 `positive & BCE & (~Hill | ~APL)`.
- 각 split에서 hash(seed42:영상ID) 순서로 환자당 영상 하나를 먼저 고정하고, 소견별 최대 양성200/음성200 균형 cohort를 만든다. 조건을 충족하고 앞선 사례에서 사용하지 않은 환자의 첫 영상을 고른다.
- 실제 순서는 Head의 recovered/lost/persistent/retained, 그다음 Tail의 같은 네 조건이다. B=Head lost, A=Tail recovered를 renderer에서 연결한다. “각 조건에서 독립적으로 첫 번째 영상”이라고 단순화하면 앞선 사례와 환자 중복을 피하는 절차가 빠진다.
- Dev/test의 사례를 각각 고른 사후 설명용 분석이다. Test A/B를 dev에서 선정한 사례라고 쓰지 않는다. t-SNE의 보기 좋은 위치나 silhouette로 선택하는 코드는 없다.
- 원래 A/B 후보는 새 layer cohort에서 그대로 유지했다. BCE/APL의 동일 feature 재사용을 독립 관측으로 중복 집계하지 않는다.

## 기존 development 오류 집계행

기준은 각 모델의 고정 per-class threshold, 비교 기준 BCE다. Full dev 양성 수는 Head9595, Tail440이며 balanced feature cohort의 양성200/72와 다르다. Hill/APL 회복·손실 수는 서로 겹칠 수 있어 두 수를 더해 OR 사건 수로 쓰면 안 된다.

'''+tab+'''
`source_csv_line`은 원 error_changes_vs_bce.csv의 header를 1행으로 센 실제 줄 번호다. 선택된 두 소견×모든6정책×11loss 행과 전체26소견의 dev 집계도 함께 제공한다. 새 ranking을 계산하지 않았다.

## 전문의 판독과 해석 기록

기존 README는 별도 영상의학과 재판독을 하지 않았다고 명시한다. 확인 가능한 기존 설명은 dataset label, 원 score/threshold에 따른 예측 사건, 동일 A/B 연결 및 영상 source 유형이다. 환자별 원 판독문이나 전문의 주석은 이 사례 자료에서 확인되지 않았다. 병변 위치/미세 소견/오진 원인 설명을 새로 생성하지 않는다. 확대본은 전체 영상 표시 확대이며 병변 crop이나 localization이 아니다.
'''
 write('03_selection_evidence/SELECTION_RATIONALE.md',selection,[ROOT/'scripts/linked_visual_analysis.py',V/'03_linked_review/README.md',V/'03_linked_review/protocol.json',err])
 for src,name in [(ROOT/'scripts/linked_visual_analysis.py','linked_visual_analysis.py'),(ROOT/'scripts/render_linked_visual_review.py','render_linked_visual_review.py'),(ROOT/'scripts/render_linked_paper_figures.py','render_linked_paper_figures.py'),(ROOT/'scripts/layer_feature_analysis.py','layer_feature_analysis.py'),(ROOT/'scripts/record_visual_model_selection.py','record_visual_model_selection.py')]:copy(src,'03_selection_evidence/code/'+name)
 for src,name in [(V/'03_linked_review/README.md','original_linked_review_README.md'),(V/'03_linked_review/protocol.json','original_protocol.json'),(V/'00_layout_review/model_selection.md','historical_model_selection.md'),(V/'05_layer_representatives/README.md','current_layer_classification.md'),(V/'05_layer_representatives/selection.json','current_layer_selection.json')]:copy(src,'03_selection_evidence/records/'+name)
 # Deliver existing separate paper t-SNE + unoccluded enlarged A/B views.
 panel_inventory=[];proof=fitz.open()
 for cohort,public,groups in [('original',old.PUBLIC,['bce_hill_apl','bce_pgl_dr']),('layer',layer.PUBLIC,['l0_l1_l2','l0_l3_l4'])]:
  for split in old.SPLITS:
   for group in groups:
    for ext in ('pdf','png'):
     p=public/'paper'/f'{split}_tsne_{group}.{ext}';dest=f'01_panels/{cohort}/{p.name}';copy(p,dest)
     panel_inventory.append(dict(file=dest,split=split,content='t-SNE; A=Tail anchor, B=Head anchor',case_aliases=f'{"DEV" if split=="development" else "TEST"}-A;{ "DEV" if split=="development" else "TEST"}-B',source=rel(p),status='included unchanged'))
    if cohort=='layer':
     with fitz.open(public/'paper'/f'{split}_tsne_{group}.pdf') as d:proof.insert_pdf(d)
   for letter in ('A','B'):
    for ext in ('pdf','png'):
     p=public/f'{split}_case_{letter}_enlarged.{ext}';dest=f'01_panels/{cohort}/{p.name}';copy(p,dest)
     panel_inventory.append(dict(file=dest,split=split,content='existing full-image enlarged view and saved decisions; no lesion crop',case_aliases=f'{"DEV" if split=="development" else "TEST"}-{letter}',source=rel(p),status='included unchanged'))
    if cohort=='layer':
     with fitz.open(public/f'{split}_case_{letter}_enlarged.pdf') as d:proof.insert_pdf(d)
   if cohort=='original':
    for ext in ('pdf','png'):
     p=public/f'{split}_linked_bce_hill_apl.{ext}';dest=f'01_panels/original/{p.name}';copy(p,dest)
     panel_inventory.append(dict(file=dest,split=split,content='original combined t-SNE + A/B X-ray review; recovery/loss defined with BCE/Hill/APL',case_aliases=f'{"DEV" if split=="development" else "TEST"}-A;{ "DEV" if split=="development" else "TEST"}-B',source=rel(p),status='included unchanged; historical comparison'))
 proof.save(OUT/'QUICK_AB_LAYER_REVIEW.pdf');proof.close()
 PROV.append(dict(file='QUICK_AB_LAYER_REVIEW.pdf',sha256=sha(OUT/'QUICK_AB_LAYER_REVIEW.pdf'),operation='concatenate existing layer t-SNE and enlarged A/B PDF pages without rerendering',sources=[dict(path=x['source'],sha256=sha(ROOT/x['source'])) for x in panel_inventory if '/layer/' in x['file'] and x['file'].endswith('.pdf')]))
 table('01_panels/PANEL_INVENTORY.csv',panel_inventory)
 write('01_panels/PANEL_GUIDE.md','''# 완료된 패널과 A/B 연결

original: 기존 BCE/Hill/APL·BCE/PGL/DR t-SNE, 기존5모델(BCE/Hill/APL/PGL/DR) 판정표 확대본, BCE/Hill/APL 결합 검토본.
layer: 현재 BCE/Focal/CB/APL/MFM t-SNE 2종 및 같은5모델 판정표가 있는 A/B 확대본. BCE 공통 기준은 반복된 같은 embedding이다. 그림 모델 수보다 CSV(전체11개)가 많은 것은 저장 score 판정표에만 나머지 loss를 추가 발췌했기 때문이다. 새 feature는 추출하지 않았다.

Split 이름과 A/B 글자로 연결한다. Dev A와 Test A는 다른 환자 영상이다. 새 layer 그림에서는 A/B를 소견별 익명 anchor로만 부르고 모든 모델에 동일한 recovery/loss 이름을 붙이지 않는다. 확대본에는 실제 모델별 결과가 표시돼 있다.

기존 layer/paper/test_linked_cases PDF/PNG에서는 정사각형 영상이 표 일부를 덮는 레이아웃 문제를 확인했다. 이 파일과 새 layer의 과거 결합 검토본은 전달 그림에서 제외하고, **기존의 읽을 수 있는 case_A/B_enlarged PDF/PNG**를 그대로 넣었다. 영상·표 값·좌표를 새로 그리거나 변경하지 않았다. 두 그림으로 분리하는 기존 승인 형식을 유지한다. 모든 복사본은 source SHA256과 동일하다.

paper t-SNE는 6.5인치·8–9pt, 확대 검토본은 기존9인치 폭이다. 확대 검토본을 본문에 그대로 축소 삽입하기보다는 최종 레이아웃 검토에 사용한다. 확대본의 수치는 표시용 반올림이며 정확한 값은 02_case_tables를 사용한다.
''')
 # Caption drafts describe stored events only, not a new medical interpretation.
 cap='''# 연결 캡션 초안 — 임상 재판독 아님

**공통 영문 초안:** Matched radiographs corresponding to anchors A (Pleural Thickening, Tail) and B (Pleural Effusion, Head) in the class-conditioned t-SNE panels. Development and test cases are separate. Both target findings have dataset label 1. Scores are the original full-split predictions from the frozen seed-42 models evaluated at batch size 20; per-label thresholds were selected on internal validation and held fixed. A/B were originally selected using BCE/Hill/APL disagreement conditions and are retained unchanged for the layer representatives. A model-specific TP or FN is defined relative to the dataset label and its own fixed threshold. The enlarged panels show whole radiographs, with no lesion localization or independent radiologist rereading.

**공통 한글 설명:** A/B는 모델 출력 비교를 위한 dataset-positive 사례다. 실제 병변 존재·위치나 누락 원인에 대한 전문의 판단을 뜻하지 않는다. 같은 score라도 loss마다 threshold가 다르므로 원 점수 크기만으로 더 잘 검출했다고 해석하지 않는다. 이전 소견/사례 선정은 사후 설명용이며 통계적 대표성이나 임상적 일반성을 주장하지 않는다.

'''
 for cm in case_meta:
  rows=[r for r in case_rows if r['case_alias']==cm['case_alias']]
  status='; '.join(f'{r["loss"].upper()} {r["outcome"]}' for r in rows if r['loss'] in ('bce','hill','apl','focal','cb','mfm'))
  cap+=f'## {cm["case_alias"]}\n\n{cm["finding"]}; dataset label = 1. Stored decisions: {status}. Source: {cm["image_source"]}. These decisions describe the saved operating point, not a new clinical interpretation.\n\n'
 write('CAPTION_DRAFTS.md',cap,[V/'03_linked_review/README.md']+bundles)
 # Read-only seed 43/44 status: inspect durable state and completed evaluation artifacts.
 seed_rows=[];sr=ROOT/'save/orchestration/training/basic-v7-completion/states'
 evals=[]
 for p in (ROOT/'save/evaluations/basic').rglob('test_metrics.json'):
  s=json.loads(p.read_text());m=re.search(r'/seed_(43|44)/',s.get('checkpoint',''))
  if m and s.get('status')=='completed':evals.append((p,s,int(m[1])))
 for seed in (43,44):
  for loss in LOSSES:
   matches=list(sr.glob(f'seed-{seed}-{loss}-frozen-*.json'));assert len(matches)<=1
   status='not_started';cp='';source='';valid=False
   if matches:
    p=matches[0];s=json.loads(p.read_text());tr=list(s.get('rungs',{}).get('20',{}).get('trials',{}).values());source=rel(p)
    valid=bool(tr and len(tr)==len(s.get('candidates',[])) and all(t.get('status')=='completed' for t in tr) and s.get('best'))
    status='completed' if valid else ('running' if any(t.get('status')=='running' for t in tr) else 'pending')
    cp=((s.get('best') or {}).get('early_stopping_details') or {}).get('best_checkpoint','')
   r=dict(seed=seed,loss=loss,training_state=status,development_complete=False,test_complete=False,state_source=source)
   for ep,es,eseed in evals:
    if eseed==seed and cp and es.get('checkpoint')==cp:
     for split in old.SPLITS:
      if f'/{loss}/{split}/' in str(ep):r[split+'_complete']=True
   seed_rows.append(r)
 table('04_seed_status/seed43_44_status.csv',seed_rows)
 policy=ROOT/'save/orchestration/evaluations/replica_nightly_policy.json';watch=ROOT/'save/orchestration/evaluations/basic-v7-replicas-nightly/status.json'
 copy(policy,'04_seed_status/existing_nightly_policy.json');copy(watch,'04_seed_status/existing_watcher_status.json')
 status_md=f'# Seed43/44 읽기 전용 상태\n\n확인 시각: {NOW.isoformat()}. 재시작·학습·평가·예약 수정 없이 state 및 save/evaluations/basic의 completed metrics를 읽었다.\n\n| Seed | 학습 완료 | Dev 완료 | Test 완료 |\n|---|---:|---:|---:|\n'
 for seed in (43,44):
  rr=[r for r in seed_rows if r['seed']==seed]
  status_md+=f'| {seed} | {sum(r["training_state"]=="completed" for r in rr)}/11 | {sum(r["development_complete"] for r in rr)}/11 | {sum(r["test_complete"] for r in rr)}/11 |\n'
 status_md+='\n학습 running은 durable state의 표시이며 GPU가 이 순간 계산 중이라는 별도 검증은 아니다. 미완료 평가를 실행하지 않았다. 기존 seed43/44, GPU2·3 유휴 시, 00:00–05:00 평가 예약과 seed42 제외 정책을 유지한다.\n'
 write('04_seed_status/STATUS.md',status_md,[policy,watch]+[p for p in sr.glob('seed-*.json')])
 write('GROUPS_AND_SCOPE.md','''# 고정 범위

CheXFusion §4.3 기준 Head8 / Medium10 / Tail8을 유지했다. model/cxr_base.py SHOT_GROUPS와 scripts/threshold_analysis.py GROUPS의 인덱스가 동일하고 26개를 중복·누락 없이 포함하는지 읽기 전용 검증했다. 사용자 제공 평균 학습 양성 수 63,918 / 10,910 / 1,877을 인용 메모로 보존하며 이번 작업에서 재계산하거나 새 prevalence 기준으로 나누지 않았다.

L0 BCE / L1 Focal / L2 CB / L3 APL / L4 MFM 대표는 frozen internal-validation macro-mAP 기준을 유지한다. L2 CB/DB frequency + DR ranking, L4 MFM/PGL. 11loss seed42 batch20 dev/test22개 원 평가가 원고 정량 근거다. 별도 grouping으로 오해할 수 있는 PGL 내부 probability grouping은 Head/Medium/Tail 고정 분류와 다르다.

기존 feature 모델 집합은 BCE/Hill/APL/PGL/DR, 현재 대표는 BCE/Focal/CB/APL/MFM이다. 합집합8모델이고 BCE/APL은 동일 feature를 재사용했다. 두 소견×두 split 측정에서 각 집합20행을 더해 독립40개라고 쓰지 않는다(고유 model/finding/split 조합은32개). 이번에 embedding/silhouette를 다시 계산하지 않았다.

이번 전달은 기존 패널 복사 및 익명4사례×11loss 저장 판정값 발췌다. 재학습/HPO/threshold refit/대표 재선정/새 사례 선정/bootstrap/CI/Head margin/calibration/finer-grid 분석은 하지 않았다.
''',protected)
 write('START_HERE.md',f'''# ML4H 기존 A/B 사례 전달 묶음

생성: {NOW.isoformat()}. 이전 전체 논문 인수인계 ZIP에 더하는 사례 패키지다.

1. QUICK_AB_LAYER_REVIEW.pdf: 현 layer 대표 t-SNE와 같은 A/B의 기존 실제 영상 확대본(8쪽).
2. 01_panels: 완료된 PDF/PNG 원본 복사본과 파일 목록. 기존 BCE/Hill/APL 사례 구성 및 현재 layer 대표를 분리했다.
3. 02_case_tables/CASE_DECISIONS.md와 split별 CSV: 익명 DEV-A/DEV-B/TEST-A/TEST-B, 11loss 총44행. 기존 full-split score와 고정 per-label threshold만 사용했다.
4. 03_selection_evidence/SELECTION_RATIONALE.md: 확인된 선택 조건과 기록의 한계. 해당 원 집계행·줄 번호·선택 스크립트·기존 MD 포함.
5. CAPTION_DRAFTS.md: 기존 판정 연결 설명 기반 캡션 후보. 별도 전문의 재판독 없음.
6. GROUPS_AND_SCOPE.md, 04_seed_status/STATUS.md, PROVENANCE.json / FILE_SHA256.json.

현재 A/B는 유지했다. 새 layer 대표가 모두 같은 회복/누락을 보인다고 쓰지 않는다. DEV-A는 현 대표5개 모두 FN이고, TEST-A는 현 대표 중 APL이 TP다. 소견을 top-ranked라서 선정했다는 과거 규칙은 확인되지 않았다. 당시 본 구체적 policy 행은 별도 기록이 없어 현재 per-class 집계 발췌를 당시 선택 원인으로 소급하지 않는다.

실제 영상이 포함된 로컬 전달 ZIP이다. 외부 서비스 업로드는 실행하지 않았다. 원시 전체 prediction/feature/checkpoint, 환자ID·영상ID·원 이미지 경로는 포함하지 않았다. 네 사례의 저장값만 익명 alias로 발췌했다. 기존 데이터셋 label을 전문의의 신규 판독으로 바꾸지 않는다.

원고 과학적 내용과 references.bib, seed43/44 작업·예약은 이번에 수정하지 않았다. 8/10/8 분류·HPO·threshold·대표를 유지했다.
''')
 # Metadata and identifier checks; panel pixel content was also visually inspected.
 pdf_count=0
 for p in OUT.rglob('*.pdf'):
  with fitz.open(p) as d:
   assert not d.embfile_count();txt='\n'.join(pg.get_text() for pg in d)+str(d.metadata)
   assert not any(x in txt for x in PRIVATE_IDENTIFIERS)
   assert all(not pg.get_links() for pg in d)
   pdf_count+=1
 for p in OUT.rglob('*'):
  if p.is_file() and p.suffix in ('.md','.csv','.json','.py'):
   assert not any(x in p.read_text() for x in PRIVATE_IDENTIFIERS),p
  assert p.suffix not in ('.npz','.npy','.ckpt','.jpg','.jpeg','.dcm')
 assert all(sha(ROOT/k)==v for k,v in SOURCE_HASH.items())
 write('VALIDATION.json',json.dumps(dict(status='passed',case_rows=44,unique_cases=4,source_cohort_values_match_full_split=True,replay_scores_used=False,group_sizes=[8,10,8],protected_sources_unchanged=SOURCE_HASH,pdfs_checked=pdf_count,identifier_check='selected case identifiers absent in text/PDF metadata; no PDF attachments/links; displayed radiographs visually reviewed',clinical_review_performed=False),indent=2)+'\n')
 copy(Path(__file__),'03_selection_evidence/code/package_ab_case_handoff.py')
 write('PROVENANCE.json',json.dumps(PROV,ensure_ascii=False,indent=2)+'\n')
 # Provenance file describes every payload above; checksum manifest covers it too.
 checks={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}
 (OUT/'FILE_SHA256.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
 zp=OUT.with_suffix('.zip')
 with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(OUT.rglob('*')):
   if p.is_file():z.write(p,str(p.relative_to(OUT)))
 with zipfile.ZipFile(zp) as z:
  assert z.testzip() is None
  for name,expected in checks.items():assert hashlib.sha256(z.read(name)).hexdigest()==expected
 (OUT.parent/'latest_ab_cases_directory.txt').write_text(str(OUT)+'\n')
 print(json.dumps(dict(directory=str(OUT),archive=str(zp),bytes=zp.stat().st_size,sha256=sha(zp),seed_status=seed_rows),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
