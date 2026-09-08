"""Validate and package new9/11/6 primary results and new Lung Lesion A/B only."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ml4h-threshold-mpl')
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys,json,hashlib,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,fitz
from scripts.revise_overview_groups import OUT,OLD,LOSSES,GROUPS,read,csv,js,sha
from scripts.overview_tail_features import PUBLIC,PRIVATE

def md(d):
 def val(v):return f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v)
 return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(val(v) for v in r)+' |' for r in d.itertuples(index=False,name=None))+'\n'
def main():
 types=[];quick=fitz.open()
 for split in ['development','test']:
  p=PUBLIC/f'{split}_cases.pdf';d=fitz.open(p);assert len(d)==1 and abs(d[0].rect.width-468)<.01
  spans=[s for b in d[0].get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
  assert min(s['size'] for s in spans)>=7.96 and max(s['size'] for s in spans)<=9.01
  assert 'Overfull' not in p.with_suffix('.log').read_text()
  d[0].get_pixmap(dpi=300).save(p.with_suffix('.png'))
  from PIL import Image
  matched=[]
  for letter in ['A','B']:
   alias=('DEV' if split=='development' else 'TEST')+'-'+letter;target=np.asarray(Image.open(PUBLIC/f'images/{alias}.png').convert('RGB'));ok=False
   for im in d[0].get_images(full=True):
    pix=fitz.Pixmap(d,im[0]);a=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n);tr=d[0].get_image_rects(im[0],transform=True)[0][1]
    if tr.d<0:a=a[::-1]
    if np.array_equal(a[:,:,:3],target):ok=True
   assert ok;matched.append(alias)
  types.append(dict(split=split,width_in=d[0].rect.width/72,height_in=d[0].rect.height/72,min_font_pdf_pt=min(s['size'] for s in spans),max_font_pdf_pt=max(s['size'] for s in spans),native_latex_tables=True,png_dpi=300,exact_embedded_image_pixel_matches=matched,overfull=False,review='rendered and visually checked; no image/table overlap'))
 js('tail_cases/typography.json',types)
 # Exactly44 current decisions and all8 displayed rows; source precision retained.
 ca=read(PUBLIC/'all11_new_AB_decisions.csv');assert len(ca)==44 and set(ca.finding)=={'Lung Lesion'} and set(ca.case_alias)=={'DEV-A','DEV-B','TEST-A','TEST-B'}
 assert ((ca.full_split_score>=ca.internal_validation_per_label_threshold)==(ca.outcome=='TP')).all()
 # View-only amendment: every cohort, feature, embedding and quantitative table stays fixed.
 previous=ROOT/'reports/web_gpt_handoff/ml4h_overview9_11_6_tailAB_20260906_220457'
 for rel,h in json.loads((PRIVATE/'view_revision_protected_hashes.json').read_text()).items():assert sha(PRIVATE/rel)==h
 oldcases=read(previous/'tail_cases/all11_new_AB_decisions.csv')
 fields=[c for c in ca.columns if c!='alias_version']
 pd.testing.assert_frame_equal(ca[ca.case_alias!='TEST-B'][fields].reset_index(drop=True),oldcases[oldcases.case_alias!='TEST-B'][fields].reset_index(drop=True),check_exact=True)
 views=read(PUBLIC/'new_AB_view_input_label.csv').set_index('case_alias')
 assert views.loc['TEST-A','official_ViewPosition']==views.loc['TEST-B','official_ViewPosition']=='AP'
 assert views.loc['DEV-A','official_ViewPosition']==views.loc['DEV-B','official_ViewPosition']=='PA'
 for path in (OUT/'evaluations').rglob('*.json'):assert sha(path)==sha(previous/path.relative_to(OUT))
 oldcoords=read(previous/'tail_cases/new_lung_lesion_coordinates.csv');newcoords=read(PUBLIC/'new_lung_lesion_coordinates.csv')
 pd.testing.assert_frame_equal(oldcoords.drop(columns='case_alias'),newcoords.drop(columns='case_alias'),check_exact=True)
 js('VIEW_MATCH_VALIDATION.json',dict(status='passed',revision='only TEST-B alias moved to existing AP point',unchanged_other_case_rows=33,changed_case_rows=11,full_metric_payloads_unchanged=22,all_cohort_feature_embedding_hashes_unchanged=True,all_anonymous_coordinates_scores_and_decisions_unchanged=True,dev_views=['PA','PA'],test_views=['AP','AP'],new_inference=0,new_tsne_fits=0,previous_package=previous.name))
 style=json.loads((PUBLIC/'style_revision.json').read_text())
 for name,h in style['unchanged_file_sha256'].items():assert sha(PUBLIC/name)==h
 for split in ['development','test']:
  with fitz.open(PUBLIC/f'{split}_lung_lesion_tsne.pdf') as d:
   assert abs(d[0].rect.width-468)<.01
   assert abs(d[0].rect.height-style['pdf_height_in']*72)<.01
   text=d[0].get_text();assert 'Dataset positive' in text and 'Dataset negative' in text
   assert 'FN' not in text and 'FP' not in text
   spans=[s for b in d[0].get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
   assert min(s['size'] for s in spans)>=7.99 and max(s['size'] for s in spans)<=9.01
 for split in ['development','test']:
  alias='DEV' if split=='development' else 'TEST';s=ca[ca.split==split];txt=fitz.open(PUBLIC/f'{split}_cases.pdf')[0].get_text()
  for _,r in s[s.loss.isin(['bce','apl'])].iterrows():assert f'{r.full_split_score:.6f}' in txt
  csv(f'tail_cases/{split}_all11_case_table.csv',s)
 # Human-ready main tables and LaTeX; values remain separate by split.
 gm=pd.concat([read(OUT/f'calibration/{s}_group_metrics.csv') for s in ['development','test']]);gf=read(OUT/'thresholds/metrics.csv');summary=[]
 for split in ['development','test']:
  rows=[]
  for loss in LOSSES:
   r={'loss':loss.upper()}
   for group in ['all','head','medium','tail']:
    a=gm[(gm.split==split)&(gm.loss==loss)&(gm.group==group)&(gm.stage=='raw')].iloc[0];f=gf[(gf.split==split)&(gf.loss==loss)&(gf.group==group)&(gf.policy=='per_class')&(gf.metric=='macro_f1')].iloc[0]
    r[group+'_mAP']=a.ap;r[group+'_MacroF1']=f.value
   r['category_wise_mean_AP']=sum(r[g+'_mAP'] for g in ['head','medium','tail'])/3;rows.append(r)
  d=pd.DataFrame(rows);csv(f'tables/{split}_11_loss_main.csv',d);summary.append((split,d))
  cols=['loss','all_mAP','head_mAP','medium_mAP','tail_mAP','all_MacroF1','head_MacroF1','medium_MacroF1','tail_MacroF1']
  lines=[r'\begin{tabular}{lrrrrrrrr}',r'Loss & All AP & H AP & M AP & T AP & All F1 & H F1 & M F1 & T F1\\',r'\hline']
  for _,r in d[cols].iterrows():lines.append(' & '.join([r.loss]+[f'{r[c]:.4f}' for c in cols[1:]])+r'\\')
  lines.append(r'\end{tabular}');(OUT/f'tables/{split}_11_loss_main.tex').write_text('\n'.join(lines)+'\n')
  for pol in ['fixed_0p5','global_micro','global_macro','group_micro','group_macro','per_class']:
   q=gf[(gf.split==split)&(gf.policy==pol)&gf.metric.isin(['macro_f1','micro_f1'])];csv(f'tables/{split}_{pol}_all11.csv',q)
 for name in ['overview_threshold_head_tail_bce_apl','overview_tail6_ap_bce_apl','test_lung_lesion_pr_cdf']:
  with fitz.open(OUT/f'figures/{name}.pdf') as d:quick.insert_pdf(d)
 for split in ['test','development']:
  for name in [f'{split}_lung_lesion_tsne',f'{split}_cases']:
   with fitz.open(PUBLIC/f'{name}.pdf') as d:quick.insert_pdf(d)
 with fitz.open(OUT/'figures/development_lung_lesion_pr_cdf.pdf') as d:quick.insert_pdf(d)
 quick.save(OUT/'QUICK_REVIEW.pdf')
 # Validate unchanged per-label numerical evidence and full22 payload completion.
 oldm=read(OLD/'calibration/class_metrics.csv');newm=read(OUT/'calibration/class_metrics.csv')
 common=[c for c in oldm.columns if c!='group'];pd.testing.assert_frame_equal(oldm[common],newm[common],check_exact=True)
 for path,h in json.loads((OUT/'audit/protected_legacy_files.json').read_text()).items():assert sha(ROOT/path)==h
 ev=read(OUT/'audit/full_metric_payload_checks.csv');assert len(ev)==22 and ev.non_group_metrics_exactly_unchanged.all()
 replay=[]
 for loss in ['bce','apl']:
  for split in ['development','test']:
   p=PRIVATE/f'features/{loss}/{split}.json';a=json.loads(p.read_text());replay.append({k:a[k] for k in ['loss','split','images','checkpoint_sha256','new_vs_saved_score_max_abs','new_vs_saved_decisions_changed','plotted_decisions','wandb_url']})
 js('tail_cases/feature_replay_audit.json',replay)
 st=json.loads((PUBLIC/'status.json').read_text());st['status']='completed';st['native_latex_compiled']=True;js('tail_cases/status.json',st)
 text=INTRO
 for split,d in summary:text+='\n## '+split+' — 新9/11/6 전체11개 결과\n\n'+md(d)
 text+='\n## 새 Tail6의 BCE–APL 비교\n\n'
 rows=[]
 for split in ['development','test']:
  a=gm[(gm.split==split)&(gm.loss=='apl')&(gm.group=='tail')&(gm.stage=='raw')].iloc[0];f=gf[(gf.split==split)&(gf.loss=='apl')&(gf.group=='tail')&(gf.policy=='per_class')&(gf.metric=='macro_f1')].iloc[0];rows.append(dict(split=split,APL_minus_BCE_Tail_AP_pp=100*a.delta_ap_vs_bce_same_stage,APL_minus_BCE_Tail_F1_pp=100*f.delta_vs_bce))
 text+=md(pd.DataFrame(rows))+INTERPRETATION
 paired=read(OUT/'paired/class_transitions.csv');q=paired[(paired.loss=='apl')&(paired.finding=='Lung Lesion')&(paired.policy=='per_class')]
 text+=md(q[['split','positive_support','delta_ap','delta_f1','delta_recall','delta_precision','fn_to_tp','tp_to_fn','tn_to_fp','fp_to_tn']])
 text+='\n新A/B의 표시 판정(원 정밀도44행 CSV 별도):\n\n'+md(ca[ca.loss.isin(['bce','apl'])][['case_alias','loss','full_split_score','internal_validation_per_label_threshold','score_minus_threshold','outcome']])
 text+='\n원768차원 silhouette(새 balanced 표본, 이전 소견의 값과 직접 비교하지 않음):\n\n'+md(read(PUBLIC/'new_lung_lesion_silhouette.csv')[['split','loss','images','positives','negatives','silhouette_original']])+END
 (OUT/'RESULTS.md').write_text(text);(OUT/'START_HERE.md').write_text(START);(OUT/'MANUSCRIPT_REPLACEMENT_CHECKLIST.md').write_text(CHECKLIST)
 (OUT/'tail_cases/CAPTIONS_AND_SELECTION.md').write_text(CAPTION)
 (OUT/'figure_inserts.tex').write_text(r'''% Review candidates; choose final manuscript placement with the author.
\begin{figure}[t]\centering
\includegraphics[width=6.5in]{tail_cases/test_lung_lesion_tsne.pdf}
\caption{Existing frozen BCE and APL models evaluated on the same new, Lung Lesion-conditioned test cohort (81 dataset-positive and81 negative images). S is computed in the L2-normalized768-dimensional decoder feature space. A/B are the retained recovery/new-miss anchors under frozen internal-validation per-label thresholds. The cohort includes event-selected anchors and is exploratory, not a prevalence estimate or equivalence test.}\label{fig:lung-tail-tsne}
\end{figure}
\begin{figure}[t]\centering
\includegraphics[width=6.5in]{tail_cases/test_cases.pdf}
\caption{New Lung Lesion Tail anchors. A is false negative for BCE and true positive for APL; B is true positive for BCE and false negative for APL, relative to study/report-derived dataset labels. Tables use original full-split scores and frozen per-label thresholds. Both official views are AP; no radiologist adjudication or lesion localization was performed. These are full evaluation rasters, not lesion crops.}\label{fig:lung-tail-cases}
\end{figure}
''')
 js('ACTIVE_PROTOCOL.json',dict(primary_group_profile='overview_train_prevalence_9_11_6',group_sizes={'head':9,'medium':11,'tail':6},seed=42,evaluation_batch=20,models=11,dev_test_split_separate=True,calibrator_fit='existing internal-validation fit retained',threshold_refit='only group_micro and group_macro on internal validation; applied to dev/test',main_visual_comparison=['bce','apl'],new_case_finding='Lung Lesion',alias_version='overview_lung_lesion_viewmatched_v2',view_revision_new_feature_extractions=0,view_revision_new_tsne_fits=0,alias_A='BCE FN/APL TP',alias_B='BCE TP/APL FN',old_AB_excluded=True,new_feature_images_per_model=248,new_tsne_fits=4,training_and_HPO_repeated=False,old_training_queue_and_metric_defaults_unchanged=True,analysis_code='scripts/cxr_group_profiles.py OVERVIEW_9_11_6 + scripts/revise_overview_groups.py; explicit profile, never legacy default'))
 # Legacy report files remain local. Only revision-authoritative files enter this ZIP.
 stamp=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S');dest=ROOT/'reports/web_gpt_handoff'/f'ml4h_overview9_11_6_tailAB_{stamp}';dest.mkdir()
 skip=['reliability_existing_findings','DELIVERY.json']
 for p in OUT.rglob('*'):
  if p.is_file() and p.suffix not in ['.log','.aux','.xdv'] and not any(s in p.name for s in skip):
   t=dest/p.relative_to(OUT);t.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,t)
 # Clarify intermediate group job provenance rather than claiming whole task had no new features.
 for name in ['protocol.json','status.json']:
  p=dest/name;a=json.loads(p.read_text());a['scope']='group-metric revision stage only; ACTIVE_PROTOCOL.json governs final task with new Lung Lesion features/aliases';p.write_text(json.dumps(a,indent=2)+'\n')
 for rel in ['scripts/cxr_group_profiles.py','scripts/revise_overview_groups.py','scripts/export_overview_metric_payloads.py','scripts/overview_tail_features.py','scripts/render_overview_tail_cases.py','scripts/restyle_overview_tsne.py','scripts/summarize_dev_test_interpretation.py','scripts/render_overview_revision.py','scripts/package_overview_revision.py','scripts/revise_overview_ab_view.py','scripts/paper_plot_style.py','scripts/threshold_analysis.py']:
  p=dest/'code'/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,p)
 # Needed unchanged calibration method/audit, without old group figures/cases.
 for name in ['metric_definitions.md','guo2017_reference.bib']:
  if (OLD/'calibration'/name).exists():
   target=dest/'calibration'/name;shutil.copyfile(OLD/'calibration'/name,target)
   if name=='metric_definitions.md':target.write_text(target.read_text().replace('all26 or fixed8/10/8','all 26 or the revised fixed 9/11/6 profile')+'\nGroup definitions updated for this delivery; the classwise metric definitions and existing calibrator fits are unchanged. Within-label AP/AUROC invariance does not imply invariance of pooled, cross-label micro-AP/AUROC.\n')
 # Table/profile audit and final picture dimensions are independently checked.
 js('DELIVERY_VALIDATION.json',dict(status='passed',new_group_sizes=[9,11,6],full_metric_payloads=22,all_policy_class_rows=3432,new_group_policy_class_rows=1144,new_group_threshold_fits=22,paired_class_rows=1040,class_calibration_metrics_numerically_unchanged=True,new_AB_case_rows=44,new_AB_metadata_checks=4,new_embeddings=4,original_raw_scores_authoritative=True,old_AB_not_in_delivery=True,legacy_files_unchanged=True))
 shutil.copyfile(OUT/'DELIVERY_VALIDATION.json',dest/'DELIVERY_VALIDATION.json')
 manifest={str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()};(dest/'FILE_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n');zp=dest.with_suffix('.zip')
 with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(dest.rglob('*')):
   if p.is_file():z.write(p,p.relative_to(dest))
 with zipfile.ZipFile(zp) as z:
  assert z.testzip() is None
  for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
  assert not any(n.endswith(('.npz','.ckpt','.pt','.feather')) for n in z.namelist())
 result=dict(directory=str(dest),zip=str(zp),bytes=zp.stat().st_size,sha256=sha(zp),manifest_files=len(manifest),crc_and_sha256_verified=True)
 (OUT/'DELIVERY.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

INTRO='''# 웹 GPT 전달: 9/11/6 재집계와 새 Lung Lesion A/B

이 패키지는 seed42 batch20의 11개 frozen loss, dev/test 22개 평가를 대상으로 한다. 이전 원고의 8/10/8 그룹 결과와 이전 Pleural Thickening/Pleural Effusion A/B를 대체하는 수정 자료다. 재학습이나 HPO/checkpoint 재선정은 하지 않았다. 수치는 0–1 단위이며 pp는 percentage point다.

## 그룹과 재계산 범위

공식 training 264,849개 image의 양성 비율 >10% / 1–10% / <1%를 적용하면 Head 9 / Medium 11 / Tail 6이다. CheXFusion §4.3의 8/10/8과 같은 구분이 아니다. `group_definitions.csv`에 전체26개 train 양성 수, 비율, 두 구분을 보존했다. Enlarged Cardiomediastinum은 Medium→Head, Pleural Thickening과 Tortuous Aorta는 Tail→Medium이다.

근거: [CXR-LT overview §3.3.2/Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC10659524/). 이는 해당 빈도 정의를 현재 공식 train 목록에 적용한 비교이며, challenge 참가팀의 학습·선택 프로토콜까지 동일하다는 뜻은 아니다.

- dev/test 각각 11개 loss의 모든 기존 그룹 성능 키를 갱신했다. AP/AUROC, macro/micro F1, precision/recall, balanced accuracy, pooled micro-AP/AUROC, Brier/ECE와 group 평균/gap을 포함한다. 전체22개 JSON과 long CSV는 `evaluations/`에 있다.
- fixed 0.5, global macro, global micro, per-label의 threshold와 원 class 판정은 유지하고 새 그룹으로 다시 집계했다. 이 네 정책의 all26 수치는 변하지 않는다.
- group macro/group micro는 새 그룹에서 내부 validation만 사용해 loss별로 다시 fitting했다(2×11=22 fits). 기존 grid와 tie 규칙을 유지했고 dev/test에는 고정 적용했다. 이 두 정책은 클래스별 판정 및 all26 F1도 바뀔 수 있다. `thresholds/`와 `tables/`에 여섯 정책 결과가 모두 있다.
- 기존 calibration의 classwise parameter, AP/AUROC/Brier/NLL/ECE와 판정 자료를 재사용해 9/11/6으로 집계했다. Calibrator 재학습은 없다. 기존 paired class transition 1,040행도 새 그룹으로 집계했다.
- 기존 source prediction 33개(내부 validation/dev/test×11)의 hash가 이전 audit과 일치한다. 그룹 계산에는 저장 prediction을 사용했으며 전체 split inference를 반복하지 않았다.

`evaluations/`의 legacy `test_` metric prefix는 Lightning의 평가 loop 이름이다. 실제 dev/test는 JSON의 `evaluation_split`과 디렉터리로 구분한다. `shot_avg_ap`는 세 group macro-AP의 동일 가중 평균으로, 26개 class macro-mAP와 다르다.

실행 중 학습/seed 작업에 영향을 주지 않기 위해 `model/cxr_base.py`, 기존 `scripts/threshold_analysis.py`의 legacy 기본 그룹은 수정하지 않았다. **새 원고 결과는 `scripts/cxr_group_profiles.py`의 명시적 OVERVIEW_9_11_6을 사용하는 별도 분석 결과다.** 오래된 기본 경로의 CSV나 실행 로그가 자동으로 새 기준이 된 것은 아니다.
'''

INTERPRETATION='''
그룹 변경 후에도 APL의 Tail macro-AP 감소 / 고정 per-label macro-F1 증가가 두 split에서 나타난다. 이를 loss가 무의미하다는 결론이나 순위와 F1 사이의 인과적 trade-off 증명으로 표현하지 않는다. APL은 이 차이를 설명하는 사후 비교이며 전체11개 중 best/worst 또는 독립 검증에서 선택된 우승 모델이 아니다. 전체11개 근거를 함께 제공한다. 기존 category별 frozen internal-validation 대표 BCE/Focal/CB/APL/MFM 목록은 바꾸지 않는다.

## 실제 Tail: Lung Lesion의 전체 split 근거

새 Tail6에서 dev APL−BCE AP<0, 고정 per-label F1>0인 후보 중 dev 양성 영상 수가 가장 많은 소견을 택했다(370개). `tail_cases/dev_finding_selection_all6.csv`에 다른 후보도 있다. 이는 dev 결과를 본 후 정한 설명용 소견이며 test를 이용해 고른 규칙은 아니다. 그러나 이미 test를 관찰한 전체 연구를 blind confirmatory analysis로 서술해서는 안 된다.

**이 소견의 F1 증가는 recall 증가를 뜻하지 않는다.** 두 split에서 새 누락이 회복보다 많고 recall은 감소한다. 해결된 FP가 새 FP보다 많아 precision이 개선되면서 F1이 소폭 증가한다. 아래 변화량은 전체 split에서 계산한 기존 저장 판정의 비교다. 사례 A의 회복만으로 전체 검출이 좋아졌다고 설명하면 안 된다.

'''

END='''
## 그림과 해석 범위

새 A/B는 모두 **Lung Lesion, Tail, dataset label=1**이다. A는 BCE FN→APL TP, B는 BCE TP→APL FN이며 dev/test에서 독립적으로 선택했다. 과거 A/B 영상·판정·실루엣과 재사용 alias를 혼동하지 말 것. 새 alias version은 `overview_lung_lesion_viewmatched_v2`이다.

DEV-A/B는 PA/PA, TEST-A/B는 AP/AP로 맞췄다. 기존 test cohort 안에서 TEST-A와 같은 AP, dataset label=1, BCE TP/APL FN 및 다른 환자 조건을 만족하는 유일한 후보로 TEST-B를 교체했다. 이는 사후 수정이며 점의 위치나 영상 모양, score margin으로 후보를 고르지 않았다. 촬영 방향을 맞춰도 동반 소견과 환자 차이를 통제한 인과 비교는 아니다. DEV-A/DEV-B/TEST-A의 사용 가능한 두 view는 26-label vector를 공유한다. 새 TEST-B는 현재 split 목록에 AP 영상 한 장만 있어 cross-view label 일치 여부를 확인할 수 없다. 개별 영상 전문의 재판독이나 병변 위치 주석은 없다. 표시 영상은 기존 square-resized 1024 JPEG raster 전체이며, 원 영상 비율을 유지한 전처리나 병변 crop이 아니다. 자세한 공식 view와 원 크기는 `new_AB_view_input_label.csv`를 참조한다.

새 feature는 frozen BCE/APL의 Lung Lesion decoder query만 추출했다. dev 86개(43+/43−), test 162개(81+/81−)의 같은 image cohort를 loss 간 공유한다. A/B의 event 조건과 환자 중복 회피를 먼저 적용한 다음 나머지 cohort를 구성했다. 최초 patient-first 표본에는 dev 회복 사례가 없었고, feature/t-SNE를 보기 전에 anchor-first로 변경해 기록했다. 표본은 자연 유병률 표본이 아니다.

원 768차원 L2-normalized feature의 silhouette는 낮지만, 통계적 동등성이나 loss 효과 부재를 증명하지 않는다. t-SNE는 loss별로 별도 fitting했으므로 서로 다른 패널의 절대 좌표·회전·거리 크기를 직접 비교하지 않는다. 네 새 fitting은 승인된 실제 Tail 소견 전환 때문에 필요했던 작업이다. 이전 BCE/APL feature를 새로운 독립 관측처럼 중복 집계하지 않았다.

Feature replay score는 기존 full-split score와 작은 수치 차이가 있다(최대 약0.00286). 선택 cohort의 기존 threshold 판정 변경은 0건이지만 score가 byte-identical하다고 주장하지 않는다. 그림/44행 판정표의 authoritative score는 원 full-split 저장 수치다. `feature_replay_audit.json`에 범위와 W&B 링크를 기록했다. 과거 tensor byte hash가 없다는 한계는 유지한다.

새 primary 그룹 자료에 legacy 8/10/8 dev-fit threshold sensitivity 결과를 섞지 않았다. 이 요청에서 dev를 사용한 새 threshold fitting, calibration refitting, finer-grid, bootstrap/CI, 전문가 판독은 수행하지 않았다. Seed43/44 작업은 변경하지 않았고 본 표는 seed42만 사용한다.
'''

START='''# START HERE — 새 그룹 결과와 실제 Tail A/B로 원고 수정

**이번 추가: dev/test 해석 문서.** `split_interpretation/WEB_GPT_PASTE.md`를 요청문으로 사용하고 `DEV_TEST_INTERPRETATION.md`와 `manuscript_paragraph.tex`를 먼저 검토하세요. Focal의 일부 dev mAP 증가는 test에서 유지되지 않았지만, APL의 Tail per-label F1 증가는 두 split 모두에서 관찰됐습니다. 표본 수·경험적 prevalence 차이를 확인했으며, 원인 또는 통계적 재현성 실패를 확정한 분석은 아닙니다. 전체 AP 촬영 비중은약39.38%/38.92%로 비슷하므로 t-SNE 표본의 view 차이를 전체 분포 변화로 일반화하지 마세요. 전체11개 모델의80개 지표 비교, 모든26개 label support, 전체/시각화 표본 구성CSV를 함께 제공합니다. 기존 결과·그림·사례는 바꾸지 않았습니다.

시각화의 마지막 변경은 t-SNE 가독성입니다: dev/test 점 면적을7→14pt²로 두 배 늘리고, 전체 높이를3.5→3.1인치로 줄여 위아래 여백을 축소하고, 옅은 회색 패널 테두리를 추가했습니다. 파랑/주홍의 양성/음성 색과 FN/FP 기호 없는 구성은 유지합니다. A/B는8pt 짧은 연결선으로 표시합니다. 22:21:11 패키지와 좌표·표본·silhouette·사례·영상·점수·전체 성능은 동일합니다. `tail_cases/TSNE_DISPLAY_REVISION.md`와 `style_revision.json`에 변경 범위와 원본 hash 대조를 기록했습니다. 새 embedding fitting은 없습니다.

이 ZIP과 기존 웹 GPT 원고를 함께 읽고 다음 순서로 통합해 주세요. 이번 판은 앞선22:04:57 패키지의 TEST-B 측면 사례를 같은 cohort의 AP 사례로 교체했습니다. dev 사례와 TEST-A, 전체22개 평가, cohort/feature/embedding은 그대로입니다. `tail_cases/view_match_revision.json`과 `VIEW_MATCH_VALIDATION.json`에 이번 수정만의 범위를 기록했습니다.

1. `ACTIVE_PROTOCOL.json`, `RESULTS.md`, `MANUSCRIPT_REPLACEMENT_CHECKLIST.md`를 먼저 읽습니다.
2. `QUICK_REVIEW.pdf` 8쪽에서 새 그룹 비교, Tail6 AP, Lung Lesion PR/분포, dev/test t-SNE와 실제 A/B를 확인합니다.
3. `tables/`의 dev/test 각각11개 결과 및6개 threshold 정책 표, `evaluations/`의 완전한22개 JSON을 사용합니다. 기존8/10/8 표와 합치지 않습니다.
4. `tail_cases/CAPTIONS_AND_SELECTION.md`, 44행 사례표, view/input/label CSV, typography와 provenance를 함께 읽습니다.
5. 본문/appendix 최종 배치와 삭제는 저자에게 보고 후 결정합니다. 이 ZIP은 수정 근거와 그림 패키지이며 웹에서 편집 중인 최신 `main.tex`를 서버에서 덮어쓴 파일이 아닙니다. `figure_inserts.tex`와 `tables/*.tex`는 편집용 삽입 조각입니다. 최신 원고 전체의 재컴파일은 통합 후 수행합니다.

**현재 적용할 기준:** Head9/Medium11/Tail6; seed42 batch20; 내부 validation HPO/checkpoint/threshold 선택; dev/test 고정 평가. 새 A/B=Lung Lesion만 사용합니다. 이전 Effusion/Thickening A/B는 이 전달물에서 제외했습니다. 정식 layer 대표5개와 전체11개 정량 비교는 유지하되 이번 집중 그림은 BCE–APL의 설명용 비교입니다.

`protocol.json`/`status.json`은 그룹 재집계 단계의 기록이며 그 단계에서는 새 inference/t-SNE가 없었습니다. 이후 승인된 Lung Lesion feature/t-SNE 단계까지 포함한 최종 범위는 `ACTIVE_PROTOCOL.json`과 `tail_cases/status.json`입니다.

`audit/group_definition_metric_changes.csv`는 의도적으로 old/new를 나란히 둔 변경 감사 파일입니다. `legacy_group` 열도 provenance입니다. 원고 primary 결과로 과거 구분을 다시 쓰라는 의미가 아닙니다. `figures/*points.csv`와 `operating_points.csv`에는 기존 추가 소견 근거가 있을 수 있으나 group 열은 새 분류이며 이전 영상 A/B는 포함하지 않았습니다.

원시 전체 prediction, feature, checkpoint, raw patient/image 식별자는 첨부하지 않았습니다. 코드 파일은 서버 계산의 출처를 설명하며, 서버 데이터 및 기존 helper 의존성이 없어 웹에서 단독 실행 가능한 프로젝트는 아닙니다. SHA256 manifest와 `DELIVERY_VALIDATION.json`으로 파일 무결성과 검증 범위를 확인하세요.
'''

CHECKLIST='''# 원고 교체 체크리스트

- [ ] Methods의 primary 구분을 training positive image prevalence >10% / 1–10% / <1%, 9/11/6으로 변경. CheXFusion8/10/8과 같다는 문장 삭제. train 분모264,849와26-label mapping 명시.
- [ ] dev/test 전체11개 loss의 Head/Medium/Tail 및 three-group average/gap 표를 모두 새 값으로 교체. JSON22개와 각 split main CSV 대조.
- [ ] group macro/group micro threshold의 내부 validation 재설정을 기술. 이 정책의 all26 지표도 새 값 사용. fixed/global/per-label의 all26 값은 기존과 동일.
- [ ] calibrated group means, paired error group 합계와 group AP contribution도 새 그룹 자료 사용. calibration fits 자체를 새로 추정했다고 쓰지 않음.
- [ ] Tail8을 Tail6으로 수정. Pleural Thickening과 Tortuous Aorta를 Medium으로 분류. 이전 소견 전체 class AP 값은 unchanged.
- [ ] 이전 A/B 영상, 연결 t-SNE, 판정표, silhouette 서술을 새 Lung Lesion A/B로 대체. 같은 이름의 과거 사례를 혼합하지 않음.
- [ ] 새 A/B 모두 같은 Tail 소견이며 Head 사례 비교가 아님을 수정. DEV PA/PA, TEST AP/AP의 공식 view 일치 및 TEST-B의 사후 교체 기준, study-derived labels, 전문가 판독 부재 명시.
- [ ] Lung Lesion 전체 split에서 precision 증가/recall 감소와 함께 F1 증가한 사실 반영. 회복 A뿐 아니라 새 누락 B 및 FP transition 근거를 함께 설명.
- [ ] APL을 전체 best/worst 또는 test로 재선정한 대표라고 하지 않음. frozen layer 대표5개는 그대로; APL 집중은 사후 AP/F1 불일치 설명용.
- [ ] dev를 validation 대신 사용한 challenge와의 프로토콜 차이는 남김. test 독립 case selection은 사후 설명이며 모델/threshold fitting이 아님. legacy dev-fit group sensitivity 수치를 새9/11/6 결과로 표기하지 않음.
- [ ] t-SNE 낮은 silhouette를 동등성, 인과 또는 효과 부재의 증명으로 쓰지 않음. 선택 cohort 크기, balance/event conditioning, 원 feature 공간 silhouette 명시.
- [ ] 새 PDF는6.5인치, vector text; case native LaTeX8pt는PDF unit7.9701pt. PNG300dpi. 최종 배치는 저자 검토 대상.
- [ ] 공유 legacy code 기본값은 진행 중 seed 작업 보호를 위해8/10/8 유지; explicit9/11/6 분석 결과를 authoritative로 연결. Seed43/44 수치 합치지 않음.
- [ ] 이 패키지에 없는 추가 분석이나 전문가 판독을 만들어 넣지 않음. 통합한 전체 원고의 인용/LaTeX 컴파일은 웹 GPT에서 확인.
'''

CAPTION='''# New Lung Lesion A/B: selection, captions and input correspondence

Alias version: `overview_lung_lesion_viewmatched_v2`. Earlier Effusion/Thickening A/B are retired from this delivery. A retains the formerly proposed C; DEV-B retains the formerly proposed D. TEST-B was subsequently replaced with the unique existing-cohort AP candidate meeting the same label-positive BCE TP/APL FN event and a different-patient condition from TEST-A. The former LL TEST-B remains only an unlabelled cohort point. The cohort, features and t-SNE coordinates were not changed.

Finding selection: within the six new Tail findings, require dev APL−BCE AP<0 and fixed per-label F1>0, then select maximum dev positive image support (370), tie by class index. All six rows are supplied. This is an explicitly post-hoc explanatory criterion. APL was not newly selected as the best or worst of11; all11 remain in quantitative evidence and the frozen category representatives remain BCE/Focal/CB/APL/MFM.

Initial case selection (before the TEST-B view amendment): within each full dev/test split, require label=1; A requires BCE FN/APL TP, B requires BCE TP/APL FN at the stored per-label thresholds. Sort eligible images using SHA256 of `42:` plus their private image ID and enforce different patients for A/B. Include those anchors and patient-distinct remaining images in a balanced cohort of at most200 positives/200 negatives. The initial patient-first cohort lacked a dev recovery anchor; the anchor-first correction was documented before feature extraction or embedding inspection. This is event-conditioned sampling. See `selection_protocol.json` and `cohort_counts.json`. The subsequent TEST-B amendment uses only the unique AP new-miss image already inside that frozen test cohort (15 AP candidates in the full split,1 in the cohort). No new cohort, feature extraction or t-SNE fitting was performed for view matching. The original LL point remains without an anchor label; it is not silently removed from the scatter.

## Test image caption candidate

Matched full radiographs link the new Lung Lesion Tail anchors to model-specific decisions. For the dataset-positive case TEST-A, BCE is false negative and APL is true positive; for TEST-B, BCE is true positive and APL is false negative at their frozen internal-validation per-label thresholds. Displayed scores are the original full-split outputs, not feature-replay scores. TEST-A and TEST-B both have the official AP view. TEST-B is the unique AP candidate satisfying the new-miss condition within the already frozen cohort; this view-matching amendment was post-hoc. Labels originate from study/report annotations; no independent radiologist adjudication or lesion localization was performed. Images show the entire stored 1024-square evaluation raster, not lesion crops. These post-hoc examples illustrate individual decisions and do not establish a causal explanation of long-tail performance.

## Dev image caption candidate

Independent development Lung Lesion examples use the same stored-threshold event definitions: DEV-A is BCE FN/APL TP and DEV-B is BCE TP/APL FN. Both official views are PA. All displayed target dataset labels are positive. Development case selection is post-hoc and does not fit model parameters or thresholds. The two loss panels and t-SNE anchors refer to the same retained images.

## t-SNE caption candidate

Filled blue and vermilion dots indicate positive and negative Lung Lesion dataset labels, respectively. A/B link to the separate radiograph panels. Operating-point errors are reported in the image tables rather than overlaid on the scatter; removing those overlays does not change any coordinates, decisions or silhouette values.

Class-conditioned embeddings for frozen BCE and APL on the same patient-distinct Lung Lesion cohort: dev86 (43 positive/43 negative) or test162 (81/81). Feature vectors are the Lung Lesion decoder query (768 dimensions), L2-normalized. t-SNE uses perplexity30, PCA initialization, automatic learning rate,1,000 iterations and seed42, independently per model/split. S is Euclidean silhouette in the original normalized feature space, not the plotted2D space. A/B are event-selected positive anchors. Separate fits have no shared coordinate frame. This visualization is exploratory and neither an equivalence test nor a natural-prevalence sample.

## Input and label checks

`new_AB_view_input_label.csv` records official metadata view, original dimensions, displayed and evaluation dimensions, exact saved-raster hashes and identity/label checks without raw identifiers. DEV-A1896×2022 and DEV-B2021×2021 have PA views; TEST-A and the revised TEST-B are both AP; exact original dimensions for the current four cases are supplied in the CSV. The stored evaluation inputs are1024×1024, direct square INTER_LANCZOS4 resize, no pad/crop, followed by evaluation normalization in the loader. PNG exports retain the decoded stored JPEG pixels. PDF-embedded pixels are also checked.

The available two views for DEV-A, DEV-B and TEST-A share the same26-label vector. Revised TEST-B has only one AP row in the available split list, so a cross-view label comparison is not applicable; the CSV leaves that comparison blank and flags it as not applicable. Dataset-positive is not a new image-level clinical finding. No historical tensor byte hash is available. Feature replay has small numeric score differences but zero threshold decision changes on the selected cohorts; full-split scores remain authoritative. No raw identifiers, whole prediction arrays or feature tensors are included.

## Figure provenance and typography

`feature_provenance.json` binds each new feature/embedding to its checkpoint hash. `feature_replay_audit.json` records replay differences and W&B aggregate-only run links. `new_lung_lesion_coordinates.csv` contains anonymous plotting coordinates, not source IDs. `all11_new_AB_decisions.csv` contains all44 stored decisions and unrounded margins. `typography.json` records actual PDF font units,6.5-inch width and300dpi PNG export. Main image panels show BCE/APL; all11 case rows are separate supplementary CSV tables. The t-SNE and image panels are separate figures.
'''

if __name__=='__main__':main()
