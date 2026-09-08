"""Read-only split composition and existing metric comparisons for manuscript handoff."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scripts.revise_overview_groups import OUT,read,sha
from scripts.overview_tail_features import PRIVATE,PUBLIC
DEST=OUT/'split_interpretation'

def save(name,rows):pd.DataFrame(rows).to_csv(DEST/name,index=False)
def md(df):
 def fmt(v):return f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v)
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'

def main():
 DEST.mkdir(exist_ok=True)
 previous=ROOT/'reports/web_gpt_handoff/ml4h_overview9_11_6_tailAB_20260906_222620'
 protected=[p for folder in ['evaluations','thresholds','calibration','paired','tables','tail_cases','figures'] for p in (OUT/folder).rglob('*') if p.is_file() and p.suffix in ['.csv','.json','.pdf','.png']]
 before={str(p.relative_to(OUT)):sha(p) for p in protected}
 summaries=[];views=[];labels=[];patients={};cohort_patients={};sources=[]
 mapping=read(OUT/'group_definitions.csv')
 for split in ['development','test']:
  source=ROOT/f'data/cxr-lt-2023/{split}.csv';df=pd.read_csv(source);patients[split]=set(df.subject_id)
  sources.append(dict(split=split,source_csv_sha256=sha(source)))
  with np.load(PRIVATE/f'{split}_cohort.npz',allow_pickle=False) as z:
   cohort=df.iloc[z['indices']];np.testing.assert_array_equal(cohort.dicom_id.astype(str).to_numpy(),z['dicom_id']);cohort_patients[split]=set(z['subject_id'].tolist())
  for scope,data in [('full_split',df),('tsne_cohort',cohort)]:
   counts=data.ViewPosition.fillna('UNKNOWN').value_counts()
   summaries.append(dict(split=split,scope=scope,images=len(data),unique_patients=data.subject_id.nunique(),unique_studies=data.study_id.nunique(),lung_positive=int(data['Lung Lesion'].sum()),lung_positive_patients=data.loc[data['Lung Lesion']==1,'subject_id'].nunique(),lung_prevalence=float(data['Lung Lesion'].mean()),AP_count=int(counts.get('AP',0)),AP_percent=100*counts.get('AP',0)/len(data)))
   for view,n in counts.items():views.append(dict(split=split,scope=scope,official_view=view,images=int(n),percent=100*n/len(data)))
  for _,m in mapping.iterrows():
   y=df[m.finding];labels.append(dict(split=split,class_index=m.class_index,finding=m.finding,group=m.overview_cutoff_group,images=len(df),positive_images=int(y.sum()),positive_patients=df.loc[y==1,'subject_id'].nunique(),prevalence=float(y.mean())))
 assert not patients['development']&patients['test']
 assert not cohort_patients['development']&cohort_patients['test']
 save('split_and_tsne_composition.csv',summaries);save('official_view_counts.csv',views);save('all26_label_support.csv',labels)
 tables={s:read(OUT/f'tables/{s}_11_loss_main.csv').set_index('loss') for s in ['development','test']}
 changes=[]
 for loss in tables['development'].index:
  if loss=='BCE':continue
  for group in ['all','head','medium','tail']:
   for metric in ['mAP','MacroF1']:
    col=group+'_'+metric;d=tables['development'].loc[loss,col]-tables['development'].loc['BCE',col];t=tables['test'].loc[loss,col]-tables['test'].loc['BCE',col]
    changes.append(dict(loss=loss,group=group,metric=metric,threshold_policy='per_class' if metric=='MacroF1' else 'not applicable',dev_delta_pp=100*d,test_delta_pp=100*t,dev_gain_not_positive_on_test=bool(d>0 and t<=0)))
 changes=pd.DataFrame(changes);save('all_loss_dev_test_deltas.csv',changes);reversals=changes[changes.dev_gain_not_positive_on_test];save('dev_positive_test_nonpositive.csv',reversals)
 metrics=read(OUT/'calibration/class_metrics.csv');f1=read(OUT/'thresholds/class_metrics_six_policies.csv');lung=[]
 for split in ['development','test']:
  for loss in ['bce','apl']:
   m=metrics[(metrics.split==split)&(metrics.loss==loss)&(metrics.finding=='Lung Lesion')&(metrics.stage=='raw')].iloc[0]
   f=f1[(f1.split==split)&(f1.loss==loss)&(f1.finding=='Lung Lesion')&(f1.policy=='per_class')].iloc[0]
   lung.append(dict(split=split,loss=loss,AP=m.ap,AUROC=m.auroc,precision=f.precision,recall=f.recall,F1=f.f1))
 save('lung_lesion_existing_metrics.csv',lung)
 selected=changes[((changes.loss=='FOCAL')&changes.group.isin(['all','tail'])&(changes.metric=='mAP'))|((changes.loss=='APL')&(changes.group=='tail'))]
 text=INTRO+'\n## 확인된 성능 비교 (BCE 대비 percentage points)\n\n'+md(selected.drop(columns=['dev_gain_not_positive_on_test']))
 text+='\n## 전체 split과 t-SNE 표본 구성\n\n'+md(pd.DataFrame(summaries))
 text+=EXPLANATION+'\n## Lung Lesion의 실제 저장 성능\n\n'+md(pd.DataFrame(lung))
 text+='\n## 원 특징 공간 silhouette\n\n'+md(read(PUBLIC/'new_lung_lesion_silhouette.csv')[['split','loss','images','silhouette_original']])
 text+=HANDOFF
 (DEST/'DEV_TEST_INTERPRETATION.md').write_text(text)
 (DEST/'WEB_GPT_PASTE.md').write_text(PASTE)
 (DEST/'manuscript_paragraph.tex').write_text(PARAGRAPH)
 for p,h in before.items():assert sha(OUT/p)==h
 audit=dict(status='passed',scope='descriptive counts and differences from existing metrics only',full_split_patient_overlap=0,tsne_cohort_patient_overlap=0,compared_loss_group_metric_pairs=len(changes),dev_positive_test_nonpositive_rows=len(reversals),source_metadata=sources,existing_evidence_files_unchanged=len(before),new_inference=0,new_tsne_fits=0,new_threshold_fits=0,bootstrap_CI_significance_tests=0,causal_attribution=False,reference_package=previous.name)
 (DEST/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
 print(selected.to_string(index=False))

INTRO='''# Dev/test 결과 차이: 웹 GPT 원고 해석 지침

Primary evidence remains seed42 batch20,11 frozen losses,9/11/6 groups, and separately evaluated dev/test. This document adds descriptive metadata counts and comparisons of already saved metrics. It does not change figures, cases, thresholds, checkpoints or results.

**결론: 일부 dev mAP 증가가 test에서 유지되지 않았다는 관찰은 가능하지만, 그 원인을 데이터 수 또는 분포 중 하나로 확정할 수는 없다. APL의 Tail F1 개선까지 test에서 사라졌다고 쓰면 틀리다.**

비교는 각 split 내 같은 이미지로 평가한 loss−BCE 차이다. 단순히 dev의 절대 AP와 test의 절대 AP를 비교한 것과 구분한다. 모든 차이는 단일 seed의 point estimate다. 유의성이나 통계적 재현성 실패 판정은 수행하지 않았다. `dev_positive_test_nonpositive.csv`의 모든 해당 조합을 제공하며, 작은 차이도 임의로 유의한 효과라 부르지 않는다.
'''

EXPLANATION='''
## 데이터 수인가, 분포인가?

1. **전체 test가 작아서 생긴 문제라고 할 수 없다.** Test는75,492장으로 dev36,769장보다 크다. 영상 수 자체가 AP/F1의 방향을 정하지 않는다. 같은 분포에서도 표본에 따라 추정값은 달라지며, 희귀 소견의 양성 수와 환자·study별 반복 영상 구조가 중요하다. 전체 이미지 수를 독립 관측 수로 취급하지 않는다. 현재 sampling variability의 크기를 추정하지 않았으므로 수의 영향을 수치로 분해하지 않는다.
2. **경험적 label 비율 차이는 실제로 확인됐다.** Lung Lesion은 dev370/36,769=1.0063%, test548/75,492=0.7259%다. 양성 개수는 test가 더 많지만 비율은 낮다. Precision과 PR 기반 지표는 양성/음성 비율에 영향을 받는다. 같은 TPR/FPR을 가정하면 precision=pi*TPR/[pi*TPR+(1-pi)*FPR]다. 따라서 test AP/F1 하락을 전부 학습 실패로 읽을 수 없다. 그러나 이 일반적 성질이 현재 loss−BCE 차이의 부호 반전을 전부 설명한다고 검증한 것도 아니다. [Saito & Rehmsmeier2015, primary research](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432); existing bibliography key `saito2015pr`.
3. **표본 비율 차이가 모집단의 구조적 distribution shift를 증명하지는 않는다.** 관찰된 prevalence/case composition 차이는 기술할 수 있지만, sampling variation과 case-mix 또는 조건부 feature 차이의 기여를 분리하지 않았다. 한 소견의 비율 차이로 모든 Tail 지표 변화를 설명하지 않는다. 전체26개 label support는 별도CSV에 있다.
4. **전체 split의 촬영 방향과 t-SNE 표본의 촬영 방향은 구분한다.** 전체 AP 비중은 dev약39.38%, test약38.92%로 비슷하다. 반면 선택 t-SNE cohort의 AP는24/86(27.91%),66/162(40.74%)다. 이 선택 표본의 차이를 전체 dev/test의 큰 projection shift로 일반화하지 않는다. 전체 ViewPosition 세부 수는CSV를 제공한다.
5. **현재 t-SNE는 split 차이의 원인 분석이 아니다.** 서로 다른 환자 표본(dev86,test162), 균형 양성/음성, event-selected A/B를 포함하고 독립 t-SNE fitting을 사용한다. 두 모델은 각 split 안에서 동일 cohort를 공유한다. 다르게 늘어선2D 도형만으로 분포 변화나 loss 효과를 증명하지 않는다. 원 특징 silhouette는 BCE 약0.050/0.047, APL 약0.018/0.021로 둘 다 낮다. 값이 비슷하다는 것은 통계적 동등성 검정이 아니다.

Dev/test 전체 환자 목록과 t-SNE 표본 환자 목록 모두 교집합0명을 확인했다. Raw identifiers는 공유하지 않는다. 이 확인은 환자 분리의 근거이며, 모든 가능한 누출 원인을 배제했다는 포괄적 주장은 아니다.

## 평가 프로토콜과 문장 범위

- 내부 validation에서 HPO/checkpoint/threshold를 고정했고 dev/test는 별도 평가 split이다. 원고에서 challenge dev를 모델 선택에 사용한 validation이라고 바꾸지 않는다. Group threshold는9/11/6으로 바꿀 때 내부 validation에서만 재설정했다.
- Dev 그림은 관찰된 변화와 개별 사건을 설명하는 사후 자료다. Test 그림도 이미 관찰한 데이터에서 선택한 사후 사례이며, blind clinical validation이나 loss 효과의 원인 증명이 아니다.
- **현재 그림은 BCE–APL이다. Focal의 dev mAP 증가가 test에서 사라진 현상을 이 APL t-SNE가 설명한다고 연결하지 않는다.** Focal 관찰은 전체11개 정량 표에서 설명한다.
- APL의 Tail mAP 감소/F1 증가 양상은 dev/test 모두 유지된다. Lung Lesion 자체도 AP 감소/F1 증가가 두 split에서 관찰되며, F1 증가는 recall 개선이 아니라 precision 증가와 함께 나타난다. 그림A 하나의 회복으로 전체 recall이 좋아졌다고 쓰지 않는다.
- 최종 본문/appendix 배치는 저자 검토 대상으로 유지한다. Dev 그림을 설명용으로 규정하는 것과 임의로 원고에서 삭제하는 것은 별개다.
'''

HANDOFF='''
## 해도 되는 표현과 피해야 하는 표현

권장: “일부 loss에서 관찰된 dev mAP 증가는 test에서 유지되지 않았다. 반면 고정 per-label threshold에서 APL의 Tail F1 증가는 두 split 모두에서 관찰됐다. 이 지표별 차이는 일반적인 long-tail 성능 개선으로 단순화하기 어렵다.”

피할 표현: “Test 데이터가 부족해서 실패했다”, “Dev/test가 다른 분포라서 실패했다(원인 확정)”, “모든 dev 개선이 test에서 재현되지 않았다”, “t-SNE가 달라서 일반화에 실패했다”, “낮은 silhouette가 loss 무효 또는 통계적 동등성을 증명했다”, “Dev에서 고른 APL을 test에서 독립 검증했다”.

현재 요청에서 원인 확인을 위한 matched resampling, view-stratified 성능 재계산, prevalence standardization, bootstrap/CI, 다중 seed 통합은 수행하지 않았다. 필요하면 나중에 구체적인 질문과 분석 규칙을 정해 수행할 수 있지만, 현재 초안을 전달하기 위해 새로운 실험을 필수로 기다릴 필요는 없다.

## 전달 파일

`WEB_GPT_PASTE.md`를 요청문으로 사용하고 `manuscript_paragraph.tex`를 원고 삽입 후보로 검토한다. `all_loss_dev_test_deltas.csv`는10개 loss×4개group×2개지표=80개 비교를 모두 제공한다. F1 열은 frozen per-label policy이며 다른 threshold 정책까지 일반화하지 않는다. 모든6개 threshold 정책의 전체 성능은 패키지의 기존 `thresholds/metrics.csv`에 있다.
'''

PASTE='''첨부 ZIP의 START_HERE.md와 split_interpretation/DEV_TEST_INTERPRETATION.md를 먼저 읽고 원고의 dev/test 해석을 수정해줘.

- “일부 dev 개선이 test에서 재현되지 않았다”는 문장을 구체적인 loss·지표에 한정해줘. Focal의 BCE 대비 dev/test overall mAP 차이는+0.145/−0.181pp, Tail mAP는+0.422/−0.786pp야. 단일 seed point estimate이며 통계적 유의성이나 재현성 실패를 검정한 것은 아니야.
- APL의 Tail per-label macro-F1 차이는dev+1.332pp/test+2.299pp로 두 split 모두 양수이고, Tail mAP는둘 다 음수야. APL의 F1 개선까지 test에서 사라졌다고 쓰면 안 돼.
- Test가 dev보다 크므로 “test 표본 부족 때문에 실패”라고 쓰지 마. Lung Lesion의 경험적 양성 비율은1.0063%→0.7259%로 다르지만, 이 차이를 원인으로 확정하지 마. 전체 AP view 비중은39.38%/38.92%로 비슷하고, t-SNE 표본의 AP 비중 차이와 구분해줘.
- Dev 그림은 사후 변화 설명용이고, test 정량 결과와 분리해서 보고해줘. 현재 t-SNE는BCE–APL 비교이므로 Focal의 일반화 양상을 설명하는 그림이라고 연결하지 마. Test 사례도사후 선택이야.
- 내부 validation에서 모델·threshold 선택, dev/test 고정 평가 원칙을 유지해줘. 시드42 batch20,9/11/6,11개 loss,6개 threshold 정책을 유지하고 새 fitting/분석을 했다고 쓰지 마.
- split_interpretation/manuscript_paragraph.tex를 문장 후보로 사용하고, 기존references.bib의saito2015pr를 필요한 곳에 인용해줘. 중복bib를 추가하지 마.
- 본문/appendix 배치와 삭제는 나에게 먼저 보고해줘. 먼저 수정안과 해석 한계를 설명한 뒤 원고를 편집해줘.
'''

PARAGRAPH=r'''% Descriptive single-seed comparison; review wording and placement with the author.
Relative to BCE, Focal increased development macro-AP by 0.145 percentage points overall and 0.422 points for Tail classes, whereas the corresponding test differences were -0.181 and -0.786 points. Thus, some development ranking gains were not maintained on test. This observation did not apply to every metric: APL increased Tail macro-F1 at frozen internal-validation per-label thresholds on both development (+1.332 points) and test (+2.299 points), while its Tail macro-AP decreased on both splits. These are descriptive seed-42 estimates, without a statistical significance or replication test.

The development and test splits contain 36,769 and 75,492 images, respectively, with no overlapping patients in the available metadata. Lung Lesion prevalence differs between these splits (1.0063\% versus 0.7259\%). Precision--recall measures depend on class balance \citep{saito2015pr}; however, we did not isolate the contributions of sampling variability, prevalence or case mix to the observed differences. The AP projection proportions in the full splits are similar (39.38\% and 38.92\%), and the projection composition of the smaller visualization cohorts should not be generalized to the full evaluations.

Development visualizations provide post-hoc descriptions of model-specific changes; test metrics are reported separately. The BCE--APL t-SNE panels use different development and test cohorts and independently fitted projections, so their two-dimensional geometry does not establish a cause of between-split performance differences. Neither the development nor test image examples constitute independent radiologist adjudication or a causal explanation of long-tail performance.
'''

if __name__=='__main__':main()
