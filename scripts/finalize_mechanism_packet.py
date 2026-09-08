"""Write manuscript-ready text, validate figures/data and archive public evidence."""
import hashlib
import json
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import fitz
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.mechanism_probe import OUT,PRIVATE,sha,read,put


def text(name,value):
    (OUT/name).write_text(value.strip()+'\n')


def main():
    h=pd.read_csv(OUT/'training_history.csv');s=pd.read_csv(OUT/'checkpoint_selection_sensitivity.csv')
    g=pd.read_csv(OUT/'probe_group_gradients.csv');cl=pd.read_csv(OUT/'probe_class_gradients.csv')
    assert len(h)==112 and h.loss.nunique()==11 and len(s)==11
    assert len(cl)==416 and len(g)==64 and cl.support.gt(0).all()
    assert all(x['passed'] for x in read(OUT/'gradient_validation.json'))
    assert read(OUT/'controlled_validation.json')['training_steps_executed']==0
    aliases=pd.read_csv(OUT/'probe_sample_aliases.csv');assert len(aliases)==5120 and aliases.anonymous_image_key.nunique()==5120
    assert aliases.anonymous_patient_key.nunique()==4444
    for state in ['bce','apl']:
        r=read(OUT/f'replay_{state}.json');assert r['images']==5120 and r['batches']==256 and r['optimizer_steps']==0
    for state in ['bce','apl']:
        for obj in cl.objective.unique():
            q=cl[(cl.logit_checkpoint==state)&(cl.objective==obj)]
            assert q.support.sum()==5120*26 and np.isclose(q.whole_objective_mass_fraction.sum(),1)
            for group in ['all','head','medium','tail']:
                for sign in ['positive','negative']:
                    x=q[(q.label_sign==sign)&((q.group==group) if group!='all' else True)]
                    y=g[(g.logit_checkpoint==state)&(g.objective==obj)&(g.group==group)&(g.label_sign==sign)].iloc[0]
                    assert np.isclose(x.sum_abs_g.sum(),y.pooled_sum_abs_g)
                    assert np.isclose(x.mean_abs_g.mean(),y.class_mean_abs_g)
    original=ROOT/'reports/ml4h_findings/analyses/dev_lung_decision_scatter_20260906/existing_cases/new_lung_lesion_coordinates.csv'
    a=pd.read_csv(original,float_precision='round_trip');b=pd.read_csv(OUT/'tsne_plot_data.csv',float_precision='round_trip')
    for col in b.columns:np.testing.assert_array_equal(a[col].to_numpy(),b[col].to_numpy())
    dt=pd.to_datetime(h.recorded_at);tmp=h.assign(t=dt)
    elapsed=tmp.groupby('loss').t.diff().dt.total_seconds().dropna()
    q=elapsed.quantile([.25,.5,.75])
    put(OUT/'controlled_cost_estimate.json',dict(status='estimate; full training not started',
        source='101 adjacent epoch timestamp intervals from the 11 historical winning runs; includes train and validation',
        interval_seconds_q25=float(q.loc[.25]),interval_seconds_median=float(q.loc[.5]),interval_seconds_q75=float(q.loc[.75]),
        four_arms_40_epochs_gpu_hours_median=float(q.loc[.5]*40/3600),
        gpu_hours_q25_q75=[float(q.loc[.25]*40/3600),float(q.loc[.75]*40/3600)],
        sequential_wall_hours_median=float(q.loc[.5]*40/3600),two_gpu_ideal_wall_hours=float(q.loc[.5]*20/3600),
        queue_and_contention_excluded=True,current_training_vram_observation_gib=41612/1024,
        recommended_memory_capacity_gib=48,new_arm_training_vram_measured=False,
        seed_jobs='GPUs1/4/5/6/7 occupied by existing jobs at initial read-only check; GPUs2/3 reserved for idle-only evaluation; GPU0 used for completed small probe only',
        no_training_scheduled=True))
    sel=read(ROOT/'reports/ml4h_findings/visualizations/05_layer_representatives/selection.json')
    sel.pop('source',None)
    sel['current_interpretation']='APL is the approved L3 figure representative; not the best of all11 or a guarantee of category-wide performance. BCE/APL is also the current AP/F1 discrepancy case.'
    put(OUT/'APL_selection_provenance.json',sel)
    calibration=ROOT/'reports/ml4h_findings/analyses/objective_effect_decomposition_20260906/calibration'
    reuse=[]
    for filename,n in [('calibrator_parameters.csv',286),('invariance_checks.csv',572)]:
        p=calibration/filename;assert len(pd.read_csv(p))==n
        reuse.append(dict(artifact=filename,rows=n,sha256=sha(p),action='existing file inspected; not refitted or rerun'))
    reuse.append(dict(artifact='existing Lung Lesion coordinates',sha256=sha(original),action='coordinates identical; label-only display; no new t-SNE fit'))
    put(OUT/'reused_evidence.json',reuse)
    text('START_HERE.md', '''# 웹 GPT 전달 — 본문 t-SNE 정리 및 학습 신호 진단 완료

기존 최신 원고에 추가하는 패키지다. main.tex는 덮어쓰지 않았다. `MANUSCRIPT_INSERT.tex`와 `FIGURE_CAPTIONS.md`는 원고 통합용 문장이다. 새 결과를 기다리지 않고 이 근거로 초안을 마무리할 수 있다. 인과 검증용 4-arm 전체 학습은 실행하지 않았다.

## 즉시 적용할 그림 수정

본문 dev t-SNE는 `figures/development_tsne_labels_only.pdf`로 교체한다. Dataset-positive(파란 채움 원)와 Dataset-negative(주황 빈 원)만 표시한다. FN/FP 중첩 기호와 A/B 문자는 제거했다. Test 동일 형식은 supplement 후보다. 기존 전체 feature/영상 패킷은 중복 첨부하지 않았다.

기존 dev cohort 86장의 음성 43개는 BCE/APL 모두 TN이므로 실제 FP는 0개다. 이것은 누락된 marker나 전체 dev FP=0을 뜻하지 않는다. FP를 보여주기 위한 표본 추가·재선정은 하지 않았다. 이전 Test cohort에서는 BCE FP=3, APL FP=2였으며 원 판정은 `tsne_outcome_counts.csv`에 보존했다. 두 그림의 목적을 분리한다: t-SNE는 feature 분리, 앞서 제공한 전체 양성370장 산점도는 판정 변화다. 전체 dev FP 654→354는 전체 음성 집계에서 설명한다.

APL은 승인된 **L3 범주의 그림 대표**(frozen internal-validation macro-mAP 기준)다. 11개 loss 전체의 best나 모든 loss를 대변한다는 뜻은 아니다. 이번 BCE/APL 사례는 AP–F1 차이의 사후 설명에도 사용된다. 이전 문서의 단순한 “대표가 아니다”는 표현을 이 문장으로 고친다. L0 BCE / L1 Focal / L2 CB / L3 APL / L4 MFM은 유지한다.

## 완료한 첨부 요청

1. 11개 winning HPO run의 112개 epoch 기록과 2,912개 class AP를 대조했다. 현재 9/11/6은 class AP로 재집계했다. 원 legacy8/10/8 값도 별도 열에 있다.
2. 같은 run에서 All-best와 Tail-best를 비교했다. 8개 loss에서 같은 epoch이며, DB/Focal/RAL만 다르다. BCE/APL에서는 checkpoint 기준 때문에 다른 Tail-best를 놓쳤다는 설명이 지지되지 않는다. 다른 HPO candidate를 새로 선택하지 않았다.
3. 내부 train에서 예측을 보지 않고 고정한 5,120장(4,444환자) × 두 checkpoint의 새 소규모 replay와 실제 autograd를 완료했다. 각 256 physical batches×20, optimizer step=0. True pre-sigmoid logits이며 과거 full-split score를 덮어쓰지 않았다. 416개 class/sign/objective/state 행과 64개 group 행을 제공한다.
4. 4개 YAML, 동일 초기 state bytes, RNG·data 검증, 실행 script와 비용 추정을 준비했다. 전체 학습은 미실행이다. 현재 예상은 4 arms×10 epochs 총 약90 GPU-hours이며 실제 새 학습 VRAM/시간 벤치마크를 완료한 수치는 아니다.

## 읽는 순서와 파일

`MECHANISM_FINDINGS.md` → `FIGURE_CAPTIONS.md` → `MANUSCRIPT_INSERT.tex` → `QUICK_REVIEW.pdf` → 필요한 CSV/JSON. `availability.md`는 기록의 범위, `CONTROLLED_PLAN.md`는 미실행 통제 실험이다. `completion_status.json`은 완료/보존 부재를 구별한다.

`plotting/render_mechanism_figures.py --packet-dir .`는 numpy/pandas/matplotlib 환경에서 그림을 재생성한다. `scripts/`는 실제 서버 코드이고 감사/replay/통제 코드는 원 저장 자료가 있는 CheXFusion repo에서 실행한다. 패키지만으로 raw-data 분석을 재실행할 수 있다고 주장하지 않는다. `source_snapshot/`은 실행 당시 주요 코드/config를 보존한다.

Primary seed42/batch20/11 loss/26 label/overview9_11_6 및 내부-val 고정 threshold는 변경하지 않았다. Dev와 test는 구별한다. Seed43/44 작업은 변경·중단하지 않았다. 환자 원 ID·private 경로·원 영상·raw logits/features/weights는 ZIP에서 제외했다.
''')
    text('MECHANISM_FINDINGS.md','''# Loss가 바꾼 학습 신호와 Tail 결과

## 1. 파일로 확인한 사실

11개 frozen winning HPO run에는 총112개 validation epoch, 2,912개 class AP가 남아 있다. 모든 epoch에서 소견 AP 평균과 기록된 All-mAP가 일치했으며 이를 9/11/6으로 집계했다. 11개 모두 관측된 첫 epoch보다 Tail AP가 상승했고, 최고점 이후 마지막 기록에서 하락했다. 이는 validation 경로에 대한 기술이며 train AP 이력이 없으므로 train–val gap이나 overfitting의 확정이 아니다.

All-best와 Tail-best는 BCE/APL/ASL/CB/DR/Hill/MFM/PGL의 8개 run에서 같다. BCE는 zero-based epoch5(6번째 완료 epoch), APL은 epoch6(7번째)다. DB는 All7/Tail6, Focal은 All6/Tail7, RAL은 All5/Tail4다. 세 대안 epoch의 checkpoint bytes는 남아 있지 않아 그 모델의 dev/test 효과를 측정했다고 쓰지 않는다. 나머지 8개는 같은 checkpoint의 기존 dev 예측을 참조한다. 미보존 모델 때문에 새 primary 평가를 무효화하거나 재선정하지 않는다.

BCE 내부-val Tail AP는 첫0.092277→최대0.169190→마지막0.163929, APL은 0.097366→0.187126→0.160119였다. 내부-val에서 APL의 선택 시점 Tail AP가 BCE보다 높았다는 사실과, 이미 확인한 dev/test에서 APL Tail AP가 BCE보다 낮았다는 사실을 구별한다. 새로운 dev/test 분석으로 선택 기준을 바꾸지 않았다.

## 2. 실제 probe 측정

예측과 독립적으로 내부 train의 자연 빈도에서 고정한 5,120장(4,444환자, 26 label)에 BCE/APL primary checkpoint를 eval 모드로 각각 실행했다. BF16 forward의 true logits를 float32로 저장하고, 실제 BCE/APL 구현의 float32 autograd를 사용했다. 각 checkpoint256 physical batches×20, 총10,240 image-forward이며 optimizer step은 없다. Replay loop는 BCE83.19초/APL70.35초, peak allocated 약3.82GiB, reserved 약5.54GiB였다(모델 초기 로딩은 loop 시간에 포함하지 않음).

Tail6개 positive support는 Fibrosis19, Lung Lesion45, Pleural Other7, Pneumomediastinum18, Pneumoperitoneum10, Subcutaneous Emphysema63이다. Tail 양성 label entries162, 음성30,558이며 동일 이미지의 여러 소견을 서로 다른 환자로 세지 않는다. 모든 소견에 양성이 있었지만 규칙상 양성이 없었다면 NA로 처리하며 재표본화하지 않는다.

| 동일 logits에서 Full APL / BCE | 양성 class-mean | 음성 class-mean |
|---|---:|---:|
| BCE checkpoint, Tail | 1.069144 | 0.019110 |
| APL checkpoint, Tail | 1.022434 | 0.005569 |

이는 각 class의 mean absolute logit gradient를 구한 뒤 class 평균을 취한 크기의 비율이다. 전체 pooled gradient mass와 다르며 양쪽을 CSV에 제공한다. 단위는 원 g와 보고용520g를 구별했다. Full APL은 이 표본에서 Tail 양성 평균을 약6.9%/2.2% 늘린 반면 음성 평균을 크게 줄였다. 반대로 APL checkpoint의 Head 양성 평균 비율은0.812329로 감소했다. 따라서 “모든 양성을 더 강조한다”는 설명은 맞지 않는다.

BCE logits의 Tail 음성 zero-gradient 비율은 Full APL에서98.7336%, APL logits에서는0.0295%였다. 동일 objective라도 checkpoint가 만든 logits 상태에 따라 달라진다. Full APL에서 Tail 양성의 전체 절대 gradient mass 비중은 각각1.6968%/1.1386%이며, 이 비중의 증가는 해당 양성 항 자체의 증가와 다른 항의 감소 모두에 영향을 받는다. 자연 빈도의 sum과 양성/음성별 mean을 함께 해석한다.

Frozen APL(gamma_neg4/gamma_pos0/clip.05/epsilon_pos1/epsilon_pos_pow−2.5/epsilon_neg0)의 polynomial-only와 asymmetric-only를 같은 logits에서 분해했다. 양성에서는 Full APL과 polynomial-only가 같고, 음성에서는 Full APL과 asymmetric-only가 같다. 그림에서 겹치는 선은 계산 누락이 아니다. Asymmetric 요인은 focusing+clipping 묶음이며 각각의 독립 효과를 식별한 것이 아니다. 별도로 HPO한 ASL을 이 대조군으로 대체하지 않았다.

Stop-gradient를 유지한 수식 검산에서 두 실제 replay 상태의 최대 원 gradient 오차는4.57e−10 미만이었다. Autograd 결과를 finite-difference에 맞춰 수정하지 않았다. 수식 확인은 새로운 성능 결과나 역사적 학습 경로 측정이 아니다.

## 3. 지지되거나 지지되지 않는 설명

지지되는 것은 loss가 positive/negative logit 학습 신호를 비대칭적으로 바꾸며, 그 크기가 probability/logit 상태에 의존한다는 점이다. 기존 전체 dev Lung Lesion 결과에서 APL은 TP61→45, FP654→354, recall 감소와 precision/F1 상승을 함께 보였다. 이것은 순위 성능(AP)과 threshold-dependent F1을 따로 평가해야 함을 보여준다.

BCE/APL에서 All-best와 Tail-best가 같으므로, 같은 winning run의 다른 Tail epoch를 놓쳤다는 설명은 지지되지 않는다. 또한 Tail validation AP는 학습 중 전혀 증가하지 않은 것이 아니다. 이 결과를 “loss가 학습되지 않았다”로 쓰지 않는다.

기존 seed42 test에서 다른10개 loss의 평균 Tail mAP는 모두 BCE보다 낮았다. 결론은 해당 조건에서 loss 변화가 평균 test Tail ranking 개선으로 이어지지 않았다는 것이다. Loss가 보편적으로 무의미하다는 결론, APL probe를 나머지9개 loss 또는 모든 데이터셋에 일반화하는 결론은 아니다.

## 4. 남는 원인 질문과 통제 실험

국소 logit gradient는 backbone gradient, AdamW update, label 간 gradient conflict 또는 역사적 학습 경로를 측정하지 않는다. 따라서 gradient 억제가 test AP 부재의 원인임을 단독으로 입증하지 않는다. 낮은 silhouette만으로 label noise를 원인이라고 단정하지 않는다. Dev/test 차이가 데이터 개수 또는 분포 중 무엇 때문인지 이번 probe로 인과 분해한 것도 아니다.

원인을 더 강하게 검증하려면 사전 지정한 2×2 training intervention이 필요하다. 4-arm10epoch 설계와 동일 초기 weights/RNG/data 검증을 준비했으며 실제 학습은 수행하지 않았다. 초안에는 현재 측정 결과와 한계를 완성된 문장으로 쓰고, 통제 실험을 완료된 실험으로 넣지 않는다.

APL 원 논문은 polynomial coefficients와 asymmetric focusing을 구분한다([Huang et al., 2023](https://arxiv.org/abs/2304.05361)). 이번 backward의 기준은 제공한 실제 model/loss.py snapshot과 검산 결과다.
''')
    text('FIGURE_CAPTIONS.md','''# 최종 통합용 캡션

## 본문 dev t-SNE — labels only

Class-conditioned t-SNE for Lung Lesion in the retained development cohort (43 dataset-positive and 43 dataset-negative images per model). Blue filled and orange open circles encode dataset labels only; S is silhouette in the original normalized feature space, and the existing cohorts and embeddings are unchanged.

본문 연결 문장: APL is retained as the frozen L3 figure representative and as a post-hoc example of discordant AP and F1 changes; it is not an overall best-loss selection. The development feature plots describe label separation, while operating-point changes are quantified separately using all development images.

서버 판정 확인: 기존 dev t-SNE cohort에서 BCE FP0/APL FP0(음성 각43), test에서 BCE FP3/APL FP2(음성 각81)다. 본문 범례에서 FP를 빼는 이유는 데이터가 없어서 표시를 감추는 것이 아니라, **그림의 시각 부호를 dataset label 두 종류로 통일**하기 위해서다. TP/FN도 모두 제거했다. 기존 전체 dev FP654/354와 혼동하지 않는다. 기존 좌표·사례는 변경하지 않았다.

## Supplement test t-SNE

The corresponding test visualization uses the unchanged cohort of 81 dataset-positive and 81 dataset-negative images per model. Colors encode dataset labels only, with no threshold-dependent decision overlays; S is measured in the original normalized feature space.

## 학습 이력 후보

Internal-validation All and Tail mAP across the recorded epochs of the frozen BCE and APL winning HPO runs, with the first exact maximum circled. Tail mAP is reaggregated from stored class AP using the overview 9/11/6 grouping; All-best and Tail-best coincide within both runs, and completed-epoch numbering is one-based in the figure.

## Local gradient 후보

Actual float32 logit-gradient magnitudes on a prediction-independent, natural-frequency sample of 5,120 training images (4,444 patients), comparing four objectives at the same BCE or APL checkpoint logits. Values are equal-class means of positive/negative mean |520g|, divided by the corresponding BCE value within the same logit state; negative panels use a logarithmic y-axis, overlapping component curves are expected, and support and pooled gradient mass are reported separately.

Tail positive supports: Fibrosis19, Lung Lesion45, Pleural Other7, Pneumomediastinum18, Pneumoperitoneum10, Subcutaneous Emphysema63. Natural-frequency sampling is unchanged. These are local logit signals, not measured backbone updates or proof of test-performance causation.
''')
    text('MANUSCRIPT_INSERT.tex',r'''% Integration fragment only: do not replace the web-edited main.tex.
% Requires graphicx in the manuscript. Use at native 6.5-inch width for 8--9pt.
\paragraph{Representative comparison and feature visualization.}
APL is retained as the frozen L3 figure representative, selected by internal-validation macro-mAP within its category, and as a post-hoc example of discordant AP and F1 changes. It is not an overall best-loss selection. The development feature visualization encodes dataset labels only; operating-point changes are quantified separately using all development images.

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figures/development_tsne_labels_only.pdf}
\caption{Class-conditioned t-SNE for Lung Lesion in the retained development cohort (43 dataset-positive and 43 dataset-negative images per model). Blue filled and orange open circles encode dataset labels only; $S$ is silhouette in the original normalized feature space, and the existing cohorts and embeddings are unchanged.}
\label{fig:dev-lung-labels}
\end{figure}

\paragraph{Checkpoint selection sensitivity.}
We retrospectively audited 112 recorded validation epochs from the 11 frozen winning HPO runs. Current Head/Medium/Tail metrics were reaggregated from the stored 26-class AP values using the 9/11/6 grouping. All-mAP and Tail-mAP selected the same epoch in eight runs, including BCE and APL. Thus, within these two winning runs, selecting All-mAP did not discard a different Tail-best epoch. DB, Focal, and RAL selected different epochs, but the alternative checkpoint files were not retained; their downstream effects were not evaluated.

\paragraph{Local objective signals.}
For a post-hoc diagnostic, we sampled 5,120 internal-training images from 4,444 patients without using predictions. Both primary checkpoints were replayed in evaluation mode in 256 physical batches of 20 images each. We differentiated the actual float32 objectives at the resulting true pre-sigmoid logits, preserving detached focusing weights and mean reduction over $20\times26$ entries, with no optimizer updates. Across the six Tail classes, Full APL relative to BCE increased the equal-class mean positive absolute logit gradient by factors of 1.069 and 1.022 at BCE and APL logits, respectively; the corresponding negative-gradient factors were 0.0191 and 0.00557. Positive effects were not uniform: the Head-positive factor at APL logits was 0.812. Polynomial-only and asymmetric-only comparisons isolate the specified component bundle at fixed logits, rather than measuring its historical training effect.

\paragraph{Interpretation.}
Under the frozen seed-42 evaluation, objective changes altered prediction rankings and decision patterns, but none of the ten alternatives exceeded BCE in mean test Tail AP. The APL diagnostic shows that substantial asymmetric changes in local learning signals can coexist with modest or adverse ranking changes and different threshold-dependent F1 behavior. These observations do not establish that objectives are generally ineffective, nor do local logit gradients identify the causal mechanism of the test result. A controlled training intervention would be needed for that stronger claim; such an intervention has been prepared but has not been run.
''')
    text('CONTROLLED_PLAN.md',f'''# 통제 학습: 준비 완료, 실행하지 않음

4개 arm은 BCE(Y00), polynomial-only(Y10), asymmetric-only(Y01), full APL(Y11)이다. 같은 serialized initialization을 모두 사용하며 SHA256은 `{read(OUT/'controlled_initialization.json')['initial_state_sha256']}`다. 기존 HPO run을 대조군으로 재사용하지 않는다.

Seed42, 동일 internal train238006/val26843, batch20/accumulation1, 고정10epochs, AdamW3e−5/weight_decay1e−4, 119010-step cosine 및3% warmup, early stopping/HPO 없음이다. 20epoch HPO schedule을 자동 재사용하지 않고10epoch에 맞춘 공통 schedule을 명시했다. Primary는 마지막 epoch의 internal-val class AP와 All/Head/Medium/Tail mAP다. All-best는 secondary이며 Tail-best로 endpoint를 바꾸지 않는다.

Polynomial contrast=((Y10−Y00)+(Y11−Y01))/2, asymmetric bundle=((Y01−Y00)+(Y11−Y10))/2, interaction=Y11−Y10−Y01+Y00을 고정했다. 한 seed의 조건부 비교이며 통계적 유의성으로 해석하지 않는다. Asymmetric bundle은 focusing과 clipping을 함께 바꾼다.

Epoch별 sampler 순서, 항목별 augmentation seed, 동일 training/dropout RNG와 validation RNG 복구를 구현했다. 4개 config 공통 조건 일치, 초기 file hash, data split/label hash, synthetic dropout/RNG 및 epoch0 순서를 검증했다. 전체 실제 training epoch 검증은 수행하지 않았다. 준비 script의 변경을 기존 seed jobs에 적용하지 않았다.

관측된 과거 epoch 간격의 중앙값은 {q.loc[.5]/3600:.2f}h이다. 4×10 epochs 예상은 약{q.loc[.5]*40/3600:.1f}GPU-hours, 과거 Q25–Q75 기준 {q.loc[.25]*40/3600:.1f}–{q.loc[.75]*40/3600:.1f}GPU-hours다. 한GPU순차 약90h, 2GPU이상적 병렬 약45h이며 대기·I/O 경쟁은 제외했다. 현재 동일 batch20 학습 job의 관측 메모리는40.64GiB였고48GiB급GPU를 전제로 한다. 새4arms 학습 VRAM 측정값은 아니다. 초기 점검에서GPU1/4/5/6/7은사용중,2/3은기존평가용이므로 점유하지 않았다. 완료된 작은 probe만GPU0을 사용했다.

실행 코드는 `scripts/controlled_apl_ablation.py`다. 기본 mode는 validate이며 전체 학습은 시작하지 않는다. 향후 실행 범위와 자원 사용을 승인받은 뒤 repo에서 `--mode train --arm <arm> --gpu <idle GPU>`를 명시한다. `CXR_DATA_DIR`에는 기존 이미지 root가 필요하다. 기존 namespace가 있으면 자동 덮어쓰기/재개하지 않는다.

이 실행 script는 ranking-only internal validation까지다. Dev/test는 모든 arm 완료 후 별도 후속 평가로 수행해야 하며 이미 본 test를 untouched confirmatory라고 부르지 않는다. F1을 추가하면 각 arm/checkpoint에 대해 기존 grid·6개 정책을 internal validation에서 fitting한 뒤 dev/test에 고정해야 한다. 이번에는 새 threshold fitting이나 dev/test inference를 수행하지 않았다.
''')
    put(OUT/'completion_status.json',dict(training_history='completed: all11/112 epochs/2912 class AP',
        checkpoint_selection='completed: 8 same, DB/Focal/RAL different',
        unavailable_preserved_files=['DB Tail-best epoch6 checkpoint','Focal Tail-best epoch7 checkpoint','RAL Tail-best epoch4 checkpoint'],
        consequence='No downstream inference of the three unavailable alternatives; validation sensitivity is completed.',
        replay='completed: 2*256*20 image-forward; no optimizer steps',gradients='completed: 416 class and 64 group rows',
        controlled_training='code/config/shared initialization/RNG-data checks and costs prepared; zero training steps',
        tsne='labels-only rendering completed; coordinates unchanged; dev main/test supplement candidates',
        seeds43_44='existing jobs unchanged',main_tex='web-edited main untouched; integration fragment provided',
        calibration='existing286 fits and572 checks inspected, no refit',new_primary_results=False))
    # Latest user steering: one compact Head/Tail figure for the main text.
    head_caption=('Class-conditioned t-SNE of development images for Pleural Effusion (Head; 200 positive/200 negative) and Lung Lesion (Tail; 43 positive/43 negative), comparing the frozen BCE and APL models. '
        'Filled blue and open orange circles denote dataset-positive and dataset-negative labels; S is silhouette in the original normalized feature space, and the retained embeddings are displayed with a fixed rigid rotation and equal axis scaling.')
    start=(OUT/'START_HERE.md').read_text().replace('figures/development_tsne_labels_only.pdf','figures/development_head_tail_single_column.pdf')
    start=start.replace('Test 동일 형식은 supplement 후보다.', '폭3.25×높이3.75인치의 2×2 구성으로 위는 기존 Pleural Effusion(Head), 아래는 Lung Lesion(Tail), 열은 BCE/APL이다. Test 동일 형식은 supplement 후보다.')
    start=start.replace('본문 범례에서 FP를 빼는', '본문 범례에서 FP를 빼는')
    (OUT/'START_HERE.md').write_text(start)
    caps=(OUT/'FIGURE_CAPTIONS.md').read_text()
    caps=caps.replace('## 본문 dev t-SNE — labels only','## 본문 dev t-SNE — Head/Tail, single-column')
    old_caption='Class-conditioned t-SNE for Lung Lesion in the retained development cohort (43 dataset-positive and 43 dataset-negative images per model). Blue filled and orange open circles encode dataset labels only; S is silhouette in the original normalized feature space, and the existing cohorts and embeddings are unchanged.'
    caps=caps.replace(old_caption,head_caption)
    caps=caps.replace('The corresponding test visualization uses the unchanged cohort of 81 dataset-positive and 81 dataset-negative images per model.',
        'The corresponding test visualization uses the unchanged Head cohort of 200 positive/200 negative images and Tail cohort of 81 positive/81 negative images per model.')
    caps+='\n## Head 재사용과 출력 원칙\n\n기존 Pleural Effusion feature·image order·label·checkpoint hash를 현재 primary와 대조해 모두 일치했다. Head는 현재9/11/6에서도 Head다. Pleural Thickening을 Tail로 다시 넣지 않았다. 3.25인치 너비에서8–9pt를 직접 설정했다. 원 좌표에 모든 패널 동일45도 회전과 평행이동만 표시 단계에서 적용하고, x/y의 단위 축척을 같게 유지했다. 점 사이 거리·silhouette·cohort는 변경되지 않는다. 지도를 보기 좋게 늘이거나 새 embedding을 fitting하지 않았다.\n\nHead와 Tail은 서로 다른 class-conditioned feature이고 cohort 크기·소견·view·동반 label 구성이 다르다. Dev 두 cohort에는45개, test에는86개 이미지/환자가 겹친다. 이들은 합산하여 새 독립 관측으로 집계하지 않는다. 행 간 밀도나 silhouette 차이를 빈도 효과의 인과 증명으로 쓰지 않는다.\n'
    (OUT/'FIGURE_CAPTIONS.md').write_text(caps)
    tex=(OUT/'MANUSCRIPT_INSERT.tex').read_text()
    tex=tex.replace('Use at native 6.5-inch width for 8--9pt.','Main Head/Tail figure is native 3.25 inches wide with 8--9pt text.')
    tex=tex.replace(r'\includegraphics[width=\linewidth]{figures/development_tsne_labels_only.pdf}',r'\includegraphics[width=3.25in]{figures/development_head_tail_single_column.pdf}')
    original_tex_caption='Class-conditioned t-SNE for Lung Lesion in the retained development cohort (43 dataset-positive and 43 dataset-negative images per model). Blue filled and orange open circles encode dataset labels only; $S$ is silhouette in the original normalized feature space, and the existing cohorts and embeddings are unchanged.'
    tex=tex.replace(original_tex_caption,head_caption.replace(' S is',' $S$ is'))
    (OUT/'MANUSCRIPT_INSERT.tex').write_text(tex)
    text('FIGURE_READING_GUIDE.md', '''# 이 그림을 읽는 법

본문 후보: development_head_tail_single_column.pdf (3.25×3.75인치,8–9pt).

1. 위 행은 기존 Pleural Effusion(Head), 아래 행은 Lung Lesion(Tail)이다. 왼쪽 BCE와 오른쪽 APL은 각 행에서 동일 영상들을 사용한다.
2. 파란 채움 원은 해당 소견의 dataset-positive, 주황 빈 원은 dataset-negative다. 한 영상이 여러 소견에 양성일 수 있지만 각 행의 색은 그 행 소견 하나의 label이다. 모델이 예측한 양성/음성 색이 아니다.
3. 색이 서로 섞이는 정도를 본다. 같은 영상의 모델 간 이동 거리, 그림의 좌우 방향, 점 구름 크기로 우열을 판정하지 않는다. t-SNE는 각 모델에서 따로 fitting했던 기존 embedding이다.
4. S는 원래 normalized feature에서 계산한 silhouette다. Dev Head는 BCE0.214/APL0.156, Tail은 BCE0.050/APL0.018이다. 이 선택된 두 cohort에서는 APL의 분리도가 더 높아지지 않았고, Tail은 두 모델 모두 양·음성의 겹침이 크다는 기술이 가능하다. 유의성·인과·전체11개 loss의 대표 결과라고 확대하지 않는다.
5. FN/FP를 이 그림에서 읽지 않는다. 판정 변화는 전체370개 dev 양성 산점도와 전체 dev TP/FP 지표에서 읽는다. 기존 Lung Lesion dev t-SNE 표본의 FP0은 전체 dev FP가 없다는 뜻이 아니다.

그림 하나가 전달할 메시지는 “이 설명용 Head/Tail 비교에서 APL의 feature 분리 개선이 관찰되지 않았다”다. 논문의 주된 성능 결론은 전체11개 loss·26개 소견의 frozen dev/test 정량표가 뒷받침한다. Head/Tail 빈도만으로 이 차이가 발생했다고 주장하지 않는다.
''')
    status=read(OUT/'completion_status.json');status['tsne']='compact3.25in Head/Tail2x2 main dev and supplement test; labels only; fixed rigid display rotation, original embeddings reused'
    put(OUT/'completion_status.json',status)
    put(OUT/'display_transform.json',dict(transform='(xy - mean(xy)) @ [[1,1],[-1,1]] / sqrt(2)',
        scope='identical fixed45degree rigid rotation for every compact Head/Tail panel',
        fitted_to_labels=False,source_coordinates_changed=False,distances_preserved=True,new_tsne_fit=False,
        axes='equal x/y unit scale, centered square limits with12percent padding',figure_width_inches=3.25,fonts_points=[8,9]))
    # Final layout instruction supersedes both the 2x2 and labels-only drafts.
    head_caption=('Development class-conditioned t-SNE for Pleural Effusion (Head; 200 dataset-positive and 200 dataset-negative images per model), using the retained BCE/APL embeddings. '
        'Blue filled and orange open circles encode dataset labels, with crosses marking FN and plus signs FP at each model\'s fixed internal-validation per-label threshold; S is silhouette in the original normalized feature space.')
    tail_caption=('Development class-conditioned t-SNE for Lung Lesion (Tail; 43 dataset-positive and 43 dataset-negative images per model), with the same label and fixed-threshold error encoding as the Head figure. '
        'The retained negative subset contains no FP for either model; full-development FP are reported separately, and S is silhouette in the original normalized feature space.')
    start=(OUT/'START_HERE.md').read_text()
    begin=start.index('## 즉시 적용할 그림 수정');end=start.index('## 완료한 첨부 요청')
    replacement='''## 즉시 적용할 그림 수정

최종 사용자 지시: Head와 Tail을 각각 별도 1-column 그림으로 넣고 FN/FP를 표시한다. 그림 안 Development 표기는 제거하고 캡션에 split을 명시한다.

- 본문 Head: `figures/development_head_single_column.pdf` / PNG
- 본문 Tail: `figures/development_tail_single_column.pdf` / PNG
- Supplement 후보: 같은 이름의 test Head/Tail 두 그림

각 그림은 폭3.25×높이2.35인치,8–9pt의 BCE/APL 두 패널이다. 원 label은 파란 채움 원/주황 빈 원, 고정 운영점 오류는 ×FN/+FP다. 기존 좌표·표본·checkpoint를 유지했다. Dev Head의 FP는 BCE29/APL30, Tail은 둘 다0이다. Tail 전체 dev의 FP654/354와 t-SNE subset을 구별한다. FP를 추가하기 위한 표본 재선정은 없었다. 확대·왜곡 없이 동일45도 rigid rotation과 등축척으로 표시했다.

APL은 승인된 L3 범주의 그림 대표(frozen internal-validation macro-mAP 기준)이며 BCE/APL은 AP–F1 차이의 사후 설명 사례다. 11개 전체의 best나 범주 전체 효과를 보증한다는 뜻은 아니다. Focal/CB/MFM의 기존 대표 지위는 바꾸지 않는다. 이전의 labels-only·2×2 그림 지침은 이번 지침으로 대체한다.

'''
    (OUT/'START_HERE.md').write_text(start[:begin]+replacement+start[end:])
    caps=(OUT/'FIGURE_CAPTIONS.md').read_text();rest=caps[caps.index('## 학습 이력 후보'):]
    rest=rest.replace('본문 범례에서 FP를 빼는','이전 검토본의 범례에서 FP를 빼는')
    text('FIGURE_CAPTIONS.md','# 최종 분리 그림 캡션\n\n## 본문 Head\n\n'+head_caption+'\n\n## 본문 Tail\n\n'+tail_caption+
        '\n\n## Supplement test\n\nHead: replace Development with Test; retain 200 positive/200 negative. Tail: Test uses 81 positive/81 negative, with BCE FP3/APL FP2; do not reuse the development zero-FP sentence. All panels use the same frozen checkpoints and existing coordinates.\n\n'+rest)
    tex=(OUT/'MANUSCRIPT_INSERT.tex').read_text();b=tex.index(r'\begin{figure}');e=tex.index(r'\end{figure}',b)+len(r'\end{figure}')
    blocks=[]
    for group,caption in [('head',head_caption),('tail',tail_caption)]:
        blocks.append('\\begin{figure}[t]\n\\centering\n\\includegraphics[width=3.25in]{figures/development_'+group+'_single_column.pdf}\n\\caption{'+caption.replace(' S is',' $S$ is')+'}\n\\label{fig:dev-'+group+'-tsne}\n\\end{figure}')
    tex=tex[:b]+'\n\n'.join(blocks)+tex[e:]
    tex=tex.replace('The development feature visualization encodes dataset labels only; operating-point changes are quantified separately using all development images.',
        'The development feature visualizations distinguish dataset labels from fixed-threshold errors; full-split operating-point changes are quantified separately using all development images.')
    (OUT/'MANUSCRIPT_INSERT.tex').write_text(tex)
    text('FIGURE_READING_GUIDE.md', '''# 본문에 넣을 두 그림을 읽는 법

각 그림은3.25×2.35인치(8–9pt)다. Head와 Tail을 별도 figure로 넣고, split은 캡션에서 Development라고 명시한다.

**Head: Pleural Effusion.** 왼쪽 BCE와 오른쪽 APL은 같은400장(양성200/음성200)을 쓴다. **Tail: Lung Lesion.** 두 모델은 같은86장(43/43)을 쓴다. Head와 Tail의 점 개수가 다르므로 화면의 밀도를 직접 비교하지 않는다.

파란 채움 원=해당 소견의 dataset-positive, 주황 빈 원=dataset-negative다. ×는 양성을 놓친 FN, +는 음성을 양성으로 판정한 FP다. 기호가 없는 파란 점은 TP이고, 기호가 없는 주황 빈 원은 TN이다. 색은 모델의 예측 label이 아니다. Multi-label이지만 각 그림의 색은 해당 소견 하나의 binary label이다.

Dev Head: BCE TP153/FN47/FP29/TN171, APL TP156/FN44/FP30/TN170. Dev Tail: BCE TP7/FN36/FP0/TN43, APL TP5/FN38/FP0/TN43. 따라서 Head에는 실제 +가 보이고 Tail에는 +가 없다. 이것은 marker 누락이 아니며, 전체 dev의 Tail FP654/354와 작은 balanced t-SNE cohort는 서로 다른 범위다. 그림을 채우기 위해 FP 영상을 새로 고르지 않았다.

S는 t-SNE 평면이 아니라 원래 normalized feature의 silhouette다. Dev Head BCE0.214/APL0.156, Tail BCE0.050/APL0.018이다. 이 두 설명용 cohort에서 APL의 분리도는 더 높아지지 않았고, Tail에서는 두 모델 모두 양·음성의 겹침이 크다. 점의 좌우 방향·모델 사이 이동 거리·구름 크기로 우열을 판단하지 않는다. 45도 회전은 모든 패널에 동일한 rigid display transform이며 원 점 사이 거리는 보존된다.

기존 Head feature/영상 순서/label/primary checkpoint hash의 일치를 확인했다. Head와 Tail cohort에는 dev45개/test86개 영상·환자가 겹치므로 합쳐 새 독립 관측으로 세지 않는다. 소견·표본 수·view·동반 label 차이가 있어 이 차이를 빈도 효과만의 인과 증명으로 쓰지 않는다. 전체11개 loss·26개 소견·dev/test 표가 성능 결론의 주 근거다.
''')
    status=read(OUT/'completion_status.json');status['tsne']='separate Head and Tail native3.25in figures; FN/FP overlays restored from saved full-split scores; split in captions only'
    put(OUT/'completion_status.json',status)
    # Code snapshots and executable plotting code are part of the evidence.
    (OUT/'scripts').mkdir(exist_ok=True);(OUT/'plotting').mkdir(exist_ok=True)
    for filename in ['mechanism_probe.py','audit_mechanism_history.py','summarize_mechanism_probe.py','controlled_apl_ablation.py','prepare_head_tail_tsne.py','finalize_mechanism_packet.py']:
        shutil.copyfile(ROOT/'scripts'/filename,OUT/'scripts'/filename)
    shutil.copyfile(ROOT/'scripts/render_mechanism_figures.py',OUT/'plotting/render_mechanism_figures.py')
    for name in ['model/loss.py','model/cxr_model.py','model/cxr_base.py','model/layers.py','model/ml_decoder.py',
                 'dataset/cxr_dataset.py','dataset/cxr_datamodule.py','dataset/transforms.py','dataset/image_cache.py',
                 'callbacks/metrics_json_callback.py','scripts/cxr_group_profiles.py','config.yaml']:
        p=OUT/'source_snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    audit=[];review=fitz.open()
    for name in ['development_head_single_column','development_tail_single_column','test_head_single_column','test_tail_single_column','validation_history_bce_apl','local_gradient_comparison']:
        p=OUT/'figures'/f'{name}.pdf';doc=fitz.open(p);page=doc[0]
        spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
        expected_width=234 if 'single_column' in name else 468
        assert abs(page.rect.width-expected_width)<.01
        assert all(7.99<=s['size']<=9.01 for s in spans),(name,sorted(set(s['size'] for s in spans)))
        assert all(page.rect.contains(fitz.Rect(s['bbox'])) for s in spans),name
        if 'single_column' in name:
            assert all(x in page.get_text().split() for x in ['FN','FP'])
            assert 'Development' not in page.get_text() and 'Test' not in page.get_text()
        with Image.open(p.with_suffix('.png')) as im:
            assert im.width==int(expected_width/72*300) and min(im.info['dpi'])>=299.9
            size=im.size
        audit.append(dict(figure=name,width_inches=expected_width/72,height_inches=page.rect.height/72,fonts=sorted(set(s['size'] for s in spans)),
            vector_text=True,png_pixels=size,png_dpi=300,text_inside_page=True,
            renderer_sha256=sha(ROOT/'scripts/render_mechanism_figures.py'),pdf_sha256=sha(p),png_sha256=sha(p.with_suffix('.png'))))
        review.insert_pdf(doc)
    review.save(OUT/'QUICK_REVIEW.pdf');put(OUT/'typography_and_figure_audit.json',audit)
    put(OUT/'final_validation.json',dict(status='passed',class_gradient_rows=416,group_gradient_rows=64,
        support_and_mass_aggregation_consistent=True,all_gradients_finite=True,
        existing_coordinates_exactly_unchanged=True,figures=6,native_font_points=[8,9],
        primary_checkpoints_and_seed_jobs_not_modified=True,controlled_training_steps=0))
    stamp=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S')
    packet=ROOT/'reports/web_gpt_handoff'/f'ml4h_mechanism_final_{stamp}'
    shutil.copytree(OUT,packet,ignore=shutil.ignore_patterns('*_tsne_labels_only.*','*_head_tail_single_column.*'))
    files=sorted(p for p in packet.rglob('*') if p.is_file())
    for p in files:
        assert p.suffix not in ['.npz','.pt','.pth','.ckpt']
        if p.suffix in ['.md','.json','.yaml','.csv','.py','.tex']:
            assert not re.search(r'/(?:mnt|home)/[A-Za-z0-9_]',p.read_text()),f'Private absolute path: {p.name}'
        if p.suffix=='.csv':assert not set(pd.read_csv(p,nrows=0).columns)&{'dicom_id','subject_id','study_id','path','image_path'}
    pd.DataFrame([dict(file=str(p.relative_to(packet)),bytes=p.stat().st_size,sha256=sha(p)) for p in files]).to_csv(packet/'manifest_sha256.csv',index=False)
    archive=packet.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(packet.rglob('*')):
            if p.is_file():z.write(p,arcname=f'{packet.name}/{p.relative_to(packet)}')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for r in pd.read_csv(packet/'manifest_sha256.csv').itertuples():assert hashlib.sha256(z.read(f'{packet.name}/{r.file}')).hexdigest()==r.sha256
    print(json.dumps(dict(zip=str(archive),files=len(files)+1,bytes=archive.stat().st_size,status='passed'),indent=2))


if __name__=='__main__':main()
