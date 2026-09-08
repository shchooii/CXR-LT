"""Write the supplemental web handoff from completed, validated A/B/C tables."""
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
import pandas as pd
from paired_label_recall_ap import OUT, ROOT, LOSSES, GROUPS, sha, put, csv


def mdtable(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v) for v in row)+' |' for row in rows])


def write(name,text):
    (OUT/name).write_text(text.strip()+'\n')


def main():
    assert json.loads((OUT/'validation.json').read_text())['status']=='passed'
    a=pd.read_csv(OUT/'A/paired_group_metrics.csv',float_precision='round_trip')
    b=pd.read_csv(OUT/'B/bce_apl_tail_all_targets.csv',float_precision='round_trip')
    c=pd.read_csv(OUT/'C/all260_contribution_change_summary.csv',float_precision='round_trip')
    reused=pd.read_csv(OUT/'reused/test_tail_all_loss_primary_transitions.csv',float_precision='round_trip')
    classes=json.loads((ROOT/'reports/ml4h_findings/visualizations/01_threshold/six_policies/bce/audit.json').read_text())['classes']
    csv('group_manifest.csv',[dict(class_index=i,finding=classes[i],group=g,group_profile='overview_train_prevalence_9_11_6')
        for g,indices in GROUPS.items() if g!='all' for i in indices])
    # Retain provenance and old aggregate gradient measurements, not old training plans.
    prior=ROOT/'reports/ml4h_findings/analyses/mechanism_diagnosis_20260907'
    copies=[]
    for filename in ['APL_selection_provenance.json','probe_group_gradients.csv','probe_support.csv',
                     'objective_definitions.json','gradient_validation.json']:
        source=prior/filename;target=OUT/'reused'/filename
        shutil.copyfile(source,target)
        copies.append(dict(file='reused/'+filename,source='previous_mechanism_packet/'+filename,sha256=sha(source),status='reused_without_recomputation'))
    for src in ['paired_label_recall_ap.py','validate_paired_label_recall_ap.py','package_paired_label_recall_ap.py','cxr_group_profiles.py']:
        dest=OUT/'code'/src;dest.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/'scripts'/src,dest)
    request_root=Path('/mnt/zvrs202/cshoon/.codex/attachments')
    for ident,name in [('ff4c9b0a-e495-43a4-b99c-ec6fc9eb50eb','01_EXECUTION_REQUEST.txt'),
                       ('96d520b5-2d3c-42bd-a4b4-b0dbe785f67e','02_INTERPRETIVE_GUIDANCE.txt')]:
        dest=OUT/'requests'/name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(request_root/ident/'pasted-text.txt',dest)
    put(OUT/'reused/provenance.json',copies)
    ar=[]
    for loss in LOSSES:
        sub=a[(a.cohort=='all_available_study_views')&(a.group=='tail')&(a.loss==loss)].set_index('label_version')
        ar.append([loss.upper()]+[f'{100*sub.loc[v,m]:+.3f}' for v,m in [
            ('automated','delta_vs_bce_map_common_valid_labels'),('manual_report','delta_vs_bce_map_common_valid_labels'),
            ('automated','delta_vs_bce_f1_class_mean'),('manual_report','delta_vs_bce_f1_class_mean')]])
    atable=mdtable(['Loss','ΔTail mAP auto (pp)','ΔTail mAP manual (pp)','ΔTail F1 auto (pp)','ΔTail F1 manual (pp)'],ar)
    br=[]
    for split in ['development','test']:
        for target in [.1,.2,.4,.6,.8]:
            q=b[(b.split==split)&(b.target_recall==target)].set_index('loss')
            br.append([split,f'{target:.2f}',f'{100*q.loc["bce","recall_class_mean"]:.2f}',
                       f'{100*q.loc["apl","recall_class_mean"]:.2f}',
                       f'{q.loc["bce","fp_per_1000_negatives_class_mean"]:.3f}',
                       f'{q.loc["apl","fp_per_1000_negatives_class_mean"]:.3f}',
                       f'{100*q.loc["apl","delta_vs_bce_f1_class_mean"]:+.3f}'])
    btable=mdtable(['Split','Val recall target','BCE actual recall %','APL actual recall %',
                   'BCE FP/1000 neg','APL FP/1000 neg','APL−BCE F1 pp'],br)
    cr=[]
    for r in c[(c.loss=='apl')&(c.group=='tail')].itertuples():
        cr.append([r.finding,r.positive_support,r.positive_change_count,r.negative_change_count,r.zero_change_count,
                   f'{100*r.gain_sum:+.4f}',f'{100*r.loss_sum:+.4f}',f'{100*r.net_sum:+.4f}'])
    ctable=mdtable(['Finding','Dev positives','Contribution ↑','↓','Same','Gain sum pp','Loss sum pp','Net AP pp'],cr)
    contrast=[]
    for loss in ['apl','asl','db','pgl']:
        r=reused[reused.loss==loss].iloc[0]
        contrast.append([loss.upper()]+[f'{100*r[m]:.2f}' for m in ['recovery_rate_positive_label_macro',
            'new_miss_rate_positive_label_macro','new_alarm_rate_negative_label_macro','resolved_alarm_rate_negative_label_macro']]+
            [f'{100*r.delta_f1_label_macro:+.2f}'])
    contrasttable=mdtable(['Loss','Recovery %','New miss %','New alarm %','Resolved alarm %','ΔF1 pp'],contrast)

    write('START_HERE.md', '''# Web GPT handoff — completed supplemental A/B/C

이번 패키지는 **완료된 seed42 후속 분석**이다. 먼저 `RESULTS_AND_LIMITS.md`, `MANUSCRIPT_TEXT.md`, `availability.json`을 읽고 기존 원고에 통합한다. 표 단위·denominator·split을 반드시 유지한다.

- 주 결과는 seed42 / 평가 batch20 / 11 loss / 26 labels / Head9·Medium11·Tail6 / frozen internal-validation selection 그대로다. 기존 주 6-policy 파일을 덮어쓰지 않았다.
- A: 배포된 수동 **보고서** 라벨을 같은 frozen test score에 적용. 전체 해당 study view 624장과 배포 목록 406장 결과를 별도로 제공한다. 독립 영상의학과 재판독이 아니다.
- B: **새 보충 threshold fitting** 1,430개를 internal validation에서만 수행했다. 5개 목표 전부 제공하며 dev/test의 실제 recall은 동일하지 않다.
- C: dev 10 alternatives×26 소견의 기존 AP를 양성 영상별로 분해했다. Lung Lesion 370개 모두와 기존 DEV-A/B를 연결했다.
- 두 번째 첨부의 APL/ASL/DB/PGL 오류 변화 수치 20개는 기존 집계와 모두 일치한다. APL을 모든 loss의 공통 메커니즘으로 일반화하지 않는다.
- 이번에 새 training, X-ray inference, t-SNE fitting, 사례 선정, calibration, primary threshold 변경, seed43/44 변경은 없다. 4-arm 및 2-arm continuation은 실행하지 않았다. 전체11loss gradient 확장은 두 번째 문서의 후속 제안으로 남기고 이번 A–C 완료 결과와 혼합하지 않았다.

`REQUEST_COVERAGE.md`는 두 첨부의 반영 범위, `TABLES.md`는 검토용 수치, `DATA_DICTIONARY.md`는 파일별 의미, `FIGURE_PROPOSAL.md`는 새 그림 1개 제안이다. 결과를 보고 유리한 recall 목표나 사례를 새 대표로 고르지 않는다.

이 ZIP은 `ml4h_mechanism_final_20260907_083116.zip`에 이어지는 **추가 근거 패키지**다. 웹에서 수정한 main.tex/PDF를 서버가 최신본으로 보유한다고 가정하지 않는다. 이번 서버 작업은 원고 후보 문장을 제공하며 웹 원고를 덮어쓰거나 다시 컴파일하지 않았다. 기존 Head/Tail 분리 single-column t-SNE, FN/FP 표식, dev split을 캡션에 적는 구성은 유지한다. 폐 X-ray 추가·변형은 없다.

`manifest.csv`에 모든 전달 파일의 SHA256을 기록했다. 원 prediction/feature/checkpoint, raw X-ray, raw patient/image/study ID 및 원 영상 경로는 포함하지 않았다. C의 환자·study key는 기존 무작위 익명 alias다.
''')
    write('TABLES.md',f'''# 검토용 표 — 전체 정밀도는 CSV

## A. 같은624장, 같은score에서 라벨만 변경

모든 값은 동일 cohort의 BCE 대비 차이. 26개 전체와 Tail6개 모두 두 라벨 버전에서 양성/음성이 있어 AP 유효하다. 아래는 Tail6개 class mean. 각 label의 이미지 support는 `A/support_and_discordance.csv`에 있다.

{atable}

배포406장만의 결과는 별도 CSV cohort=`released_406_images`다. 두 cohort는 중첩되므로 합산하지 않는다.

## B. 보충 validation recall 정책 — Tail6 class mean

Recall/FP는 **실제 dev/test 측정값**이다. FP/1000은 label별 음성 이미지 수를 분모로 계산한 뒤 class mean. 서로 다른 label의 음성 기회를 합친 pooled 값은 별도 group CSV에 있다. F1은 class별 F1 평균이며 mean precision/mean recall의 조화평균이 아니다.

{btable}

## C. APL−BCE dev AP 기여 분해

기여 변화의 부호는 TP/FN 변화와 다른 개념이며 exact float64 차이로 구분했다. Gain/loss 합의 단위는 AP percentage point.

{ctable}

## 기존 test 주 per-class 정책: loss별 다른 오류 변화

{contrasttable}

Recovery/new miss는 각 소견의 **전체 양성 수**, new/resolved alarm은 **전체 음성 수**가 분모다. 이후 Tail6개 class mean을 취했다. 따라서 두 종류의 비율을 서로 빼거나 같은 denominator의 확률로 취급하지 않는다. pooled counts는 기존 CSV에 별도로 있다.
''')
    write('RESULTS_AND_LIMITS.md', '''# 결과와 해석 범위

## 완료 상태

A–C를 순서대로 CPU에서 완료했다. 분석 전 `protocol.json`과 frozen score/audit metadata SHA256을 고정했다. 분석 후 44개 audit/metadata snapshot 불변을 확인했고 모든 사용 NPZ의 실제 해시도 로딩 시 검증했다. `validation.json`은 통과다. 세부 수치는 `TABLES.md`와 CSV를 사용한다.

## A. 라벨 민감도는 실제로 관찰되며, subset 선택 효과와 구분해야 한다

기존 로컬 v2.0.0의 `cxr-lt-2024/test_labeled_task2.csv`는 406행/406 study/330환자다. SHA256은 배포 manifest와 일치한다. 406개 image 모두 frozen2023 test annotation에 연결됐으며 study의 `s` 접두사만 정규화한 뒤 study·subject 대응도 모두 확인했다. ID 누락·중복·study 충돌은 없다. 수동26label은 모두 binary이며 unknown을0으로 채우지 않았다.

2024 `Normal`은 이번 26-class 수동 report subset에서 2023 `No Finding` 슬롯으로 대응했다. 수동 양성37개 및 다른25개 소견의 prevalence가 2023 overview Table4의 표시 정밀도와 모두 일치한다. 이는 공개 계보·스키마·분포의 정합성을 지지한다. 별도 2023 수동 원파일은 로컬에 없어 **독립적인 두 버전 ID/label/byte equality를 입증한 것은 아니다**. 이번 결과의 식별자는 명시적으로 v2.0.0의 실제 2024 Task2 파일이다.

요청한 모든 view를 포함하면624장이다. 추가218장은 수동 보고서 라벨을 동일 study 키로 연결했으며 새 영상 판독으로 생성한 label이 아니다. study당 영상 수는1장219개,2장160개,3장23개,4장4개다. 배포 목록 자체는 한 study당1장인406장이고 이것도 별도 secondary 결과로 제공한다. 두 결과는 image-level 평가이며 임의 study score 평균을 사용하지 않았다. 추가 view는 서로 독립된 환자 관측이 아니며 study마다 가중되는 이미지 수가 다르다.

624장의 같은 score에서 label만 교체하면 전체16,224 image-label 중1,129개(6.96%)가 달라진다: auto-positive→manual-negative907개, 반대222개. 공식406장에서는10,556개 중753개가 달라진다. 전체26개/Tail6개 모두 공통 AP-valid mask에 남는다. 그럼에도 Lung Lesion 수동 양성은624장 중6장뿐이다(자동 양성47장). 작은 support에 대한 point estimate이며 유의성/CI를 계산하지 않았다.

**624장 Tail에서 CB/MFM/PGL/DR의 BCE 대비 AP 차이는 라벨 교체 후 양수에서 음수로 바뀐다.** APL은 두 라벨 버전에서 Tail AP 차이가 각각+1.394/+1.595pp로 양수이며, Tail F1 차이는−0.256→+0.914pp다. DB의 Tail F1 차이는+1.351→−1.655pp로 바뀐다. 전체26label APL mAP 차이는+0.223→−0.025pp로 부호가 바뀌지만 매우 작은 차이이므로 실질적 우열을 확정하지 않는다. 상반되는 loss와 유지된 결과도 모두 반환했다.

**전체 test에서 모든 대안의 Tail AP가 BCE보다 낮았던 결과와, 이 disease-enriched subset에서 일부 대안이 높은 결과를 비교하여 ‘수동 라벨이 원인’이라고 하면 안 된다.** APL/DB는 이 subset의 자동 라벨에서도 이미 Tail AP가 높다. 비교 cohort가 바뀐 효과와 label만 바뀐 효과를 구분한다. 배포406장만 쓰면 Hill/Focal/RAL의 작은 AP 차이 부호도 달라져 view 포함 범위에도 의존한다. 이는 generalization 한계이며 새로운 최적 평가 cohort를 고르는 근거가 아니다.

이 분석은 **평가 라벨 버전에 대한 수치 민감도**를 보여준다. 학습 라벨 noise가 평균 Tail 개선 부재를 유발했다는 인과 설명이나 영상의 참된 병변 여부를 입증하지 않는다.

## B. APL의 F1 이득은 정책 전반에서 유지되지 않는다

내부 validation의 unique score에서 target recall0.10/0.20/0.40/0.60/0.80을 만족하는 최고 threshold를11loss×26label마다 정했다. Tie block을 통째로 포함했고 다음으로 높은 unique score에서는 목표를 만족하지 못하는지 검증했다. 전부 양성 support가 있어1,430개 정책 모두 유효하다. Threshold 동률에는 최대531개 이미지가 포함되며 validation 달성 recall은 목표보다 최대0.0481 높았다. 이것은 tie와 support의 결과다.

Threshold 파일을 저장·해시 고정한 후2,860개의 dev/test class 결과와440개 group 결과를 계산했다. **주 per-label F1 threshold의 대체가 아닌 새로운 보충 fitting**이다. dev/test를 fitting에 사용하지 않았으며 실제 test recall을 같게 맞췄다고 하지 않는다.

Test Tail에서 APL−BCE F1 차이는 목표 순서대로 **+0.858, −1.661, −1.765, −0.922, −0.477pp**다. 목표0.10에서는 APL의 FP/1000음성 class mean이3.854로 BCE4.070보다 낮지만, 나머지 목표에서는 더 높다. 실제 recall도 다르다. 목표0.20의 test recall은 BCE32.82%,APL28.40%이며 목표0.60에서는 BCE66.65%,APL68.27%다.

Dev에서는5개 목표 중0.60에서만 APL의 Tail F1 차이가 양수다. 따라서 주 per-class 정책에서 관찰된 APL의 test Tail F1+2.299pp를 정책 불변의 우위로 일반화할 수 없다. 더 큰 raw threshold 숫자 자체가 더 좋은 판별 또는 일관되게 보수적인 모델을 뜻하지 않는다. 저/고 목표의 FP·recall·F1을 함께 보아야 한다.

## C. 작은 AP 감소 안에도 증가와 감소 기여가 함께 있다

동일 positive의 tie-block precision/Npositive를 계산했다. 모든286개 loss-label에서 기여 합과 기존 저장 AP의 최대 차이는2.22e−16이며 같은 평가 함수의 torchmetrics float32 결과와 최대 차이는1.10e−7이다. 평가 정의를 바꾼 것이 아니라 기존 noninterpolated AP를 분해한 것이다. 인위적 tie 순서에 불변인 synthetic tie 검산도 통과했다.

APL dev Lung Lesion370개 중 **171개는 AP 기여 증가,198개는 감소,1개는 동일**했다. 증가 기여 합+0.8029pp, 감소−0.9236pp, 순변화−0.1206pp다. AP는0.0527816177→0.0515751753이다. 증가한 양성이 없었던 것이 아니라, 감소 기여의 크기가 증가를 상쇄했다.

보존한 DEV-A는 BCE FN→APL TP이며 기여도+0.00009304 증가했다. DEV-B는 TP→FN이며 기여도−0.00005542 감소했다. 두 사례를 새로 고르지 않았고 전체370개를 함께 제공한다. 개별 기여는 해당 양성보다 높은 score를 받은 다른 양성/음성들에도 의존하므로 그 영상 자체의 절대적 품질이나 임상 원인을 뜻하지 않는다.

370개 기존 alias·score·threshold·TP/FN·projection과 co-label count를 기존 metadata와 검증했다. Projection은340개 확인,30개는 기존 metadata에서도 결측이다. 결측을 임의로 추정하지 않았다. Co-label count는 target을 뺀 dataset-positive 개수이며 전문가 판독이 아니다.

## Loss별 해석과 원고 결론

두 번째 문서의 APL/ASL/DB/PGL20개 수치는 기존 test Tail per-class 집계의 반올림과 모두 일치한다. APL/ASL은 class-mean 관점에서 recovery보다 new miss가 많고 new alarm보다 resolved alarm이 많다. DB/PGL은 recovery가 new miss보다 많으면서 new alarm이 resolved alarm보다 많다. DB는F1+1.00pp, PGL은−2.00pp다. 서로 다른 오류 재분배가 나타나므로 ‘F1 증가=희귀 양성 회복’이라는 단일 설명은 맞지 않는다. 클래스별 F1의 비선형성 때문에 group rate만으로 F1 변화량을 분해했다고 하지는 않는다.

APL은 승인된 **L3 그림 대표**이며, 현재 BCE/APL 비교에서는 **AP/F1 차이를 설명하는 case study**다. L3의 frozen internal-validation macro-mAP 기준 선정과, test 결과를 이미 본 뒤 그림 대표를 논의했다는 기록을 그대로 보존했다. 전체11loss의 best/worst나 공통 메커니즘 대표로 재선정하지 않는다.

기존 frozen-logit probe는 APL의 국소 negative-label gradient가 줄어드는 것을 확인했다. 이는 **음성 label을 가진 학습 항의 gradient 기여 감소**이며 ‘negative prediction을 억제’하거나 최종 FP 감소를 인과적으로 증명하는 것과 다르다. 새 A–C도 그 연결을 입증하는 통제 학습은 아니다.

**현재 Findings의 관찰적 결론은 A–C만으로 완성할 수 있다.** 주 seed42에서 평균 test Tail ranking 개선은 없었고, 오류 변화와 F1 이득은 objective·운영점·평가 label/cohort에 의존한다. 원인 규명 완료, 데이터셋 전반의 loss 무용론, ICD 결과 차이의 단일 원인으로 확대하지 않는다. 현재 실행에 4-arm/2-arm continuation이나 all11 gradient extension을 포함시키지 않았다.
''')
    write('MANUSCRIPT_TEXT.md', '''# 원고에 넣을 수 있는 문장 후보

These are manuscript-ready observational descriptions, not a new primary protocol. Cite the supplied CSVs for numerical audit and merge citations into the existing references.bib without duplicating entries.

## Main results / discussion

Under the frozen seed-42 protocol, none of the ten alternative objectives improved mean test Tail AP over BCE. However, changes in Tail F1 reflected heterogeneous error trade-offs. At the primary per-label operating points, APL and ASL had more newly missed than recovered positives on a class-macro basis, while resolving more false alarms than they introduced. DB recovered more positives and introduced more false alarms, with a Tail F1 gain of 1.00 percentage point; PGL exhibited changes in the same directions but a Tail F1 decrease of 2.00 percentage points. These group-level rates describe error redistribution and are not an additive causal decomposition of macro-F1.

APL is used as a concrete AP/F1 case study and retains its previously approved role as the L3 visualization representative selected by frozen internal-validation macro-mAP. It is not assumed to explain the mechanisms of all evaluated objectives. In particular, suppression of negative-label logit gradients in the existing APL probe does not establish that this local behavior caused the observed false-positive reduction after training.

Supplementary validation-recall-targeted policies further showed that the APL F1 gain was operating-point dependent. Across targets of 0.10, 0.20, 0.40, 0.60, and 0.80, the test Tail macro-F1 differences from BCE were +0.858, −1.661, −1.765, −0.922, and −0.477 percentage points. These policies were fit only on internal validation and applied unchanged to development and test; they did not match the models' achieved test recall. Thus the primary per-label F1 gain should not be interpreted as a policy-invariant improvement in rare-positive detection.

## Supplement: paired report-label sensitivity

We conducted a paired sensitivity analysis using the locally available CXR-LT v2.0.0 Task2 manual-report annotation file. All 406 released image rows mapped to frozen 2023 test predictions and to 406 studies from 330 patients. Including all available test views of those studies yielded 624 images; report labels were shared through the verified study mapping. The released 406-image list was evaluated separately, without score-based view selection or study-score aggregation. The two cohorts overlap and should not be treated as independent replications.

For each label, automated and manual-report labels were evaluated on the same observed images using identical scores and the primary frozen internal-validation per-label thresholds. AP was reported only when both positive and negative observations were available in both label versions; all 26 labels met this condition here. Precision, recall, and F1 used zero for zero denominators when observations were present. Unknown labels would have been excluded rather than treated as negative; none occurred in this release file. The annotation source and the challenge overview are documented in SOURCE_VERIFICATION.md.

Among the 624 images, 1,129 of 16,224 image-label entries differed between versions. Relative Tail AP differences for CB, MFM, PGL, and DR changed from positive to negative after label replacement, whereas APL remained above BCE under both versions (+1.394 and +1.595 percentage points). APL's Tail F1 difference changed from −0.256 to +0.914 percentage point, while DB's changed from +1.351 to −1.655 percentage points. These comparisons support sensitivity of evaluation to the report-label version, but do not identify training-label noise as the cause of the full-test findings. The disease-enriched subset also differed from the full test set under automated labels, and manual Lung Lesion support was only six images. No independent radiologist image adjudication was performed.

## Supplement: AP contributions

For a positive development image i in class c, we assigned the contribution a_ic = precision_c(score ≥ score_ic) / N_c_positive. All members of a score-tie block were retained when computing precision. Summing these contributions reproduced the stored noninterpolated AP, with maximum absolute error 2.22×10^−16 across 286 loss-class combinations. The decomposition introduces no alternative primary AP definition.

For Lung Lesion, APL increased the contributions of 171 of the 370 development positives, decreased those of 198, and left one unchanged. Positive and negative changes summed to +0.8029 and −0.9236 AP percentage points, respectively, yielding the observed net decrease of 0.1206 percentage point. The retained DEV-A and DEV-B examples were linked without reselection, and all 370 positive cases were exported with their existing anonymous aliases. A contribution depends on other observations ranked above the image and is not an image-specific causal attribution or clinical explanation.

## Closing interpretation

Long-tail mitigation cannot be characterized by a single aggregate F1 gain or a generic notion of positive emphasis. Under this protocol, objectives altered ranking contributions and redistributed missed positives and false alarms differently. Their evaluation also depended on operating-point selection and the report-label version in a selected subset. Ranking quality, rare-positive recovery, and false-alarm burden should therefore be reported separately. These observational findings do not establish a shared causal learning mechanism or explain the difference from the earlier ICD-coding study.
''')
    write('SOURCE_VERIFICATION.md', '''# Label-source and evaluation-unit verification

- [CXR-LT v2.0.0 release](https://physionet.org/content/cxr-lt-iccv-workshop-cvamd/2.0.0/) describes the manual-report subset and names the Task2 files. The actual local Task2 test CSV was verified against its release SHA256: `0bc761558306983f953d3a53357719b4777e2de4c461b84ecc57df05325e9193`. This is evidence of an available artifact, not just a website description.
- [2023 challenge overview, final published article, §2.1.2/§2.2/§3.4](https://pmc.ncbi.nlm.nih.gov/articles/PMC11365790/) describes report annotation and the image-prediction challenge; Table4 provides manual prevalence used only for a coarse provenance check. This is the final article corresponding to the [requested preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC10659524/).

Local verification is in `availability.json` and `A/provenance_label_alignment.csv`. All26 manual prevalence values agree with the published rounded values, including37/406 for the Normal/No Finding column. This is not a proof of row-level identity with a separate 2023 manual file. No such independent artifact was present in the inspected local release. Use the verified2024Task2 artifact name explicitly.

Official released list:406 images, one per report study. Requested supplemental expansion:624 existing test images from the same406 studies, using their report-level labels; no study-averaged scores or view selection by performance. Label provenance is report-based in both cohorts. The added218 views were not newly reread or manually annotated as separate images.

No new citation entry is supplied blindly: match these sources to the existing overview/dataset references in the latest web manuscript. Do not overwrite the references.bib with template examples.
''')
    write('DATA_DICTIONARY.md', '''# Files and numerical conventions

## A

- `paired_class_metrics.csv`:1,144 rows =2 overlapping cohorts×2 label versions×11 losses×26 labels. AP, original primary threshold, support, TP/FP/FN/TN, precision/recall/F1 and same-cohort/same-label-version BCE differences.
- `paired_group_metrics.csv`:176 rows =2cohorts×2versions×11losses×4groups. `map_common_valid_labels` averages the explicitly listed shared valid-label mask. `*_class_mean` and `*_pooled` differ in weighting. AP is not pooled here.
- `paired_label_version_differences.csv`:572rows, manual−automated metric differences and changes in BCE-relative differences on exactly the same images.
- `support_and_discordance.csv`:52rows with classwise paired/unknown/positive/negative counts and discordance2×2 counts; images/studies/patients are cohort counts, not summed across labels.
- `provenance_label_alignment.csv`:26 source-column names and the coarse published-prevalence check. Not an independent2023 ID identity test.
- `cohort=all_available_study_views` is the requested624-image analysis; `released_406_images` preserves the official list as a separate secondary analysis. The406 rows are contained in624 and must never be added to it.

## B

- `validation_recall_thresholds.csv`:1,430 new supplementary thresholds. Each row records fit split, achieved recall, ties, highest feasible threshold and the next higher unique threshold's recall. Values are serialized with17 significant digits and reloaded before application. Float32 score/threshold precision is preserved.
- `threshold_freeze.json`:SHA256 and timestamp immediately before dev/test application. `application_started=false` records that freeze-time state; completed application is recorded in top-level `execution.json`.
- `frozen_recall_policy_class_metrics.csv`:2,860rows =2splits×11losses×26labels×5targets. BCE deltas compare the same target and split, not matched actual test recall.
- `frozen_recall_policy_group_metrics.csv`:440rows =2splits×11losses×5targets×4groups. Class means weight labels equally; pooled counts sum image-label opportunities and are not unique-patient counts. `fp_per_1000_negatives_pooled=1000ΣFP/Σnegative`.
- `bce_apl_tail_all_targets.csv`:20-row convenience subset, with all5targets and bothsplits retained.

## C

- `all260_contribution_change_summary.csv`:10alternatives×26classes, development only. Counts refer to positive images whose AP contribution increased/decreased/was exactly unchanged. `gain_sum+loss_sum=net_sum`; `existing_ap_delta` is from stored primary metrics. Medians cover all changes and positive/negative subsets separately. No effect-size significance cutoff is used.
- `all286_ap_implementation_checks.csv`:11losses×26labels, sum vs sklearn, torchmetrics used by current evaluation implementation, and saved AP. Tiny float32/float64 differences are not metric changes.
- `dev_lung_lesion_all370_contributions.csv`:all370 existing dev target-positive image aliases; original score/threshold/outcomes, AP contributions, dataset co-label count excluding target, existing projection.30official views are missing and remainUNKNOWN. There is no new clinical interpretation.
- `retained_DEV_AB_contributions.csv`:two unchanged PA cases from the370; subset only, never independent observations.

## Units, validity, privacy

Raw AP/F1/recall/precision differences use0–1units. Multiply by100 for percentage points. FP burden already uses1000negative-image opportunities. `NA` means unavailable/undefined; it is not0. A requires both positive and negative support for AP in both versions. Class precision/recall/F1 zero denominators yield0 when observations exist; no observations yieldsNA. In this run all requested strata have observed binary labels and valid thresholds.

Checkpoint hashes identify frozen models, not patients. Anonymous image/patient/study keys in C reuse an existing private random mapping; they are not raw identifiers or per-ID hashes. Private mapping, raw scores outside the requested370, full labels per image, images and private paths are excluded.

`input_provenance.json` lists logical inputs with hashes, `protocol.json` holds the before-analysis design/snapshot, `execution.json` the run state, and `validation.json` the independent output checks. `reused/` contains old aggregate evidence copied without rerunning it. `manifest.csv` covers all packaged files except itself; `manifest.sha256` authenticates that CSV.
''')
    write('REQUEST_COVERAGE.md', '''# 두 첨부 요청의 반영 범위

| 요청 | 상태 | 근거 |
|---|---|---|
| A local release/README/label availability | 완료 | availability.json, source verification, actual checksum |
| A study/image/subject join and all available views | 완료 |406studies/330patients/624images; released406 separately |
| A same-image paired masks, all11loss/26labels, support and NA | 완료 | A CSVs; no unknown cells here |
| A 2023 vs2024 exact artifact identity | 한계 확인 완료 | independent2023 manual file absent; available2024 file named explicitly, no equality assumption |
| B all5 recall targets, internal-val fitting, highest threshold/ties | 완료 |1,430frozen thresholds; dev/test2,860class rows |
| B class means vs pooled, all targets returned | 완료 |440group rows, no target picked after results |
| C tie-invariant AP contributions, existing AP verification | 완료 |260decompositions,286checks |
| C370positives and retainedDEV-A/B | 완료 | oldaliases/scores/thresholds preserved, metadata checks370 |
| 두 번째 문서의 loss별 상이한 오류 구성 | 반영 | all10alternative transitions reused, supplied20values match |
| APL의 L3대표 / mechanistic case 구분 | 반영 | reused selection provenance and manuscript text |
| APL gradient에서 FP원인으로 비약하지 않기 | 반영 | existing probe aggregates, causal limits explicit |
| 전체11loss common-logit gradient 확장 제안 | 미실행 | 첫첨부 A–C 우선범위에 포함하지 않았음; all11signal을 측정했다고 쓰지 않음 |
| D2-arm continuation /4-arm training | 미실행 | current observations sufficient for Findings; no costs newly estimated |
| 새로운 그림1–2개 |1개 제안만 | FIGURE_PROPOSAL.md; figure approval/layout unchanged |
| 주 프로토콜/seed43/44 | 변경 없음 | score/audit snapshot checks; seed processes not controlled |

두 원문은 requests/에 그대로 보존했다. 학습 개입 제안은 완료 실험으로 옮기지 않는다. 기존4-arm준비자료가 이전ZIP에 있어도 이번 실행이나 의무 후속 실험으로 서술하지 않는다.
''')
    write('FIGURE_PROPOSAL.md', '''# 새 그림은1개만 제안 — 아직 생성/최종 배치하지 않음

**우선 후보: validation recall 목표에 따른 test Tail의 실제 recall과 FP부담.** BCE/APL을 같은 x축5개 목표(0.1/0.2/0.4/0.6/0.8)에 표시하고, 위 패널은 실제 test recall, 아래 패널은 FP/1000negative의 class mean으로 둔다. 각 loss는 두 패널에서 같은 색/선 스타일을 사용한다. Dev와11loss전체 결과는 기존 CSV/보충 표로 남긴다. 목표 하나를 골라 이득을 강조하지 않는다.

- 목적: 내부val의 같은 recall 목표가 같은 test recall을 보장하지 않는다는 점과, APL의 낮은 FP가 모든 운영점에서 유지되지 않는다는 점을 동시에 보인다.
- native 폭3.25inch, 글자8–9pt, 세로두패널, 하단 공통legend하나. PDF vector text/PNG300dpi이상. 기존 먹색·회색·파랑 계열에서 BCE/APL mapping을 고정하고 선 스타일도 구분한다. 새 무지개 palette를 만들지 않는다.
- 제목 대신 캡션에 Test/seed42/batch20/Tail6/내부val보충fit을 적는다. Raw threshold값을 보수성의 축으로 쓰지 않는다.
- 근거: B/bce_apl_tail_all_targets.csv의test10행. 실제 test recall을 matched라고 표기하지 않는다.

A의 label버전 민감도는 TABLES.md의 작은paired표가 핵심을 전달한다. C는370양성 중171증가/198감소/1동일과 gain/loss 합을 표·문장으로 충분히 설명할 수 있어 새scatter/영상/t-SNE를 추가하지 않는다. 유의한 원인을 보여주는 그림처럼 포장하지 않는다.

기존 승인 t-SNE는 Head/Tail각각single-column·BCE/APL·FN×/FP+를 유지하고 development는 캡션에 표기한다. 이번 결과를 이유로 임베딩·대표·A/B를 새로 고르지 않는다. 이 문서는 구성 제안이며 그림 제작이나 최종 본문 배치 승인을 대신하지 않는다.
''')
    write('WEB_GPT_PASTE.md', '''# 웹 GPT 원고 통합 요청

첨부 ZIP의 A–C 후속 분석을 기존 ML4H 원고에 통합해 줘. START_HERE.md, RESULTS_AND_LIMITS.md, MANUSCRIPT_TEXT.md, availability.json을 먼저 읽어 줘. 이전 t-SNE와 seed42 주 결과표는 유지하고 새 보충 결과와 합치지 마.

- A는 실제 2024 Task2 수동 보고서 라벨을 사용한 paired sensitivity야. 해당 study의 전체 view 624장과 배포 목록 406장을 구분해. 같은 영상에서 라벨만 바꾼 비교와 full test–subset 차이를 구분해야 해. APL은 이 subset의 자동 라벨에서도 Tail AP가 높았어. 독립 영상 판독이나 학습 noise의 원인을 규명했다고 쓰지 마.
- B는 internal validation에서 새로 고정한 recall-target 보충 정책 5개야. APL의 test Tail F1 차이는 목표 순서대로 +0.858/−1.661/−1.765/−0.922/−0.477pp야. 새 보충 fitting을 명시하고 실제 test recall이 같다는 표현은 쓰지 마. 유리한 목표만 고르지 마.
- C는 dev AP 기여 분해야. Lung Lesion 양성 370개에서 171개 기여 증가/198개 감소/1개 동일이며 기존 AP와 검산했어. 기존 DEV-A/B를 유지했어.
- APL은 승인된 L3 그림 대표이자 구체적인 AP/F1 case study야. 전체 loss의 공통 메커니즘으로 일반화하지 마. APL/ASL/DB/PGL 오류 trade-off의 기존 수치 20개는 서버에서 대조했고 모두 일치했어.
- 전체 11-loss gradient 확장, 4-arm, 2-arm continuation은 이번 완료 실험에 없어. 현재 관찰적 Findings 결론을 완성하고 인과 원인까지 증명한 것처럼 쓰지 마.
- 새 그림은 FIGURE_PROPOSAL.md의 1개 후보만 검토하자. 기존 Head/Tail 분리 single-column t-SNE와 FN/FP를 유지하고 본문/appendix 배치 변경은 먼저 보고해 줘.

모든 수치와 denominator는 CSV를 우선하고 원고 문장 후보는 MANUSCRIPT_TEXT.md에서 가져와 줘. 기존 references.bib의 항목을 확인한 뒤 출처를 연결하고 중복 인용 항목은 만들지 마.
''')
    write('REPRODUCIBILITY.md', '''# Server reproduction and audit

Run in the original repository environment; the ZIP intentionally does not supply restricted source data. Place the analysis/validation scripts under scripts/ if reproducing in another authorized checkout, and preserve protocol.json/protocol.sha256 at their declared output location. Review the design before any rerun; the shipped artifacts are already complete and do not require rerunning.

```bash
PYTHONPATH=/tmp/ml4h-draft-python MPLCONFIGDIR=/tmp/ml4h-threshold-mpl OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .conda/bin/python scripts/paired_label_recall_ap.py --release-root "$CXR_LT_RELEASE_ROOT"
PYTHONPATH=/tmp/ml4h-draft-python .conda/bin/python scripts/validate_paired_label_recall_ap.py
```

CXR_LT_RELEASE_ROOT must be supplied by the authorized local operator and is not included. Scripts read frozen NPZ bundles, original audits, existing annotations and existing anonymous alias mapping. No model or optimizer is instantiated. The contribution validation imports the same torchmetrics binary_average_precision function called by model/cxr_base.py. On this dataset no class has zero positive/negative support. This run completed in about22seconds of CPU execution after implementation; it is not a GPU/training cost estimate.

The initial run emitted a Matplotlib temporary-cache notice during torchmetrics import; this was unrelated to the analysis and no figure was rendered. The command above provides a writable cache setting. All analyses completed and validation passed.

The package script is supplied as an archival record of packaging in this workspace; its request-attachment directory is an author-side input. It is not needed to reproduce the numerical A–C analysis. Manifest validation requires only the ZIP files and standard-library hashlib/csv/zipfile.
''')
    # Protocol and snapshot are immutable; packaging metadata is a separate artifact.
    put(OUT/'package_status.json',dict(status='complete',new=['A report-label sensitivity','B supplementary recall threshold fit/application','C AP contributions'],
        reused=['primary paired errors','APL probe aggregates','APL selection provenance'],
        not_run=['training','inference','new t-SNE','all11 gradient extension','4-arm','2-arm continuation','seed43/44 changes'],
        figure_generation='proposal only',main_manuscript_changed=False))
    # No absolute private path may occur in the shared text, including source code.
    forbidden=[b'/mnt/',b'/home/',b'files/p1',b'files/p2']
    for p in OUT.rglob('*'):
        if p.is_file() and p.suffix in ['.md','.json','.csv','.py','.txt']:
            data=p.read_bytes()
            # Package source uses a local attachment root; sanitize the copy only.
            if p==OUT/'code/package_paired_label_recall_ap.py':
                text=p.read_text().replace("Path('/mnt/zvrs202/cshoon/.codex/attachments')", "Path('AUTHOR_REQUEST_ATTACHMENTS')")
                # Scanner literals are not data paths but remove them in shareable copy.
                text=text.replace("forbidden=[b'/mnt/',b'/home/',b'files/p1',b'files/p2']", "forbidden=[bytes([47,109,110,116,47]),bytes([47,104,111,109,101,47]),bytes([102,105,108,101,115,47,112,49]),bytes([102,105,108,101,115,47,112,50])]")
                p.write_text(text);data=p.read_bytes()
            assert not any(x in data for x in forbidden), f'Private path in output: {p.name}'
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ['manifest.csv','manifest.sha256'])
    csv('manifest.csv',[dict(file=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=sha(p)) for p in files])
    (OUT/'manifest.sha256').write_text(sha(OUT/'manifest.csv')+'  manifest.csv\n')
    tag=datetime.now().strftime('%Y%m%d_%H%M%S')
    dest=ROOT/'reports/web_gpt_handoff'/f'ml4h_paired_label_recall_ap_{tag}.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p,arcname=str(p.relative_to(OUT)))
    # Read the actual final archive and validate its manifest, not just the folder.
    import hashlib,io
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        manifest=pd.read_csv(io.BytesIO(z.read('manifest.csv')))
        for row in manifest.itertuples():
            content=z.read(row.file)
            assert len(content)==row.bytes and hashlib.sha256(content).hexdigest()==row.sha256
        assert set(z.namelist())==set(manifest.file)|{'manifest.csv','manifest.sha256'}
    print(json.dumps(dict(zip=str(dest.relative_to(ROOT)),files=len(files)+2,bytes=dest.stat().st_size,sha256=sha(dest)),indent=2))


if __name__=='__main__': main()
