"""Build cumulative, identifier-free web handoff for the Tail follow-up."""
import csv
import hashlib
import io
import json
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
import pandas as pd
from tail_consistency_fpr import OUT,ROOT,LOSSES,TAIL,save
from paired_label_recall_ap import sha,put


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])


def write(name,s):
    (OUT/name).write_text(s.strip()+'\n')


def main():
    assert json.loads((OUT/'validation.json').read_text())['status']=='passed'
    p=pd.read_csv(OUT/'primary/tail_consistency_summary.csv',float_precision='round_trip')
    c=pd.read_csv(OUT/'primary/tail_class_changes.csv',float_precision='round_trip')
    f=pd.read_csv(OUT/'fpr_cap/dev_test_group_metrics.csv',float_precision='round_trip')
    t=pd.read_csv(OUT/'fpr_cap/thresholds.csv',float_precision='round_trip')
    summaries=[]
    for split in ['development','test']:
        q=p[p.split==split]
        summaries.append(dict(split=split,alternative_count=10,strict_joint_improved_mean=int(q.strict_joint_improved_mean.sum()),
            weak_pareto_improved_mean=int(q.weak_pareto_improved_mean.sum()),
            individually_joint_improved_pairs=int(q.strict_joint_improved_labels.sum())))
    put(OUT/'claim_checks.json',summaries)
    # Original request's rounded table must not replace unrounded source counts.
    expected={'focal':[-2.97,.08,.56],'hill':[-4.26,-.23,.64],'cb':[-6.71,-.18,-.08],
              'db':[5.46,1.03,1.00],'dr':[-3.00,-.01,.37],'asl':[-2.60,-.18,1.44],
              'apl':[-1.71,-.26,2.30],'ral':[-.88,.28,1.56],'mfm':[-6.12,-.05,.48],'pgl':[7.37,2.37,-2.00]}
    audit=[]
    for loss,values in expected.items():
        r=p[(p.split=='test')&(p.loss==loss)].iloc[0]
        for metric,v in zip(['recall','fpr','f1'],values):
            actual=100*r['delta_'+metric+'_class_mean']
            audit.append(dict(loss=loss,metric=metric,request_table_pp=v,unrounded_source_pp=actual,
                correct_two_decimal_pp=round(actual,2),matches_request_rounding=round(actual,2)==v))
    save('primary/request_rounding_audit.csv',audit)
    summary_tables=[]
    for split in ['development','test']:
        rows=[]
        for loss in LOSSES[1:]:
            r=p[(p.split==split)&(p.loss==loss)].iloc[0]
            rows.append([loss.upper()]+[f'{100*r["delta_"+m+"_class_mean"]:+.3f}' for m in ['recall','fpr','f1','ap']]+
                        [f'{int(r.recall_increased_labels)}/{int(r.recall_decreased_labels)}/{int(r.recall_unchanged_labels)}',
                         f'{int(r.fpr_increased_labels)}/{int(r.fpr_decreased_labels)}/{int(r.fpr_unchanged_labels)}',
                         int(r.strict_joint_improved_labels)])
        summary_tables.append('## '+split+' — primary per-class\n\n'+table(
            ['Loss','ΔRecall pp','ΔFPR pp','ΔF1 pp','ΔAP pp','Recall ↑/↓/=','FPR ↑/↓/=','Joint ↑recall/↓FPR labels'],rows))
    cap_tables=[]
    for split in ['development','test']:
        rows=[]
        for loss in LOSSES:
            r=f[(f.split==split)&(f.loss==loss)].iloc[0]
            rows.append([loss.upper()]+[f'{100*r[m+"_class_mean"]:.4f}' for m in ['recall','fpr','f1']]+
                        [f'{100*r["delta_vs_bce_"+m+"_class_mean"]:+.4f}' for m in ['recall','fpr','f1']])
        cap_tables.append('## '+split+' — supplementary validation FPR cap\n\n'+table(
            ['Loss','Recall %','FPR %','F1 %','ΔRecall pp','ΔFPR pp','ΔF1 pp'],rows))
    write('TABLES.md','# Tail6 class-mean results\n\n'+ '\n\n'.join(summary_tables+cap_tables)+
          '\n\nAll differences use the same-split BCE primary per-class operating point. Group means weight the six findings equally. Pooled counts/rates are separately available in the CSV. F1 class mean is not reconstructed from mean recall/FPR or pooled counts.')
    # Small appendix matrices, complete four metrics for both splits; no heatmap selection.
    matrix_md=['# 6 Tail findings × 10 alternatives — primary policy','All cells are alternative−BCE percentage points. Columns keep the frozen loss order; no best/worst selection.']
    tex=['% Supplementary table fragments; existing primary scores and thresholds.','% Units: percentage points; seed42, batch20, overview Tail6.']
    abbreviations=['FIB','LL','PO','PM','PP','SE']
    for split in ['development','test']:
        for metric in ['recall','fpr','f1','ap']:
            q=pd.read_csv(OUT/f'primary/{split}_delta_{metric}_pp_matrix.csv',float_precision='round_trip')
            matrix_md.extend(['## '+split+' / Δ'+metric.upper(),table(['Finding']+[s.upper() for s in LOSSES[1:]],
                [[r.finding]+[f'{getattr(r,loss):+.2f}' for loss in LOSSES[1:]] for r in q.itertuples()])])
            tex.extend(['\\begin{table}[tb]','\\centering','{\\fontsize{8}{9.5}\\selectfont',
                '\\setlength{\\tabcolsep}{3pt}','\\begin{tabular}{lrrrrrr}','\\hline',
                'Loss & '+' & '.join(abbreviations)+' \\\\','\\hline'])
            for loss in LOSSES[1:]:
                tex.append(loss.upper()+' & '+' & '.join(f'{v:+.2f}' for v in q[loss])+' \\\\')
            tex.extend(['\\hline','\\end{tabular}}',
                '\\caption{'+split.capitalize()+' changes in '+metric.upper()+' relative to BCE (percentage points) at the primary frozen per-label thresholds. '
                'FIB: Fibrosis; LL: Lung Lesion; PO: Pleural Other; PM: Pneumomediastinum; PP: Pneumoperitoneum; SE: Subcutaneous Emphysema.}',
                '\\label{tab:tail-consistency-'+split+'-'+metric+'}','\\end{table}',''])
    write('TAIL_MATRICES.md','\n\n'.join(matrix_md))
    write('tail_consistency_tables.tex','\n'.join(tex))
    write('START_HERE.md','''# 웹 GPT 전달 — Tail consistency / FPR-cap 후속 분석

이번 요청의 세 작업을 완료했다: (1) 주 per-label 정책의 recall↑/FPR↓ 동시 개선 여부 검산, (2)6소견×10대안의 ΔRecall/ΔFPR/ΔF1/ΔAP 표, (3)BCE 내부-validation FPR을 상한으로 한 새 보충 threshold 비교.

**먼저 RESULTS_AND_LIMITS.md와 MANUSCRIPT_TEXT.md를 읽는다.** 중요한 반대 결과: 주 정책의 평균에서는 동시 개선이 없지만, 새 정책의 test에서는 ASL/APL의 class-mean recall↑/FPR↓가 관찰된다. 따라서 “어떤 정책에서도 동시 개선이 없다”는 문장을 만들면 안 된다.

TABLES.md는 전체 loss 요약, TAIL_MATRICES.md는 소견별 전체 표다. CSV는 원 정밀도를 보존한다. tail_consistency_tables.tex는8pt appendix 후보 표8개이며 웹 원고에 통합·컴파일·최종 배치한 상태가 아니다. 새 heatmap/t-SNE/영상은 생성하지 않았다.

새 fitting은 Tail6개×대안10개=60개이고 BCE6개 주 threshold는 유지했다. 총66행을 기록했다. dev/test는 고정 적용했으며 actual FPR이 같다고 하지 않는다. 주6-policy/HPO/checkpoint, seed43/44는 변경하지 않았다. 새 학습·추론·gradient probe는 없다.

이 ZIP의 prior_ABC/에는 이전 완료 A–C 패키지를 그대로 보존했다. 이전 결과와 최신 보완을 한 번에 전달할 수 있다. 현재 root 문서의 문장·한계를 우선하고 prior_ABC는 과거 결과/코드의 근거로 사용한다. 웹에서 편집한 최신 main.tex를 서버가 보유한다고 가정하지 않았고 원고 파일을 덮어쓰지 않았다.

WEB_GPT_PASTE.md를 붙여넣고 이 ZIP을 첨부하면 된다. File provenance와 검산은 protocol.json, input_provenance.json, execution.json, validation.json, manifest.csv를 참고한다.
''')
    write('RESULTS_AND_LIMITS.md','''# 완료 결과와 주장 범위

## 1. 주 정책에서의 평균 관찰은 확인됐다

저장된 per-class paired 오류 집계를 재사용했다. 원본 counts로 ΔRecall=(TP_alt−TP_BCE)/positive, ΔFPR=(FP_alt−FP_BCE)/negative를 확인하고, 소견 평균을 기존 group 결과와 대조했다. dev와 test 모두10개 대안 중 strict recall↑/FPR↓를 동시에 보인 평균은0개다. 한쪽 개선/다른 쪽 동일까지 포함하는 weak Pareto 기준도0개다.

이것은 **seed42의 primary frozen per-label 운영점에서 Tail6개를 동등 가중한 평균**이다. 개별 소견의 동시 개선은 dev60쌍 중2쌍, test60쌍 중4쌍 있다. Test 예외는 Hill/CB/ASL의 Lung Lesion, APL의 Pneumomediastinum이다. 따라서 “모든 Tail 소견에서 모든 loss가 한쪽을 희생했다”라는 일반화는 틀리다. 개별 소견 예외는 숨기지 않고 전체 표에 포함했다.

첨부의 일부 FPR 수치는 원자료를 최종 반올림한 값과0.01pp 다르다. 정확한2자리 값은 Hill−0.22, DB+1.04, MFM−0.04, PGL+2.38pp다. Recovery/new alarm 같은 이미 반올림된 비율을 빼지 않고 원 confusion counts로 계산한 값을 사용한다. PGL은 첨부 본문과 표에도2.38/2.37로 혼재했다. 방향과 핵심 결론은 바뀌지 않는다.30개 표시 수치 검산은 primary/request_rounding_audit.csv에 있다.

## 2. 평균 패턴은 모든 finding에서 같지 않다

주 test APL은 recall3개 증가/3개 감소, FPR2개 증가/4개 감소다. 따라서 평균 recall−1.713pp/FPR−0.264pp는 여섯 소견의 동일한 반응을 뜻하지 않는다. APL의 Pneumomediastinum F1+8.224pp, Pneumoperitoneum+5.137pp는 Tail 평균에 합계 약+2.227pp를 기여한다. 전체 평균 F1 이득은+2.299pp이며 다른4개 소견의 순기여는 작다. 각 소견의 지지도/오류/ΔAP를 함께 제공해 임의 대표 소견으로 바꾸지 않았다.

DB/PGL은 모두 주 test recall4개 증가/2개 감소, FPR4개 증가/2개 감소다. 예컨대 DB Lung Lesion은 recall+17.336pp/FPR+3.927pp이지만 F1−0.908pp다. PGL Lung Lesion은 recall+33.394pp/FPR+11.362pp/F1−2.885pp다. 주 평균 F1의 부호만으로 모든 희귀 소견의 이득을 말할 수 없다. Focal/RAL의 평균 recall 감소/FPR 증가/F1 증가도 서로 다른 클래스의 비선형 F1을 평균한 결과로 해석해야 한다.

## 3. Validation FPR-cap 정책 결과는 주 관찰을 모든 운영점으로 확장하지 못하게 한다

각 Tail label에서 기존 BCE primary threshold의 internal-validation FP 수를 cap으로 삼았다. 같은 validation 영상과 음성 수를 사용하는10개 대안에서 그 cap을 넘지 않는 가장 낮은 unique-score threshold를 선택했다. Score 동률을 나누지 않았다. 낮은 threshold일수록 recall이 감소하지 않으므로 cap 안의 최대 available recall을 얻는다. 모든unique threshold가 cap을 넘으면 max score 바로 위의 float32 boundary를 허용하는 규칙도 사전에 정했다. BCE는 원 threshold를 그대로 유지했다.

대안60개 중31개는 validation FPR이 BCE와 정확히 같고29개는 더 낮았다. 가장 큰 gap은−0.06026pp였다. 60개를 “정확히 matched”라고 부르지 않는다. 총66 threshold행을 저장하고 해시 고정한 뒤 dev/test132개class 결과와22개group 결과를 만들었다. dev/test FPR을 보고 threshold를 바꾸지 않았다.

**새 정책의 test에서 ASL/APL은 class-mean recall↑/FPR↓를 함께 보였다.** ASL은 ΔRecall+0.0731pp/ΔFPR−0.0363pp/ΔF1−0.8167pp, APL은+0.3226pp/−0.0018pp/−0.7879pp다. 특히 APL FPR차이는 매우 작고 유의성이나 임상적 의미를 입증하지 않았다. 이 결과는 보존하고 “모든 운영점에서 동시 개선이 없다”는 문장을 금지한다.

동시에 **같은 실제 test FPR에서 recall을 비교한 분석은 아니다.** 새 정책의 test DB는 recall−0.7805pp/FPR−0.0642pp로, DB가 같은 FPR에서 더 많이 검출한다고 결론낼 근거도 없다. Dev에서는10개 대안 모두 평균 recall/FPR이 BCE보다 낮았다. 이 split 차이를 test 재선정으로 해결하지 않는다.

평균과 pooled 결과도 구분한다. 새 정책의 test APL class-mean recall은+0.3226pp지만 pooled recall은−0.8444pp다. ASL도 class-mean recall+0.0731pp와 pooled recall−0.7556pp가 함께 있다. Tail6개를 동일 가중하는지, 모든 positive image-label 기회를 합치는지에 따라 요약이 다르다. class-macro recall/FPR 동시 개선이 class-macro F1 상승을 보장하지 않는 이유도 평균 rates에서 F1을 재구성할 수 없기 때문이다.

## 4. 원고 표현

APL은 본문에서 **an objective-level post-hoc case study**로 부른다. 양 split의 AP/F1 불일치를 설명하는 사후 사례라는 역할을 명확히 하되, 이것을 원래부터 확정된 선정 이유처럼 소급하지 않는다. 승인된 L3 그림 대표의 frozen internal-validation macro-mAP 기준 및 test 결과를 본 뒤 대표 구성을 논의한 이력은 appendix provenance에 유지한다. 전체11loss의 best/worst나 보편 메커니즘으로 재선정하지 않았다.

기존 APL gradient 측정은 학습 항의 국소 gradient 변화다. FP 감소의 원인, 전체loss 공통 mechanism 또는 이전 ICD 연구와 결과가 달라진 원인을 식별하지 않는다. 이번 추가 자료도 통제 학습이 아니다.

현재 Findings는 “주 per-label 평균에서 simultaneous improvement가 없고, 소견별·운영점별 결과는 다르며, F1/rare-positive recovery/false-alarm 부담을 각각 보고해야 한다”로 구체화할 수 있다. 강한 주장은 조건을 더 정확하게 적는 데서 나온다. 운영점 전반의 무용론이나 임상적 우월성으로 확대하지 않는다.
''')
    write('MANUSCRIPT_TEXT.md','''# Manuscript-ready replacement text

## Primary-results addition

At the primary frozen internal-validation per-label operating points, none of the ten alternative objectives simultaneously increased class-mean Tail recall and reduced class-mean Tail false-positive rate relative to BCE, in either development or test. This observation applies to the equal-weight average of six Tail findings, not to every individual finding or every operating policy. Individual joint improvements occurred in two of the60 development loss–finding pairs and four of the60 test pairs. F1 differences therefore reflected heterogeneous class-specific error changes rather than a uniform improvement in rare-positive detection.

## Finding-level consistency

The group-level patterns were not shared uniformly across findings. For APL on test, recall increased in three Tail findings and decreased in three, while FPR increased in two and decreased in four. Pneumomediastinum and Pneumoperitoneum had F1 gains of8.224 and5.137 percentage points, respectively, accounting for approximately2.227 percentage points of the net2.299-point Tail macro-F1 gain after equal class weighting. Complete changes in recall, FPR, F1 and AP for all six findings and ten alternatives are reported in the supplement.

## Supplementary FPR-constrained operating points: methods

We performed a supplementary internal-validation FPR-cap analysis for all six Tail findings. For each finding, the false-positive count of BCE at its unchanged primary per-label threshold defined the validation cap. For each alternative objective, we selected the lowest unique-score threshold whose false-positive count did not exceed this cap, retaining complete score-tie blocks. This maximized available validation recall within the cap; an above-maximum-score boundary was permitted if necessary. BCE retained its original threshold. The resulting thresholds were frozen before development and test evaluation. Thirty-one of60 alternative thresholds exactly matched BCE's validation FPR, while29 fell below it. This procedure did not match achieved development or test FPR and did not replace any primary operating point.

## Supplementary FPR-constrained operating points: results

Under the supplementary policy, ASL and APL showed small simultaneous increases in class-mean recall and decreases in class-mean FPR on test. The recall/FPR differences were+0.0731/−0.0363 percentage points for ASL and+0.3226/−0.0018 for APL; nevertheless, their Tail macro-F1 differences were−0.8167 and−0.7879 percentage points, respectively. These are descriptive point estimates, particularly the small APL FPR difference, and do not establish clinical or statistical superiority. All ten alternatives had lower class-mean recall and FPR than BCE on development under this policy. The primary-policy observation consequently must not be generalized to all operating points.

Pooled recall also differed from equal-class-mean recall: on test, APL and ASL had pooled recall changes of−0.8444 and−0.7556 percentage points under this policy. Pooled counts weight positive image-label occurrences, whereas the reported class-macro statistics weight the six findings equally. Neither macro-F1 nor its changes can be reconstructed from averaged recall and FPR alone.

## APL wording and provenance

Replace “a mechanistic case study” with “an objective-level post-hoc case study.” Suggested main-text sentence: “We use APL as an objective-level post-hoc case study to illustrate the observed AP/F1 discrepancy across development and test.” Retain the historical category-based visualization selection rule and timing in the supplement; do not replace that historical rule retrospectively with a new selection criterion. APL is not an all-objective best/worst or a shared causal explanation.

## Discussion boundary

Together, these analyses support objective-, finding-, and operating-point-dependent error redistribution. At the primary policy, the lack of simultaneous improvement concerned class-mean Tail recall and FPR; selected findings and supplementary policies showed exceptions. Frozen-logit gradient effects characterize local objective contributions and do not establish the causes of the trained models' error patterns. Ranking quality, positive recovery and false-alarm burden should be reported separately, with the aggregation and operating policy stated explicitly.
''')
    write('WEB_GPT_PASTE.md','''# 최신 원고 통합 요청

이 ZIP의 root START_HERE.md, RESULTS_AND_LIMITS.md, MANUSCRIPT_TEXT.md부터 읽고 내 원고에 반영해 줘. prior_ABC/는 이전 완료 결과를 그대로 보존한 근거이며 root의 최신 해석을 우선해.

1. “평균 Tail recall↑/FPR↓를 동시에 달성한 alternative가 없었다”는 관찰은 주 frozen per-label 정책, seed42, Tail6개 class mean으로 한정해. dev/test 모두 확인됐지만 소견별 예외는 dev2쌍/test4쌍이 있어.
2. 새 validation FPR-cap 보충 정책에서는 test ASL/APL이 class-mean recall↑/FPR↓를 함께 보였지만 macro-F1은 낮아졌어. 이 반대 결과를 반드시 포함하고 ‘모든 운영점에서 개선이 없다’고 쓰지 마. 실제 test FPR을 같게 맞춘 분석도 아니야.
3. Tail6×10대안의 ΔRecall/ΔFPR/ΔF1/ΔAP 전체 표를 appendix 후보로 넣어 줘. 새 best/worst나 대표 소견을 선정하지 마. 첨부 리뷰의 일부0.01pp 반올림 차이는 원 CSV 기준으로 바로잡아.
4. 본문 APL 표현은 ‘an objective-level post-hoc case study’로 수정하고 L3 대표 선정의 실제 기준·시점은 appendix provenance에 보존해. 새 선정 근거를 과거 이력처럼 쓰지 마.
5. prior_ABC/의 수동 report-label 민감도, recall 목표5개, dev AP기여분해는 완료된 자료야. 새로운 FPR-cap 정책과 기존 주 정책을 구분하고 어떤 결과도 누락하거나 덮어쓰지 마.

새 학습·추론·주 threshold 변경·seed43/44 변경은 없었어. 새 그림은 만들지 않았고 기존 t-SNE/사례는 유지했어. 원고 통합과 최종 본문/appendix 배치는 먼저 보고해 줘. tail_consistency_tables.tex는 검토용 표 fragment이므로 최신 템플릿에서 컴파일 확인해 줘.
''')
    write('DATA_AND_PROVENANCE.md','''# Data dictionary and execution boundaries

- `primary/tail_class_changes.csv`:120rows =2splits×10alternatives×6findings, reused primary per_class metrics and confusion counts. ΔFPR is obtained from original integer counts and checked against the existing transition rates. Direction flags use unrounded differences, with strict and weak Pareto definitions recorded in protocol.json. These are numerical signs, not significance tests.
- `primary/tail_consistency_summary.csv`:20rows, class-mean deltas and counts of findingwise increases/decreases/equalities. Eight `*_pp_matrix.csv` files give all four metrics for both splits. Units in the matrices are percentage points; long-table metrics remain0–1.
- `primary/request_rounding_audit.csv`:30display values from the user's review checked against original unrounded source values. Four FPR entries need a0.01pp display correction; underlying primary metrics are unchanged.
- `fpr_cap/thresholds.csv`:66rows,60new alternative thresholds and6unchanged BCE reference thresholds. Includes validation cap, achieved recall/FPR, ties and next-lower-threshold infeasibility check. All six labels have negative support; no unsupported threshold here. Higher score predicts positive (`score>=threshold`).
- `fpr_cap/freeze.json`:threshold file hash recorded before applying to dev/test. The flag describes the freeze-time state; execution.json records completed application.
- `fpr_cap/dev_test_class_metrics.csv`:132rows =2splits×11losses×6findings. Compare all rates and counts to same-split BCE; no assumption of matched achieved test FPR.
- `fpr_cap/dev_test_group_metrics.csv`:22rows. Class mean and pooled metrics are separate. Pooled observations are image-label opportunities, not unique patients. Precision/recall/F1 zero denominators follow the existing zero convention; unsupported values would beNA.
- `prior_ABC/`:complete earlier delivered A–C package, byte-preserved. Its within-folder manifest remains valid. Current root manifest independently covers it again.
- `code/`:executed new script, helper, packaging script and group definitions. The new script imports the existing cached-bundle loader and verifies frozen bundle/audit snapshots; it requires the authorized original server files. Prior protocol is present in prior_ABC/protocol.json for audit. In the original repository the helper reads that prior analysis's declared path.

Numerical execution used CPU only and no model was instantiated. Primary files were read, never edited. Existing seed43/44 work was not controlled or reconfigured. No additional training/inference, calibration, t-SNE, case selection, gradient study or clinical rereading was performed. A separate new-figure approval was not inferred: the requested findingwise tables were supplied without generating a heatmap.

The newest web-edited manuscript was not attached as a source file, so main.tex was not overwritten or compiled here. Manuscript wording and LaTeX table fragments are reviewable deliverables. No raw predictions/images/features/checkpoints or raw image/patient/study IDs appear in the ZIP. The previous C370case table contains only the previously authorized random aliases.
''')
    # Include entire previous validated packet, preserving its historical manifests.
    previous=ROOT/'reports/web_gpt_handoff/ml4h_paired_label_recall_ap_20260907_110939.zip'
    with zipfile.ZipFile(previous) as z:
        for name in z.namelist():
            assert not name.startswith('/') and '..' not in Path(name).parts
            dest=OUT/'prior_ABC'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
    put(OUT/'previous_packet.json',dict(filename=previous.name,sha256=sha(previous),reuse='byte-preserved extraction; newest root interpretation takes precedence'))
    code=OUT/'code';code.mkdir(exist_ok=True)
    for name in ['tail_consistency_fpr.py','package_tail_consistency_fpr.py','paired_label_recall_ap.py','cxr_group_profiles.py']:
        shutil.copyfile(ROOT/'scripts'/name,code/name)
    files=sorted(q for q in OUT.rglob('*') if q.is_file() and q not in [OUT/'manifest.csv',OUT/'manifest.sha256'])
    for q in files:
        data=q.read_bytes()
        assert bytes([47,109,110,116,47]) not in data and bytes([47,104,111,109,101,47]) not in data,q.name
        assert not re.search(rb'\b[0-9a-f]{8}(?:-[0-9a-f]{8}){4}\b',data),q.name
    save('manifest.csv',[dict(file=str(q.relative_to(OUT)),bytes=q.stat().st_size,sha256=sha(q)) for q in files])
    (OUT/'manifest.sha256').write_text(sha(OUT/'manifest.csv')+'  manifest.csv\n')
    archive=ROOT/'reports/web_gpt_handoff'/('ml4h_tail_consistency_fpr_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for q in sorted(OUT.rglob('*')):
            if q.is_file():z.write(q,str(q.relative_to(OUT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for r in csv.DictReader(io.StringIO(z.read('manifest.csv').decode())):
            data=z.read(r['file']);assert hashlib.sha256(data).hexdigest()==r['sha256'] and len(data)==int(r['bytes'])
    print(json.dumps(dict(zip=str(archive.relative_to(ROOT)),bytes=archive.stat().st_size,files=len(files)+2,sha256=sha(archive)),indent=2))


if __name__=='__main__':main()
