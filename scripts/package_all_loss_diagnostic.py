"""Cumulative <180-file delivery, with completed diagnostic and one review page."""
import csv
import hashlib
import io
import json
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from all_loss_probe import ROOT,OUT,OLD,PRIVATE,LOSSES,read,put,sha


def write(name,s): (OUT/name).write_text(s.strip()+'\n')
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
    validation=read(OUT/'validation.json');assert validation['status']=='passed' and not validation['missing_states']
    assert (OUT/'ALL_LOSS_REVIEW.pdf').exists()
    g=pd.read_csv(OUT/'gradient_group.csv',float_precision='round_trip')
    j=pd.read_csv(OUT/'outcome_gradient_group_join.csv',float_precision='round_trip')
    def val(comparison,loss,sign,field='ratio_of_class_mean_abs_to_bce'):
        return float(g[(g.comparison==comparison)&(g.objective==loss)&(g.group=='tail')&(g.label_sign==sign)].iloc[0][field])
    def regime(p,n):return ('positive '+('up' if p>1 else 'down' if p<1 else 'equal')+', negative '+('up' if n>1 else 'down' if n<1 else 'equal'))
    baseline=j[(j.comparison=='common_bce_state')&(j.group=='tail')&(j.label_sign=='positive')&(j.split=='test')]
    improved=baseline[(baseline.objective!='bce')&(baseline.delta_f1_label_macro>0)].objective.tolist()
    rows=[];regimes=[]
    for loss in LOSSES:
        delta=float(baseline[baseline.objective==loss].iloc[0].delta_f1_label_macro)*100
        values=[val(comparison,loss,sign) for comparison in ['common_bce_state','own_state'] for sign in ['positive','negative']]
        allocation=[val(comparison,loss,sign,'allocation_share_ratio_to_bce') for comparison in ['common_bce_state','own_state'] for sign in ['positive','negative']]
        rows.append([loss.upper(),f'{delta:+.3f}']+[f'{x:.4g}' for x in values+allocation])
        regimes.append(dict(objective=loss,primary_test_tail_delta_f1_pp=delta,
            common_native_regime=regime(*values[:2]),own_native_regime=regime(*values[2:]),
            common_allocation_regime=regime(*allocation[:2]),own_allocation_regime=regime(*allocation[2:]),
            common_positive_ratio=values[0],common_negative_ratio=values[1],own_positive_ratio=values[2],own_negative_ratio=values[3]))
    pd.DataFrame(regimes).to_csv(OUT/'tail_regime_summary.csv',index=False,float_format='%.17g')
    reg=pd.DataFrame(regimes);subset=reg[reg.objective.isin(improved)]
    descriptions=[]
    for col in ['common_native_regime','own_native_regime','common_allocation_regime','own_allocation_regime']:
        descriptions.append(col+': '+ '; '.join(f'{key} → {", ".join(q.objective.str.upper())}' for key,q in subset.groupby(col,sort=False)))
    audit=read(OUT/'sample_and_checkpoint_audit.json');replays=[]
    for loss in LOSSES:
        source=(OLD if loss in ['bce','apl'] else OUT)/f'replay_{loss}.json'
        a=read(source);a['reused_previous_forward']=loss in ['bce','apl'];replays.append(a)
    audit.update(final_available_states=list(LOSSES),missing_states=[],
        new_model_forward_batches=sum(a['batches'] for a in replays if not a['reused_previous_forward']),
        new_image_forwards=sum(a['images'] for a in replays if not a['reused_previous_forward']),
        reused_model_forward_batches=512,reused_image_forwards=10240,
        new_backward_batches=validation['new_backward_batches'],
        overlap_validation_backward_batches=validation['overlap_validation_backward_batches'],
        unique_state_objective_pairs=validation['unique_state_objective_pairs'],
        total_possible_cartesian_pairs=121,cartesian_grid_run=False,model_parameter_backward_steps=0,
        optimizer_steps=0,source_code_sha256={name:sha(ROOT/name) for name in ['model/loss.py','scripts/all_loss_probe.py','scripts/all_loss_gradient_diagnostic.py']})
    put(OUT/'sample_and_checkpoint_audit.json',audit);put(OUT/'replay_inventory.json',replays)
    backward=[read(q) for q in sorted(OUT.glob('gradient_*.json'))]
    put(OUT/'backward_inventory.json',backward)
    # Original endpoint checksum and supplied values already verified in the prior packet.
    checks=ROOT/'reports/ml4h_findings/analyses/paired_label_recall_ap_20260907/reused/user_interpretation_numeric_checks.csv'
    assert pd.read_csv(checks).matches_at_two_decimals.all()
    shutil.copyfile(checks,OUT/'endpoint_numeric_checks.csv')
    shutil.copyfile(OLD/'probe_support.csv',OUT/'probe_support.csv')
    shutil.copyfile(OLD/'probe_config.json',OUT/'original_probe_config.json')
    write('START_HERE.md','''# 전체11loss 목적함수 진단 — 최신 전달본

**전체11개 objective의 공통 BCE-logit 비교와 각 own-logit 비교를 모두 완료했다.** ALL_LOSS_DIAGNOSTIC_FINDINGS.md를 먼저 읽고 ALL_LOSS_REVIEW.pdf와 CSV를 함께 확인한다. 그림 오른쪽은 완료된11개 own 상태이며, 이전 중간본의 빈 NA 표가 아니다.

새 작업은 고정 train표본에 대한 model.eval logits 추출과 detached-logit autograd다. Optimizer/model-parameter backward는0회다. 주 평가·HPO/checkpoint/threshold fitting은 하지 않았다. 기존 BCE/APL logits와 겹치는 gradient 조합은 재사용했고 다른9개 모델만 같은5120장에 forward했다. GPU0이 비어 있을 때만 실행하고16배치마다 다른 프로세스가 나타나는지 확인했다. 추가 seed 작업을 중단하거나 재시작하지 않았다.

gradient_class.csv, gradient_group.csv는 native gradient와 normalized allocation을 구분한다. outcome_gradient_join.csv와 outcome_gradient_group_join.csv는 새 gradient와 기존 primary per-class dev/test 성능을 구분해서 연결한다. 두 split 또는 common/own을 하나로 평균내지 않는다.

검산·source/checkpoint/sample hash·reduction/detach·DR batch support·PGL fallback은 objective_definitions.json, sample_and_checkpoint_audit.json, validation.json, batch_support_and_fallback.csv에 있다. 새 선정·새 전체 학습·인과실험으로 표현하지 않는다.

completed_operating_point_work/는 앞서 완료한 Tail consistency/FPR-cap 및 이전 A–C 결과를 그대로 포함한다. 이는 추가 요청에 앞서 진행한 별도 보충 작업이며 이번 gradient 진단에서 threshold를 다시 fitting한 것이 아니다. 재실행할 필요가 없다. 현재 root 문서가 진단 완료 상태와 최신 원고 지침이다.

ALL_LOSS_REVIEW.pdf는1쪽 검토용(폭6.5inch,8–9pt)이다. 기존 본문 그림을 대체하지 않았다. 원시 logit/gradient cache, raw IDs, 이미지, checkpoint는 연구 서버에만 있다. 이 ZIP의 manifest를 검증한 뒤 웹 GPT에 WEB_GPT_PASTE.md와 함께 전달한다.
''')
    narrative=f'''# 전체 loss diagnostic: 관찰과 한계

## 완료 범위

기존 자연분포 train5120장/4444환자/5070study, 원래 row 순서와256개 batch×20을 그대로 사용했다.26개 label 모두 유지했고 새 희귀 양성 추출은 없다. BCE/APL true pre-sigmoid logits는 기존 cache를 재사용했다. 다른9개 frozen checkpoint를 같은 deterministic eval transform/bf16 precision으로 추론해46,080 image-forward/2,304 batches를 추가했다. 학습/optimizer/model-parameter backward는0회다.

공통 비교11조합과 own상태의 objective/BCE 비교를 합친 **고유 state–objective 조합은31개**다. 기존4개 gradient 조합은 재사용했고 검산용 첫batch4회만 추가 backward했다. 새27개 조합×256=6,912batch의 detached-float32-logit backward를 수행했다.31은121개 조합이 아니며, common BCE/BCE와 own BCE/BCE는 같은 조합이다. 표의 반복 표시를 독립 관측으로 세지 않는다.

## (a) F1이 오른 loss들의 공통 regime인가?

주 test Tail macro-F1이 오른 대안은 {', '.join(x.upper() for x in improved)}다. 아래 분류는 사전 지정한 **ratio of class-equal mean absolute gradients**의1기준 부호다. 유의성·임상 유용성 기준이 아니다.

'''+'\n\n'.join(descriptions)+f'''

같은 BCE logits에서 ASL의 Tail native positive/negative 비율은 {val('common_bce_state','asl','positive'):.6f}/{val('common_bce_state','asl','negative'):.6f}, APL은 {val('common_bce_state','apl','positive'):.6f}/{val('common_bce_state','apl','negative'):.6f}, DR은 {val('common_bce_state','dr','positive'):.6f}/{val('common_bce_state','dr','negative'):.6f}다. 이들은 동일한 native positive/negative 패턴이 아니다. CB/PGL을 포함한 전체11개 수치도 유지했다.

Native 배율과 배분은 다르다. 공통 BCE 상태에서 DR의 Tail 양성 allocation-share/BCE 비율은 {val('common_bce_state','dr','positive','allocation_share_ratio_to_bce'):.6f}다. Native gradient는크지만 전체 absolute-gradient mass에서 Tail양성이 차지하는 상대 몫은줄어드는 예다. PGL은 공통 상태에서 Tail음성 native 비율 {val('common_bce_state','pgl','negative'):.6f}>1이지만 allocation-share 비율 {val('common_bce_state','pgl','negative','allocation_share_ratio_to_bce'):.6f}<1이다. 전역 loss배율과 gradient 배분을 같은 주장으로 쓰면 안 된다.

DR native값은26개 class mean인 실제 scalar에서 나온 값이며 다른loss의520image-label mean에 맞춰 나누지 않았다. Native ratio는 이러한 reduction/scale 차이도 포함한다. Allocation은각조합의 전체 absolute mass로 별도 정규화한 요약이며 native backward를 바꾼 값이 아니다.

## (b) Common과 own logit상태에 따라 해석이 달라지는가?

달라진다. 상태별 정량값과 regime 전환은 TAIL_COMPARISON.md / tail_regime_summary.csv를 사용한다. APL Tail native positive/negative는 common상태 {val('common_bce_state','apl','positive'):.6f}/{val('common_bce_state','apl','negative'):.6f}에서 own상태 {val('own_state','apl','positive'):.6f}/{val('own_state','apl','negative'):.6f}로 바뀐다. 기존 APL probe비율을 재현했다. 분모는 각각 해당same-state logits에서 계산한 BCE다.

Common상태에서는 입력logit을 고정한 objective/설정의 국소 차이를 비교한다. Own상태에는 해당모델이 학습으로 형성한 score상태도 들어가므로 순수 objective효과로 해석하지 않는다. 양쪽을 섞어 평균내거나 다른 checkpoint의 BCE를 분모로 삼지 않았다.

Ratio of means와 mean of ratios도 별개다. 예를 들어 common Focal Tail양성의 ratio of class means는 {val('common_bce_state','focal','positive'):.6f}, mean of class ratios는 {float(g[(g.comparison=='common_bce_state')&(g.objective=='focal')&(g.group=='tail')&(g.label_sign=='positive')].iloc[0].mean_of_class_abs_ratios):.6f}다.1보다 큰지 여부마저 달라질 수 있어, 원고에 aggregation정의를 반드시 적는다.

## (c) Support와 batch의 제한

Tail양성 support는 Fibrosis19/Lung Lesion45/Pleural Other7/Pneumomediastinum18/Pneumoperitoneum10/Subcutaneous Emphysema63이다. DR의 positive–negative가 같은label안에서 공존하는batch 수는 각각18/41/7/17/10/56개, 총256개 중 일부뿐이다. 음성robust항은 이 Tail소견들에서256batch 전부에 적용된다. 양성없는batch를 삭제하거나 재편성하지 않았다.

PGL의 HPO group_fraction=.2에 따른 probability groups는5/16/5다. 이는 평가용9/11/6과 다르다. PGL의 가장낮은빈도5개group에는175batch에서양성이전혀없어 own-negative-confidence fallback이사용된다. Subcutaneous Emphysema는평가Tail이지만 PGL에서는중간probability group이다. 각class의group-mean/own-negative/0.5 fallback 횟수와 confidence clamp범위를CSV로반환했다. 이는실제group membership와코드분기의audit이며 새sampling이아니다.

Support가작고 같은영상에여러label이있으므로 loss/label 쌍을독립반복으로취급하지않는다. P-value/bootstrap/CI를생성하지않았다. Signedgradient에서양성의예상단조방향은g≤0,음성은g≥0이며 opposite비율과zero비율을각각반환했다. 큰|g|가좋은학습이라는뜻은아니다. Nonfinite수와범위는validation.json에기록하고0으로치환하지않았다.

## 기존결과와원고해석

새gradient와endpoint는서로다른측정이다. endpoint는기존primary per-class threshold에서얻은dev/test ΔAP/ΔF1/Δrecall/Δprecision 및네전환count/rate다. 예측을다시평가하거나threshold를fit하지않았다. APL/ASL/DB/PGL의첨부20개표시수치는기존자료와모두일치했다. Focal/RAL처럼meanrecall감소/FPR증가와macro-F1증가가함께있는경우도포함했다.

이진단은“F1이비슷하게바뀌어도동일한국소gradient regime을공유하지않을수있다”는관찰을뒷받침한다. APL의negative-label gradient억제가최종FP감소의원인이라고증명하지않는다. 학습항의gradient감소와negative prediction억제는다르다. APL은objective-level post-hoc case study로표현하고, 역사적L3그림대표선정근거는보존한다.

이전완료FPR-cap결과는 별도조건이다. 주per-class 정책에서Tail평균recall↑/FPR↓를함께이룬대안이없다는관찰을새FPR-cap이나모든운영점으로확장하지않는다. 새보충정책의test ASL/APL예외도completed_operating_point_work/에유지했다. 현재본문그림을임의로대체하지않았다.
'''
    shared_allocation='''

### 반대 방향의 관찰도 함께 보고

Own-state의 **정규화된 Tail allocation**에서는 주 test F1이 오른8개 대안 모두 양성 share↑/음성 share↓라는 방향을 공유한다. 이것을 누락하고 “어떤 공통성도 없다”고 쓰면 안 된다. 다만 F1이 낮아진 PGL도 같은 방향이다. 따라서 이 allocation 방향은 F1 이득을 구별하는 충분한 조건이나 인과 설명이 아니다. Native 배율의 공통성, normalized allocation의 공통성, 성능 개선에 대한 특이성을 구분한다.

상태에 따른 전환도 뚜렷하다. Focal Tail 양성 native 비율은 common1.0227에서 own0.9405로1의 반대편에 놓인다. PGL Tail 음성 native 비율은 common1.9857에서 own0.0164로 바뀐다. DR의 normalized Tail 양성/음성 allocation은 common0.8471/1.4975에서 own2.0991/0.0587로 방향이 뒤집힌다. Common과 own을 합쳐 단일 objective 특성으로 요약하면 이러한 차이를 잃는다.
'''
    write('ALL_LOSS_DIAGNOSTIC_FINDINGS.md',narrative+shared_allocation)
    write('TAIL_COMPARISON.md','# Tail native and normalized allocation ratios\n\n'+table(
        ['Loss','Primary test ΔF1 pp','Native C+','Native C−','Native O+','Native O−','Allocation C+','Allocation C−','Allocation O+','Allocation O−'],rows)+
        '\n\nC=common BCE state, O=own state. Native values are ratios of class-equal mean |gradient|. Allocation is summed stratum |gradient| / whole-objective mass, divided by the corresponding same-state BCE share. These are distinct statistics. Endpoints are reused primary-policy results, not outcomes of the probe.')
    write('MANUSCRIPT_TEXT.md',f'''# Suggested manuscript additions

We performed a post-hoc objective-level diagnostic on the same fixed natural-frequency sample of5,120 internal-training images, retaining256 physical batches of20. We compared all11 objectives on common BCE-checkpoint logits and each objective against BCE on its own checkpoint logits. References always used the same input logits as the numerator. The actual resolved criteria and native reductions were preserved; only detached float32 logits received gradients, with no optimizer or model-parameter updates.

The objectives with higher primary test Tail macro-F1 did not share a single native positive/negative gradient regime. On common BCE logits, ASL's Tail positive/negative mean-absolute-gradient ratios to BCE were {val('common_bce_state','asl','positive'):.3f}/{val('common_bce_state','asl','negative'):.4f}, compared with {val('common_bce_state','apl','positive'):.3f}/{val('common_bce_state','apl','negative'):.4f} for APL and {val('common_bce_state','dr','positive'):.2f}/{val('common_bce_state','dr','negative'):.2f} for DR. These native ratios include objective scale and reduction differences. After normalization by each objective's total absolute-gradient mass, DR's relative Tail-positive allocation was {val('common_bce_state','dr','positive','allocation_share_ratio_to_bce'):.3f} times BCE's despite its larger native gradient magnitude.

The local diagnostic was state dependent: APL's Tail-negative native ratio changed from {val('common_bce_state','apl','negative'):.4f} on common BCE logits to {val('own_state','apl','negative'):.4f} on its own logits. The own-state comparison includes the state produced by training and is not a pure objective intervention. Neither comparison identifies the causes of final false-positive or false-negative changes.

Batch composition also limits the interpretation. The six Tail findings had only7–63 positive occurrences in the fixed sample. Positive and negative observations coexisted within a DR class in only7–56 of256 batches, although its negative-robust term remained applicable in all256 batches for these findings. PGL used its resolved5/16/5 probability groups rather than the evaluation9/11/6 grouping; its lowest-frequency probability group had no positives in175 batches and invoked the specified fallback. Batches were retained without resampling.

These measurements characterize local objective contributions rather than historical backbone gradients, optimizer updates or causal training effects. Negative-label gradient suppression does not mean suppression of negative predictions, and a larger gradient magnitude is not evidence of improved learning. The primary performance/error tables and the supplementary operating-point analyses remain separate from this diagnostic.
''')
    ms=OUT/'MANUSCRIPT_TEXT.md'
    text=ms.read_text()+'''\nIn the own-state comparison, all eight alternatives with increased primary test Tail macro-F1 shared an increased normalized Tail-positive allocation and a decreased Tail-negative allocation. However, PGL showed the same allocation directions despite a lower Tail macro-F1. This shared allocation pattern is therefore not specific to F1 improvement and should not be treated as a sufficient or causal explanation. Common-state allocation did not show the same uniform pattern across those eight objectives.\n'''
    for before,after in [('of5,120','of 5,120'),('retaining256','retaining 256'),('of20','of 20'),('all11','all 11'),('only7','only 7'),('of256','of 256'),('all256','all 256'),('resolved5','resolved 5'),('in175','in 175')]:text=text.replace(before,after)
    ms.write_text(text)
    write('DATA_DICTIONARY.md','''# Reading the tidy data

`gradient_class.csv`:2comparisons×11objectives×26classes×2label signs=1,144rows. `checkpoint_state` identifies the numerator and BCE reference logit state; `objective_config_checkpoint_sha256` identifies the actual frozen settings. `signed_mean_g`, `mean_abs_g`, `sum_abs_g` are native scalar-loss gradients. No520rescale is applied. `native_ratio_to_bce` is stratum mean|g| divided by same-state BCE mean|g|. `allocation_share` is stratum sum|g| divided by total sum|g| across all5120×26entries of that state/objective. Share ratios are separate from native ratios. The full actual share and reference share are both provided.

`gradient_group.csv`:176rows, including All/Head/Medium/Tail. Primary native group ratio is ratio of supported class means; mean of class ratios is a separate column. Pooled means weight support and are separate. Allocation shares sum constituent class mass fractions; this is not an equal-class conditional mean. All groups overlap with their component groups and are not independent observations. All26classes have both label signs in this sample; support-zero would yieldNA, not0.

`outcome_gradient_join.csv`:2,288rows after joining each gradient row to development and test independently. `gradient_split` is fixed internal train; `split`/`policy` identify the reused endpoint. Counts/rates are repeated across sign/comparison views of the same endpoint and must not be summed across them. Positive-transition denominators are classpositive support; negative-transition denominators are classnegative support. BCE endpoint differences/transitions are0byidentity. `outcome_gradient_group_join.csv` provides352group rows.

`batch_support_and_fallback.csv`:26class rows, counts of existingbatch composition/DRranking availability/PGLfallback code branches. Counts refer to the same256batches and are not independent state replications. `pgl_confidence_clamp_summary.csv` distinguishes the commonBCE and ownPGL logit-dependent clamps.

`old_probe_numerical_checks.csv`:208checks of the four reused gradient combinations against previous classmeans. Reused caches receive one fixedbatch backward check each; they are not counted as new fullsample probes. `unique_gradient_id` exposes repeated displays of the same gradient, especiallycommon/ownBCE.

`objective_definitions.json`:actual resolvedloss config, checkpoint/codehash, native reduction, detach path, buffers verified against checkpoint, and PGL probabilitygroups. No frequencygroup is replaced by evaluation9/11/6. `replay_inventory.json` and `backward_inventory.json` separate reused/new work, with optimizersteps0. NaN/Inf must remainexplicit: support/counts are retained and contaminatedstatistics becomeNA rather than silently excluding or zeroing entries. Zero reference ratios areNA.

Review colors map ratios below/above1tovermilion/blue on a shared log2scale; they do not encode positive/negative labels. Label signs are the+/−column headings. Zero/NA are gray with literaltext. Numeric annotations areunclipped; the colors saturate at1/128and128. Native and allocation panels have different denominators, stated in thefigure and CSV. The printed values are rounded review aids; CSVs retain fullprecision.
''')
    write('WEB_GPT_PASTE.md','''# 전체 loss 진단까지 반영한 최신 원고 통합 요청

START_HERE.md와 ALL_LOSS_DIAGNOSTIC_FINDINGS.md를 먼저 읽고, ALL_LOSS_REVIEW.pdf와 CSV를 대조해 줘. 전체11loss 공통BCE-logit/own-logit 진단을 완료했으며 오른쪽NA 중간본은 폐기했어. 이 PDF는 검토용이며 기존 본문 그림의 자동 대체가 아니야.

실제 model/loss.py, frozen HPO 설정, 같은5120장/256batch, native reduction과 detach를 유지했어. BCE/APL 캐시와4개 겹치는gradient는 재사용했고, 나머지9개 모델만추가forward했어.31개고유 state/objective조합이지121개전체조합이아니야. 큰nativegradient를좋은학습으로해석하거나normalizedallocation과혼동하지마.

F1이오른loss들이동일한gradientregime을공유한다는주장은지지되지않아. Common과own상태의차이, ratio of means와mean of ratios, DR배치내양성희소성/PGLfallback을같이설명해줘. 사후목적함수진단이며FP감소의원인이나역사적학습경로를입증한게아니야. APL은objective-level post-hoc case study로쓰고L3선정이력은appendix에보존해.

completed_operating_point_work/에는이미완료한Tail소견별4metric표, FPR-cap 및이전A–C가있어. 중복분석하지마. 주per-label에서평균recall↑/FPR↓가없다는주장은그정책에한정해. 새FPR-cap test ASL/APL의작은동시개선과F1하락은반대결과로유지해. Primaryseed42와추가seed를합치지마.

새training/HPO/primarythreshold변경,추가seed중단·재시작은없었어. 원고삽입은먼저보고하고현웹원고에서컴파일확인해줘. MANUSCRIPT_TEXT.md의문장과원정밀도CSV를우선해.
''')
    # Bundle only deliberate public artifacts; individual execution shards stay on server.
    staging=ROOT/'reports/web_gpt_handoff'/('ml4h_all_loss_diagnostic_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    staging.mkdir()
    public=['START_HERE.md','ALL_LOSS_DIAGNOSTIC_FINDINGS.md','TAIL_COMPARISON.md','MANUSCRIPT_TEXT.md','DATA_DICTIONARY.md','WEB_GPT_PASTE.md',
        'gradient_class.csv','gradient_group.csv','outcome_gradient_join.csv','outcome_gradient_group_join.csv',
        'batch_support_and_fallback.csv','pgl_confidence_clamp_summary.csv','old_probe_numerical_checks.csv','endpoint_numeric_checks.csv',
        'tail_regime_summary.csv','review_plot_data.csv','objective_definitions.json','sample_and_checkpoint_audit.json',
        'validation.json','protocol.json','replay_inventory.json','backward_inventory.json','probe_support.csv','original_probe_config.json',
        'ALL_LOSS_REVIEW.pdf','ALL_LOSS_REVIEW.png','typography.json','figure_validation.json']
    for name in public:shutil.copyfile(OUT/name,staging/name)
    code=staging/'code';code.mkdir()
    for name in ['all_loss_probe.py','all_loss_gradient_diagnostic.py','render_all_loss_review.py','package_all_loss_diagnostic.py',
                 'mechanism_probe.py','cxr_group_profiles.py']:
        # mechanism_probe has only relative data paths; no private sample is included.
        shutil.copyfile(ROOT/'scripts'/name,code/name)
    shutil.copyfile(ROOT/'model/loss.py',code/'model_loss_snapshot.py')
    previous=ROOT/'reports/web_gpt_handoff/ml4h_tail_consistency_fpr_20260907_112815.zip'
    with zipfile.ZipFile(previous) as z:
        for name in z.namelist():
            assert '..' not in Path(name).parts and not name.startswith('/')
            dest=staging/'completed_operating_point_work'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
    put(staging/'previous_packet.json',dict(filename=previous.name,sha256=sha(previous),status='already_completed; no duplicate analysis'))
    files=sorted(x for x in staging.rglob('*') if x.is_file());assert len(files)+2<180
    for path in files:
        b=path.read_bytes()
        if path.suffix not in ['.pdf','.png']:
            assert bytes([47,109,110,116,47]) not in b and bytes([47,104,111,109,101,47]) not in b,path.name
            assert not re.search(rb'\b[0-9a-f]{8}(?:-[0-9a-f]{8}){4}\b',b),path.name
    pd.DataFrame([dict(file=str(p.relative_to(staging)),bytes=p.stat().st_size,sha256=sha(p)) for p in files]).to_csv(staging/'manifest.csv',index=False)
    (staging/'manifest.sha256').write_text(sha(staging/'manifest.csv')+'  manifest.csv\n')
    archive=staging.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(staging.rglob('*')):
            if path.is_file():z.write(path,str(path.relative_to(staging)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for r in csv.DictReader(io.StringIO(z.read('manifest.csv').decode())):
            data=z.read(r['file']);assert len(data)==int(r['bytes']) and hashlib.sha256(data).hexdigest()==r['sha256']
    print(json.dumps(dict(zip=str(archive.relative_to(ROOT)),files=len(files)+2,bytes=archive.stat().st_size,sha256=sha(archive)),indent=2))


if __name__=='__main__':main()
