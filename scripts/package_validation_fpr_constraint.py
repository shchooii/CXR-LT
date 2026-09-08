"""Deliver completed symmetric FPR policy and read-only feature audit."""
import csv
import hashlib
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
import pandas as pd
import paired_label_recall_ap as b
from validation_fpr_constraint import OUT, POLICY, ANCHOR


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
    valid=json.loads((OUT/'validation.json').read_text());assert valid['status']=='passed'
    t=pd.read_csv(OUT/'fpr_constrained_thresholds.csv',float_precision='round_trip')
    g=pd.read_csv(OUT/'frozen_fpr_group_metrics.csv',float_precision='round_trip')
    c=pd.read_csv(OUT/'frozen_fpr_class_metrics.csv',float_precision='round_trip')
    groups=g[g.policy==POLICY].copy()
    # Compact tables summarize the new policy, not the already-delivered primary transitions.
    keep=['split','loss','group','policy','ap_class_mean','recall_class_mean','fpr_class_mean','f1_class_mean',
          'fp_per_1000_negatives_class_mean','recall_pooled','fpr_pooled','f1_pooled','fp_per_1000_negatives_pooled',
          'delta_vs_constrained_bce_ap_class_mean','delta_vs_constrained_bce_recall_class_mean',
          'delta_vs_constrained_bce_fpr_class_mean','delta_vs_constrained_bce_f1_class_mean',
          'delta_vs_primary_bce_anchor_recall_class_mean','delta_vs_primary_bce_anchor_fpr_class_mean',
          'delta_vs_primary_bce_anchor_f1_class_mean']
    groups[keep].to_csv(OUT/'all11_group_summary.csv',index=False,float_format='%.17g')
    joints=c[(c.policy==POLICY)&(c.loss!='bce')&(c.delta_vs_constrained_bce_recall>0)&(c.delta_vs_constrained_bce_fpr<0)]
    joints.to_csv(OUT/'new_policy_joint_improvement_classes.csv',index=False,float_format='%.17g')
    text='''# Validation FPR-constrained policy: findings

## Scope and policy identity

Seed42 / batch20 / 11 losses / 26 labels / Head9–Medium11–Tail6. This is a **new supplementary policy with 286 threshold-selection items**, including BCE. The existing six policies, previous 1,430 recall-target selections, and earlier asymmetric Tail-only FPR-cap are distinct and unchanged. A–C and primary loss-by-Tail transition tables were not rerun. No training, model inference, HPO, checkpoint selection, calibration, feature extraction, or seed-job change was performed.

The anchor is the integer false-positive count under the original BCE internal-validation per-label F1 threshold. It connects this sensitivity analysis to the already-interpreted primary operating point; it is not a clinically optimal FPR. All 26 labels were included before new-policy fitting.

Candidates are every observed unique validation score plus a finite nextafter(max,+infinity) predict-none sentinel. Predictions use score >= threshold and never split a tie. With identical validation image order and label support across models, selection uses integer FP <= anchor FP, then maximum TP/recall, minimum FP/FPR, maximum threshold. BCE undergoes the same selection as every alternative. Thresholds are frozen before dev/test application.

All286 items are valid. None has missing positive/negative support, zero anchor FP budget, or zero recall for every feasible candidate. Forty selections reach the anchor FP count exactly; 246 stay below it. Slack is not necessarily just an unattainable FPR: the minimum-FP secondary objective can leave unused budget at maximum recall. All26 BCE numeric thresholds differ from their coarse primary anchors; a numeric change alone does not imply changed predictions. The unchanged primary anchor remains a separate row/policy.

## Tail class-equal means at the new policy

Rates and deltas below are percentage points (pp), relative to **reselected FPR-constrained BCE**, not primary BCE. Decisions about strict signs use unrounded values. R/FPR/F1 are class-equal means, not pooled metrics.

'''
    for split in ['development','test']:
        q=groups[(groups.split==split)&(groups.group=='tail')].set_index('loss').loc[list(b.LOSSES)]
        rows=[]
        for loss,r in q.iterrows():
            rows.append([loss.upper()]+[f'{100*r[m]:.4f}' for m in ['recall_class_mean','fpr_class_mean','f1_class_mean',
                'delta_vs_constrained_bce_recall_class_mean','delta_vs_constrained_bce_fpr_class_mean','delta_vs_constrained_bce_f1_class_mean']])
        text+='### '+split+'\n\n'+table(['Loss','R (%)','FPR (%)','F1 (%)','ΔR (pp)','ΔFPR (pp)','ΔF1 (pp)'],rows)+'\n\n'
    text+='''## Counterexamples and aggregation

At the new policy, strict Tail mean recall increase/FPR decrease occurs for **Focal on dev** and **ASL on test**. Dev Focal: Δrecall +0.1476 pp, ΔFPR −0.0163 pp, Δmacro-F1 +0.3553 pp. Test ASL: Δrecall +1.1571 pp, ΔFPR −0.0226 pp, but Δmacro-F1 −0.6015 pp. These are two different losses on different held-out splits, not a replicated effect in the same model.

Class-equal mean and pooled metrics answer different questions. Test ASL's pooled recall changes by −0.0444 pp while its pooled FPR changes by −0.0224 pp and pooled F1 by +0.3959 pp. Dev Focal's pooled recall also decreases (−0.0895 pp), despite its positive class-mean recall delta. Therefore the macro joint-improvement examples do not establish pooled recall improvement.

At the individual Tail-label level, the new policy has 4/60 strict joint pairs on dev and 4/60 on test. The test pairs are Focal–Subcutaneous Emphysema, CB–Pneumoperitoneum, DB–Pneumomediastinum, and ASL–Pleural Other. All four have increased per-label F1. These new-policy counts must not replace the **separate primary-policy test count of4/60** merely because the totals happen to match.

The previously reported primary-policy Tail mean count0, primary-policy individual test count4/60, and recall-target count7/50 (three with lower Macro-F1) remain policy-specific counterexamples. They were supplied/verified in earlier work and are not recomputed here. Do not generalize any one policy to “no joint improvement at any threshold.” The older Tail-only FPR-cap kept coarse BCE and selected a different feasible boundary for alternatives; its ASL/APL findings are historical results under that distinct policy, not a contradiction to this symmetric policy.

## Interpretation and manuscript candidate

This evaluates **transfer of a common validation false-positive budget**. Neither actual dev/test FPR nor achieved validation FPR is forced equal across losses. Do not call it matched-test-FPR or claim equal test FP burden. Class-specific FP differences and FP/1,000 negatives are provided; class-equal and pooled summaries are separate. AP is linked byte-unchanged from existing frozen-score analyses and cannot change when only thresholds change.

> Under a supplementary policy constrained by each label's primary BCE validation false-positive budget, all objectives, including BCE, underwent the same threshold selection. Relative to the reselected BCE reference, ASL increased test Tail class-mean recall by 1.16 percentage points and reduced class-mean FPR by 0.023 points, while class-mean F1 decreased by 0.60 points. Its pooled recall did not increase. Thus, improvements depended on the operating policy and aggregation, and did not establish uniformly improved Tail detection at matched test false-positive burden.

The original per-label tables remain primary. No new representative, lesion, case, or t-SNE cohort was selected. These are single-seed, post-hoc operating-policy observations, not causal learning explanations or three-seed estimates. No CI/bootstrap or hypothesis test was added. The web's latest main.tex is authoritative and was not edited/compiled on this server.

## Verification

protocol.json was hashed before new-policy fitting. threshold_freeze.json records all286 items before dev/test application. validation.json records736 independent small brute-force budget checks,286 monotonic/tie/budget/lexicographic checks, exact frozen threshold reuse,208 primary BCE confusion-count comparisons, unchanged source hashes, and zero new training/inference. Missing-support branches are specified in protocol; all actual labels had positive and negative support.
'''
    (OUT/'FPR_CONSTRAINT_FINDINGS.md').write_text(text)
    (OUT/'FEATURE_AND_FAMILY_AUDIT.md').write_text('''# Approved family metadata and existing feature correspondence

Current families are Baseline(BCE), Instance-wise(Focal/Hill/ASL/APL/RAL), Frequency/confidence(CB/DB/MFM/PGL), and Within-label ranking(DR). The user-approved frozen internal-validation All mAP representatives are BCE/APL/CB/DR. Existing stored values verify this mapping without new model evaluation: BCE0.3192829192, APL0.3239695728, CB0.3244698048, DR0.3242629468. DR is the only candidate in its family. approved_family_metadata.csv retains historical L0–L4 columns separately from the approved family and representative columns. The referenced web-derived CSV was not attached in this message; this audit uses existing server taxonomy values and the explicit approved mapping, not a claim to have read that attachment.

## Head matches

For both dev and test, CB (layer/features/cb) and DR (linked/features/dr) have the same400 Pleural Effusion image IDs in the same order as current BCE/APL Head features, with identical full26-label vectors. Each file's own-model checkpoint hash agrees with its frozen seed42 checkpoint. Different models are not expected to have the same checkpoint hash. NPZ bytes and cohort hashes were verified locally. The linked/layer cohort files can have different whole-file hashes because their metadata/model score arrays differ, while the selected Head IDs/order/labels still match.

## Current Tail does not match

The existing CB/DR class-conditioned feature files contain Pleural Effusion and Pleural Thickening, not Lung Lesion. Current BCE/APL Lung Lesion cohorts contain86 images on dev and162 on test. Therefore these CB/DR files cannot be used as matched current Tail class-conditioned features. feature_correspondence.csv reports incidental ID overlap in each entire older feature file, but such overlap does not supply the missing Lung Lesion class feature. Pooled features and old Pleural Thickening features were not substituted. No new feature extraction, embedding fitting, case selection, or visualization was started.

Private IDs were compared in memory only. The delivery lists logical file aliases, counts and hashes; no raw image ID or patient path is included. Existing full-split labels were checked against cohort labels. Feature replay scores never overwrite stored full-split scores or thresholds. This is metadata/array correspondence, not a new inference or clinical rereading.
''')
    gradient=b.ROOT/'reports/ml4h_findings/analyses/all_loss_diagnostic_20260907'
    gv=json.loads((gradient/'validation.json').read_text());assert gv['status']=='passed' and not gv['missing_states']
    (OUT/'GRADIENT_STATUS.md').write_text('''# Existing all-loss gradient diagnostic: completed, not rerun

Completed source: reports/ml4h_findings/analyses/all_loss_diagnostic_20260907/. Previous complete delivery: ml4h_all_loss_single_column_20260907_115215.zip. The original5120 train images,256 physical batches×20 were used. Common BCE logits with11 actual objectives and own logits with own/same-state BCE objectives are complete:31 unique state/objective combinations, not121. There are176 group rows and264 figure values, no missing own states. Existing BCE/APL features/gradients repeated for presentation are not independent observations.

The gradient_evidence/ folder carries existing results and interpretation byte-unchanged. Actual reduction/detach/HPO/frequency/PGL fallback/DR within-label class mean are retained. Native magnitude and allocation share have different denominators. Common and own diagnostics are separate; own includes learned score state. Signed/absolute/support metadata remain in the evidence. These are post-hoc gradients at frozen logits, not reconstructed training paths or proof of the learning cause of FP reduction.

Among the8 alternatives with improved primary test Tail F1, native patterns differ, but all8 share own-state Tail positive allocation↑/negative allocation↓. F1-decreased PGL also has that allocation pattern, so it is not a sufficient/specific explanation of F1 improvement. Keep this distinction when summarizing earlier text about “no common gradient regime.”

No gradient, model forward, optimizer step, or seed job was launched/changed during this FPR request. Additional seed status was not newly queried and no three-seed result is asserted. Two/4-arm retraining is outside this delivery. The newer approved four-family metadata in this delivery supersedes historical L0–L4 grouping for current manuscript metadata, while old diagnostic results remain unchanged.
''')
    (OUT/'START_HERE.md').write_text('''# New symmetric all26-label validation FPR policy

Read FPR_CONSTRAINT_FINDINGS.md, FEATURE_AND_FAMILY_AUDIT.md and GRADIENT_STATUS.md. This packet completes the requested CPU-only extension using frozen seed42/batch20 scores. No A–C, primary transition table, gradient, training or inference was rerun. The web's latest main.tex remains authoritative.

- validation_fpr_anchors.csv:26 original primary BCE validation thresholds/FP budgets and alpha.
- fpr_constrained_thresholds.csv:286 newly selected items, including reselected BCE; all valid.
- frozen_fpr_class_metrics.csv:572 new-policy dev/test rows plus52 unchanged-primary-BCE anchor rows, identified by policy. Scores are not exported. Both comparison references have separate columns.
- frozen_fpr_group_metrics.csv:96 rows =2splits×4groups×(11 constrained losses+1 primary BCE anchor). Class-equal and pooled values are separate; AP is reused.
- all11_group_summary.csv: compact results for all11 losses and four groups.
- new_policy_joint_improvement_classes.csv: individual-label counterexamples under this policy; not a new representative selection.
- protocol.json, threshold_freeze.json, validation.json: before-fit input lock, before-application threshold lock and verification.
- approved_family_metadata.csv and feature_correspondence.csv: approved BCE/APL/CB/DR families and Head-match/Tail-mismatch audit.
- gradient_evidence/: already-completed all-loss gradient evidence, copied unchanged. No new figure is needed for this request.

The prior Tail-only asymmetric cap and recall-target policies must not be relabeled as this policy. Primary six-policy results are not overwritten. A–C are already in the manuscript and do not need to be re-imported from this packet. All CSV metrics retain original precision; displayed rounding does not define direction tests. No full raw prediction, feature, checkpoint, image or patient identifier is included.
''')
    (OUT/'WEB_GPT_PASTE.md').write_text('''이번 서버 전달본의 START_HERE.md와 FPR_CONSTRAINT_FINDINGS.md를 먼저 읽어 줘. 최신 웹 main.tex가 기준이며 서버가 본문을 수정했다고 가정하지 마.

이번 새 정책은26개 label 전체, BCE 포함11loss에 같은 validation FP budget과 recall최대→FP최소→threshold최대 기준을 적용한286개 threshold야. 기존6정책, 이전1430개 recall-target, 이전 Tail-only 비대칭 FPR-cap과 별개로 써 줘. AP는 기존 값이며 새 학습/inference는0회야.

주 비교는 새로 재선택된 constrained BCE이고 원래 primary BCE anchor 대비는 별도 열이야. 이 정책에서 dev Focal/test ASL은 Tail class-mean recall↑/FPR↓이고 test ASL은 Macro-F1↓야. Pooled recall은 다른 방향이므로 분리해 줘. Primary4/60, recall-target7/50 반례도 지우지 마. 동일 validation budget의 전이이지 matched-test-FPR가 아니야.

Family 대표 BCE/APL/CB/DR는 승인된 그대로야. CB/DR Head400개씩은 현재 BCE/APL과 대응하지만 현재 Lung Lesion Tail feature는 없어. 기존 Pleural Thickening feature를 대신 쓰지 마. 별도 새 추출은 하지 않았어. Gradient는 이미 완료된 상태이며 결과를 재실행하지 않았어. 본문/appendix 변경안을 먼저 보고하고, 원정밀도 CSV와 정책 식별자를 대조해서 편집해 줘.
''')
    handoff=b.ROOT/'reports/web_gpt_handoff'
    dest=handoff/('ml4h_symmetric_fpr_all26_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    shutil.copytree(OUT,dest)
    ge=dest/'gradient_evidence';ge.mkdir()
    names=['gradient_class.csv','gradient_group.csv','outcome_gradient_join.csv','outcome_gradient_group_join.csv',
        'batch_support_and_fallback.csv','pgl_confidence_clamp_summary.csv','tail_regime_summary.csv',
        'objective_definitions.json','sample_and_checkpoint_audit.json','validation.json','protocol.json',
        'ALL_LOSS_DIAGNOSTIC_FINDINGS.md','MANUSCRIPT_TEXT.md','DATA_DICTIONARY.md','TAIL_COMPARISON.md']
    for name in names:shutil.copyfile(gradient/name,ge/name)
    code=dest/'code';code.mkdir()
    for name in ['validation_fpr_constraint.py','audit_family_features.py','package_validation_fpr_constraint.py',
                 'paired_label_recall_ap.py','cxr_group_profiles.py']:
        shutil.copyfile(b.ROOT/'scripts'/name,code/name)
    files=sorted(p for p in dest.rglob('*') if p.is_file())
    with (dest/'manifest.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','bytes','sha256'])
        w.writerows((p.relative_to(dest).as_posix(),p.stat().st_size,b.sha(p)) for p in files)
    (dest/'manifest.sha256').write_text(''.join(f'{b.sha(p)}  {p.relative_to(dest).as_posix()}\n' for p in files))
    archive=dest.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(dest).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())<180
        for p in files:assert hashlib.sha256(z.read(p.relative_to(dest).as_posix())).hexdigest()==b.sha(p)
        count=len(z.namelist())
    print(json.dumps(dict(zip=str(archive.relative_to(b.ROOT)),files=count,bytes=archive.stat().st_size,sha256=b.sha(archive)),indent=2))


if __name__=='__main__':main()
