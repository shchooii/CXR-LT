"""Record descriptive model choices before any t-SNE fitting or case selection.

These choices explain observed results, including test results already inspected.
They are not a preregistered best/worst ranking or evidence of superiority.
"""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'reports/ml4h_findings'
OUT=PAPER/'visualizations/00_layout_review'
LOSSES=('bce','hill','focal','cb','db','asl','apl','ral','mfm','pgl','dr')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    metrics={};sources=[]
    for loss in LOSSES:
        audit=json.loads((PAPER/f'visualizations/01_threshold/six_policies/{loss}/audit.json').read_text())
        for split in ('development','test'):
            path=Path(audit['original_evaluation_checks'][split]['metrics_path'])
            payload=json.loads(path.read_text())
            assert payload['evaluation_batch_size']==20 and payload['status']=='completed'
            assert payload['evaluation_split']==split and payload['checkpoint_sha256']==audit['checkpoint_sha256']
            metrics[loss,split]=payload['metrics']
            sources.append(dict(loss=loss,split=split,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),checkpoint_sha256=audit['checkpoint_sha256']))
    sensitivity_path=PAPER/'analyses/threshold_fit_source/paired_differences.csv'
    sensitivity=list(csv.DictReader(sensitivity_path.open()))
    rows=[]
    for loss in LOSSES:
        row={'loss':loss}
        for split in ('development','test'):
            m=metrics[loss,split];base=metrics['bce',split]
            for name,key in [('tail_map','test_tail_map'),('head_map','test_head_map'),
                             ('tail_f1','test_tail_f1_macro_valopt'),('head_f1','test_head_f1_macro_valopt')]:
                row[f'{split}_{name}']=m[key]
                row[f'{split}_{name}_delta_pp']=100*(m[key]-base[key])
        extra=next(r for r in sensitivity if (r['loss'],r['policy'],r['group'],r['metric'])==(loss,'per_class','tail','macro_f1'))
        row['test_tail_f1_devfit_delta_vs_bce_pp']=100*float(extra['advantage_vs_bce_dev'])
        row['primary_visual_comparison']=loss in ('bce','focal','apl')
        row['additional_visual_comparison']=loss in ('bce','pgl','dr')
        rows.append(row)
    assert all(r['test_tail_map_delta_pp']<0 for r in rows if r['loss']!='bce')
    with (OUT/'model_selection_all11.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# 연구 질문을 설명하는 시각화 모델 선정',
        '\n2026-09-06. 사용자 요청에 따라 단순 validation best/worst 기준을 대체한다. 현재 11개 모델의 seed42 batch20 결과를 모두 검토했고, t-SNE와 silhouette를 계산하기 전에 선택을 기록했다. Test 결과까지 관찰한 사후 설명용 선정이며 독립적인 우월성 검증으로 취급하지 않는다.\n',
        '## 주 비교: BCE · Focal · APL\n',
        '- **BCE:** 공통 기준. 현재 test Tail-mAP은 대안 10개 모두 BCE보다 낮다. “실제 Tail ranking 개선을 입증한 모델”이 있다고 가정하지 않는다.\n',
        '- **Focal:** dev에서 Tail-mAP이 BCE보다 높지만 test에서는 낮다. 내부 validation으로 선택한 설정의 평가 split 간 결과 차이를 설명할 후보다. 이것만으로 validation 설계가 원인이거나 distribution shift가 확인됐다고 주장하지 않는다.\n',
        '- **APL:** 주 분석의 per-class threshold에서 dev/test Tail Macro-F1이 모두 높지만 Tail-mAP은 모두 낮다. 실제 판정 개선과 ranking 개선을 구분하는 후보다. Dev-fitted threshold에서는 test Tail F1의 BCE 대비 이득이 더 작아진다.\n',
        '## 추가 비교: BCE · PGL · DR\n',
        '이번 연구에 추가된 objective들의 결과를 같은 방식으로 설명한다. 기존 사용자가 요청한 비교 범위를 유지한다. PGL/DR을 보편적 worst로 부르지 않으며 본문/appendix 위치도 아직 정하지 않는다.\n',
        'ASL을 포함한 다른 loss의 source 민감도도 전체 정량 표에 유지한다. 예컨대 ASL의 F1 우열 변화는 threshold-source 보충 분석에서 확인할 수 있고, 같은 checkpoint의 threshold 변경만을 보여주려고 feature 그림을 중복 생성하지 않는다.\n',
        '## 모든 모델의 근거 — BCE 대비 차이 (%p)\n',
        'F1은 Tail Macro-F1이며 Internal fit은 주 분석의 per-class threshold다. Dev fit은 사후 보충 분석으로 checkpoint/score는 같다.\n',
        '| Loss | Dev Tail-mAP | Test Tail-mAP | Dev Tail F1 | Test Tail F1 (Internal fit) | Test Tail F1 (Dev fit) | Test Head-mAP |\n|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        fields=('development_tail_map_delta_pp','test_tail_map_delta_pp','development_tail_f1_delta_pp',
                'test_tail_f1_delta_pp','test_tail_f1_devfit_delta_vs_bce_pp','test_head_map_delta_pp')
        lines.append('| '+r['loss'].upper()+' | '+' | '.join(f'{r[k]:+.3f}' for k in fields)+' |')
    lines.extend(['\n## 후속 그림의 해석 범위\n',
        '선정 목적은 개선 사례를 연출하는 것이 아니라 관찰된 이득·실패·민감도를 설명하는 것이다. 소견/영상은 아직 정하지 않았다. 모든 26개 소견의 AP/F1, positive support, FN 회복·TP 손실·FP 변화, 반대 방향 사례를 함께 검토하고 후보를 보고한다. 예쁜 t-SNE 분리나 낮은 silhouette를 보고 모델/소견을 바꾸지 않는다.\n',
        '같은 영상, 같은 feature 위치와 거리·정규화 기준으로 비교한다. Figure의 label 양성/음성과 예측 TP/FN을 구분하고, silhouette만으로 모델 효과의 유무를 판정하지 않는다. 학습 seed43/44 결과가 완료되면 선정 패턴의 재현 여부를 별도로 확인한다. 현재 결과는 seed42이며 CI/유의성/Head 비열등성 주장을 하지 않는다.\n'])
    (OUT/'model_selection.md').write_text('\n'.join(lines))
    record=dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(),primary_models=['bce','focal','apl'],
        additional_models=['bce','pgl','dr'],reviewed_losses=list(LOSSES),seed=42,batch_size=20,
        based_on_already_observed_dev_and_test_results=True,tsne_or_silhouette_inspected=False,
        findings_selected=False,images_selected=False,final_paper_placement_selected=False,
        sources=sources,sensitivity_source_sha256=hashlib.sha256(sensitivity_path.read_bytes()).hexdigest())
    (OUT/'model_selection.json').write_text(json.dumps(record,indent=2)+'\n')
    print(OUT/'model_selection.md')


if __name__=='__main__':main()
