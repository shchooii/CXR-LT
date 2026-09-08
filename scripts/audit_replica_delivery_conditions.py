"""Read-only audit of running seed replicas and existing evaluation artifacts."""
import json
import re
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from scripts import run_basic_v7_completion as campaign
from scripts.paper_plot_style import LOSS_ORDER
from scripts.paired_label_recall_ap import ROOT, sha, put

OUT=ROOT/'reports/ml4h_findings/analyses/replica_delivery_conditions_20260907'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    c=json.loads(campaign.CAMPAIGN_STATE.read_text())
    complete={str(p.resolve()) for p in campaign._completed_replica_states(c)}
    states={}
    for split in ['development','test']:
        p=ROOT/f'save/orchestration/evaluations/basic-v7-replicas-nightly/{split}/state.json'
        states[split]=json.loads(p.read_text()) if p.exists() else {'runs':{}}
    rows=[];evaluations=[];thresholds=[];configs=[]
    for seed in [43,44]:
        for loss in LOSS_ORDER:
            winner=dict(c['frozen_winners'][loss]);winner.setdefault('state',winner.get('source_state'))
            job=campaign.seed_job(loss,seed,winner);p=Path(job['state']);s=json.loads(p.read_text()) if p.exists() else {}
            trials=[v for rung in s.get('rungs',{}).values() for v in rung.get('trials',{}).values()]
            assert all(v['parameters']==winner['parameters'] for v in trials)
            row=dict(seed=seed,loss=loss,training_complete=str(p.resolve()) in complete,
                training_status='completed' if str(p.resolve()) in complete else ';'.join(sorted({v.get('status','unknown') for v in trials})) or 'not_started',
                batch_size=winner['parameters']['data.dataloader_init_args.batch_size'],
                hpo='shared_frozen_seed42_loss_specific_winner; no per-seed search',
                candidate_count=s.get('identity',{}).get('candidate_count'),
                source_fingerprint=s.get('identity',{}).get('training_source_fingerprint'),
                checkpoint_selection_metric='val_map_macro',checkpoint_selection_mode='max',
                own_internal_validation_score=(s.get('best') or {}).get('metric'),
                best_epoch=((s.get('best') or {}).get('early_stopping_details') or {}).get('best_epoch'),
                actual_epochs=((s.get('best') or {}).get('early_stopping_details') or {}).get('actual_epochs'),
                requested_group_profile='overview_train_prevalence_9_11_6',native_group_profile='legacy_8_10_8',
                full_six_policy_delivery_complete=False)
            configs.append(dict(seed=seed,loss=loss,parameters=winner['parameters'],seed42_winner_validation_metric=winner['metric'],
                frozen_parameters_sha256=winner['parameters_sha256'],per_seed_hpo=False))
            for split,state in states.items():
                matches=[r for r in state.get('runs',{}).values() if r.get('source_state') and str(Path(r['source_state']).resolve())==str(p.resolve()) and r.get('status')=='completed']
                assert len(matches)<=1
                row[split+'_complete']=bool(matches)
                if not matches:continue
                r=matches[0];metrics_path=Path(r['metrics_path']);payload=json.loads(metrics_path.read_text());metrics=payload['metrics']
                assert r['parameters']==winner['parameters'] and payload['evaluation_batch_size']==20
                manifest=json.loads(Path(r['manifest_path']).read_text());data=manifest['data']
                summary=json.loads((Path(r['run_dir'])/'summary.json').read_text())
                assert summary['monitor']=='val_map_macro' and summary['mode']=='max' and summary['selection_scope']=='best_validation'
                assert r['validation_score']==summary['best_score']
                keys=[k for k in metrics if k.startswith('test_class/') and k.endswith('_threshold')]
                assert len(keys)==26
                for key in keys:
                    thresholds.append(dict(seed=seed,loss=loss,split=split,label_key=key,threshold=metrics[key],checkpoint_sha256=r['checkpoint_sha256']))
                evaluations.append(dict(seed=seed,loss=loss,split=split,evaluation_batch_size=20,
                    checkpoint_sha256=r['checkpoint_sha256'],validation_metric=r['validation_metric'],validation_score=r['validation_score'],
                    threshold_count=len(keys),threshold_source='own_checkpoint_buffer; internal-validation fit in training',
                    data_split_seed=data['split_seed'],val_fraction=data['val_split'],split_group=data['split_group'],
                    train_csv_sha256=data['train_df_path']['sha256'],dev_csv_sha256=data['pred_df_path']['sha256'],test_csv_sha256=data['test_df_path']['sha256'],
                    raw_metrics_sha256=sha(metrics_path),native_group_profile='legacy_8_10_8',policies_present='fixed_0p5;per_label',
                    group9_11_6_six_policies_complete=False,wandb_online_recorded=bool(r.get('wandb_url'))))
            rows.append(row)
    status=pd.DataFrame(rows);evals=pd.DataFrame(evaluations);th=pd.DataFrame(thresholds)
    for _,q in th.groupby(['seed','loss','label_key']):
        assert q.threshold.nunique()==1 and q.checkpoint_sha256.nunique()==1
    assert evals[['data_split_seed','val_fraction','split_group','train_csv_sha256','dev_csv_sha256','test_csv_sha256']].nunique().max()==1
    status.to_csv(OUT/'seed_loss_status_and_conditions.csv',index=False,float_format='%.17g')
    evals.to_csv(OUT/'completed_evaluation_conditions.csv',index=False,float_format='%.17g')
    th.to_csv(OUT/'completed_per_label_threshold_alignment.csv',index=False,float_format='%.17g')
    put(OUT/'shared_frozen_loss_configs.json',configs)
    counts={str(seed):{k:int(status[status.seed==seed][k].sum()) for k in ['training_complete','development_complete','test_complete']} for seed in [43,44]}
    note='''# 추가 seed 전달 조건 — read-only 확인

표시 순서·대칭FPR·gradient·A–C를 재실행하지 않았다. 이미 완료된 표시 결과는 ml4h_display_alignment_20260907_122359.zip이며264개 gradient 값과 presentation 원행 보존을 확인했다.

## 실제 조건

- 추가 seed43/44는 loss별 seed42 HPO winner 설정을 공유한다. seed마다 재탐색하지 않는다. tuner가 쓰여도 candidate_count=1, fixed_parameters,20epoch budget의 반복학습이다.
- Batch size는20이다. 각 seed에서 내부 validation `val_map_macro` 최대 checkpoint를 선택한다. 완료된 run의 summary monitor/mode/selection_scope와 평가기록 validation_score를 대조했다.
- 데이터 분할은 학습seed와 별개로 split_seed42, subject_id 단위, validation10%를 유지한다. 완료평가의 train/dev/test CSV hash와 분할 설정이 같다. dev를 checkpoint 선택용 val로 사용하지 않는다.
- Per-label threshold는 각 seed 모델의 내부 validation에서 F1 기준으로 선택되어 checkpoint buffer에 저장되는 코드경로다. Grid0.05–0.95(19점), F1동률이면0.5에 가까운 후보를 선택한다. 완료된 dev/test의26개 threshold와 checkpoint hash는 loss/seed별로 일치한다. seed42 threshold를 그대로 복사한 것으로 기록하지 않는다.
- 완료된 평가에는 frozen checkpoint의 fixed0.5/per-label 지표가 있다. dev/test에서 threshold fitting하는 경로가 아니다. global/group macro/micro 정책을 선택하는 추가 분석은 현 야간 runner에 들어있지 않다.

## 평균내기 전 해결할 차이

**현재 원시 야간 group 지표는 코드 기본8/10/8이며, 요청한9/11/6·6개 정책 완성표가 아니다.** 학습/평가가 완료됐다는 status와 최종원고 matrix 완전성을 구분한다. 나머지4개 global/group 정책 및9/11/6 pooled F1을 이미 존재하는 것으로 표시하지 않는다. 현재 seed43/44의 analysis_predictions batch20 raw-score bundle도 발견되지 않았다. 이 확인만으로 추가 GPU 추론이나 threshold fitting을 시작하지 않았다.

완료된 class별AP/F1로9/11/6 class-mean을 집계할 수 있는 부분과, 원시 score/label 또는 confusion counts가 필요한 pooled/6정책 부분을 구분해야 한다. 반올림된 비율에서 FP/TP를 역산하거나 seed42 threshold를 조용히 재사용하지 않는다. 최종6정책은 각seed의 동일 내부validation 선택 후 dev/test 고정 적용 여부를 별도로 기록해야 한다.

training_source_fingerprint도 row별로 반환한다. 서로 다른 fingerprint가 있으며 이는 실행 코드 provenance 차이다. 그 자체로 성능차이 원인/실험무효를 단정하지 않지만, 설정이 같다는 이유로 코드까지 byte동일하다고 주장하지 않는다. 비교 전 해당 차이의 영향범위를 대조해야 한다.

최종 전달 대상은 seed별11loss×26label·dev/test·9/11/6·6정책·full-precision All/Head/Medium/Tail mAP 및Macro/Micro-F1이다. 모든 조건이 확인되기 전3-seed 평균을 내지 않는다. 단일seed의gradient/manual-label/기타진단은3-seed 평균 대상이 아니다.

기존 학습과 야간 idle-GPU2/3·online 평가 계획은 변경하지 않았다. 이 audit는 조회 및MD/CSV 작성뿐이며 실행/중단/재시작/HPO/새진단을 하지 않았다. 아직 미완료이므로 최종3seed matrix로 납품하지 않는다.

## 현재 완료 수(각11개 중)

'''
    note+=json.dumps(counts,indent=2)+'\n\n조회 UTC: '+datetime.now(timezone.utc).isoformat()+'\n'
    (OUT/'REPLICA_DELIVERY_CONDITIONS.md').write_text(note)
    put(OUT/'validation.json',dict(status='read_only_audit_complete',counts=counts,new_training=0,new_inference=0,new_fitting=0,
        completed_evaluation_rows=len(evals),threshold_rows=len(th),dev_test_threshold_hash_alignment=True,
        complete_six_policy_matrix=False,seed_jobs_changed=False))
    print(json.dumps(counts,indent=2))


if __name__=='__main__':main()
