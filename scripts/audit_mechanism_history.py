"""Read-only audit of the 11 frozen winning HPO training histories."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.mechanism_probe import OUT,sha,read,put
from scripts.cxr_group_profiles import OVERVIEW_9_11_6,PROFILE


def main():
    assert (OUT/'hypothesis_registry.json').exists()
    c=read(ROOT/'save/orchestration/training/basic-v7-completion/campaign.json')
    classes=yaml.safe_load((ROOT/'config.yaml').read_text())['model']['classes']
    history=[];classrows=[];manifests=[];selection=[];availability=[];runconfigs={};candidates=[]
    for loss,w in c['frozen_winners'].items():
        state=read(w['source_state']);best=state['best'];cp=Path(best['early_stopping_details']['best_checkpoint']);run=cp.parent.parent
        m=read(run/'manifest.json');summary=read(run/'summary.json')
        records=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines() if x.strip()]
        keys=[(r['epoch'],r['global_step']) for r in records]
        assert len(keys)==len(set(keys)),f'{loss}: duplicate epochs/steps need explicit audit'
        records.sort(key=lambda r:(r['epoch'],r['global_step']))
        rows=[]
        for r in records:
            metrics=r['metrics'];ap=np.asarray([metrics.get('val_class/'+re.sub(r'[^a-zA-Z0-9_-]+','_',name).strip('_')+'_ap',np.nan) for name in classes],dtype=float)
            complete=bool(np.isfinite(ap).all())
            row=dict(loss=loss,candidate_id=best['candidate_id'],epoch=r['epoch'],global_step=r['global_step'],recorded_at=r['recorded_at'],
                val_all_map_logged=metrics.get('val_map_macro'),val_all_map_reaggregated=float(ap.mean()) if complete else np.nan,
                callback_train_loss=metrics.get('train_loss'),last_batch_loss=metrics.get('loss'),val_loss=metrics.get('val_loss'),
                lr_logged=metrics.get('lr'),class_ap_complete=complete,group_profile=PROFILE,history_sha256=sha(run/'metrics.jsonl'))
            for group,idx in OVERVIEW_9_11_6.items():
                row[f'val_{group}_map']=float(ap[list(idx)].mean()) if complete else np.nan
                row[f'legacy_8_10_8_{group}_map_logged']=metrics.get(f'val_{group}_map')
            rows.append(row);history.append(row)
            for i,name in enumerate(classes):classrows.append(dict(loss=loss,epoch=r['epoch'],global_step=r['global_step'],finding=name,class_index=i,ap=ap[i]))
        h=pd.DataFrame(rows);assert h.class_ap_complete.all(),f'{loss}: missing class AP'
        assert np.allclose(h.val_all_map_logged,h.val_all_map_reaggregated,atol=1e-7,rtol=0)
        ai=int(h.val_all_map_logged.idxmax());ti=int(h.val_tail_map.idxmax())
        a=h.loc[ai];t=h.loc[ti];assert int(a.epoch)==summary['best_epoch']
        snapshots=[]
        for file in sorted((run/'checkpoints').glob('*.ckpt')):
            z=torch.load(file,map_location='cpu',weights_only=False,mmap=True)
            hp=z['hyper_parameters'];lr=z.get('optimizer_states',[{}])[0].get('param_groups',[{}])[0].get('lr')
            sh=sha(file);snap=dict(loss=loss,checkpoint_alias=f'{loss}-'+('last' if file.name=='last.ckpt' else 'primary'),
                epoch=int(z['epoch']),global_step=int(z['global_step']),checkpoint_sha256=sh,bytes=file.stat().st_size,
                lr_snapshot=lr,is_primary=file==cp,actual_epochs=summary['actual_epochs'],manifest_sha256=sha(run/'manifest.json'))
            snapshots.append(snap);manifests.append(snap)
            if file==cp:
                runconfigs[loss]=dict(candidate_id=best['candidate_id'],final_parameters=w['parameters'],resolved_loss=hp['resolved_loss'],
                    resolved_optimizer=hp.get('resolved_optimizer'),resolved_scheduler=hp.get('resolved_scheduler'),
                    model_hparams={k:v for k,v in hp.items() if k not in ['resolved_loss']},
                    base_config_sha256=m['identity']['config_sha256'],historical_source_sha256=m['identity']['source_sha256'],
                    manifest_sha256=sha(run/'manifest.json'),history_sha256=sha(run/'metrics.jsonl'),summary_sha256=sha(run/'summary.json'),
                    hpo_state_sha256=sha(Path(w['source_state'])),backbone_sha256=m['backbone']['sha256'],
                    full_initial_state_sha256=None,initialization_note='Pinned backbone hash exists; exact full initial state_dict bytes were not archived.',
                    train_data_sha256=m['data']['train_df_path']['sha256'],split_group=m['data']['split_group'],split_seed=m['data']['split_seed'],val_split=m['data']['val_split'],
                    early_stopping=summary.get('early_stopping'),actual_epochs=summary['actual_epochs'],best_epoch=summary['best_epoch'],
                    first_started_at=m.get('first_started_at'),finished_at=m.get('finished_at'),
                    augmentation='current dataset/transforms.py recorded separately; historical per-epoch RNG streams not archived',
                    sampler='ordinary shuffled image DataLoader in current datamodule; no positive-balanced resampling',
                    package_versions=m['packages'])
            del z
        sa=next(s for s in snapshots if s['is_primary']);st=next((s for s in snapshots if s['epoch']==int(t.epoch)),None)
        dev_a=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{sa["checkpoint_sha256"]}/batch_20/development.json'
        dev_t=ROOT/f'save/analysis_predictions/basic/{loss}/seed_42/checkpoint_{st["checkpoint_sha256"]}/batch_20/development.json' if st else None
        both=bool(dev_a.exists() and dev_t and dev_t.exists())
        sr=dict(loss=loss,candidate_id=best['candidate_id'],recorded_epoch_count=len(h),all_best_epoch=int(a.epoch),tail_best_epoch=int(t.epoch),
            epoch_difference=int(t.epoch-a.epoch),same_epoch=bool(a.epoch==t.epoch),tie_rule='first exact maximum; strict > update',
            all_checkpoint_saved=True,tail_checkpoint_saved=st is not None,all_checkpoint_sha256=sa['checkpoint_sha256'],
            tail_checkpoint_sha256=st['checkpoint_sha256'] if st else None,existing_dev_both=both,
            dev_comparison_status='same checkpoint; identical existing prediction source' if both and a.epoch==t.epoch else ('available' if both else 'missing alternative checkpoint or exact saved dev predictions'),
            first_tail_map=float(h.iloc[0].val_tail_map),last_tail_map=float(h.iloc[-1].val_tail_map),
            max_tail_map=float(t.val_tail_map),max_to_last_tail_delta=float(h.iloc[-1].val_tail_map-t.val_tail_map),group_profile=PROFILE)
        for which,row in [('all_best',a),('tail_best',t)]:
            for group in ['all','head','medium','tail']:sr[f'{which}_{group}_map']=row['val_all_map_logged' if group=='all' else f'val_{group}_map']
        if both:
            # Same-model source uses the already completed 9/11/6 aggregate; no new inference or fitting.
            if sa['checkpoint_sha256']==st['checkpoint_sha256']:
                existing=pd.read_csv(ROOT/'reports/ml4h_findings/analyses/dev_lung_decision_scatter_20260906/results/seed42_metrics.csv')
                for group in ['All','Head','Medium','Tail']:
                    q=existing[(existing.loss==loss)&(existing.split=='development')&(existing.group.str.lower()==group.lower())&(existing.metric=='mAP')]
                    if len(q)==1:sr[f'dev_both_{group.lower()}_map']=float(q.iloc[0].value)
            else:
                # Only existing true-score bundles of the two epochs may be read here.
                from sklearn.metrics import average_precision_score
                for which,meta_path in [('all_best',dev_a),('tail_best',dev_t)]:
                    meta=read(meta_path);p=meta_path.with_suffix('.npz');assert sha(p)==meta['bundle_sha256']
                    with np.load(p,allow_pickle=False) as z:
                        vals=np.asarray([average_precision_score(z['labels'][:,i],z['scores'][:,i]) for i in range(26)])
                    sr[f'dev_{which}_all_map']=float(vals.mean())
                    for group,idx in OVERVIEW_9_11_6.items():sr[f'dev_{which}_{group}_map']=float(vals[list(idx)].mean())
        selection.append(sr)
        for budget,rung in state['rungs'].items():
            for ident,tr in rung['trials'].items():
                candidates.append(dict(loss=loss,candidate_id=tr.get('candidate_id'),budget=budget,status=tr.get('status'),
                    metric=tr.get('metric'),chosen=tr.get('candidate_id')==best['candidate_id'],
                    parameters=json.dumps(tr.get('parameters') or next((x.get('parameters',x) for x in state.get('candidates',[]) if x.get('candidate_id',x.get('id'))==tr.get('candidate_id')),{}),sort_keys=True)))
        availability.append(dict(loss=loss,epochs=len(h),class_ap_epochs=int(h.class_ap_complete.sum()),train_loss_callback_records=int(h.callback_train_loss.notna().sum()),
            lr_history_records=int(h.lr_logged.notna().sum()),saved_checkpoints=len(snapshots),train_ap_available=False,
            history_kind='local metrics.jsonl',checkpoint_selection='All-best; Tail retrospective within same winning run'))
        print(f'HISTORY {loss}: {len(h)} epochs; All={int(a.epoch)} Tail={int(t.epoch)}; tail file={st is not None}',flush=True)
    for name,rows in [('training_history',history),('training_class_ap',classrows),('checkpoint_manifest',manifests),
                      ('checkpoint_selection_sensitivity',selection),('history_availability',availability),('hpo_candidates',candidates)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    put(OUT/'winning_run_configs.json',runconfigs)
    put(OUT/'history_audit.json',dict(losses=len(runconfigs),all_class_ap_reaggregation_passed=True,
        primary_best_epoch_matches_logged_all_max=True,tie_source='JsonMetricsCallback._is_better uses >; Lightning ModelCheckpoint.check_monitor_top_k uses torch.gt',
        current_code_sha256={p:sha(ROOT/p) for p in ['callbacks/metrics_json_callback.py','model/cxr_base.py','dataset/cxr_datamodule.py','dataset/transforms.py']},
        no_new_dev_test_inference=True,no_primary_threshold_reuse_for_alternate_checkpoint=True))
    table='| Loss | Epoch records | Class AP epochs | Callback train-loss records | LR history records | Saved checkpoints |\n|---|---:|---:|---:|---:|---:|\n'
    table+='\n'.join(f'| {r["loss"]} | {r["epochs"]} | {r["class_ap_epochs"]} | {r["train_loss_callback_records"]} | {r["lr_history_records"]} | {r["saved_checkpoints"]} |' for r in availability)
    (OUT/'availability.md').write_text('# 학습 이력 가용성\n\n'+table+'\n\n'
        '전체 11개 frozen winning run의 local metrics.jsonl에서 epoch/global step 및 소견별 AP를 확인했다. 9/11/6 곡선은 26개 class AP로 새로 집계했으며 당시 8/10/8 로그는 legacy 열에 구별해 보존했다.\n\n'
        '`callback_train_loss`는 validation-end callback에서 관측된 값이다. training epoch 집계가 뒤에 확정되는 hook 순서 때문에 같은 행의 validation epoch와 정렬된 train loss로 가정하지 않는다. `loss`는 마지막 batch 값이며 서로 다른 objective의 수렴 비교 척도가 아니다. Train AP 이력이 없어 train–val AP gap이나 overfitting을 확인했다고 쓰지 않는다.\n\n'
        'LR은 저장 checkpoint의 optimizer state에서만 직접 확인했으며 없는 epoch LR을 관측값으로 생성하지 않았다. Full initial state_dict는 없고 pinned backbone hash만 확인된다. 과거 모든 augmentation/dropout RNG의 일치는 미검증이다.\n\n'
        'All-best/Tail-best 비교는 동일 winning HPO run의 동일 기록 epoch 집합에서 strict > 갱신을 따른다. 미보존 epoch 모델은 복원하거나 재추론하지 않았다. Tail-best의 validation 이득은 선택 효과이며 test 일반화 증명이 아니다.\n')


if __name__=='__main__':main()
