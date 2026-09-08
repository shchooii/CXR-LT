#!/usr/bin/env python3
"""Complete all eleven batch-20 exports on the next idle GPU, adopting live work."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.eval_frozen_predictions import _atomic_json, _exclusive_lock, _sha256_file
from scripts.run_nightly_seed42_tests import _gpu_free
from scripts import run_basic_v7_completion as campaign, run_tuned_tests as evaluation

STATE=ROOT/'save/orchestration/analysis/seed42-thresholds-batch20'
PYTHON=ROOT/'.conda/bin/python'
GPUS=('0','2','3')
LOSSES=tuple(campaign.LOSSES)
PRIORITY=ROOT/'save/orchestration/evaluations/seed42_analysis_priority.json'
KST=ZoneInfo('Asia/Seoul')


def owns_live_export(pid,loss,gpu):
    try:
        proc=Path(f'/proc/{pid}')
        if proc.joinpath('stat').read_text().split(') ',1)[1].split()[0]=='Z':return False
        args=proc.joinpath('cmdline').read_bytes().decode().split('\x00')
        return (any(Path(arg).name=='export_analysis_predictions.py' for arg in args if arg)
                and args[args.index('--loss')+1]==loss and args[args.index('--gpu')+1]==gpu)
    except (OSError,ValueError,IndexError):
        return False


def pending_losses(completed,active,failed):
    assigned={row['loss'] for row in active.values()}
    return [loss for loss in LOSSES if loss not in completed and loss not in assigned and failed.get(loss,0)<2]


def verified_complete(job):
    directory=ROOT/'save/analysis_predictions/basic'/job.loss/'seed_42'/f'checkpoint_{job.checkpoint_sha256}'/'batch_20'
    for split in ('internal_validation','development','test'):
        manifest_path=directory/f'{split}.json'
        if not manifest_path.exists():return False
        manifest=json.loads(manifest_path.read_text())
        assert manifest['status']=='completed' and manifest['evaluation_batch_size']==20
        assert manifest['split']==split and manifest['checkpoint_sha256']==job.checkpoint_sha256
        assert manifest['bundle_sha256']==_sha256_file(directory/f'{split}.npz')
        if split!='internal_validation':
            split_job=evaluation.discover_tuned_job(job.source_state,
                evaluation_root=campaign.EVALUATION_OUTPUT_ROOT,evaluation_split=split)
            if evaluation._validated_test_metrics(split_job) is None:return False
    return True


def run():
    STATE.mkdir(parents=True,exist_ok=True)
    with _exclusive_lock(STATE/'.parallel_exports.lock'):
        previous=json.loads((STATE/'parallel_exports.json').read_text()) if (STATE/'parallel_exports.json').exists() else {}
        frozen=json.loads(campaign.CAMPAIGN_STATE.read_text())['frozen_winners']
        jobs={loss:evaluation.discover_tuned_job(Path(frozen[loss]['source_state']),
              evaluation_root=campaign.EVALUATION_OUTPUT_ROOT,evaluation_split='test') for loss in LOSSES}
        assert all(job.evaluation_batch_size==20 for job in jobs.values())
        active={gpu:row for gpu,row in previous.get('active',{}).items()
                if gpu in GPUS and row['loss'] in LOSSES and owns_live_export(row['pid'],row['loss'],gpu)}
        completed=set()
        for loss,job in jobs.items():
            if loss not in {row['loss'] for row in active.values()} and verified_complete(job):completed.add(loss)
        processes={};logs={};failed={};errors=[]
        for gpu,row in active.items():print(f'[ADOPTED] {row["loss"]} gpu={gpu} pid={row["pid"]}',flush=True)
        while len(completed)<len(LOSSES):
            for gpu,row in list(active.items()):
                proc=processes.get(gpu)
                alive=proc.poll() is None if proc is not None else owns_live_export(row['pid'],row['loss'],gpu)
                if alive:continue
                loss=row['loss']
                try:
                    success=verified_complete(jobs[loss])
                except Exception as exc:
                    success=False;errors.append({'loss':loss,'error':str(exc)})
                if success:completed.add(loss)
                else:failed[loss]=failed.get(loss,0)+1
                if gpu in logs:logs.pop(gpu).close()
                processes.pop(gpu,None);del active[gpu]
                print(f'[FINISHED] {loss} verified={success} completed={len(completed)}/11',flush=True)
            # Reserve the GPU pool for this finite eleven-model priority task.
            _atomic_json(PRIORITY,dict(status='running',pid=os.getpid(),updated_at=dt.datetime.now(KST).isoformat(),
                active=active,completed=sorted(completed),target=11,gpus=list(GPUS),
                reason='User requested completion of all eleven seed-42 models first'))
            for gpu in GPUS:
                pending=pending_losses(completed,active,failed)
                if gpu in active or not pending or not _gpu_free(gpu,1024):continue
                loss=pending[0]
                log=(STATE/f'{loss}_export_gpu{gpu}.log').open('a')
                command=[str(PYTHON),'-u',str(ROOT/'scripts/export_analysis_predictions.py'),'--loss',loss,'--gpu',gpu]
                proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                active[gpu]={'loss':loss,'pid':proc.pid};processes[gpu]=proc;logs[gpu]=log
                print(f'[STARTED] {loss} gpu={gpu} pid={proc.pid}',flush=True)
            pending=pending_losses(completed,active,failed)
            status='completed' if len(completed)==11 else 'failed' if not pending and not active else 'running'
            state=dict(updated_at=dt.datetime.now(KST).isoformat(),pid=os.getpid(),status=status,
                scheduling='next idle GPU; no clock cutoff',gpus=list(GPUS),active=active,pending=pending,
                completed=sorted(completed),completed_models=len(completed),target_models=11,
                failed_attempts=failed,errors=errors,evaluation_batch_size=20,seed=42,wandb_mode='online',
                nightly_seed_43_44='enabled; waits for this finite priority task then uses idle GPUs in its existing window')
            _atomic_json(STATE/'parallel_exports.json',state)
            if status!='running':
                _atomic_json(PRIORITY,dict(status=status,pid=os.getpid(),updated_at=state['updated_at'],active={},
                    completed=sorted(completed),target=11))
                return int(status!='completed')
            time.sleep(15)
        _atomic_json(PRIORITY,dict(status='completed',pid=os.getpid(),active={},completed=sorted(completed),target=11))
        return 0


if __name__=='__main__':raise SystemExit(run())
