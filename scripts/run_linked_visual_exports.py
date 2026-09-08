"""Finite five-model feature queue; starts only on idle GPUs 0/2/3."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.linked_visual_analysis import MODELS, PRIVATE, PUBLIC, write_json, digest
from scripts.run_nightly_seed42_tests import _gpu_free
from scripts.eval_frozen_predictions import _exclusive_lock


def complete(loss):
    for split in ('development','test'):
        p=PRIVATE/'features'/loss/f'{split}.npz'
        if not p.exists() or not p.with_suffix('.json').exists():return False
        m=json.loads(p.with_suffix('.json').read_text())
        cohort=json.loads((PRIVATE/f'{split}_cohort.json').read_text())
        assert m['sha256']==digest(p) and m['cohort_sha256']==cohort['cohort_sha256']
    return True


def main():
    PRIVATE.mkdir(parents=True,exist_ok=True)
    with _exclusive_lock(PRIVATE/'.feature_queue.lock'):
        pending=[loss for loss in MODELS if not complete(loss)];active={};done=[loss for loss in MODELS if loss not in pending];failed=[]
        while pending or active:
            for gpu,(loss,proc,log) in list(active.items()):
                if proc.poll() is not None:
                    log.close();del active[gpu]
                    if proc.returncode==0 and complete(loss):done.append(loss)
                    else:failed.append(dict(loss=loss,exit_code=proc.returncode))
                    print(f'[FINISHED] {loss}: {proc.returncode}',flush=True)
            for gpu in ('0','2','3'):
                if gpu in active or not pending or not _gpu_free(gpu,1024):continue
                loss=pending.pop(0);log=(PRIVATE/f'{loss}_export.log').open('w')
                command=[str(ROOT/'.conda/bin/python'),'-u',str(ROOT/'scripts/linked_visual_analysis.py'),'export','--loss',loss,'--gpu',gpu]
                proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
                active[gpu]=(loss,proc,log);print(f'[START] {loss} gpu={gpu} pid={proc.pid}',flush=True)
            write_json(PUBLIC/'feature_queue_status.json',dict(status='running' if pending or active else ('failed' if failed else 'completed'),
                completed=done,pending=pending,active={g:{'loss':l,'pid':p.pid} for g,(l,p,f) in active.items()},failed=failed))
            if pending or active:time.sleep(5)
        if failed:raise RuntimeError(failed)


if __name__=='__main__':main()
