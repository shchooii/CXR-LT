"""Finite missing-feature queue, idle GPUs 0/2/3 only; existing features reused."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.layer_feature_analysis import MODELS,PRIVATE,PUBLIC
from scripts.linked_visual_analysis import digest,write_json
from scripts.run_nightly_seed42_tests import _gpu_free
from scripts.eval_frozen_predictions import _exclusive_lock

def complete(loss):
    for split in ('development','test'):
        p=PRIVATE/'features'/loss/f'{split}.npz'
        if not p.is_file() or not p.with_suffix('.json').is_file():return False
        m=json.loads(p.with_suffix('.json').read_text());cm=json.loads((PRIVATE/f'{split}_cohort.json').read_text())
        assert m['sha256']==digest(p) and m['cohort_sha256']==cm['cohort_sha256']
        assert m['checkpoint_sha256']==cm['checkpoint_sha256'][loss]
    return True

def main():
    with _exclusive_lock(PRIVATE/'.queue.lock'):
        done=[loss for loss in MODELS if complete(loss)];pending=[loss for loss in MODELS if loss not in done];active={};failed=[]
        while pending or active:
            for gpu,(loss,p,log) in list(active.items()):
                if p.poll() is not None:
                    log.close();del active[gpu]
                    if p.returncode==0 and complete(loss):done.append(loss)
                    else:failed.append(dict(loss=loss,exit_code=p.returncode))
                    print(f'[FINISHED] {loss} exit={p.returncode}',flush=True)
            for gpu in ('0','2','3'):
                if gpu in active or not pending or not _gpu_free(gpu,1024):continue
                loss=pending.pop(0);log=(PRIVATE/f'{loss}_export.log').open('w')
                p=subprocess.Popen([str(ROOT/'.conda/bin/python'),'-u',str(ROOT/'scripts/layer_feature_analysis.py'),
                    'export','--loss',loss,'--gpu',gpu],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
                active[gpu]=(loss,p,log);print(f'[STARTED] {loss} gpu={gpu} pid={p.pid}',flush=True)
            write_json(PUBLIC/'feature_queue_status.json',dict(status='running' if active or pending else ('failed' if failed else 'completed'),
                completed=done,pending=pending,active={g:dict(loss=l,pid=p.pid) for g,(l,p,f) in active.items()},failed=failed))
            if pending or active:time.sleep(5)
        if failed:raise RuntimeError(failed)

if __name__=='__main__':main()
