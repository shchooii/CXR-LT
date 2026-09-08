#!/usr/bin/env python3
"""Finish frozen seed-42 dev/test on user-authorized GPUs 0, 2, and 3.

GPU 0 waits for the earlier Hill test. GPU 2 runs PGL dev then test.
GPU 3 runs ASL/DR dev then reuses their completed tests. GPU 0 fills Hill
dev and adopts the other completed results. Each lane preserves dev -> test.
After this one-shot phase, resume the existing GPU-0 replica watcher.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_basic_v7_dev_test_gpu0 as sequence
from scripts import run_tuned_tests as evaluation

HERE = ROOT / 'save/orchestration/evaluations/basic-v7-seed42-gpu023-20260905'
LANES = {'2': ('pgl',), '3': ('asl', 'dr'),
         '0': ('hill', 'bce', 'focal', 'cb', 'db', 'apl', 'ral', 'mfm')}


def gpu_idle(gpu):
    output = subprocess.run(
        ['nvidia-smi', '-i', gpu, '--query-gpu=memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True,
    ).stdout
    memory, utilization = map(int, output.strip().split(','))
    return memory < 100 and utilization == 0


def run_lane(gpu, sources):
    lane_dir = HERE / f'gpu{gpu}'
    lane_dir.mkdir(parents=True, exist_ok=True)
    def report(status, **fields):
        evaluation._atomic_json(lane_dir / 'lane.json',
            {'gpu': gpu, 'status': status, 'updated_at': evaluation._utc_now(), **fields})
        print(json.dumps({'gpu': gpu, 'status': status, **fields}), flush=True)
    while (gpu == '0' and sequence.previous_queue_active()) or not gpu_idle(gpu):
        report('waiting_for_gpu')
        time.sleep(15)
    for split in ('development', 'test'):
        report('evaluating', split=split, losses=list(LANES[gpu]))
        code = evaluation.main([
            *map(str, sources), '--gpus', gpu, '--state-dir', str(lane_dir / split),
            '--evaluation-root', str(sequence.campaign_runner.EVALUATION_OUTPUT_ROOT),
            '--evaluation-split', split,
            '--wandb', '--wandb-mode', 'online',
        ])
        if code:
            report('failed', split=split, exit_code=code)
            raise RuntimeError(f'GPU {gpu} {split} returned {code}')
    report('completed', losses=list(LANES[gpu]))


def main():
    if sequence.WANDB_APPROVAL_HOLD.exists():
        raise RuntimeError('W&B upload approval is pending; do not launch online evaluation')
    campaign = sequence.read_campaign()
    winners = campaign['frozen_winners']
    flattened = [loss for losses in LANES.values() for loss in losses]
    assert len(flattened) == len(set(flattened)) == 11
    assert set(flattened) == set(winners) == set(sequence.campaign_runner.LOSSES)
    sources = {gpu: [Path(winners[loss]['source_state']) for loss in losses]
               for gpu, losses in LANES.items()}
    evaluation.ALLOWED_EVALUATION_GPUS = frozenset(LANES)
    HERE.mkdir(parents=True, exist_ok=True)
    progress = {'pid': os.getpid(), 'started_at': evaluation._utc_now(),
                'seed': 42, 'gpus': list(LANES), 'lanes': LANES,
                'source_states': {gpu: list(map(str, paths)) for gpu, paths in sources.items()},
                'order_per_lane': ['development', 'test'], 'status': 'running'}
    with ExitStack() as stack:
        stack.enter_context(evaluation.exclusive_lock(HERE / '.runner.lock'))
        for legacy_root in sequence.campaign_runner.EVALUATION_ROOTS.values():
            stack.enter_context(evaluation.exclusive_lock(legacy_root / '.runner.lock'))
        evaluation._atomic_json(HERE / 'sequence.json', progress)
        try:
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = [executor.submit(run_lane, gpu, paths) for gpu, paths in sources.items()]
                # Await every lane even if another fails, retaining its running work.
                errors = []
                for future in futures:
                    try:
                        future.result()
                    except Exception as exc:
                        errors.append(str(exc))
            if errors:
                raise RuntimeError('; '.join(errors))
            progress.update(status='completed', finished_at=evaluation._utc_now())
        except Exception as exc:
            progress.update(status='failed', error=str(exc), finished_at=evaluation._utc_now())
            evaluation._atomic_json(HERE / 'sequence.json', progress)
            raise
        evaluation._atomic_json(HERE / 'sequence.json', progress)
    # Locks are released before the unchanged replica watcher resumes.
    with (sequence.DEFAULT_STATE / 'runner.log').open('a') as log:
        process = subprocess.Popen(
            [str(ROOT / '.conda/bin/python'), '-u', str(Path(sequence.__file__))],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    progress['resumed_replica_watcher_pid'] = process.pid
    evaluation._atomic_json(HERE / 'sequence.json', progress)


if __name__ == '__main__':
    main()
