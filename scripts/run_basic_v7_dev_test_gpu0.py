#!/usr/bin/env python3
"""User-authorized GPU-0-only dev -> test queue for frozen Basic v7 fits.

The eleven seed-42 winners run first. Completed seed-43/44 replicas are
subsequently adopted in waves, each with development before test. Existing
metrics are validated and reused by run_tuned_tests. No training is started.
Legacy automatic evaluation locks are held while this queue owns evaluation;
the independent training orchestrator and its training children keep running.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_basic_v7_completion as campaign_runner
from scripts import run_tuned_tests as evaluation

DEFAULT_STATE = ROOT / 'save/orchestration/evaluations/basic-v7-dev-test-gpu0-20260905'
PREVIOUS_STATE = ROOT / 'save/orchestration/evaluations/basic-v7-test-gpu0-20260905'
WANDB_APPROVAL_HOLD = ROOT / 'save/orchestration/evaluations/wandb_upload_approval_pending.json'
NIGHTLY_REPLICA_POLICY = ROOT / 'save/orchestration/evaluations/replica_nightly_policy.json'


def read_campaign():
    return json.loads(campaign_runner.CAMPAIGN_STATE.read_text())


def frozen_sources(campaign):
    winners = campaign.get('frozen_winners', {})
    if set(winners) != set(campaign_runner.LOSSES):
        return []
    return [Path(winners[loss]['source_state']) for loss in campaign_runner.LOSSES]


def ready_sources(campaign):
    sources = frozen_sources(campaign)
    if sources:
        sources += campaign_runner._completed_replica_states(campaign)
    return sources


def gpu_zero_idle():
    result = subprocess.run(
        ['nvidia-smi', '-i', '0', '--query-gpu=memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], check=True, text=True,
        capture_output=True,
    )
    memory, utilization = [int(x.strip()) for x in result.stdout.strip().split(',')]
    return memory < 100 and utilization == 0


def previous_queue_active():
    path = PREVIOUS_STATE / 'process.json'
    if not path.exists():
        return False
    pid = int(json.loads(path.read_text())['pid'])
    try:
        args = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        return False
    return str(PREVIOUS_STATE / 'run_gpu0.py').encode() in args


def run_wave(sources, state_dir):
    """Do not open test when development failed; never retry a failure silently."""
    for split in ('development', 'test'):
        status = evaluation.main([
            *map(str, sources), '--gpus', '0',
            '--state-dir', str(state_dir / split),
            '--evaluation-root', str(campaign_runner.EVALUATION_OUTPUT_ROOT),
            '--evaluation-split', split,
            '--wandb', '--wandb-mode', 'online',
        ])
        if status:
            raise RuntimeError(f'{split} evaluation returned {status}; inspect split logs')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir', type=Path, default=DEFAULT_STATE)
    parser.add_argument('--poll-seconds', type=float, default=60)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if NIGHTLY_REPLICA_POLICY.exists() and not args.dry_run:
        print('[DELEGATED] seed 43/44 evaluation belongs to the idle-GPU 2/3 nightly worker', flush=True)
        return 0
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    evaluation.ALLOWED_EVALUATION_GPUS = frozenset({'0'})
    if args.dry_run:
        sources = ready_sources(read_campaign())
        if not sources:
            print('WAIT: not all eleven loss winners are frozen')
            return 3
        for split in ('development', 'test'):
            jobs, incomplete = evaluation.discover_tuned_jobs(
                sources, evaluation_root=campaign_runner.EVALUATION_OUTPUT_ROOT,
                evaluation_split=split,
            )
            if incomplete:
                raise RuntimeError(str(incomplete))
            reused = sum(evaluation._validated_test_metrics(job) is not None for job in jobs)
            print(json.dumps({'split': split, 'gpu': '0', 'frozen_fits': len(jobs),
                              'reuse_completed': reused, 'pending': len(jobs)-reused,
                              'seeds': sorted({job.seed for job in jobs})}))
        return 0
    args.state_dir.mkdir(parents=True, exist_ok=True)
    progress = {'pid': os.getpid(), 'gpu': '0', 'started_at': evaluation._utc_now(),
                'order': ['development', 'test'], 'target_fits': 33,
                'training_launched': False, 'visualizations': 'awaiting review and prediction export'}
    def report(status, **fields):
        progress.update(status=status, updated_at=evaluation._utc_now(), **fields)
        evaluation._atomic_json(args.state_dir / 'sequence.json', progress)
        print(json.dumps({'status': status, **fields}), flush=True)
    with ExitStack() as stack:
        stack.enter_context(evaluation.exclusive_lock(args.state_dir / '.sequence.lock'))
        # These exact locks exclude the older overnight GPU-2/3 evaluators.
        # We use separate state directories, but share validated metric outputs.
        for legacy_root in campaign_runner.EVALUATION_ROOTS.values():
            legacy_root.mkdir(parents=True, exist_ok=True)
            stack.enter_context(evaluation.exclusive_lock(legacy_root / '.runner.lock'))
        done = set()
        frozen_identity = None
        try:
            while True:
                if WANDB_APPROVAL_HOLD.exists():
                    report('waiting_for_wandb_upload_approval')
                    time.sleep(args.poll_seconds)
                    continue
                campaign = read_campaign()
                sources = ready_sources(campaign)
                if not sources:
                    report('waiting_for_all_frozen_winners')
                    time.sleep(args.poll_seconds)
                    continue
                identity = json.dumps(campaign['frozen_winners'], sort_keys=True)
                if frozen_identity is not None and identity != frozen_identity:
                    raise RuntimeError('frozen winner configuration changed during evaluation')
                frozen_identity = identity
                pending = [path for path in sources if str(path) not in done]
                if pending:
                    if previous_queue_active() or not gpu_zero_idle():
                        report('waiting_for_gpu0', ready_fits=len(sources), completed_fits=len(done))
                        time.sleep(args.poll_seconds)
                        continue
                    evaluation._atomic_json(args.state_dir / 'frozen_winners.json', campaign['frozen_winners'])
                    report('evaluating_dev_then_test', source_states=list(map(str, pending)))
                    run_wave(pending, args.state_dir)
                    done.update(map(str, pending))
                    report('wave_completed', completed_fits=len(done))
                if len(done) == 33:
                    report('completed', completed_fits=33)
                    return 0
                report('waiting_for_replica_training', completed_fits=len(done), ready_fits=len(sources))
                time.sleep(args.poll_seconds)
        except Exception as exc:
            report('failed', error=str(exc))
            raise


if __name__ == '__main__':
    raise SystemExit(main())
