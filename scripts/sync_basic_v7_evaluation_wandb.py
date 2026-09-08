#!/usr/bin/env python3
"""Backfill verified seed-42 dev/test metrics to the existing W&B project.

No inference is performed. Existing matching remote results are reused. Missing
results use the exact deterministic run identity from eval_checkpoint.sh and
are explicitly marked as a post-hoc metrics upload, not live inference logging.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_basic_v7_dev_test_gpu0 as sequence
from scripts import run_tuned_tests as evaluation

HERE = ROOT / 'save/orchestration/evaluations/basic-v7-wandb-recovery-20260905'
ENTITY = 'hoonwin02-seoul-national-university-ofscience-and-technology'
PROJECT = 'CXR-LT'


def same_value(left, right):
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-8)
    return left == right


def run_id(job):
    return f'evaluation-{job.evaluation_split}-{job.model}-{job.loss}-{job.checkpoint_sha256}'


def matching_metrics(remote, metrics):
    return all(key in remote and same_value(remote[key], value)
               for key, value in metrics.items())


def upload(job, payload):
    import wandb
    identity = run_id(job)
    path = f'{ENTITY}/{PROJECT}/{identity}'
    api = wandb.Api(timeout=45)
    try:
        remote = api.run(path)
    except wandb.errors.CommError as exc:
        if not any(s in str(exc).lower() for s in ('could not find run', 'not found', 'does not exist')):
            raise
        remote = None
    metrics = payload['metrics']
    if remote is not None:
        summary = dict(remote.summary)
        if remote.state == 'running':
            raise RuntimeError(f'Remote run is still active; do not write concurrently: {path}')
        if matching_metrics(summary, metrics):
            return {'status': 'verified_existing', 'url': remote.url}
        conflicts = [key for key, value in metrics.items()
                     if key in summary and not same_value(summary[key], value)]
        if conflicts:
            raise RuntimeError(f'Remote metric conflict in {path}: {conflicts[:8]}')
    env = job.environment(use_wandb=True, wandb_mode='online')
    with wandb.init(
        entity=ENTITY, project=PROJECT, id=identity, resume='allow', mode='online',
        name=env['WANDB_NAME'], group=env['WANDB_RUN_GROUP'],
        job_type=env['WANDB_JOB_TYPE'], dir=str(HERE), save_code=False,
        tags=env['WANDB_TAGS'].split(',') + ['metrics-backfill'],
        notes='Post-hoc upload of locally saved final evaluation metrics. '
              'Inference ran with the logger disabled; this run is not its live trace.',
        config={'model': job.model, 'loss': job.loss, 'seed': job.seed,
                'evaluation_split': job.evaluation_split,
                'checkpoint_sha256': job.checkpoint_sha256,
                'parameters': dict(job.parameters),
                'validation_selection_metric': job.validation_metric,
                'validation_selection_score': job.validation_score,
                'logging_recovery': 'post_hoc_final_metrics',
                'original_evaluation_finished_at': payload.get('finished_at')},
        settings=wandb.Settings(init_timeout=60, quiet=True, disable_git=True),
    ) as run:
        run.log(metrics)
        run.summary.update({'logging_recovery': 'post_hoc_final_metrics',
                            'source_metrics_sha256': evaluation._sha256_file(job.metrics_path),
                            'evaluation_split': job.evaluation_split,
                            'original_evaluation_finished_at': payload.get('finished_at')})
        url = run.url
    # Fetch from the service after finish; a local receipt alone is insufficient.
    for attempt in range(6):
        remote = wandb.Api(timeout=45).run(path)
        if matching_metrics(dict(remote.summary), metrics):
            return {'status': 'uploaded_and_verified', 'url': url}
        time.sleep(5)
    raise RuntimeError(f'Remote summary not yet verified: {path}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--poll-seconds', type=float, default=30)
    args = parser.parse_args(argv)
    if args.poll_seconds <= 0:
        parser.error('--poll-seconds must be positive')
    HERE.mkdir(parents=True, exist_ok=True)
    sources = sequence.frozen_sources(sequence.read_campaign())
    if len(sources) != 11:
        raise RuntimeError('All eleven seed-42 winners must be frozen')
    jobs = []
    for split in ('development', 'test'):
        found, incomplete = evaluation.discover_tuned_jobs(
            sources, evaluation_root=sequence.campaign_runner.EVALUATION_OUTPUT_ROOT,
            evaluation_split=split)
        if incomplete:
            raise RuntimeError(str(incomplete))
        jobs.extend(found)
    assert len(jobs) == 22 and all(job.seed == 42 for job in jobs)
    with evaluation.exclusive_lock(HERE / '.sync.lock'):
        path = HERE / 'state.json'
        state = json.loads(path.read_text()) if path.exists() else {'runs': {}}
        state.update(pid=os.getpid(), entity=ENTITY, project=PROJECT, status='running',
                     inference_run=False, expected_evaluations=22)
        evaluation._atomic_json(path, state)
        while True:
            pending = []
            for job in jobs:
                identity = run_id(job)
                if state['runs'].get(identity, {}).get('status') in {'verified_existing','uploaded_and_verified'}:
                    continue
                payload = evaluation._validated_test_metrics(job)
                if payload is None:
                    pending.append(identity)
                    continue
                try:
                    receipt = upload(job, payload)
                except Exception as exc:
                    receipt = {'status': 'failed', 'error': str(exc)}
                state['runs'][identity] = dict(receipt, loss=job.loss, seed=42,
                    split=job.evaluation_split, updated_at=evaluation._utc_now(),
                    source_metrics_sha256=evaluation._sha256_file(job.metrics_path))
                state['updated_at'] = evaluation._utc_now()
                evaluation._atomic_json(path, state)
                print(json.dumps(state['runs'][identity]), flush=True)
            failed = [key for key, value in state['runs'].items() if value['status']=='failed']
            state.update(status='failed' if failed else ('waiting_for_metrics' if pending else 'completed'),
                         pending_evaluations=pending, updated_at=evaluation._utc_now())
            evaluation._atomic_json(path, state)
            if failed:
                return 1
            if not pending or not args.watch:
                return 0 if not pending else 3
            print(json.dumps({'waiting_for_metrics': pending}), flush=True)
            time.sleep(args.poll_seconds)


if __name__ == '__main__':
    raise SystemExit(main())
