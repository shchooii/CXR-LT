#!/usr/bin/env python3
"""Audit frozen prediction bundles and prepare threshold/error review artifacts.

Fitting uses internal validation only. Checkpoint per-class thresholds remain
the historical reference; a fresh per-class fit is recorded as a sensitivity
check, never silently substituted. Image identifiers remain under save/.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.threshold_analysis import GROUPS, fit_policies, f1_metrics, validate
from scripts.eval_frozen_predictions import _atomic_json, _sha256_file, _exclusive_lock
from scripts import run_basic_v7_completion as campaign
from scripts import run_tuned_tests as evaluation

PUBLIC = ROOT / 'reports/ml4h_findings/visualizations/01_threshold/six_policies'
PRIVATE = ROOT / 'save/analysis_reports/seed42-thresholds'
SPLITS = ('internal_validation', 'development', 'test')
POLICIES = ('fixed_0p5', 'global_micro', 'global_macro', 'group_micro', 'group_macro', 'per_class')


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load_bundle(path, job, split):
    manifest = json.loads(path.with_suffix('.json').read_text())
    assert manifest['status'] == 'completed'
    assert manifest['split'] == split and manifest['seed'] == 42
    assert manifest['loss'] == job.loss and manifest['checkpoint_sha256'] == job.checkpoint_sha256
    assert manifest['evaluation_batch_size'] == job.evaluation_batch_size == 20
    assert manifest['bundle_sha256'] == _sha256_file(path)
    with np.load(path, allow_pickle=False) as source:
        bundle = {key: source[key] for key in source.files}
    validate(bundle['labels'], bundle['scores'])
    assert bundle['labels'].shape == (manifest['samples'], len(manifest['classes']))
    assert bundle['class_names'].tolist() == manifest['classes']
    assert len(np.unique(bundle['dicom_id'])) == len(bundle['labels'])
    assert all(len(bundle[key]) == len(bundle['labels']) for key in ('dicom_id', 'subject_id', 'image_path'))
    return bundle, manifest


def error_changes(labels, reference, compared):
    y = np.asarray(labels, dtype=bool)
    return {'fn_recovered': y & ~reference & compared,
            'tp_lost': y & reference & ~compared,
            'fp_added': ~y & ~reference & compared,
            'fp_removed': ~y & reference & ~compared,
            'fn_persistent': y & ~reference & ~compared}


def candidate_rows(bundle, ref_scores, scores, ref_thresholds, thresholds,
                   reference, compared, split, policy, limit=8):
    """Return counts plus deterministic review candidates; no final case selection."""
    masks = error_changes(bundle['labels'], ref_scores >= ref_thresholds, scores >= thresholds)
    counts, candidates = [], []
    class_groups = {c: group for group, ids in GROUPS.items() for c in ids}
    # Hash ordering avoids ranking by model confidence or manually selected IDs.
    order = np.argsort(np.array([hashlib.sha256(str(i).encode()).hexdigest()
                                for i in bundle['dicom_id']]))
    for c, name in enumerate(bundle['class_names']):
        if class_groups[c] not in ('head', 'tail'):
            continue
        for event, mask in masks.items():
            common = dict(split=split, policy=policy, reference=reference, compared=compared,
                          group=class_groups[c], finding=str(name), event=event)
            counts.append(dict(common, image_count=int(mask[:, c].sum()),
                               positive_support=int(bundle['labels'][:, c].sum())))
            eligible = order[mask[order, c]][:limit]
            for i in eligible:
                candidates.append(dict(common, dicom_id=str(bundle['dicom_id'][i]),
                    subject_id=int(bundle['subject_id'][i]), image_path=str(bundle['image_path'][i]),
                    all_positive_labels='|'.join(bundle['class_names'][bundle['labels'][i].astype(bool)]),
                    reference_score=float(ref_scores[i, c]), compared_score=float(scores[i, c]),
                    reference_threshold=float(ref_thresholds[c]), compared_threshold=float(thresholds[c]),
                    target=int(bundle['labels'][i, c]), final_case_selected=False))
    return counts, candidates


def metric_rows(bundle, policies, loss, split):
    rows = []
    for policy, thresholds in policies.items():
        for group, metrics in f1_metrics(bundle['labels'], bundle['scores'], thresholds).items():
            for metric, value in metrics.items():
                if metric not in ('macro_f1', 'micro_f1'):
                    continue
                rows.append(dict(loss=loss, seed=42, split=split, group=group, policy=policy,
                                 metric=metric, value=value,
                                 threshold_source='fixed' if policy == 'fixed_0p5' else
                                 'checkpoint_internal_validation' if policy == 'per_class' else
                                 'exported_internal_validation'))
    return rows


def compare_existing(bundle, policies, job):
    payload = evaluation._validated_test_metrics(job)
    if payload is None:
        raise ValueError(f'Missing validated original metrics: {job.metrics_path}')
    rows = []
    for policy, suffix in (('fixed_0p5', '0p5'), ('per_class', 'valopt')):
        actual = f1_metrics(bundle['labels'], bundle['scores'], policies[policy])
        for group, metrics in actual.items():
            prefix = 'test_' if group == 'all' else f'test_{group}_'
            for average in ('macro', 'micro'):
                key = f'{prefix}f1_{average}_{suffix}'
                value = metrics[average + '_f1']
                original = float(payload['metrics'][key])
                rows.append(dict(policy=policy, metric_key=key, original=original,
                                 exported=value, abs_difference=abs(value-original)))
    return dict(metrics_path=str(job.metrics_path),
                metrics_sha256=_sha256_file(job.metrics_path), comparisons=rows,
                max_abs_difference=max(row['abs_difference'] for row in rows),
                passed=all(row['abs_difference'] <= 1e-5 for row in rows), tolerance=1e-5)


def run_once(make_plots=False):
    frozen = json.loads(campaign.CAMPAIGN_STATE.read_text())['frozen_winners']
    grid = torch.linspace(.05, .95, 19, dtype=torch.float32).numpy()
    metrics, threshold_rows, curve_rows, counts, sources, warnings = [], [], [], [], [], []
    ready = {}
    for loss in campaign.LOSSES:
        job = evaluation.discover_tuned_job(Path(frozen[loss]['source_state']),
            evaluation_root=campaign.EVALUATION_OUTPUT_ROOT, evaluation_split='test')
        directory = ROOT / 'save/analysis_predictions/basic' / loss / 'seed_42' / f'checkpoint_{job.checkpoint_sha256}' / 'batch_20'
        if not (directory / 'internal_validation.json').exists():
            continue
        val, val_manifest = load_bundle(directory / 'internal_validation.npz', job, 'internal_validation')
        policies, curves = fit_policies(val['labels'], val['scores'], grid)
        refitted = policies['per_class'].copy()
        policies['per_class'] = val['checkpoint_thresholds'].astype(np.float32).copy()
        differences = ~np.isclose(refitted, policies['per_class'], rtol=0, atol=1e-6)
        audit = dict(loss=loss, checkpoint_sha256=job.checkpoint_sha256,
                     validation_bundle_sha256=val_manifest['bundle_sha256'],
                     classes=val['class_names'].tolist(), threshold_grid=grid.tolist(),
                     thresholds={k: v.tolist() for k, v in policies.items()},
                     refitted_per_class=refitted.tolist(),
                     refit_changed_classes=val['class_names'][differences].tolist(),
                     per_class_reference='checkpoint thresholds, retained pending sensitivity review',
                     original_evaluation_checks={})
        if differences.any():
            warnings.append(f'{loss}: per-class refit differs for {audit["refit_changed_classes"]}; checkpoint reference retained')
        for policy, thresholds in policies.items():
            for c, value in enumerate(thresholds):
                threshold_rows.append(dict(loss=loss, policy=policy, finding=str(val['class_names'][c]),
                                           threshold=float(value)))
        for group, group_curves in curves.items():
            for metric, values in group_curves.items():
                for threshold, value in zip(grid, values):
                    curve_rows.append(dict(loss=loss, group=group, metric=metric,
                                           threshold=float(threshold), value=float(value)))
        seen_subjects = set(val['subject_id'])
        for split in ('development', 'test'):
            if not (directory / f'{split}.json').exists():
                continue
            split_job = evaluation.discover_tuned_job(Path(frozen[loss]['source_state']),
                evaluation_root=campaign.EVALUATION_OUTPUT_ROOT, evaluation_split=split)
            if not split_job.metrics_path.exists():
                continue
            bundle, manifest = load_bundle(directory / f'{split}.npz', split_job, split)
            assert bundle['class_names'].tolist() == val['class_names'].tolist()
            np.testing.assert_array_equal(bundle['checkpoint_thresholds'], val['checkpoint_thresholds'])
            assert not seen_subjects.intersection(bundle['subject_id'])
            seen_subjects.update(bundle['subject_id'])
            check = compare_existing(bundle, policies, split_job)
            audit['original_evaluation_checks'][split] = check
            if not check['passed']:
                warnings.append(f'{loss}/{split}: original metric mismatch; withheld from comparison plots')
                continue
            metrics.extend(metric_rows(bundle, policies, loss, split))
            audit.setdefault('refit_sensitivity', {})[split] = {
                'checkpoint': f1_metrics(bundle['labels'], bundle['scores'], policies['per_class']),
                'refitted': f1_metrics(bundle['labels'], bundle['scores'], refitted)}
            candidates = []
            for policy in POLICIES[1:]:
                total, example = candidate_rows(bundle, bundle['scores'], bundle['scores'],
                    policies['fixed_0p5'], policies[policy], f'{loss}:fixed_0p5', f'{loss}:{policy}', split, policy)
                counts.extend(total); candidates.extend(example)
            write_csv(PRIVATE / loss / f'{split}_threshold_candidates.csv', candidates)
            ready[(loss, split)] = (directory / f'{split}.npz', policies)
            sources.append(dict(loss=loss, split=split, bundle_sha256=manifest['bundle_sha256'],
                                checkpoint_sha256=job.checkpoint_sha256, original_metrics_match=True))
        _atomic_json(PUBLIC / loss / 'audit.json', audit)
    # Cross-loss comparisons use identical images/labels, never row-number assumptions.
    for (loss, split), (path, policies) in ready.items():
        if loss == 'bce' or ('bce', split) not in ready:
            continue
        base_path, base_policies = ready[('bce', split)]
        with np.load(base_path, allow_pickle=False) as z:
            base = {key: z[key] for key in z.files}
        with np.load(path, allow_pickle=False) as z:
            other = {key: z[key] for key in z.files}
        for key in ('dicom_id', 'subject_id', 'labels', 'class_names'):
            np.testing.assert_array_equal(base[key], other[key])
        examples = []
        for policy in POLICIES:
            total, example = candidate_rows(other, base['scores'], other['scores'],
                base_policies[policy], policies[policy], 'bce', loss, split, policy)
            counts.extend(total); examples.extend(example)
        write_csv(PRIVATE / loss / f'{split}_versus_bce_candidates.csv', examples)
    write_csv(PUBLIC / 'metrics.csv', metrics)
    write_csv(PUBLIC / 'thresholds.csv', threshold_rows)
    write_csv(PUBLIC / 'validation_curves.csv', curve_rows)
    write_csv(PUBLIC / 'error_counts.csv', counts)
    status = dict(updated_at=evaluation._utc_now(), fitted_losses=sorted({r['loss'] for r in threshold_rows}),
                  evaluated_sources=sources, expected_evaluations=22, completed_evaluations=len(sources),
                  status='completed' if len(sources) == 22 else 'waiting_for_exports', warnings=warnings,
                  threshold_fit_split='internal_validation', policies=list(POLICIES),
                  final_figure_or_cases_selected=False, candidate_ids_local_only=True)
    if make_plots:
        from scripts.plot_threshold_review import render
        render(PUBLIC, metrics, curve_rows)
    _atomic_json(PUBLIC / 'status.json', status)
    print(json.dumps({k: status[k] for k in ('status', 'fitted_losses', 'completed_evaluations', 'warnings')}), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plots', action='store_true')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with _exclusive_lock(PUBLIC / '.analysis.lock'):
        previous = None
        while True:
            files = list((ROOT / 'save/analysis_predictions/basic').glob('*/seed_42/checkpoint_*/batch_20/*.json'))
            files += list((ROOT / 'save/evaluations/basic').glob('*/*/checkpoint_*/batch_20/test_metrics.json'))
            signature = [(str(p), p.stat().st_mtime_ns) for p in sorted(files)]
            if signature != previous:
                status = run_once(args.plots)
                previous = signature
                if status['status'] == 'completed':
                    break
            if not args.watch:
                break
            time.sleep(60)


if __name__ == '__main__':
    main()
