#!/usr/bin/env python3
"""Aggregate frozen CXR-LT tests with a paired subject-cluster bootstrap.

The metric estimand remains image-level (matching the challenge evaluation),
while the resampling unit is ``subject_id``.  All images from a sampled patient
are therefore retained together, and a repeatedly sampled patient contributes
the corresponding integer weight.  The same bootstrap draw is used for every
model, which yields paired confidence intervals for model/loss deltas.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
MODELS = ("basic", "comic-s")
LOSSES = ("bce", "apl", "ral")
SHOT_GROUPS = {
    "head": np.asarray((0, 2, 4, 12, 14, 16, 20, 24)),
    "medium": np.asarray((1, 3, 5, 6, 8, 9, 10, 13, 15, 22)),
    "tail": np.asarray((7, 11, 17, 18, 19, 21, 23, 25)),
}
BOOTSTRAP_METRICS = (
    "map_overall", "map_head", "map_medium", "map_tail", "map_shot_average",
    "macro_f1_0p5_overall", "macro_f1_0p5_head",
    "macro_f1_0p5_medium", "macro_f1_0p5_tail",
    "macro_f1_valopt_overall", "macro_f1_valopt_head",
    "macro_f1_valopt_medium", "macro_f1_valopt_tail",
)


def _strict_finite_mean(values: np.ndarray) -> float:
    """Keep the predeclared class set; never silently drop undefined classes."""

    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        return math.nan
    return float(values.mean())


class AggregationError(RuntimeError):
    """Prediction provenance or the paired-analysis contract is invalid."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_name = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_text(path, json.dumps(
        payload, indent=2, sort_keys=True, allow_nan=False
    ) + "\n")


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.",
            suffix=".tmp", delete=False,
        ) as stream:
            temporary_name = stream.name
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AggregationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AggregationError(f"JSON root must be an object: {path}")
    return value


class PredictionRun:
    def __init__(
        self,
        *,
        model: str,
        loss: str,
        seed: int,
        manifest_path: Path,
        manifest: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
    ):
        self.model = model
        self.loss = loss
        self.seed = seed
        self.manifest_path = manifest_path
        self.manifest = dict(manifest)
        self.dicom_id = np.asarray(arrays["dicom_id"])
        self.subject_id = np.asarray(arrays["subject_id"])
        self.labels = np.asarray(arrays["labels"], dtype=np.uint8)
        self.scores = np.asarray(arrays["scores"], dtype=np.float32)
        self.class_names = np.asarray(arrays["class_names"])
        self.thresholds = np.asarray(arrays["thresholds"], dtype=np.float64)

    @property
    def label(self) -> str:
        return f"{self.model}/{self.loss}/s{self.seed}"

    @property
    def pair_label(self) -> str:
        return f"{self.model}/{self.loss}"


def load_prediction_run(
    manifest_path: Path, *, model: str, loss: str, seed: int,
) -> PredictionRun:
    manifest_path = manifest_path.expanduser().resolve()
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != 1 or manifest.get("status") != "completed":
        raise AggregationError(f"prediction manifest is incomplete: {manifest_path}")
    if manifest.get("model") != model or manifest.get("loss") != loss:
        raise AggregationError(f"prediction manifest identity differs: {manifest_path}")
    raw_bundle = manifest.get("predictions_path")
    raw_sha = manifest.get("predictions_sha256")
    if not isinstance(raw_bundle, str) or not isinstance(raw_sha, str):
        raise AggregationError(f"prediction manifest has no bundle hash: {manifest_path}")
    bundle_path = Path(raw_bundle).expanduser().resolve()
    if not bundle_path.is_file() or _sha256_file(bundle_path) != raw_sha:
        raise AggregationError(f"prediction bundle changed: {bundle_path}")
    with np.load(bundle_path, allow_pickle=False) as payload:
        required = {
            "dicom_id", "subject_id", "labels", "scores", "class_names",
            "thresholds", "test_loss",
        }
        if set(payload.files) != required:
            raise AggregationError(f"prediction bundle fields differ: {bundle_path}")
        arrays = {name: payload[name] for name in required if name != "test_loss"}
    run = PredictionRun(
        model=model, loss=loss, seed=seed, manifest_path=manifest_path,
        manifest=manifest, arrays=arrays,
    )
    count = len(run.dicom_id)
    if run.labels.shape != (count, 26) or run.scores.shape != (count, 26):
        raise AggregationError(f"prediction matrix shape differs: {bundle_path}")
    if run.subject_id.shape != (count,) or run.class_names.shape != (26,):
        raise AggregationError(f"prediction metadata shape differs: {bundle_path}")
    if run.thresholds.shape != (26,):
        raise AggregationError(f"threshold shape differs: {bundle_path}")
    if count != manifest.get("sample_count"):
        raise AggregationError(f"manifest sample count differs: {manifest_path}")
    if len(np.unique(run.subject_id)) != manifest.get("subject_count"):
        raise AggregationError(f"manifest subject count differs: {manifest_path}")
    if len(np.unique(run.dicom_id)) != count:
        raise AggregationError(f"dicom_id values are not unique: {bundle_path}")
    if not np.isin(run.labels, (0, 1)).all():
        raise AggregationError(f"labels are not binary: {bundle_path}")
    if not np.isfinite(run.scores).all() or np.any((run.scores < 0) | (run.scores > 1)):
        raise AggregationError(f"scores are not finite probabilities: {bundle_path}")
    return run


def runs_from_evaluation_state(path: Path) -> list[PredictionRun]:
    path = path.expanduser().resolve()
    state = _read_json(path)
    records = state.get("runs")
    if not isinstance(records, dict):
        raise AggregationError(f"evaluation state has no runs mapping: {path}")
    discovered: dict[tuple[str, str, int], PredictionRun] = {}
    seeds: set[int] = set()
    for record in records.values():
        if not isinstance(record, dict) or record.get("status") != "completed":
            continue
        model, loss, seed = record.get("model"), record.get("loss"), record.get("seed")
        if model not in MODELS or loss not in LOSSES:
            continue
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise AggregationError("completed evaluation record has an invalid seed")
        raw_metrics = record.get("metrics_path")
        if not isinstance(raw_metrics, str):
            raise AggregationError("completed evaluation record has no metrics_path")
        metrics_path = Path(raw_metrics).expanduser().resolve()
        metrics = _read_json(metrics_path)
        raw_manifest = metrics.get("prediction_manifest")
        manifest_sha = metrics.get("prediction_manifest_sha256")
        if not isinstance(raw_manifest, str) or not isinstance(manifest_sha, str):
            raise AggregationError(
                f"test metrics lack prediction provenance: {metrics_path}"
            )
        manifest_path = Path(raw_manifest).expanduser().resolve()
        if not manifest_path.is_file() or _sha256_file(manifest_path) != manifest_sha:
            raise AggregationError(f"prediction manifest changed: {manifest_path}")
        key = (model, loss, seed)
        if key in discovered:
            raise AggregationError(f"multiple completed evaluations for {model}/{loss}")
        discovered[key] = load_prediction_run(
            manifest_path, model=model, loss=loss, seed=seed
        )
        seeds.add(seed)
    if len(seeds) != 3:
        raise AggregationError(
            f"final evaluation requires exactly three common seeds, got {sorted(seeds)}"
        )
    expected = {
        (model, loss, seed)
        for model in MODELS for loss in LOSSES for seed in seeds
    }
    if set(discovered) != expected:
        missing = sorted(expected - set(discovered))
        extra = sorted(set(discovered) - expected)
        raise AggregationError(
            "final evaluation must be exactly 2x3x3; "
            f"missing={missing}, extra={extra}"
        )
    return [
        discovered[(model, loss, seed)]
        for model in MODELS for loss in LOSSES for seed in sorted(seeds)
    ]


def align_and_validate_runs(runs: Sequence[PredictionRun]) -> None:
    if len(runs) != 18:
        raise AggregationError("paired analysis requires eighteen prediction bundles")
    first = runs[0]
    for run in runs[1:]:
        if not np.array_equal(run.dicom_id, first.dicom_id):
            raise AggregationError(f"dicom_id/order differs for {run.label}")
        if not np.array_equal(run.subject_id, first.subject_id):
            raise AggregationError(f"subject_id differs for {run.label}")
        if not np.array_equal(run.labels, first.labels):
            raise AggregationError(f"test labels differ for {run.label}")
        if not np.array_equal(run.class_names, first.class_names):
            raise AggregationError(f"class order differs for {run.label}")


def _weighted_class_scores(
    labels: np.ndarray, scores: np.ndarray, weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ap = np.full(26, np.nan, dtype=np.float64)
    auc = np.full(26, np.nan, dtype=np.float64)
    for index in range(26):
        target = labels[:, index]
        positive = float(np.dot(weights, target))
        negative = float(weights.sum() - positive)
        if positive > 0:
            ap[index] = average_precision_score(
                target, scores[:, index], sample_weight=weights
            )
        if positive > 0 and negative > 0:
            auc[index] = roc_auc_score(
                target, scores[:, index], sample_weight=weights
            )
    return ap, auc


def _weighted_f1(
    labels: np.ndarray, scores: np.ndarray, thresholds: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    target = labels.astype(bool, copy=False)
    predicted = scores >= thresholds[None, :]
    weight = weights[:, None]
    tp = (weight * (predicted & target)).sum(axis=0)
    fp = (weight * (predicted & ~target)).sum(axis=0)
    fn = (weight * (~predicted & target)).sum(axis=0)
    denominator = 2.0 * tp + fp + fn
    return np.divide(
        2.0 * tp, denominator, out=np.zeros(26, dtype=np.float64),
        where=denominator > 0,
    )


def metric_vector(run: PredictionRun, weights: np.ndarray) -> dict[str, float]:
    ap, auc = _weighted_class_scores(run.labels, run.scores, weights)
    f1_0p5 = _weighted_f1(
        run.labels, run.scores, np.full(26, 0.5), weights
    )
    f1_valopt = _weighted_f1(
        run.labels, run.scores, run.thresholds, weights
    )
    metrics = {
        "map_overall": _strict_finite_mean(ap),
        "mauroc_overall": _strict_finite_mean(auc),
        "macro_f1_0p5_overall": float(f1_0p5.mean()),
        "macro_f1_valopt_overall": float(f1_valopt.mean()),
    }
    for group, indices in SHOT_GROUPS.items():
        metrics[f"map_{group}"] = _strict_finite_mean(ap[indices])
        metrics[f"mauroc_{group}"] = _strict_finite_mean(auc[indices])
        metrics[f"macro_f1_0p5_{group}"] = float(f1_0p5[indices].mean())
        metrics[f"macro_f1_valopt_{group}"] = float(f1_valopt[indices].mean())
    metrics["map_shot_average"] = float(np.mean([
        metrics["map_head"], metrics["map_medium"], metrics["map_tail"]
    ]))
    metrics["head_tail_map_gap"] = metrics["map_head"] - metrics["map_tail"]
    invalid = [name for name, value in metrics.items() if not math.isfinite(value)]
    if invalid:
        raise AggregationError("non-finite aggregate metrics: " + ", ".join(invalid))
    return metrics


_BOOTSTRAP_RUNS: Sequence[PredictionRun] = ()
_BOOTSTRAP_SUBJECT_CODES: np.ndarray | None = None
_BOOTSTRAP_SUBJECT_COUNT = 0
_BOOTSTRAP_AP_PLANS: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]] = {}
_BOOTSTRAP_F1_COUNTS: dict[str, np.ndarray] = {}


def _make_ap_plan(
    labels: np.ndarray, scores: np.ndarray, subject_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-sort one class so each bootstrap draw avoids another O(N log N) sort."""

    order = np.argsort(scores, kind="mergesort")[::-1]
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(sorted_scores) - 1]
    code_dtype = np.uint16 if int(subject_codes.max()) <= np.iinfo(np.uint16).max else np.uint32
    return (
        subject_codes[order].astype(code_dtype, copy=False),
        labels[order].astype(bool, copy=False),
        ends.astype(np.uint32, copy=False),
    )


def _ap_from_plan(
    plan: tuple[np.ndarray, np.ndarray, np.ndarray],
    cluster_weights: np.ndarray,
) -> float:
    codes, target, ends = plan
    weights = cluster_weights[codes]
    cumulative_total = np.cumsum(weights)
    cumulative_positive = np.cumsum(weights * target)
    true_positive = cumulative_positive[ends]
    total_positive = true_positive[-1]
    if total_positive <= 0:
        return math.nan
    precision = np.divide(
        true_positive, cumulative_total[ends],
        out=np.zeros_like(true_positive), where=cumulative_total[ends] > 0,
    )
    increments = np.diff(np.r_[0.0, true_positive])
    return float(np.dot(increments, precision) / total_positive)


def _cluster_f1_counts(
    run: PredictionRun, subject_codes: np.ndarray, subject_count: int,
) -> np.ndarray:
    """Pre-aggregate TP/FP/FN by subject for both threshold definitions."""

    target = run.labels.astype(bool, copy=False)
    output = []
    for thresholds in (np.full(26, 0.5), run.thresholds):
        predicted = run.scores >= thresholds[None, :]
        counts = np.empty((3, subject_count, 26), dtype=np.uint16)
        for class_index in range(26):
            counts[0, :, class_index] = np.bincount(
                subject_codes,
                weights=(predicted[:, class_index] & target[:, class_index]),
                minlength=subject_count,
            ).astype(np.uint16)
            counts[1, :, class_index] = np.bincount(
                subject_codes,
                weights=(predicted[:, class_index] & ~target[:, class_index]),
                minlength=subject_count,
            ).astype(np.uint16)
            counts[2, :, class_index] = np.bincount(
                subject_codes,
                weights=(~predicted[:, class_index] & target[:, class_index]),
                minlength=subject_count,
            ).astype(np.uint16)
        output.append(counts)
    # Shapes are [threshold_kind=2, count_kind=3, subject, class].
    return np.stack(output, axis=0)


def _bootstrap_metric_vector(
    run: PredictionRun, cluster_weights: np.ndarray,
) -> dict[str, float]:
    plans = _BOOTSTRAP_AP_PLANS[run.label]
    ap = np.asarray([_ap_from_plan(plan, cluster_weights) for plan in plans])
    packed = _BOOTSTRAP_F1_COUNTS[run.label]
    weighted = np.tensordot(
        packed, cluster_weights, axes=([2], [0]),
    )
    # tensordot gives [threshold_kind, count_kind, class].
    f1_values = []
    for threshold_index in range(2):
        tp, fp, fn = weighted[threshold_index]
        denominator = 2.0 * tp + fp + fn
        f1_values.append(np.divide(
            2.0 * tp, denominator, out=np.zeros(26), where=denominator > 0
        ))
    f1_0p5, f1_valopt = f1_values
    metrics = {
        "map_overall": _strict_finite_mean(ap),
        "macro_f1_0p5_overall": float(f1_0p5.mean()),
        "macro_f1_valopt_overall": float(f1_valopt.mean()),
    }
    for group, indices in SHOT_GROUPS.items():
        metrics[f"map_{group}"] = _strict_finite_mean(ap[indices])
        metrics[f"macro_f1_0p5_{group}"] = float(f1_0p5[indices].mean())
        metrics[f"macro_f1_valopt_{group}"] = float(f1_valopt[indices].mean())
    metrics["map_shot_average"] = _strict_finite_mean(np.asarray([
        metrics["map_head"], metrics["map_medium"], metrics["map_tail"]
    ]))
    return metrics


def _bootstrap_one(seed: int) -> dict[str, dict[str, float]]:
    if _BOOTSTRAP_SUBJECT_CODES is None or not _BOOTSTRAP_RUNS:
        raise RuntimeError("bootstrap worker was not initialized")
    generator = np.random.default_rng(seed)
    selected = generator.integers(
        0, _BOOTSTRAP_SUBJECT_COUNT, size=_BOOTSTRAP_SUBJECT_COUNT
    )
    cluster_weights = np.bincount(
        selected, minlength=_BOOTSTRAP_SUBJECT_COUNT
    ).astype(np.float64)
    return {
        run.label: _bootstrap_metric_vector(run, cluster_weights)
        for run in _BOOTSTRAP_RUNS
    }


def bootstrap_metrics(
    runs: Sequence[PredictionRun],
    *,
    replicates: int,
    seed: int,
    jobs: int,
) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    if replicates < 100:
        raise AggregationError("at least 100 bootstrap replicates are required")
    if jobs < 1:
        raise AggregationError("jobs must be positive")
    subjects, subject_codes = np.unique(runs[0].subject_id, return_inverse=True)
    if len(subjects) < 2:
        raise AggregationError("subject-cluster bootstrap requires at least two subjects")
    seed_generator = np.random.default_rng(seed)
    replicate_seeds = seed_generator.integers(
        0, np.iinfo(np.int64).max, size=replicates, dtype=np.int64
    )

    global _BOOTSTRAP_RUNS, _BOOTSTRAP_SUBJECT_CODES, _BOOTSTRAP_SUBJECT_COUNT
    global _BOOTSTRAP_AP_PLANS, _BOOTSTRAP_F1_COUNTS
    _BOOTSTRAP_RUNS = runs
    _BOOTSTRAP_SUBJECT_CODES = subject_codes
    _BOOTSTRAP_SUBJECT_COUNT = len(subjects)
    print("[BOOTSTRAP] precomputing fixed score ranks", flush=True)
    _BOOTSTRAP_AP_PLANS = {
        run.label: tuple(
            _make_ap_plan(
                run.labels[:, class_index], run.scores[:, class_index], subject_codes
            )
            for class_index in range(26)
        )
        for run in runs
    }
    _BOOTSTRAP_F1_COUNTS = {
        run.label: _cluster_f1_counts(run, subject_codes, len(subjects))
        for run in runs
    }
    collected = {
        run.label: {
            metric: np.empty(replicates, dtype=np.float64)
            for metric in BOOTSTRAP_METRICS
        }
        for run in runs
    }

    def consume(results: Iterable[dict[str, dict[str, float]]]) -> None:
        for index, result in enumerate(results):
            for label, metrics in result.items():
                for name, value in metrics.items():
                    collected[label][name][index] = value
            if (index + 1) % 100 == 0 or index + 1 == replicates:
                print(f"[BOOTSTRAP] {index + 1}/{replicates}", flush=True)

    if jobs == 1:
        consume(_bootstrap_one(int(value)) for value in replicate_seeds)
    else:
        try:
            context = mp.get_context("fork")
        except ValueError as exc:  # pragma: no cover - Linux campaign host
            raise AggregationError("parallel bootstrap requires fork support") from exc
        with context.Pool(processes=jobs) as pool:
            consume(pool.imap(_bootstrap_one, map(int, replicate_seeds), chunksize=1))
    return replicate_seeds, collected


def zero_positive_audit(
    run: PredictionRun, replicate_seeds: np.ndarray,
) -> dict[str, Any]:
    """Count zero-positive classes under the exact subject bootstrap draws."""

    subjects, codes = np.unique(run.subject_id, return_inverse=True)
    subject_positive = np.zeros((len(subjects), 26), dtype=np.uint8)
    for class_index in range(26):
        subject_positive[:, class_index] = np.bincount(
            codes,
            weights=run.labels[:, class_index],
            minlength=len(subjects),
        ) > 0
    per_class = np.zeros(26, dtype=np.int64)
    affected_replicates = 0
    for raw_seed in replicate_seeds:
        generator = np.random.default_rng(int(raw_seed))
        selected = generator.integers(0, len(subjects), size=len(subjects))
        weights = np.bincount(selected, minlength=len(subjects))
        missing = (weights[:, None] * subject_positive).sum(axis=0) == 0
        per_class += missing
        affected_replicates += int(np.any(missing))
    return {
        "rule": "fixed class set; an aggregate mAP replicate is undefined if any included class has zero positives",
        "replicates": int(len(replicate_seeds)),
        "affected_replicates_any_class": int(affected_replicates),
        "affected_replicate_fraction": float(
            affected_replicates / len(replicate_seeds)
        ),
        "classes": [
            {
                "class_index": index,
                "class_name": str(run.class_names[index]),
                "zero_positive_replicates": int(per_class[index]),
            }
            for index in range(26)
        ],
    }


def planned_pairs(runs: Sequence[PredictionRun]) -> list[dict[str, str]]:
    labels = {run.pair_label for run in runs}
    pairs: list[dict[str, str]] = []
    for model in MODELS:
        for loss in ("apl", "ral"):
            pairs.append({
                "comparison": f"{model}:{loss}-vs-bce",
                "type": "loss_vs_bce",
                "candidate": f"{model}/{loss}",
                "reference": f"{model}/bce",
            })
    for loss in LOSSES:
        pairs.append({
            "comparison": f"comic-s-vs-basic:{loss}",
            "type": "model_within_loss",
            "candidate": f"comic-s/{loss}",
            "reference": f"basic/{loss}",
        })
    for pair in pairs:
        if pair["candidate"] not in labels or pair["reference"] not in labels:
            raise AggregationError(f"planned pair is absent: {pair}")
    return pairs


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def paired_rows(
    runs: Sequence[PredictionRun],
    point: Mapping[str, Mapping[str, float]],
    bootstrap: Mapping[str, Mapping[str, np.ndarray]],
    *,
    confidence: float,
    head_margin: float,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    lower_q = 0.5 * (1.0 - confidence)
    upper_q = 1.0 - lower_q
    rows: list[dict[str, Any]] = []
    seeds = sorted({run.seed for run in runs})
    replicate_count = len(next(iter(next(iter(bootstrap.values())).values())))
    hierarchy_seed_generator = np.random.default_rng(bootstrap_seed ^ 0xC1A55E)
    hierarchy_draws = hierarchy_seed_generator.integers(
        0, len(seeds), size=(replicate_count, len(seeds))
    )
    for pair in planned_pairs(runs):
        candidate_pair, reference_pair = pair["candidate"], pair["reference"]
        for metric in BOOTSTRAP_METRICS:
            seed_deltas: list[np.ndarray] = []
            point_deltas: list[float] = []
            candidate_values: list[float] = []
            reference_values: list[float] = []
            for training_seed in seeds:
                candidate = f"{candidate_pair}/s{training_seed}"
                reference = f"{reference_pair}/s{training_seed}"
                delta = bootstrap[candidate][metric] - bootstrap[reference][metric]
                seed_deltas.append(delta)
                candidate_values.append(point[candidate][metric])
                reference_values.append(point[reference][metric])
                point_deltas.append(point[candidate][metric] - point[reference][metric])
                rows.append(_delta_row(
                    pair=pair, metric=metric, scope="per_seed",
                    training_seed=training_seed,
                    candidate_value=point[candidate][metric],
                    reference_value=point[reference][metric],
                    point_delta=point_deltas[-1], values=delta,
                    confidence=confidence, lower_q=lower_q, upper_q=upper_q,
                    head_margin=head_margin,
                ))

            stacked = np.stack(seed_deltas, axis=0)
            conditional = stacked.mean(axis=0)
            # Resample the three training seeds and the patient clusters jointly.
            hierarchical = np.asarray([
                stacked[hierarchy_draws[index], index].mean()
                for index in range(replicate_count)
            ])
            aggregate = _delta_row(
                pair=pair, metric=metric, scope="mean_across_seeds",
                training_seed=None,
                candidate_value=float(np.mean(candidate_values)),
                reference_value=float(np.mean(reference_values)),
                point_delta=float(np.mean(point_deltas)), values=conditional,
                confidence=confidence, lower_q=lower_q, upper_q=upper_q,
                head_margin=head_margin,
            )
            hierarchical_finite = hierarchical[np.isfinite(hierarchical)]
            if len(hierarchical_finite) < max(50, int(0.9 * len(hierarchical))):
                raise AggregationError(
                    f"too few finite hierarchical deltas for {pair['comparison']} {metric}"
                )
            aggregate.update(
                seed_count=len(seeds),
                delta_sd_across_seeds=float(np.std(point_deltas, ddof=1)),
                hierarchical_ci_low=float(np.quantile(hierarchical_finite, lower_q)),
                hierarchical_ci_high=float(np.quantile(hierarchical_finite, upper_q)),
                hierarchical_bootstrap_mean_delta=float(hierarchical_finite.mean()),
            )
            rows.append(aggregate)

    # Secondary only: difference-in-differences asks whether the loss effect
    # size differs by backbone.  It is deliberately not a success criterion.
    for loss in ("apl", "ral"):
        pair = {
            "comparison": f"interaction:{loss}",
            "type": "model_x_loss_interaction_secondary",
            "candidate": f"(comic-s/{loss}-comic-s/bce)",
            "reference": f"(basic/{loss}-basic/bce)",
        }
        for metric in BOOTSTRAP_METRICS:
            seed_deltas = []
            point_deltas = []
            candidate_values = []
            reference_values = []
            for training_seed in seeds:
                comic_effect = (
                    bootstrap[f"comic-s/{loss}/s{training_seed}"][metric]
                    - bootstrap[f"comic-s/bce/s{training_seed}"][metric]
                )
                basic_effect = (
                    bootstrap[f"basic/{loss}/s{training_seed}"][metric]
                    - bootstrap[f"basic/bce/s{training_seed}"][metric]
                )
                values = comic_effect - basic_effect
                comic_point = (
                    point[f"comic-s/{loss}/s{training_seed}"][metric]
                    - point[f"comic-s/bce/s{training_seed}"][metric]
                )
                basic_point = (
                    point[f"basic/{loss}/s{training_seed}"][metric]
                    - point[f"basic/bce/s{training_seed}"][metric]
                )
                seed_deltas.append(values)
                candidate_values.append(comic_point)
                reference_values.append(basic_point)
                point_deltas.append(comic_point - basic_point)
                rows.append(_delta_row(
                    pair=pair, metric=metric, scope="per_seed",
                    training_seed=training_seed,
                    candidate_value=comic_point, reference_value=basic_point,
                    point_delta=point_deltas[-1], values=values,
                    confidence=confidence, lower_q=lower_q, upper_q=upper_q,
                    head_margin=head_margin,
                ))
            stacked = np.stack(seed_deltas, axis=0)
            conditional = stacked.mean(axis=0)
            hierarchical = np.asarray([
                stacked[hierarchy_draws[index], index].mean()
                for index in range(replicate_count)
            ])
            aggregate = _delta_row(
                pair=pair, metric=metric, scope="mean_across_seeds",
                training_seed=None,
                candidate_value=float(np.mean(candidate_values)),
                reference_value=float(np.mean(reference_values)),
                point_delta=float(np.mean(point_deltas)), values=conditional,
                confidence=confidence, lower_q=lower_q, upper_q=upper_q,
                head_margin=head_margin,
            )
            hierarchical_finite = hierarchical[np.isfinite(hierarchical)]
            if len(hierarchical_finite) < max(50, int(0.9 * len(hierarchical))):
                raise AggregationError(
                    f"too few finite hierarchical deltas for {pair['comparison']} {metric}"
                )
            aggregate.update(
                seed_count=len(seeds),
                delta_sd_across_seeds=float(np.std(point_deltas, ddof=1)),
                hierarchical_ci_low=float(np.quantile(hierarchical_finite, lower_q)),
                hierarchical_ci_high=float(np.quantile(hierarchical_finite, upper_q)),
                hierarchical_bootstrap_mean_delta=float(hierarchical_finite.mean()),
                interpretation="secondary effect-modification analysis only",
            )
            rows.append(aggregate)

    scopes = {(row["scope"], row.get("training_seed")) for row in rows}
    for scope, training_seed in scopes:
        for metric in BOOTSTRAP_METRICS:
            indices = [
                index for index, row in enumerate(rows)
                if row["metric"] == metric and row["scope"] == scope
                and row.get("training_seed") == training_seed
            ]
            adjusted = _holm_adjust([
                float(rows[index]["p_two_sided"]) for index in indices
            ])
            for index, value in zip(indices, adjusted):
                rows[index]["p_holm_within_metric"] = value
    return rows


def _delta_row(
    *,
    pair: Mapping[str, str],
    metric: str,
    scope: str,
    training_seed: int | None,
    candidate_value: float,
    reference_value: float,
    point_delta: float,
    values: np.ndarray,
    confidence: float,
    lower_q: float,
    upper_q: float,
    head_margin: float,
) -> dict[str, Any]:
    valid = np.isfinite(values)
    finite = values[valid]
    if len(finite) < max(50, int(0.9 * len(values))):
        raise AggregationError(
            f"too few finite bootstrap deltas for {pair['comparison']} {metric}"
        )
    p_value = min(
        1.0,
        2.0 * min(
            (np.count_nonzero(finite <= 0) + 1) / (len(finite) + 1),
            (np.count_nonzero(finite >= 0) + 1) / (len(finite) + 1),
        ),
    )
    ci_low, ci_high = np.quantile(finite, (lower_q, upper_q))
    row: dict[str, Any] = {
        **pair,
        "scope": scope,
        "training_seed": training_seed,
        "metric": metric,
        "candidate_value": candidate_value,
        "reference_value": reference_value,
        "delta": point_delta,
        "bootstrap_mean_delta": float(finite.mean()),
        "ci_level": confidence,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_two_sided": float(p_value),
        "valid_replicates": int(len(finite)),
        "invalid_replicates": int(len(values) - len(finite)),
        "invalid_replicate_fraction": float(1.0 - len(finite) / len(values)),
    }
    if metric == "map_head":
        row.update(
            head_preservation_margin=head_margin,
            probability_head_delta_ge_minus_margin=float(
                np.mean(finite >= -head_margin)
            ),
            ci_supports_head_preservation=bool(ci_low > -head_margin),
        )
    return row


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(path, stream.getvalue())


def write_outputs(
    output_dir: Path,
    runs: Sequence[PredictionRun],
    point: Mapping[str, Mapping[str, float]],
    replicate_seeds: np.ndarray,
    bootstrap: Mapping[str, Mapping[str, np.ndarray]],
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    confidence: float,
    head_margin: float,
    zero_positive: Mapping[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    point_rows = [
        {"model": run.model, "loss": run.loss, "seed": run.seed, **point[run.label]}
        for run in runs
    ]
    _write_csv(output_dir / "point_estimates.csv", point_rows)
    _write_csv(output_dir / "paired_deltas.csv", rows)

    raw_arrays: dict[str, np.ndarray] = {"replicate_seeds": replicate_seeds}
    for label, metrics in bootstrap.items():
        safe_label = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
        for metric, values in metrics.items():
            raw_arrays[f"{safe_label}__{metric}"] = values
    raw_path = output_dir / "bootstrap_replicates.npz"
    _atomic_npz(raw_path, raw_arrays)

    lookup = {
        (row["comparison"], row["metric"]): row
        for row in rows if row.get("scope") == "mean_across_seeds"
    }
    primary: list[dict[str, Any]] = []
    markdown = [
        "# Paired subject-cluster bootstrap",
        "",
        "Image-level CXR-LT metrics; patients are the paired resampling unit.",
        "Test results are descriptive/inferential only and were not used for model selection.",
        "",
        "| Comparison | Δ tail mAP | CI | Δ head mAP | CI | Head preserved @ margin |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for pair in planned_pairs(runs):
        tail = lookup[(pair["comparison"], "map_tail")]
        head = lookup[(pair["comparison"], "map_head")]
        conclusion = {
            **pair,
            "tail_map_delta": tail["delta"],
            "tail_map_ci_low": tail["ci_low"],
            "tail_map_ci_high": tail["ci_high"],
            "head_map_delta": head["delta"],
            "head_map_ci_low": head["ci_low"],
            "head_map_ci_high": head["ci_high"],
            "head_preservation_margin": head_margin,
            "ci_supports_head_preservation": head[
                "ci_supports_head_preservation"
            ],
            "tail_ci_above_zero": bool(tail["ci_low"] > 0),
        }
        conclusion["dual_criterion_success"] = bool(
            conclusion["tail_ci_above_zero"]
            and conclusion["ci_supports_head_preservation"]
        )
        primary.append(conclusion)
        markdown.append(
            "| {comparison} | {tail_map_delta:.5f} | [{tail_map_ci_low:.5f}, "
            "{tail_map_ci_high:.5f}] | {head_map_delta:.5f} | "
            "[{head_map_ci_low:.5f}, {head_map_ci_high:.5f}] | {ni} |".format(
                **conclusion,
                ni="yes" if conclusion["ci_supports_head_preservation"] else "no",
            )
        )
    robustness = []
    for loss in ("apl", "ral"):
        matches = [
            row for row in primary
            if row["type"] == "loss_vs_bce" and row["candidate"].endswith(f"/{loss}")
        ]
        if len(matches) != 2:
            raise AggregationError(f"missing backbone-specific conclusions for {loss}")
        robustness.append({
            "loss": loss,
            "criterion": "dual criterion succeeds independently in both backbones",
            "persists_across_backbones": all(
                row["dual_criterion_success"] for row in matches
            ),
            "backbone_results": {
                row["candidate"].split("/", 1)[0]: row["dual_criterion_success"]
                for row in matches
            },
        })

    secondary_interactions = []
    for loss in ("apl", "ral"):
        for metric in ("map_tail", "map_head"):
            row = lookup[(f"interaction:{loss}", metric)]
            secondary_interactions.append({
                "loss": loss,
                "metric": metric,
                "difference_in_differences": row["delta"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "role": "secondary_effect_modification_only",
            })
    _atomic_text(output_dir / "paired_deltas.md", "\n".join(markdown) + "\n")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "finished_at": _utc_now(),
        "analysis": {
            "estimand": "image_level_metrics",
            "resampling_unit": "subject_id",
            "paired": True,
            "method": "nonparametric_subject_cluster_percentile_bootstrap",
            "training_seed_summary": (
                "paired deltas per seed plus mean and sample SD across 3 seeds"
            ),
            "primary_ci": (
                "subject-cluster bootstrap of the mean paired delta, conditional "
                "on the 3 frozen training seeds"
            ),
            "hierarchical_ci": "joint subject-cluster and training-seed resampling",
            "bootstrap_replicates": int(len(replicate_seeds)),
            "random_seed": seed,
            "confidence_level": confidence,
            "head_preservation_margin_absolute_map": head_margin,
            "zero_positive_rule": (
                "If any predeclared class has zero positive patients in a bootstrap "
                "replicate, that aggregate mAP replicate is undefined rather than "
                "dropping the class; affected replicate counts are reported and at "
                "least 90% finite paired replicates are required."
            ),
            "multiplicity": (
                "Holm adjustment across all planned primary/comparative pairs and "
                "secondary interactions within each metric"
            ),
            "test_used_for_selection": False,
        },
        "inputs": [
            {
                "model": run.model,
                "loss": run.loss,
                "seed": run.seed,
                "prediction_manifest": str(run.manifest_path),
                "prediction_manifest_sha256": _sha256_file(run.manifest_path),
                "checkpoint_sha256": run.manifest.get("checkpoint_sha256"),
            }
            for run in runs
        ],
        "sample_count": int(len(runs[0].dicom_id)),
        "subject_count": int(len(np.unique(runs[0].subject_id))),
        "point_estimates": point_rows,
        "paired_deltas": list(rows),
        "primary_conclusions": primary,
        "robustness_across_backbones": robustness,
        "secondary_interactions": secondary_interactions,
        "zero_positive_audit": dict(zero_positive),
        "bootstrap_replicates": str(raw_path),
        "bootstrap_replicates_sha256": _sha256_file(raw_path),
    }
    _atomic_json(output_dir / "paired_results.json", payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-state", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=260903)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--head-margin", type=float, default=0.01)
    parser.add_argument("--jobs", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.seed < 0:
            raise AggregationError("seed must be non-negative")
        if not 0 < arguments.confidence < 1:
            raise AggregationError("confidence must be inside (0, 1)")
        if not 0 <= arguments.head_margin < 1:
            raise AggregationError("head margin must be inside [0, 1)")
        runs = runs_from_evaluation_state(arguments.evaluation_state)
        align_and_validate_runs(runs)
        unit_weights = np.ones(len(runs[0].dicom_id), dtype=np.float64)
        point = {run.label: metric_vector(run, unit_weights) for run in runs}
        seeds, bootstrap = bootstrap_metrics(
            runs, replicates=arguments.replicates, seed=arguments.seed,
            jobs=arguments.jobs,
        )
        rows = paired_rows(
            runs, point, bootstrap, confidence=arguments.confidence,
            head_margin=arguments.head_margin, bootstrap_seed=arguments.seed,
        )
        output_dir = arguments.output_dir.expanduser().resolve()
        zero_positive = zero_positive_audit(runs[0], seeds)
        write_outputs(
            output_dir, runs, point, seeds, bootstrap, rows,
            seed=arguments.seed, confidence=arguments.confidence,
            head_margin=arguments.head_margin,
            zero_positive=zero_positive,
        )
        print(f"[PAIRED RESULTS] {output_dir / 'paired_results.json'}")
        return 0
    except (AggregationError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
