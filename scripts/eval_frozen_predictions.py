#!/usr/bin/env python3
"""Evaluate one frozen checkpoint once and retain auditable test predictions.

This executable implements the positional contract used by
``scripts/run_tuned_tests.py``::

    eval_frozen_predictions.py MODEL LOSS CHECKPOINT GPU test [MODEL_ARGS...]

The test loader is traversed once.  The resulting per-image identifiers,
labels, probabilities, and checkpoint-carried validation thresholds are
published atomically before ``test_metrics.json``.  If publication is
interrupted after the prediction bundle is complete, a retry rebuilds metrics
from that bundle without opening the test loader again.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPOSITORY_ROOT / "config.yaml"
ALLOWED_GPUS = frozenset({"3", "4", "5", "6", "7"})
MODELS = {"basic", "comic-s"}
MODEL_ALIASES = {"baseline": "basic", "comic_s": "comic-s"}
LOSSES = {
    "bce", "hill", "focal", "asl", "apl", "ral", "mfm", "cb", "db",
    "pgl", "dr",
}
SHOT_GROUPS = {
    "head": (0, 2, 4, 12, 14, 16, 20, 24),
    "medium": (1, 3, 5, 6, 8, 9, 10, 13, 15, 22),
    "tail": (7, 11, 17, 18, 19, 21, 23, 25),
}
SAFE_LOSS_ARG = re.compile(r"^--model\.loss_kwargs\.([A-Za-z_][A-Za-z0-9_.]*)=(.+)$")
SAFE_COMIC_ARG = re.compile(r"^--model\.(lambda_m|lambda_b|htb_gamma)=(.+)$")
SCHEMA_VERSION = 1


class EvaluationError(RuntimeError):
    """The frozen evaluation contract or its provenance is invalid."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_name = stream.name
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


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


@contextlib.contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise EvaluationError(f"another process owns this evaluation: {path}") from exc
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _nested_set(mapping: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cursor = mapping
    for part in parts[:-1]:
        child = cursor.setdefault(part, {})
        if not isinstance(child, dict):
            raise EvaluationError(f"loss override collides with a scalar: {dotted}")
        cursor = child
    cursor[parts[-1]] = value


def parse_model_overrides(
    arguments: Sequence[str], *, model: str,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Parse the inference-safe override subset accepted by the old launcher."""

    loss_kwargs: dict[str, Any] = {}
    comic: dict[str, float] = {}
    for argument in arguments:
        match = SAFE_LOSS_ARG.fullmatch(argument)
        if match:
            value = yaml.safe_load(match.group(2))
            if not isinstance(value, (str, int, float, bool)) or value is None:
                raise EvaluationError(f"loss override must be a JSON scalar: {argument}")
            _nested_set(loss_kwargs, match.group(1), value)
            continue
        match = SAFE_COMIC_ARG.fullmatch(argument)
        if match:
            if model != "comic-s":
                raise EvaluationError(
                    f"COMIC-S objective override is invalid for {model}: {argument}"
                )
            value = yaml.safe_load(match.group(2))
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EvaluationError(f"COMIC-S override must be numeric: {argument}")
            value = float(value)
            if not math.isfinite(value):
                raise EvaluationError(f"COMIC-S override must be finite: {argument}")
            comic[match.group(1)] = value
            continue
        raise EvaluationError(f"unsupported evaluation argument: {argument}")
    return loss_kwargs, comic


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    output = np.zeros_like(numerator, dtype=np.float64)
    np.divide(numerator, denominator, out=output, where=denominator > 0)
    return output


def _binary_ece(scores: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    target = np.asarray(labels, dtype=np.float64).reshape(-1)
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    total = len(score)
    result = 0.0
    for index, (lower, upper) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if index == 0:
            selected = (score >= lower) & (score <= upper)
        else:
            selected = (score > lower) & (score <= upper)
        if np.any(selected):
            result += selected.mean() * abs(score[selected].mean() - target[selected].mean())
    return float(result if total else math.nan)


def _class_scores(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ap = np.full(labels.shape[1], np.nan, dtype=np.float64)
    auc = np.full(labels.shape[1], np.nan, dtype=np.float64)
    for index in range(labels.shape[1]):
        target = labels[:, index]
        if target.sum() > 0:
            ap[index] = average_precision_score(target, scores[:, index])
        if target.min() != target.max():
            auc[index] = roc_auc_score(target, scores[:, index])
    return ap, auc


def compute_test_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
    class_names: Sequence[str],
    *,
    test_loss: float | None = None,
) -> dict[str, float]:
    """Reproduce the full ``CxrLightningBase._log_epoch_metrics`` surface."""

    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if labels.ndim != 2 or labels.shape[1] != 26 or labels.shape != scores.shape:
        raise EvaluationError("labels and scores must have shape [N, 26]")
    if thresholds.shape != (26,):
        raise EvaluationError("validation thresholds must have shape [26]")
    if len(class_names) != 26 or len(set(class_names)) != 26:
        raise EvaluationError("the test bundle requires 26 unique class names")
    if labels.size == 0 or not np.isin(labels, (0, 1)).all():
        raise EvaluationError("labels must be a non-empty binary matrix")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise EvaluationError("scores must be finite probabilities in [0, 1]")
    if not np.isfinite(thresholds).all() or np.any((thresholds <= 0) | (thresholds >= 1)):
        raise EvaluationError("validation thresholds must be finite and inside (0, 1)")

    labels_bool = labels.astype(bool, copy=False)
    ap, auc = _class_scores(labels_bool, scores)
    predicted_0p5 = scores >= 0.5
    predicted_valopt = scores >= thresholds[None, :]

    def classification(
        predicted: np.ndarray, indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        target = labels_bool
        if indices is not None:
            predicted = predicted[:, indices]
            target = target[:, indices]
        tp = np.sum(predicted & target, axis=0, dtype=np.float64)
        fp = np.sum(predicted & ~target, axis=0, dtype=np.float64)
        fn = np.sum(~predicted & target, axis=0, dtype=np.float64)
        tn = np.sum(~predicted & ~target, axis=0, dtype=np.float64)
        return tp, fp, fn, tn

    def classification_metrics(
        predicted: np.ndarray, indices: np.ndarray | None = None,
    ) -> dict[str, Any]:
        tp, fp, fn, tn = classification(predicted, indices)
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2.0 * precision * recall, precision + recall)
        specificity = _safe_divide(tn, tn + fp)
        balanced_accuracy = 0.5 * (recall + specificity)
        op = float(_safe_divide(np.asarray(tp.sum()), np.asarray(tp.sum() + fp.sum())))
        ore = float(_safe_divide(np.asarray(tp.sum()), np.asarray(tp.sum() + fn.sum())))
        of1 = float(_safe_divide(
            np.asarray(2.0 * op * ore), np.asarray(op + ore)
        ))
        cp, cr = float(precision.mean()), float(recall.mean())
        return {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "specificity": specificity,
            "balanced_accuracy": balanced_accuracy,
            "cp": cp, "cr": cr,
            "cf1": float(_safe_divide(
                np.asarray(2.0 * cp * cr), np.asarray(cp + cr)
            )),
            "op": op, "or": ore, "of1": of1,
        }

    def f1(predicted: np.ndarray) -> tuple[np.ndarray, float]:
        tp = np.sum(predicted & labels_bool, axis=0, dtype=np.float64)
        fp = np.sum(predicted & ~labels_bool, axis=0, dtype=np.float64)
        fn = np.sum(~predicted & labels_bool, axis=0, dtype=np.float64)
        class_f1 = _safe_divide(2.0 * tp, 2.0 * tp + fp + fn)
        micro = float(_safe_divide(
            np.asarray(2.0 * tp.sum()),
            np.asarray(2.0 * tp.sum() + fp.sum() + fn.sum()),
        ))
        return class_f1, micro

    fixed = classification_metrics(predicted_0p5)
    f1_0p5, micro_f1_0p5 = fixed["f1"], fixed["of1"]
    f1_valopt, micro_f1_valopt = f1(predicted_valopt)
    squared = (scores - labels.astype(np.float64)) ** 2
    positive = labels_bool.sum(axis=0)
    negative = (~labels_bool).sum(axis=0)
    positive_brier = np.divide(
        (squared * labels_bool).sum(axis=0), positive,
        out=np.full(26, np.nan), where=positive > 0,
    )
    negative_brier = np.divide(
        (squared * ~labels_bool).sum(axis=0), negative,
        out=np.full(26, np.nan), where=negative > 0,
    )
    balanced_brier = 0.5 * (positive_brier + negative_brier)
    class_ece = np.asarray([
        _binary_ece(scores[:, index], labels_bool[:, index])
        for index in range(26)
    ])

    metrics: dict[str, float] = {
        "test_ap": float(np.nanmean(ap)),
        "test_map_macro": float(np.nanmean(ap)),
        "test_auroc": float(np.nanmean(auc)),
        "test_mauroc_macro": float(np.nanmean(auc)),
        "test_micro_ap": float(average_precision_score(labels_bool.reshape(-1), scores.reshape(-1))),
        "test_micro_auroc": float(roc_auc_score(labels_bool.reshape(-1), scores.reshape(-1))),
        "test_cp": fixed["cp"],
        "test_precision_macro_0p5": fixed["cp"],
        "test_cr": fixed["cr"],
        "test_recall_macro_0p5": fixed["cr"],
        "test_specificity_macro_0p5": float(fixed["specificity"].mean()),
        "test_cf1": fixed["cf1"],
        "test_macro_f1": float(f1_0p5.mean()),
        "test_f1_macro_0p5": float(f1_0p5.mean()),
        "test_balanced_accuracy_macro_0p5": float(
            fixed["balanced_accuracy"].mean()
        ),
        "test_op": fixed["op"],
        "test_precision_micro_0p5": fixed["op"],
        "test_or": fixed["or"],
        "test_recall_micro_0p5": fixed["or"],
        "test_of1": fixed["of1"],
        "test_f1_micro_0p5": micro_f1_0p5,
        "test_f1_macro_valopt": float(f1_valopt.mean()),
        "test_f1_micro_valopt": micro_f1_valopt,
        "test_exact_match": float(np.all(predicted_0p5 == labels_bool, axis=1).mean()),
        "test_hamming_loss": float((predicted_0p5 != labels_bool).mean()),
        "test_valid_ap_classes": float(np.isfinite(ap).sum()),
        "test_valid_auc_classes": float(np.isfinite(auc).sum()),
        "test_brier_balanced_macro": float(np.nanmean(balanced_brier)),
        "test_ece_macro": float(class_ece.mean()),
    }
    sample_tp = np.sum(predicted_0p5 & labels_bool, axis=1, dtype=np.float64)
    sample_fp = np.sum(predicted_0p5 & ~labels_bool, axis=1, dtype=np.float64)
    sample_fn = np.sum(~predicted_0p5 & labels_bool, axis=1, dtype=np.float64)
    metrics["test_sample_f1"] = float(_safe_divide(
        2.0 * sample_tp, 2.0 * sample_tp + sample_fp + sample_fn
    ).mean())
    if test_loss is not None:
        if isinstance(test_loss, bool) or not math.isfinite(float(test_loss)):
            raise EvaluationError("test_loss must be finite")
        metrics["test_loss"] = float(test_loss)

    for group, indices in SHOT_GROUPS.items():
        index = np.asarray(indices)
        group_fixed = classification_metrics(predicted_0p5, index)
        group_scores = scores[:, index].reshape(-1)
        group_labels = labels_bool[:, index].reshape(-1)
        group_metrics = {
            "ap": float(np.nanmean(ap[index])),
            "auroc": float(np.nanmean(auc[index])),
            "cp": group_fixed["cp"],
            "cr": group_fixed["cr"],
            "cf1": group_fixed["cf1"],
            "macro_f1": float(group_fixed["f1"].mean()),
            "balanced_accuracy": float(group_fixed["balanced_accuracy"].mean()),
            "micro_ap": float(average_precision_score(group_labels, group_scores)),
            "micro_auroc": float(roc_auc_score(group_labels, group_scores)),
            "op": group_fixed["op"],
            "or": group_fixed["or"],
            "of1": group_fixed["of1"],
            "valid_ap_classes": float(np.isfinite(ap[index]).sum()),
            "valid_auc_classes": float(np.isfinite(auc[index]).sum()),
        }
        for metric_name, value in group_metrics.items():
            metrics[f"test_{group}_{metric_name}"] = value
        metrics[f"test_{group}_map"] = float(np.nanmean(ap[index]))
        metrics[f"test_{group}_mauroc"] = float(np.nanmean(auc[index]))
        metrics[f"test_{group}_f1_macro_0p5"] = float(f1_0p5[index].mean())
        metrics[f"test_{group}_f1_micro_0p5"] = group_fixed["of1"]
    metrics["test_head_tail_ap_gap"] = metrics["test_head_map"] - metrics["test_tail_map"]
    metrics["test_shot_avg_ap"] = float(np.mean([
        metrics[f"test_{group}_ap"] for group in SHOT_GROUPS
    ]))

    class_brier = squared.mean(axis=0)
    metrics.update({
        "test_brier_micro": float(squared.mean()),
        "test_brier_positive_macro": float(np.nanmean(positive_brier)),
        "test_brier_negative_macro": float(np.nanmean(negative_brier)),
        "test_ece_micro": _binary_ece(scores, labels_bool),
    })
    for group, indices in SHOT_GROUPS.items():
        index = np.asarray(indices)
        metrics[f"test_{group}_brier"] = float(class_brier[index].mean())
        metrics[f"test_{group}_brier_positive"] = float(
            np.nanmean(positive_brier[index])
        )
        metrics[f"test_{group}_brier_negative"] = float(
            np.nanmean(negative_brier[index])
        )
        metrics[f"test_{group}_brier_balanced"] = float(
            np.nanmean(balanced_brier[index])
        )
        metrics[f"test_{group}_ece"] = float(class_ece[index].mean())

    positive_per_sample = labels_bool.sum(axis=1)
    for k in (1, 3, 5):
        top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        hits = np.take_along_axis(labels_bool, top, axis=1).sum(axis=1)
        metrics[f"test_p_at_{k}"] = float((hits / k).mean())
        valid = positive_per_sample > 0
        metrics[f"test_r_at_{k}"] = float(
            (hits[valid] / positive_per_sample[valid]).mean() if valid.any() else 0.0
        )

    valopt = classification_metrics(predicted_valopt)
    metrics.update({
        "test_precision_macro_valopt": valopt["cp"],
        "test_recall_macro_valopt": valopt["cr"],
        "test_f1_macro_valopt": float(valopt["f1"].mean()),
        "test_precision_micro_valopt": valopt["op"],
        "test_recall_micro_valopt": valopt["or"],
        "test_f1_micro_valopt": valopt["of1"],
        "test_threshold_mean": float(thresholds.mean()),
        "test_threshold_min": float(thresholds.min()),
        "test_threshold_max": float(thresholds.max()),
    })
    for group, indices in SHOT_GROUPS.items():
        index = np.asarray(indices)
        group_valopt = classification_metrics(predicted_valopt, index)
        metrics[f"test_{group}_f1_macro_valopt"] = float(
            group_valopt["f1"].mean()
        )
        metrics[f"test_{group}_f1_micro_valopt"] = group_valopt["of1"]

    for index, class_name in enumerate(class_names):
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", class_name).strip("_")
        metrics[f"test_class/{safe_name}_ap"] = float(ap[index])
        metrics[f"test_class/{safe_name}_auroc"] = float(auc[index])
        metrics[f"test_class/{safe_name}_f1_0p5"] = float(f1_0p5[index])
        metrics[f"test_class/{safe_name}_brier"] = float(class_brier[index])
        metrics[f"test_class/{safe_name}_brier_positive"] = float(
            positive_brier[index]
        )
        metrics[f"test_class/{safe_name}_brier_negative"] = float(
            negative_brier[index]
        )
        metrics[f"test_class/{safe_name}_brier_balanced"] = float(
            balanced_brier[index]
        )
        metrics[f"test_class/{safe_name}_ece"] = float(class_ece[index])
        metrics[f"test_class/{safe_name}_f1_valopt"] = float(f1_valopt[index])
        metrics[f"test_class/{safe_name}_threshold"] = float(thresholds[index])
    invalid = [name for name, value in metrics.items() if not math.isfinite(value)]
    if invalid:
        raise EvaluationError("non-finite test metrics: " + ", ".join(invalid))
    return metrics


def _load_bundle(
    manifest_path: Path,
    *,
    checkpoint: Path,
    checkpoint_sha256: str,
    test_csv: Path,
    test_csv_sha256: str,
    model: str,
    loss: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"cannot read prediction manifest: {exc}") from exc
    expected = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "test_csv": str(test_csv),
        "test_csv_sha256": test_csv_sha256,
        "model": model,
        "loss": loss,
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise EvaluationError(f"prediction manifest {name} differs from frozen evaluation")
    raw_path = manifest.get("predictions_path")
    raw_sha = manifest.get("predictions_sha256")
    if not isinstance(raw_path, str) or not isinstance(raw_sha, str):
        raise EvaluationError("prediction manifest lacks bundle provenance")
    prediction_path = Path(raw_path).expanduser().resolve()
    if not prediction_path.is_file() or _sha256_file(prediction_path) != raw_sha:
        raise EvaluationError("prediction bundle is missing or its content changed")
    with np.load(prediction_path, allow_pickle=False) as bundle:
        required = {
            "dicom_id", "subject_id", "labels", "scores", "class_names",
            "thresholds", "test_loss",
        }
        if set(bundle.files) != required:
            raise EvaluationError(f"prediction bundle fields differ: {sorted(bundle.files)}")
        arrays = {name: bundle[name] for name in required}
    _validate_arrays(arrays, manifest)
    return manifest, arrays


def _validate_arrays(arrays: Mapping[str, np.ndarray], manifest: Mapping[str, Any]) -> None:
    labels = arrays["labels"]
    scores = arrays["scores"]
    count = labels.shape[0] if labels.ndim == 2 else -1
    if labels.shape != (count, 26) or scores.shape != labels.shape:
        raise EvaluationError("prediction bundle labels/scores shape is invalid")
    if arrays["dicom_id"].shape != (count,) or arrays["subject_id"].shape != (count,):
        raise EvaluationError("prediction bundle identifier shape is invalid")
    if arrays["class_names"].shape != (26,) or arrays["thresholds"].shape != (26,):
        raise EvaluationError("prediction bundle class metadata is invalid")
    if arrays["test_loss"].shape not in {(), (1,)}:
        raise EvaluationError("prediction bundle test_loss shape is invalid")
    if not np.isfinite(arrays["test_loss"]).all():
        raise EvaluationError("prediction bundle test_loss is non-finite")
    if len(np.unique(arrays["dicom_id"])) != count:
        raise EvaluationError("prediction bundle dicom_id values are not unique")
    if manifest.get("sample_count") != count:
        raise EvaluationError("prediction manifest sample_count differs from bundle")
    if manifest.get("subject_count") != len(np.unique(arrays["subject_id"])):
        raise EvaluationError("prediction manifest subject_count differs from bundle")


def _run_inference(
    *,
    model_name: str,
    loss: str,
    checkpoint: Path,
    data_dir: Path,
    loss_kwargs: Mapping[str, Any],
    comic_args: Mapping[str, float],
) -> tuple[dict[str, np.ndarray], Path]:
    # CUDA visibility must be set by main before this delayed import.
    import torch
    from dataset.cxr_datamodule import CxrDataModule
    from model.cxr_model import CxrModel
    from model.cxr_model_comic_s import CxrModelCOMICS

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise EvaluationError("frozen evaluation requires exactly one visible CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise EvaluationError("the selected CUDA GPU does not support BF16")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise EvaluationError("config.yaml root must be a mapping")
    model_config = dict(config["model"])
    model_config["loss_type"] = loss
    model_config["loss_kwargs"] = dict(loss_kwargs)
    model_config.update(comic_args)
    data_config = dict(config["data"]["datamodule_cfg"])
    data_config["data_dir"] = str(data_dir)
    test_csv = Path(data_config["test_df_path"]).expanduser()
    if not test_csv.is_absolute():
        test_csv = (REPOSITORY_ROOT / test_csv).resolve()
    data_config["test_df_path"] = str(test_csv)
    dataloader_args = dict(config["data"]["dataloader_init_args"])

    os.environ["CXR_DISABLE_PRETRAINED"] = "1"
    model_class = CxrModel if model_name == "basic" else CxrModelCOMICS
    model = model_class.load_from_checkpoint(
        str(checkpoint), map_location="cpu", strict=True, **model_config
    )
    if not bool(model.thresholds_fitted.item()):
        raise EvaluationError(
            "checkpoint has no validation-fitted thresholds; final test must use "
            "the frozen validation-best calibrated checkpoint"
        )
    datamodule = CxrDataModule(data_config, dataloader_args)
    datamodule.setup("test")
    if datamodule.test_dataset is None:
        raise EvaluationError(f"test dataframe does not exist: {test_csv}")
    frame = datamodule.test_dataset.df.reset_index(drop=True)
    required = ["dicom_id", "subject_id", *model.classes]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise EvaluationError(f"test dataframe lacks required fields: {missing}")
    if frame["dicom_id"].isna().any() or frame["dicom_id"].duplicated().any():
        raise EvaluationError("test dicom_id must be non-null and unique")
    if frame["subject_id"].isna().any():
        raise EvaluationError("test subject_id must be non-null")

    device = torch.device("cuda:0")
    model.to(device).eval()
    predictions: list[np.ndarray] = []
    observed_labels: list[np.ndarray] = []
    weighted_loss = 0.0
    observed_count = 0
    with torch.inference_mode():
        for images, labels in datamodule.test_dataloader():
            images = images.to(device, non_blocking=True)
            labels_device = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                result = model.shared_step((images, labels_device), "test")
            batch_count = int(labels.shape[0])
            weighted_loss += float(result["loss"].detach().float().cpu()) * batch_count
            observed_count += batch_count
            predictions.append(result["pred"].detach().float().cpu().numpy())
            observed_labels.append(labels.to(torch.uint8).cpu().numpy())
    scores = np.concatenate(predictions, axis=0).astype(np.float32, copy=False)
    labels = np.concatenate(observed_labels, axis=0).astype(np.uint8, copy=False)
    expected_labels = frame[list(model.classes)].to_numpy(dtype=np.uint8, copy=True)
    if not np.array_equal(labels, expected_labels):
        raise EvaluationError("test loader labels/order differ from the frozen dataframe")
    arrays = {
        "dicom_id": frame["dicom_id"].astype(str).to_numpy(dtype=str),
        "subject_id": frame["subject_id"].to_numpy(dtype=np.int64),
        "labels": labels,
        "scores": scores,
        "class_names": np.asarray(model.classes, dtype=str),
        "thresholds": model.decision_thresholds.detach().float().cpu().numpy(),
        "test_loss": np.asarray(weighted_loss / observed_count, dtype=np.float64),
    }
    return arrays, test_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("loss")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("gpu")
    parser.add_argument("mode", nargs="?", default="test")
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        model_name = MODEL_ALIASES.get(arguments.model, arguments.model)
        if model_name not in MODELS:
            raise EvaluationError(f"unknown model: {arguments.model}")
        if arguments.loss not in LOSSES:
            raise EvaluationError(f"unknown loss: {arguments.loss}")
        if arguments.gpu not in ALLOWED_GPUS:
            raise EvaluationError(
                "final evaluation may use only physical GPUs 3,4,5,6,7"
            )
        if arguments.mode != "test":
            raise EvaluationError("the prediction-retaining launcher supports final test only")
        checkpoint = arguments.checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise EvaluationError(f"checkpoint does not exist: {checkpoint}")
        data_dir_raw = os.environ.get("CXR_DATA_DIR")
        if not data_dir_raw:
            raise EvaluationError("CXR_DATA_DIR must point to the image root")
        data_dir = Path(data_dir_raw).expanduser().resolve()
        if not data_dir.is_dir():
            raise EvaluationError(f"CXR_DATA_DIR does not exist: {data_dir}")
        loss_kwargs, comic_args = parse_model_overrides(
            arguments.extra, model=model_name
        )
        checkpoint_sha256 = _sha256_file(checkpoint)
        evaluation_root = Path(
            os.environ.get("CXR_EVAL_OUTPUT_ROOT", REPOSITORY_ROOT / "save/evaluations")
        ).expanduser().resolve()
        output_dir = (
            evaluation_root / model_name / arguments.loss / "test"
            / f"checkpoint_{checkpoint_sha256}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_dir / "test_metrics.json"
        manifest_path = output_dir / "prediction_manifest.json"
        prediction_path = output_dir / "test_predictions.npz"
        with _exclusive_lock(output_dir / ".eval.lock"):
            if metrics_path.exists():
                raise EvaluationError(f"evaluation is already completed: {metrics_path}")

            config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
            raw_test_csv = Path(config["data"]["datamodule_cfg"]["test_df_path"])
            test_csv = (
                raw_test_csv.resolve() if raw_test_csv.is_absolute()
                else (REPOSITORY_ROOT / raw_test_csv).resolve()
            )
            if not test_csv.is_file():
                raise EvaluationError(f"test dataframe does not exist: {test_csv}")
            test_csv_sha256 = _sha256_file(test_csv)

            if manifest_path.exists():
                _, arrays = _load_bundle(
                    manifest_path, checkpoint=checkpoint,
                    checkpoint_sha256=checkpoint_sha256, test_csv=test_csv,
                    test_csv_sha256=test_csv_sha256, model=model_name,
                    loss=arguments.loss,
                )
                print(f"[RECOVER] deriving metrics from completed bundle: {prediction_path}")
            else:
                if prediction_path.exists():
                    raise EvaluationError(
                        "uncommitted prediction file exists without a manifest; "
                        "inspect it before any retry"
                    )
                os.environ["CUDA_VISIBLE_DEVICES"] = arguments.gpu
                arrays, resolved_test_csv = _run_inference(
                    model_name=model_name, loss=arguments.loss,
                    checkpoint=checkpoint, data_dir=data_dir,
                    loss_kwargs=loss_kwargs, comic_args=comic_args,
                )
                if resolved_test_csv != test_csv:
                    raise EvaluationError("resolved test dataframe changed during evaluation")
                provisional = {
                    "sample_count": int(arrays["labels"].shape[0]),
                    "subject_count": int(len(np.unique(arrays["subject_id"]))),
                }
                _validate_arrays(arrays, provisional)
                _atomic_npz(prediction_path, arrays)
                manifest = {
                    "schema_version": SCHEMA_VERSION,
                    "status": "completed",
                    "finished_at": _utc_now(),
                    "model": model_name,
                    "loss": arguments.loss,
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": checkpoint_sha256,
                    "test_csv": str(test_csv),
                    "test_csv_sha256": test_csv_sha256,
                    "predictions_path": str(prediction_path),
                    "predictions_sha256": _sha256_file(prediction_path),
                    "sample_count": provisional["sample_count"],
                    "subject_count": provisional["subject_count"],
                    "class_names": arrays["class_names"].tolist(),
                    "score_semantics": "sigmoid_probability_no_tta",
                    "threshold_semantics": "validation_fitted_checkpoint_buffer",
                    "test_loss": float(arrays["test_loss"]),
                    "test_passes": 1,
                }
                _atomic_json(manifest_path, manifest)
                print(f"[PREDICTIONS] {prediction_path}")

            metrics = compute_test_metrics(
                arrays["labels"], arrays["scores"], arrays["thresholds"],
                arrays["class_names"].tolist(), test_loss=float(arrays["test_loss"]),
            )
            metrics_payload = {
                "schema_version": SCHEMA_VERSION,
                "status": "completed",
                "mode": "test",
                "finished_at": _utc_now(),
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_sha256,
                "prediction_manifest": str(manifest_path),
                "prediction_manifest_sha256": _sha256_file(manifest_path),
                "metrics": metrics,
            }
            _atomic_json(metrics_path, metrics_payload)
            print(f"[EVAL-METRICS] {metrics_path}")
        return 0
    except (EvaluationError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
