"""Focused CPU tests for one-pass prediction export and paired statistics."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from sklearn.metrics import average_precision_score
import torch

from model.cxr_base import CxrLightningBase
from scripts import eval_frozen_predictions
from scripts import paired_cluster_bootstrap as paired


CLASSES = np.asarray([f"Class {index}" for index in range(26)])


class FrozenPredictionMetricTests(unittest.TestCase):
    def test_inference_safe_override_parser(self):
        loss, comic = eval_frozen_predictions.parse_model_overrides(
            (
                "--model.loss_kwargs.gamma_neg=4",
                "--model.loss_kwargs.epsilon_pos=0.5",
                "--model.lambda_m=0.75",
            ),
            model="comic-s",
        )
        self.assertEqual(loss, {"gamma_neg": 4, "epsilon_pos": 0.5})
        self.assertEqual(comic, {"lambda_m": 0.75})
        with self.assertRaises(eval_frozen_predictions.EvaluationError):
            eval_frozen_predictions.parse_model_overrides(
                ("--model.lambda_b=1",), model="basic"
            )
        with self.assertRaises(eval_frozen_predictions.EvaluationError):
            eval_frozen_predictions.parse_model_overrides(
                ("--trainer.max_epochs=20",), model="comic-s"
            )

    def test_perfect_predictions_cover_required_endpoint_schema(self):
        labels = np.asarray([
            [(row + column) % 2 for column in range(26)]
            for row in range(6)
        ], dtype=np.uint8)
        scores = np.where(labels, 0.9, 0.1).astype(np.float32)
        metrics = eval_frozen_predictions.compute_test_metrics(
            labels, scores, np.full(26, 0.5), CLASSES.tolist()
        )
        for name in (
            "test_map_macro", "test_mauroc_macro", "test_f1_macro_0p5",
            "test_f1_macro_valopt", "test_head_map", "test_medium_map",
            "test_tail_map",
        ):
            self.assertAlmostEqual(metrics[name], 1.0)
        self.assertAlmostEqual(metrics["test_head_tail_ap_gap"], 0.0)

    def test_full_metric_surface_matches_cxr_base(self):
        class MetricHarness(CxrLightningBase):
            def __init__(self):
                super().__init__(
                    lr=1e-3, classes=CLASSES.tolist(), weight_decay=0,
                    warmup_steps=0, total_steps=1, tune_thresholds=True,
                )

            def log_dict(self, metrics, **kwargs):
                self.captured = metrics

            def shared_step(self, batch, phase):  # pragma: no cover - not called
                raise NotImplementedError

            def inference_logits(self, image):  # pragma: no cover - not called
                raise NotImplementedError

        generator = np.random.default_rng(17)
        labels = np.asarray([
            [((row + column) % 3) == 0 for column in range(26)]
            for row in range(30)
        ], dtype=np.uint8)
        # Continuous values avoid backend-dependent top-k tie handling.
        scores = generator.random((30, 26), dtype=np.float32)
        thresholds = np.linspace(0.2, 0.8, 26, dtype=np.float32)
        harness = MetricHarness()
        harness._trainer = SimpleNamespace(
            world_size=1, is_global_zero=False, sanity_checking=False
        )
        harness.decision_thresholds.copy_(torch.from_numpy(thresholds))
        harness.thresholds_fitted.fill_(True)
        harness._log_epoch_metrics(
            [{"pred": torch.from_numpy(scores), "label": torch.from_numpy(labels)}],
            "test",
        )
        expected = {
            name: float(value.detach().cpu())
            for name, value in harness.captured.items()
        }
        actual = eval_frozen_predictions.compute_test_metrics(
            labels, scores, thresholds, CLASSES.tolist()
        )
        self.assertEqual(set(actual), set(expected))
        for name in expected:
            with self.subTest(metric=name):
                self.assertAlmostEqual(actual[name], expected[name], places=5)

    def test_atomic_bundle_recovery_binds_checkpoint_and_test_csv_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "winner.ckpt"
            checkpoint.write_bytes(b"frozen checkpoint")
            test_csv = root / "test.csv"
            test_csv.write_text("dicom_id,subject_id\n", encoding="utf-8")
            labels = np.asarray([
                [(row + column) % 2 for column in range(26)]
                for row in range(4)
            ], dtype=np.uint8)
            arrays = {
                "dicom_id": np.asarray([f"d-{index}" for index in range(4)]),
                "subject_id": np.asarray([1, 1, 2, 3], dtype=np.int64),
                "labels": labels,
                "scores": np.where(labels, 0.8, 0.2).astype(np.float32),
                "class_names": CLASSES.copy(),
                "thresholds": np.full(26, 0.5, dtype=np.float32),
                "test_loss": np.asarray(0.2),
            }
            bundle = root / "test_predictions.npz"
            eval_frozen_predictions._atomic_npz(bundle, arrays)
            manifest = root / "prediction_manifest.json"
            payload = {
                "schema_version": 1,
                "status": "completed",
                "model": "basic",
                "loss": "bce",
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": eval_frozen_predictions._sha256_file(checkpoint),
                "test_csv": str(test_csv),
                "test_csv_sha256": eval_frozen_predictions._sha256_file(test_csv),
                "predictions_path": str(bundle),
                "predictions_sha256": eval_frozen_predictions._sha256_file(bundle),
                "sample_count": 4,
                "subject_count": 3,
            }
            eval_frozen_predictions._atomic_json(manifest, payload)
            _, recovered = eval_frozen_predictions._load_bundle(
                manifest,
                checkpoint=checkpoint,
                checkpoint_sha256=payload["checkpoint_sha256"],
                test_csv=test_csv,
                test_csv_sha256=payload["test_csv_sha256"],
                model="basic",
                loss="bce",
            )
            np.testing.assert_array_equal(recovered["labels"], labels)
            bundle.write_bytes(bundle.read_bytes() + b"changed")
            with self.assertRaises(eval_frozen_predictions.EvaluationError):
                eval_frozen_predictions._load_bundle(
                    manifest,
                    checkpoint=checkpoint,
                    checkpoint_sha256=payload["checkpoint_sha256"],
                    test_csv=test_csv,
                    test_csv_sha256=payload["test_csv_sha256"],
                    model="basic",
                    loss="bce",
                )


def make_run(model: str, loss: str, seed: int) -> paired.PredictionRun:
    count = 16
    labels = np.asarray([
        [((row // 2) + column) % 2 for column in range(26)]
        for row in range(count)
    ], dtype=np.uint8)
    quality = {
        "bce": 0.66,
        "apl": 0.72,
        "ral": 0.75,
    }[loss]
    if model == "comic-s":
        quality += 0.02
    quality += 0.002 * (seed - 41)
    # A deterministic ranking with some errors and seed-dependent variation.
    row_effect = np.linspace(-0.18, 0.18, count)[:, None]
    class_effect = np.linspace(-0.04, 0.04, 26)[None, :]
    scores = np.clip(
        np.where(labels, quality, 1.0 - quality) + row_effect + class_effect,
        0.001, 0.999,
    ).astype(np.float32)
    arrays = {
        "dicom_id": np.asarray([f"d-{index}" for index in range(count)]),
        "subject_id": np.repeat(np.arange(8), 2),
        "labels": labels,
        "scores": scores,
        "class_names": CLASSES.copy(),
        "thresholds": np.full(26, 0.5, dtype=np.float32),
    }
    return paired.PredictionRun(
        model=model,
        loss=loss,
        seed=seed,
        manifest_path=Path(f"/{model}-{loss}-{seed}.json"),
        manifest={"checkpoint_sha256": f"sha-{model}-{loss}-{seed}"},
        arrays=arrays,
    )


class PairedClusterBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            make_run(model, loss, seed)
            for model in paired.MODELS
            for loss in paired.LOSSES
            for seed in (41, 42, 43)
        ]

    def test_presorted_weighted_ap_matches_sklearn_with_ties(self):
        labels = np.asarray([0, 1, 1, 0, 1, 0], dtype=np.uint8)
        scores = np.asarray([0.7, 0.7, 0.5, 0.4, 0.4, 0.1])
        codes = np.asarray([0, 0, 1, 1, 2, 2])
        cluster_weights = np.asarray([2.0, 0.0, 3.0])
        plan = paired._make_ap_plan(labels, scores, codes)
        expected = average_precision_score(
            labels, scores, sample_weight=cluster_weights[codes]
        )
        self.assertAlmostEqual(
            paired._ap_from_plan(plan, cluster_weights), expected, places=12
        )

    def test_bootstrap_is_reproducible_and_seed_paired(self):
        paired.align_and_validate_runs(self.runs)
        seeds1, first = paired.bootstrap_metrics(
            self.runs, replicates=100, seed=123, jobs=1
        )
        seeds2, second = paired.bootstrap_metrics(
            self.runs, replicates=100, seed=123, jobs=1
        )
        np.testing.assert_array_equal(seeds1, seeds2)
        for run in self.runs:
            for metric in paired.BOOTSTRAP_METRICS:
                np.testing.assert_array_equal(
                    first[run.label][metric], second[run.label][metric]
                )

        unit = np.ones(len(self.runs[0].dicom_id))
        point = {run.label: paired.metric_vector(run, unit) for run in self.runs}
        rows = paired.paired_rows(
            self.runs, point, first, confidence=0.95, head_margin=0.01,
            bootstrap_seed=123,
        )
        expected = 9 * len(paired.BOOTSTRAP_METRICS) * 4
        self.assertEqual(len(rows), expected)
        aggregate = [
            row for row in rows
            if row["comparison"] == "basic:apl-vs-bce"
            and row["metric"] == "map_tail"
            and row["scope"] == "mean_across_seeds"
        ]
        self.assertEqual(len(aggregate), 1)
        self.assertEqual(aggregate[0]["seed_count"], 3)
        self.assertGreater(aggregate[0]["delta"], 0)
        interaction = [
            row for row in rows
            if row["comparison"] == "interaction:apl"
            and row["metric"] == "map_tail"
            and row["scope"] == "mean_across_seeds"
        ]
        self.assertEqual(len(interaction), 1)
        self.assertEqual(
            interaction[0]["type"], "model_x_loss_interaction_secondary"
        )

    def test_zero_positive_class_invalidates_macro_replicate_without_silent_drop(self):
        run = self.runs[0]
        subjects, codes = np.unique(run.subject_id, return_inverse=True)
        paired._BOOTSTRAP_AP_PLANS = {
            run.label: tuple(
                paired._make_ap_plan(run.labels[:, index], run.scores[:, index], codes)
                for index in range(26)
            )
        }
        paired._BOOTSTRAP_F1_COUNTS = {
            run.label: paired._cluster_f1_counts(run, codes, len(subjects))
        }
        weights = np.ones(len(subjects))
        positive_subjects = np.unique(codes[run.labels[:, 0].astype(bool)])
        weights[positive_subjects] = 0.0
        metrics = paired._bootstrap_metric_vector(run, weights)
        self.assertTrue(np.isnan(metrics["map_overall"]))
        self.assertTrue(np.isnan(metrics["map_head"]))
        audit = paired.zero_positive_audit(
            run, np.asarray([1, 2, 3, 4], dtype=np.int64)
        )
        self.assertEqual(audit["replicates"], 4)
        self.assertEqual(len(audit["classes"]), 26)
        self.assertIn("zero_positive_replicates", audit["classes"][0])

    def test_evaluation_state_requires_complete_2x3x3(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = {}
            for run in self.runs:
                run_dir = root / run.model / run.loss / f"seed-{run.seed}"
                run_dir.mkdir(parents=True)
                bundle_path = run_dir / "test_predictions.npz"
                np.savez_compressed(
                    bundle_path,
                    dicom_id=run.dicom_id,
                    subject_id=run.subject_id,
                    labels=run.labels,
                    scores=run.scores,
                    class_names=run.class_names,
                    thresholds=run.thresholds,
                    test_loss=np.asarray(0.1),
                )
                manifest_path = run_dir / "prediction_manifest.json"
                manifest = {
                    "schema_version": 1,
                    "status": "completed",
                    "model": run.model,
                    "loss": run.loss,
                    "predictions_path": str(bundle_path),
                    "predictions_sha256": paired._sha256_file(bundle_path),
                    "sample_count": len(run.dicom_id),
                    "subject_count": len(np.unique(run.subject_id)),
                }
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                metrics_path = run_dir / "test_metrics.json"
                metrics_path.write_text(json.dumps({
                    "prediction_manifest": str(manifest_path),
                    "prediction_manifest_sha256": paired._sha256_file(manifest_path),
                }), encoding="utf-8")
                records[run.label] = {
                    "status": "completed",
                    "model": run.model,
                    "loss": run.loss,
                    "seed": run.seed,
                    "metrics_path": str(metrics_path),
                }
            state_path = root / "state.json"
            state_path.write_text(json.dumps({"runs": records}), encoding="utf-8")
            loaded = paired.runs_from_evaluation_state(state_path)
            self.assertEqual(len(loaded), 18)

            records.pop(next(iter(records)))
            state_path.write_text(json.dumps({"runs": records}), encoding="utf-8")
            with self.assertRaises(paired.AggregationError):
                paired.runs_from_evaluation_state(state_path)


if __name__ == "__main__":
    unittest.main()
