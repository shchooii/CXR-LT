import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from callbacks.metrics_json_callback import (
    JsonMetricsCallback,
    _json_metrics,
    write_evaluation_metrics,
)
from callbacks.rung_aware_early_stopping import RungAwareEarlyStopping
from model.cxr_base import CxrLightningBase
from main import _save_checkpoint_atomically
from scripts import tune


class _TinyModel(CxrLightningBase):
    def __init__(self, **kwargs):
        super().__init__(lr=1e-3, classes=[str(i) for i in range(26)], **kwargs)
        self.weight = torch.nn.Parameter(torch.ones(()))

    def shared_step(self, batch, phase):
        raise NotImplementedError

    def inference_logits(self, image):
        raise NotImplementedError


class _ResumeMetricModel(LightningModule):
    def __init__(self, validation_scores):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.validation_scores = tuple(float(score) for score in validation_scores)

    def training_step(self, batch, batch_idx):
        return self.weight.square() * 0.0

    def validation_step(self, batch, batch_idx):
        score = self.validation_scores[self.current_epoch]
        self.log(
            "val_map_macro",
            score,
            on_step=False,
            on_epoch=True,
            batch_size=len(batch[0]),
        )

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


class RuntimeConfigTests(unittest.TestCase):
    def test_rung_aware_early_stopping_resets_on_promotion_and_records_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            loader = DataLoader(
                TensorDataset(torch.ones(1, 1)), batch_size=1, shuffle=False
            )
            parent_run = root / "parent"
            parent_checkpoint = ModelCheckpoint(
                dirpath=str(parent_run / "checkpoints"),
                monitor="val_map_macro",
                mode="max",
                save_top_k=1,
                save_last=True,
            )
            parent_early = RungAwareEarlyStopping(
                monitor="val_map_macro",
                mode="max",
                patience=2,
                min_delta=0.0,
                reset_on_promotion=True,
            )
            parent_json = JsonMetricsCallback(endpoint_only=False)
            parent_trainer = Trainer(
                default_root_dir=parent_run,
                max_epochs=3,
                callbacks=[parent_checkpoint, parent_early, parent_json],
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                limit_train_batches=1,
                limit_val_batches=1,
                log_every_n_steps=1,
            )
            parent_trainer.fit(
                _ResumeMetricModel([0.1, 0.2, 0.3, 0.31, 0.30, 0.29, 0.28]),
                train_dataloaders=loader,
                val_dataloaders=loader,
            )

            promoted_run = root / "promoted"
            promoted_checkpoint = ModelCheckpoint(
                dirpath=str(promoted_run / "checkpoints"),
                monitor="val_map_macro",
                mode="max",
                save_top_k=1,
                save_last=True,
            )
            promoted_early = RungAwareEarlyStopping(
                monitor="val_map_macro",
                mode="max",
                patience=2,
                min_delta=0.0,
                reset_on_promotion=True,
            )
            promoted_json = JsonMetricsCallback(endpoint_only=False)
            promoted_trainer = Trainer(
                default_root_dir=promoted_run,
                max_epochs=7,
                callbacks=[promoted_checkpoint, promoted_early, promoted_json],
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                limit_train_batches=1,
                limit_val_batches=1,
                log_every_n_steps=1,
            )
            previous_resume_kind = os.environ.get("CXR_HPO_RESUME_KIND")
            os.environ["CXR_HPO_RESUME_KIND"] = "promotion"
            try:
                promoted_trainer.fit(
                    _ResumeMetricModel(
                        [0.1, 0.2, 0.3, 0.31, 0.30, 0.29, 0.28]
                    ),
                    train_dataloaders=loader,
                    val_dataloaders=loader,
                    ckpt_path=parent_run / "checkpoints" / "last.ckpt",
                )
            finally:
                if previous_resume_kind is None:
                    os.environ.pop("CXR_HPO_RESUME_KIND", None)
                else:
                    os.environ["CXR_HPO_RESUME_KIND"] = previous_resume_kind

            summary = json.loads(
                (promoted_run / "summary.json").read_text(encoding="utf-8")
            )
            self.assertTrue(promoted_early.reset_for_promotion)
            self.assertTrue(summary["stopped_early"])
            self.assertEqual(summary["requested_max_epochs"], 7)
            self.assertEqual(summary["actual_epochs"], 6)
            self.assertEqual(summary["last_epoch"], 5)
            self.assertEqual(summary["best_epoch"], 3)
            self.assertEqual(summary["selection_scope"], "best_validation")
            self.assertEqual(summary["resume_kind"], "promotion")
            self.assertTrue(summary["early_stopping"]["triggered"])
            self.assertTrue(
                (promoted_run / "checkpoints" / "last.ckpt").is_file()
            )
            trial = tune.TuningTrial(
                candidate=tune.Candidate("trial-es", {"model.lr": 3.0e-5}),
                budget=7,
                model="basic",
                loss="bce",
                seed=42,
                study_name="early-stop-test",
                early_stopping={
                    "enabled": True,
                    "patience": 2,
                    "min_delta": 0.0,
                    "check_finite": True,
                    "reset_on_promotion": True,
                },
            )
            details = tune.early_stopping_summary_details(
                trial,
                promoted_run / "summary.json",
                score=summary["best_score"],
            )
            self.assertIsNotNone(details)
            self.assertEqual(details["actual_epochs"], 6)

    def test_endpoint_only_json_summary_uses_last_validation_and_last_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            callback = JsonMetricsCallback(
                monitor="val_map_macro", mode="max", endpoint_only=True
            )
            trainer = SimpleNamespace(
                default_root_dir=str(root), sanity_checking=False,
                is_global_zero=True, current_epoch=0, global_step=1,
                callback_metrics={"val_map_macro": torch.tensor(0.8)},
                checkpoint_callback=None,
            )
            callback.on_validation_end(trainer, None)
            trainer.current_epoch = 1
            trainer.global_step = 2
            trainer.callback_metrics = {"val_map_macro": torch.tensor(0.6)}
            callback.on_validation_end(trainer, None)
            checkpoint = root / "checkpoints/last.ckpt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"endpoint")
            callback.on_fit_end(trainer, None)
            summary = json.loads((root / "summary.json").read_text())
            self.assertAlmostEqual(summary["best_score"], 0.6)
            self.assertEqual(summary["best_epoch"], 1)
            self.assertEqual(summary["selection_scope"], "rung_endpoint")
            self.assertEqual(summary["best_checkpoint"], str(checkpoint.resolve()))

    def test_retry_at_max_epochs_restores_terminal_json_state_without_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            loader = DataLoader(
                TensorDataset(torch.ones(1, 1)), batch_size=1, shuffle=False
            )
            previous_resume_kind = os.environ.pop("CXR_HPO_RESUME_KIND", None)
            try:
                checkpoint = ModelCheckpoint(
                    dirpath=str(run / "checkpoints"),
                    monitor="val_map_macro",
                    mode="max",
                    save_top_k=1,
                    save_last=True,
                )
                trainer = Trainer(
                    default_root_dir=run,
                    max_epochs=2,
                    callbacks=[
                        checkpoint,
                        RungAwareEarlyStopping(
                            monitor="val_map_macro", mode="max", patience=10
                        ),
                        JsonMetricsCallback(endpoint_only=False),
                    ],
                    logger=False,
                    enable_progress_bar=False,
                    enable_model_summary=False,
                    num_sanity_val_steps=0,
                    limit_train_batches=1,
                    limit_val_batches=1,
                    log_every_n_steps=1,
                )
                trainer.fit(
                    _ResumeMetricModel([0.1, 0.2]),
                    train_dataloaders=loader,
                    val_dataloaders=loader,
                )
                metrics_path = run / "metrics.jsonl"
                original_metrics = metrics_path.read_text(encoding="utf-8")
                (run / "summary.json").unlink()

                retry_checkpoint = ModelCheckpoint(
                    dirpath=str(run / "checkpoints"),
                    monitor="val_map_macro",
                    mode="max",
                    save_top_k=1,
                    save_last=True,
                )
                retry_early = RungAwareEarlyStopping(
                    monitor="val_map_macro", mode="max", patience=10
                )
                retry_trainer = Trainer(
                    default_root_dir=run,
                    max_epochs=2,
                    callbacks=[
                        retry_checkpoint,
                        retry_early,
                        JsonMetricsCallback(endpoint_only=False),
                    ],
                    logger=False,
                    enable_progress_bar=False,
                    enable_model_summary=False,
                    num_sanity_val_steps=0,
                    limit_train_batches=1,
                    limit_val_batches=1,
                    log_every_n_steps=1,
                )
                os.environ["CXR_HPO_RESUME_KIND"] = "retry"
                retry_trainer.fit(
                    _ResumeMetricModel([0.1, 0.2]),
                    train_dataloaders=loader,
                    val_dataloaders=loader,
                    ckpt_path=str(run / "checkpoints" / "last.ckpt"),
                )
            finally:
                if previous_resume_kind is None:
                    os.environ.pop("CXR_HPO_RESUME_KIND", None)
                else:
                    os.environ["CXR_HPO_RESUME_KIND"] = previous_resume_kind

            summary = json.loads(
                (run / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metrics_path.read_text(encoding="utf-8"), original_metrics)
            self.assertEqual(summary["actual_epochs"], 2)
            self.assertEqual(summary["last_epoch"], 1)
            self.assertEqual(summary["resume_kind"], "retry")
            self.assertFalse(summary["stopped_early"])
            self.assertTrue(summary["early_stopping"]["restored_from_checkpoint"])
            self.assertTrue(Path(summary["best_checkpoint"]).is_file())
            trial = tune.TuningTrial(
                candidate=tune.Candidate("trial-max-retry", {"model.lr": 3.0e-5}),
                budget=2,
                model="basic",
                loss="bce",
                seed=42,
                study_name="max-retry-test",
                early_stopping={
                    "enabled": True,
                    "patience": 10,
                    "min_delta": 0.0,
                    "check_finite": True,
                    "reset_on_promotion": True,
                },
            )
            self.assertIsNotNone(
                tune.early_stopping_summary_details(
                    trial, run / "summary.json", score=summary["best_score"]
                )
            )

    def test_retry_of_terminal_early_stop_does_not_train_an_extra_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            loader = DataLoader(
                TensorDataset(torch.ones(1, 1)), batch_size=1, shuffle=False
            )
            previous_resume_kind = os.environ.pop("CXR_HPO_RESUME_KIND", None)
            try:
                checkpoint = ModelCheckpoint(
                    dirpath=str(run / "checkpoints"),
                    monitor="val_map_macro",
                    mode="max",
                    save_top_k=1,
                    save_last=True,
                )
                trainer = Trainer(
                    default_root_dir=run,
                    max_epochs=3,
                    callbacks=[
                        checkpoint,
                        RungAwareEarlyStopping(
                            monitor="val_map_macro", mode="max", patience=1
                        ),
                        JsonMetricsCallback(endpoint_only=False),
                    ],
                    logger=False,
                    enable_progress_bar=False,
                    enable_model_summary=False,
                    num_sanity_val_steps=0,
                    limit_train_batches=1,
                    limit_val_batches=1,
                    log_every_n_steps=1,
                )
                trainer.fit(
                    _ResumeMetricModel([0.5, 0.4, 0.3]),
                    train_dataloaders=loader,
                    val_dataloaders=loader,
                )
                metrics_path = run / "metrics.jsonl"
                original_metrics = metrics_path.read_text(encoding="utf-8")
                (run / "summary.json").unlink()

                retry_checkpoint = ModelCheckpoint(
                    dirpath=str(run / "checkpoints"),
                    monitor="val_map_macro",
                    mode="max",
                    save_top_k=1,
                    save_last=True,
                )
                retry_early = RungAwareEarlyStopping(
                    monitor="val_map_macro", mode="max", patience=1
                )
                retry_trainer = Trainer(
                    default_root_dir=run,
                    max_epochs=3,
                    callbacks=[
                        retry_checkpoint,
                        retry_early,
                        JsonMetricsCallback(endpoint_only=False),
                    ],
                    logger=False,
                    enable_progress_bar=False,
                    enable_model_summary=False,
                    num_sanity_val_steps=0,
                    limit_train_batches=1,
                    limit_val_batches=1,
                    log_every_n_steps=1,
                )
                os.environ["CXR_HPO_RESUME_KIND"] = "retry"
                retry_trainer.fit(
                    _ResumeMetricModel([0.5, 0.4, 0.3]),
                    train_dataloaders=loader,
                    val_dataloaders=loader,
                    ckpt_path=str(run / "checkpoints" / "last.ckpt"),
                )
            finally:
                if previous_resume_kind is None:
                    os.environ.pop("CXR_HPO_RESUME_KIND", None)
                else:
                    os.environ["CXR_HPO_RESUME_KIND"] = previous_resume_kind

            summary = json.loads(
                (run / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metrics_path.read_text(encoding="utf-8"), original_metrics)
            self.assertEqual(summary["actual_epochs"], 2)
            self.assertEqual(summary["last_epoch"], 1)
            self.assertEqual(summary["resume_kind"], "retry")
            self.assertTrue(summary["stopped_early"])
            self.assertTrue(summary["early_stopping"]["triggered"])
            self.assertTrue(summary["early_stopping"]["restored_from_checkpoint"])
            self.assertTrue(Path(summary["best_checkpoint"]).is_file())
            trial = tune.TuningTrial(
                candidate=tune.Candidate("trial-es-retry", {"model.lr": 3.0e-5}),
                budget=3,
                model="basic",
                loss="bce",
                seed=42,
                study_name="es-retry-test",
                early_stopping={
                    "enabled": True,
                    "patience": 1,
                    "min_delta": 0.0,
                    "check_finite": True,
                    "reset_on_promotion": True,
                },
            )
            details = tune.early_stopping_summary_details(
                trial, run / "summary.json", score=summary["best_score"]
            )
            self.assertIsNotNone(details)
            self.assertEqual(details["actual_epochs"], 2)

    def test_scheduler_horizon_uses_estimated_steps(self):
        model = _TinyModel(total_steps=None, warmup_steps=None, warmup_ratio=0.1)
        model._trainer = SimpleNamespace(estimated_stepping_batches=100)
        configured = model.configure_optimizers()
        self.assertEqual(model.hparams["resolved_scheduler"]["total_steps"], 100)
        self.assertEqual(model.hparams["resolved_scheduler"]["warmup_steps"], 10)
        self.assertIn("lr_scheduler", configured)

    def test_scheduler_rejects_invalid_horizon(self):
        model = _TinyModel(total_steps=5, warmup_steps=5)
        model._trainer = SimpleNamespace(estimated_stepping_batches=100)
        with self.assertRaises(ValueError):
            model.configure_optimizers()

    def test_json_metrics_sanitizes_non_finite_values(self):
        result = _json_metrics({"ok": torch.tensor(1.0), "bad": float("nan")})
        self.assertEqual(result, {"ok": 1.0, "bad": None})
        json.dumps(result, allow_nan=False)

    def test_json_callback_state_dict_round_trips_finite_best_score(self):
        callback = JsonMetricsCallback()
        callback.best_score = 0.42
        callback.last_epoch = 3
        callback.last_global_step = 40
        state = callback.state_dict()
        self.assertEqual(
            state,
            {
                "best_score": 0.42,
                "best_checkpoint": None,
                "best_epoch": None,
                "best_global_step": None,
                "last_epoch": 3,
                "last_global_step": 40,
                "endpoint_only": False,
            },
        )
        restored = JsonMetricsCallback()
        restored.load_state_dict(state)
        self.assertEqual(restored.best_score, 0.42)
        self.assertEqual(restored.last_epoch, 3)
        self.assertEqual(restored.last_global_step, 40)

    def test_json_callback_state_dict_round_trips_missing_best_score(self):
        callback = JsonMetricsCallback()
        state = callback.state_dict()
        self.assertEqual(
            state,
            {
                "best_score": None,
                "best_checkpoint": None,
                "best_epoch": None,
                "best_global_step": None,
                "last_epoch": None,
                "last_global_step": None,
                "endpoint_only": False,
            },
        )
        restored = JsonMetricsCallback()
        restored.best_score = 0.42
        restored.load_state_dict(state)
        self.assertIsNone(restored.best_score)

    def test_json_callback_fit_end_persists_restored_best_in_new_run_dir(self):
        with tempfile.TemporaryDirectory() as temporary:
            callback = JsonMetricsCallback(monitor="val_map_macro", mode="max")
            callback.load_state_dict({"best_score": 0.42})
            trainer = SimpleNamespace(
                is_global_zero=True,
                default_root_dir=temporary,
                checkpoint_callback=None,
            )

            callback.on_fit_end(trainer, None)

            summary = json.loads(
                (Path(temporary) / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["monitor"], "val_map_macro")
            self.assertEqual(summary["mode"], "max")
            self.assertAlmostEqual(summary["best_score"], 0.42, places=6)
            self.assertEqual(summary["status"], "completed")

    def test_json_callback_preserves_score_checkpoint_provenance_across_rungs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent_run = root / "parent"
            parent_checkpoint = parent_run / "checkpoints" / "best.ckpt"
            parent_checkpoint.parent.mkdir(parents=True)
            parent_checkpoint.write_bytes(b"parent")
            callback = JsonMetricsCallback(monitor="val_map_macro", mode="max")
            parent_trainer = SimpleNamespace(
                sanity_checking=False,
                is_global_zero=True,
                default_root_dir=str(parent_run),
                callback_metrics={"val_map_macro": torch.tensor(0.42)},
                current_epoch=2,
                global_step=30,
                checkpoint_callback=SimpleNamespace(
                    best_model_path=str(parent_checkpoint),
                    best_model_score=torch.tensor(0.42),
                ),
            )
            callback.on_validation_end(parent_trainer, None)
            state = callback.state_dict()

            current_run = root / "promoted"
            worse_checkpoint = current_run / "checkpoints" / "worse.ckpt"
            worse_checkpoint.parent.mkdir(parents=True)
            worse_checkpoint.write_bytes(b"worse")
            (current_run / "summary.json").write_text(
                json.dumps(
                    {
                        "best_score": 0.31,
                        "best_checkpoint": str(worse_checkpoint),
                        "best_epoch": 7,
                        "best_global_step": 80,
                    }
                ),
                encoding="utf-8",
            )
            restored = JsonMetricsCallback(monitor="val_map_macro", mode="max")
            restored.load_state_dict(state)
            promoted_trainer = SimpleNamespace(
                is_global_zero=True,
                default_root_dir=str(current_run),
                checkpoint_callback=SimpleNamespace(
                    best_model_path=str(worse_checkpoint),
                    best_model_score=torch.tensor(0.31),
                ),
            )

            restored.on_fit_end(promoted_trainer, None)

            summary = json.loads(
                (current_run / "summary.json").read_text(encoding="utf-8")
            )
            self.assertAlmostEqual(summary["best_score"], 0.42, places=6)
            self.assertEqual(summary["best_checkpoint"], str(parent_checkpoint.resolve()))
            self.assertEqual(summary["best_epoch"], 2)
            self.assertEqual(summary["best_global_step"], 30)

    def test_last_checkpoint_promotion_recovers_final_epoch_optimum_from_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent_run = root / "parent"
            parent_json = JsonMetricsCallback()
            parent_checkpoint = ModelCheckpoint(
                dirpath=str(parent_run / "checkpoints"),
                filename="{epoch:02d}-{val_map_macro:.4f}",
                monitor="val_map_macro",
                mode="max",
                save_top_k=1,
                save_last=True,
            )
            loader = DataLoader(
                TensorDataset(torch.ones(1, 1)), batch_size=1, shuffle=False
            )
            parent_trainer = Trainer(
                default_root_dir=parent_run,
                max_epochs=2,
                callbacks=[parent_checkpoint, parent_json],
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                limit_train_batches=1,
                limit_val_batches=1,
                log_every_n_steps=1,
            )
            parent_trainer.fit(
                _ResumeMetricModel([0.1, 0.9, 0.2]),
                train_dataloaders=loader,
                val_dataloaders=loader,
            )

            last_checkpoint = parent_run / "checkpoints" / "last.ckpt"
            parent_summary = json.loads(
                (parent_run / "summary.json").read_text(encoding="utf-8")
            )
            self.assertAlmostEqual(parent_summary["best_score"], 0.9, places=6)
            self.assertEqual(parent_summary["best_epoch"], 1)
            self.assertTrue(Path(parent_summary["best_checkpoint"]).is_file())

            # Reproduce the unsafe hook order: last.ckpt contains the previous
            # epoch's callback state even though post-fit summary is current.
            checkpoint_payload = torch.load(
                last_checkpoint, map_location="cpu", weights_only=False
            )
            json_states = [
                state
                for state in checkpoint_payload["callbacks"].values()
                if isinstance(state, dict)
                and {"best_score", "best_checkpoint", "best_epoch", "best_global_step"}
                <= set(state)
            ]
            self.assertEqual(len(json_states), 1)
            json_states[0].update(
                best_score=0.1,
                best_checkpoint=None,
                best_epoch=0,
                best_global_step=1,
            )
            torch.save(checkpoint_payload, last_checkpoint)

            promoted_run = root / "promoted"
            promoted_json = JsonMetricsCallback()
            promoted_checkpoint = ModelCheckpoint(
                dirpath=str(promoted_run / "checkpoints"),
                filename="{epoch:02d}-{val_map_macro:.4f}",
                monitor="val_map_macro",
                mode="max",
                save_top_k=1,
                save_last=True,
            )
            promoted_trainer = Trainer(
                default_root_dir=promoted_run,
                max_epochs=3,
                callbacks=[promoted_checkpoint, promoted_json],
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                limit_train_batches=1,
                limit_val_batches=1,
                log_every_n_steps=1,
            )
            promoted_trainer.fit(
                _ResumeMetricModel([0.1, 0.9, 0.2]),
                train_dataloaders=loader,
                val_dataloaders=loader,
                ckpt_path=last_checkpoint,
            )

            promoted_summary = json.loads(
                (promoted_run / "summary.json").read_text(encoding="utf-8")
            )
            self.assertAlmostEqual(promoted_summary["best_score"], 0.9, places=6)
            self.assertEqual(promoted_summary["best_epoch"], 1)
            self.assertEqual(
                promoted_summary["best_checkpoint"],
                str(Path(parent_summary["best_checkpoint"]).resolve()),
            )

    def test_standalone_evaluation_metrics_are_atomically_persisted(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "input.ckpt"
            checkpoint.write_bytes(b"checkpoint")
            calibrated = Path(temporary) / "calibrated.ckpt"
            trainer = SimpleNamespace(
                is_global_zero=True,
                default_root_dir=temporary,
                ckpt_path=str(checkpoint),
                callback_metrics={
                    "test_map_macro": torch.tensor(0.31),
                    "undefined": float("nan"),
                },
            )

            path = write_evaluation_metrics(
                trainer, "test", calibrated_checkpoint=calibrated
            )
            payload = json.loads(path.read_text(encoding="utf-8"))

            self.assertEqual(path.name, "test_metrics.json")
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["mode"], "test")
            self.assertAlmostEqual(payload["metrics"]["test_map_macro"], 0.31)
            self.assertIsNone(payload["metrics"]["undefined"])
            self.assertEqual(payload["checkpoint"], str(checkpoint.resolve()))
            self.assertEqual(
                payload["calibrated_checkpoint"], str(calibrated.resolve())
            )
            self.assertEqual(
                list(Path(temporary).glob(".test_metrics.json.*.tmp")), []
            )

    def test_calibrated_checkpoint_is_atomically_published(self):
        class Strategy:
            def broadcast(self, value, src=0):
                return value

            def barrier(self, name):
                return None

        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "nested" / "calibrated.ckpt"
            trainer = SimpleNamespace(is_global_zero=True, strategy=Strategy())

            def save_checkpoint(path):
                Path(path).write_bytes(b"complete checkpoint")

            trainer.save_checkpoint = save_checkpoint
            result = _save_checkpoint_atomically(trainer, destination)

            self.assertEqual(result, destination.resolve())
            self.assertEqual(destination.read_bytes(), b"complete checkpoint")
            self.assertEqual(list(destination.parent.glob("*.tmp.ckpt")), [])
            with self.assertRaises(FileExistsError):
                _save_checkpoint_atomically(trainer, destination)

    def test_failed_calibrated_checkpoint_save_leaves_no_partial_target(self):
        class Strategy:
            def broadcast(self, value, src=0):
                return value

            def barrier(self, name):
                return None

        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "calibrated.ckpt"
            trainer = SimpleNamespace(is_global_zero=True, strategy=Strategy())

            def fail_save(path):
                Path(path).write_bytes(b"partial")
                raise OSError("simulated checkpoint failure")

            trainer.save_checkpoint = fail_save
            with self.assertRaisesRegex(OSError, "simulated"):
                _save_checkpoint_atomically(trainer, destination)

            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(temporary).glob("*.tmp.ckpt")), [])


if __name__ == "__main__":
    unittest.main()
