"""Local, service-independent experiment metrics."""

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


def _json_metrics(metrics):
    output = {}
    for name, value in metrics.items():
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                continue
            value = value.detach().float().cpu().item()
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if isinstance(value, (bool, int, float, str)) or value is None:
            output[str(name)] = value
    return output


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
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


def write_evaluation_metrics(trainer, mode, *, calibrated_checkpoint=None):
    """Persist standalone validation/test results after Lightning returns."""
    if mode not in {"validate", "test"}:
        raise ValueError("evaluation mode must be 'validate' or 'test'")
    if not trainer.is_global_zero:
        return None
    run_dir = Path(trainer.default_root_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    evaluation_split = os.environ.get("CXR_EVALUATION_SPLIT", mode).strip().lower()
    if evaluation_split not in {"validate", "test", "development"}:
        raise ValueError(f"unsupported evaluation split: {evaluation_split}")
    payload = {
        "status": "completed",
        "mode": mode,
        "evaluation_split": evaluation_split,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "metrics": _json_metrics(trainer.callback_metrics),
    }
    datamodule = getattr(trainer, "datamodule", None)
    loader_args = getattr(datamodule, "dataloader_init_args", {})
    actual_batch_size = loader_args.get("batch_size")
    expected_batch_size = os.environ.get("CXR_EVALUATION_BATCH_SIZE")
    if expected_batch_size is not None and actual_batch_size != int(expected_batch_size):
        raise ValueError("Actual evaluation batch size differs from the launch contract")
    if actual_batch_size is not None:
        payload["evaluation_batch_size"] = int(actual_batch_size)
    checkpoint_path = getattr(trainer, "ckpt_path", None)
    if checkpoint_path:
        payload["checkpoint"] = str(Path(checkpoint_path).expanduser().resolve())
    if calibrated_checkpoint is not None:
        payload["calibrated_checkpoint"] = str(
            Path(calibrated_checkpoint).expanduser().resolve()
        )
    path = run_dir / f"{mode}_metrics.json"
    _atomic_json(path, payload)
    return path


class JsonMetricsCallback(Callback):
    """Write validation history and a best-score summary into the run root."""

    def __init__(self, monitor="val_map_macro", mode="max", endpoint_only=False):
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        self.monitor = monitor
        self.mode = mode
        self.endpoint_only = bool(endpoint_only)
        self.best_score = None
        self.best_checkpoint = None
        self.best_epoch = None
        self.best_global_step = None
        self.last_epoch = None
        self.last_global_step = None
        self._trainer = None

    def _run_dir(self, trainer):
        return Path(trainer.default_root_dir).expanduser().resolve()

    def _is_better(self, score):
        if self.best_score is None:
            return True
        if self.mode == "max":
            return score > self.best_score
        return score < self.best_score

    def _capture_best_checkpoint(self, trainer):
        """Attach a checkpoint only when its monitored score matches our best."""
        if self.best_score is None:
            return
        checkpoint_callback = getattr(trainer, "checkpoint_callback", None)
        checkpoint_path = getattr(checkpoint_callback, "best_model_path", "")
        checkpoint_score = getattr(checkpoint_callback, "best_model_score", None)
        if isinstance(checkpoint_score, torch.Tensor):
            if checkpoint_score.numel() != 1:
                return
            checkpoint_score = checkpoint_score.detach().float().cpu().item()
        if (
            not checkpoint_path
            or not isinstance(checkpoint_score, (int, float))
            or not math.isfinite(float(checkpoint_score))
            or not math.isclose(
                float(checkpoint_score),
                float(self.best_score),
                rel_tol=1e-7,
                abs_tol=1e-12,
            )
            or not Path(checkpoint_path).is_file()
        ):
            return
        self.best_checkpoint = str(Path(checkpoint_path).expanduser().resolve())

    def _merge_resume_summary(self, trainer):
        """Recover a post-fit optimum that an earlier last.ckpt may not contain."""
        checkpoint_path = getattr(trainer, "ckpt_path", None)
        if not checkpoint_path:
            return
        checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if checkpoint_path.parent.name != "checkpoints":
            return
        summary_path = checkpoint_path.parent.parent / "summary.json"
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if (
            not isinstance(summary, dict)
            or summary.get("status") != "completed"
            or summary.get("monitor") != self.monitor
            or summary.get("mode") != self.mode
        ):
            return
        score = summary.get("best_score")
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(float(score))
        ):
            return
        score = float(score)
        better = self._is_better(score)
        equal = self.best_score is not None and math.isclose(
            score,
            float(self.best_score),
            rel_tol=1e-7,
            abs_tol=1e-12,
        )
        if not better and not equal:
            return

        best_checkpoint = summary.get("best_checkpoint")
        resolved_checkpoint = None
        if isinstance(best_checkpoint, str) and best_checkpoint:
            best_checkpoint_path = Path(best_checkpoint).expanduser()
            if not best_checkpoint_path.is_absolute():
                best_checkpoint_path = summary_path.parent / best_checkpoint_path
            if best_checkpoint_path.is_file():
                resolved_checkpoint = str(best_checkpoint_path.resolve())

        def optional_nonnegative_int(value):
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
            return None

        if better:
            self.best_score = score
            self.best_checkpoint = resolved_checkpoint
            self.best_epoch = optional_nonnegative_int(summary.get("best_epoch"))
            self.best_global_step = optional_nonnegative_int(
                summary.get("best_global_step")
            )
        else:
            if resolved_checkpoint is not None:
                self.best_checkpoint = resolved_checkpoint
            summary_epoch = optional_nonnegative_int(summary.get("best_epoch"))
            summary_step = optional_nonnegative_int(summary.get("best_global_step"))
            if summary_epoch is not None:
                self.best_epoch = summary_epoch
            if summary_step is not None:
                self.best_global_step = summary_step

    def on_fit_start(self, trainer, pl_module):
        # Lightning restores callback state before this hook. The parent summary
        # is written after its final validation/checkpoint hooks and therefore
        # closes any hook-order window in last.ckpt.
        self._trainer = trainer
        self._merge_resume_summary(trainer)

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        self._trainer = trainer
        metrics = _json_metrics(trainer.callback_metrics)
        score = metrics.get(self.monitor)
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            return

        run_dir = self._run_dir(trainer)
        run_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "epoch": trainer.current_epoch,
            "global_step": trainer.global_step,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
        }
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

        self.last_epoch = int(trainer.current_epoch)
        self.last_global_step = int(trainer.global_step)

        if self.endpoint_only or self._is_better(float(score)):
            self.best_score = float(score)
            self.best_epoch = int(trainer.current_epoch)
            self.best_global_step = int(trainer.global_step)
            self.best_checkpoint = None
            self._capture_best_checkpoint(trainer)
            summary = {
                **record,
                "monitor": self.monitor,
                "mode": self.mode,
                "best_score": self.best_score,
                "best_epoch": self.best_epoch,
                "best_global_step": self.best_global_step,
                "status": "running",
            }
            if self.best_checkpoint is not None:
                summary["best_checkpoint"] = self.best_checkpoint
            _atomic_json(run_dir / "summary.json", summary)

    def on_fit_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        self._trainer = trainer
        if not self.endpoint_only:
            self._capture_best_checkpoint(trainer)
        path = self._run_dir(trainer) / "summary.json"
        summary = {}
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
        summary["monitor"] = self.monitor
        summary["mode"] = self.mode
        if self.best_score is not None and math.isfinite(float(self.best_score)):
            summary["best_score"] = float(self.best_score)
        if self.best_epoch is not None:
            summary["best_epoch"] = int(self.best_epoch)
        if self.best_global_step is not None:
            summary["best_global_step"] = int(self.best_global_step)
        if self.last_epoch is not None:
            summary["last_epoch"] = int(self.last_epoch)
            summary["actual_epochs"] = int(self.last_epoch) + 1
        if self.last_global_step is not None:
            summary["last_global_step"] = int(self.last_global_step)
        requested_max_epochs = getattr(trainer, "max_epochs", None)
        if (
            isinstance(requested_max_epochs, int)
            and not isinstance(requested_max_epochs, bool)
            and requested_max_epochs > 0
        ):
            summary["requested_max_epochs"] = requested_max_epochs

        early_stopping_callback = next(
            (
                callback
                for callback in getattr(trainer, "callbacks", ())
                if callback.__class__.__name__ == "RungAwareEarlyStopping"
            ),
            None,
        )
        stopped_early = False
        if early_stopping_callback is not None:
            stop_reason = getattr(early_stopping_callback, "stop_reason", None)
            triggered = bool(stop_reason) and bool(
                getattr(trainer, "should_stop", False)
            )
            stopped_early = bool(
                triggered
                and self.last_epoch is not None
                and isinstance(requested_max_epochs, int)
                and self.last_epoch + 1 < requested_max_epochs
            )
            summary["early_stopping"] = {
                "enabled": True,
                "monitor": early_stopping_callback.monitor,
                "mode": early_stopping_callback.mode,
                "patience": early_stopping_callback.patience,
                "min_delta": getattr(
                    early_stopping_callback,
                    "configured_min_delta",
                    abs(float(early_stopping_callback.min_delta)),
                ),
                "check_finite": early_stopping_callback.check_finite,
                "reset_on_promotion": getattr(
                    early_stopping_callback, "reset_on_promotion", False
                ),
                "reset_for_promotion": getattr(
                    early_stopping_callback, "reset_for_promotion", False
                ),
                "restored_from_checkpoint": getattr(
                    early_stopping_callback,
                    "restored_from_checkpoint",
                    False,
                ),
                "triggered": triggered,
                "stopped_epoch": int(early_stopping_callback.stopped_epoch),
                "wait_count": int(early_stopping_callback.wait_count),
            }
            if isinstance(stop_reason, str):
                summary["stop_reason"] = stop_reason
        summary["stopped_early"] = stopped_early
        resume_kind = os.environ.get("CXR_HPO_RESUME_KIND", "").strip().lower()
        if resume_kind in {"retry", "promotion"}:
            summary["resume_kind"] = resume_kind
        summary.update(
            status="completed",
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        if self.endpoint_only:
            endpoint = self._run_dir(trainer) / "checkpoints" / "last.ckpt"
            if not endpoint.is_file():
                raise RuntimeError("endpoint-only HPO summary requires last.ckpt")
            self.best_checkpoint = str(endpoint.resolve())
            summary["best_checkpoint"] = self.best_checkpoint
            summary["selection_scope"] = "rung_endpoint"
        elif self.best_checkpoint and Path(self.best_checkpoint).is_file():
            summary["best_checkpoint"] = self.best_checkpoint
            summary["selection_scope"] = "best_validation"
        else:
            summary.pop("best_checkpoint", None)
            checkpoints = list(
                (self._run_dir(trainer) / "checkpoints").glob("*.ckpt")
            )
            best = [
                checkpoint for checkpoint in checkpoints
                if checkpoint.name != "last.ckpt"
            ]
            if best and self.best_score is None:
                summary["best_checkpoint"] = str(
                    max(best, key=lambda item: item.stat().st_mtime).resolve()
                )
            summary["selection_scope"] = "best_validation"
        _atomic_json(path, summary)

    def state_dict(self):
        """Persist callback state so resume keeps the true all-rung optimum."""
        if self._trainer is not None:
            self._capture_best_checkpoint(self._trainer)
        return {
            "best_score": self.best_score,
            "best_checkpoint": self.best_checkpoint,
            "best_epoch": self.best_epoch,
            "best_global_step": self.best_global_step,
            "last_epoch": self.last_epoch,
            "last_global_step": self.last_global_step,
            "endpoint_only": self.endpoint_only,
        }

    def load_state_dict(self, state_dict):
        if bool(state_dict.get("endpoint_only", self.endpoint_only)) != self.endpoint_only:
            raise RuntimeError("JsonMetricsCallback endpoint_only changed across resume")
        self.best_score = state_dict.get("best_score")
        self.best_checkpoint = state_dict.get("best_checkpoint")
        self.best_epoch = state_dict.get("best_epoch")
        self.best_global_step = state_dict.get("best_global_step")
        self.last_epoch = state_dict.get("last_epoch")
        self.last_global_step = state_dict.get("last_global_step")

    def on_exception(self, trainer, pl_module, exception):
        if not trainer.is_global_zero:
            return
        run_dir = self._run_dir(trainer)
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "summary.json"
        summary = {}
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
        summary.update(
            status="failed",
            failed_at=datetime.now(timezone.utc).isoformat(),
            error_type=type(exception).__name__,
            error=str(exception),
        )
        _atomic_json(path, summary)
