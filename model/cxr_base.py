import re
import warnings
import math
from typing import Optional

import lightning.pytorch as pl
import torch
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW
from torchmetrics.functional.classification import binary_average_precision, binary_auroc
from transformers import get_cosine_schedule_with_warmup


SHOT_GROUPS = {
    "head": [0, 2, 4, 12, 14, 16, 20, 24],
    "medium": [1, 3, 5, 6, 8, 9, 10, 13, 15, 22],
    "tail": [7, 11, 17, 18, 19, 21, 23, 25],
}
HEAD_IDX = SHOT_GROUPS["head"]
MEDIUM_IDX = SHOT_GROUPS["medium"]
TAIL_IDX = SHOT_GROUPS["tail"]


def _safe_divide(numerator, denominator):
    return torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(1e-12),
        torch.zeros_like(numerator),
    )


def _nanmean(values):
    values = torch.stack(values)
    valid = torch.isfinite(values)
    if valid.any():
        return values[valid].mean()
    return values.new_tensor(float("nan"))


def _safe_ap(predictions, targets):
    if targets.sum() == 0:
        return predictions.new_tensor(float("nan"))
    return binary_average_precision(predictions, targets.long())


def _safe_auc(predictions, targets):
    if targets.min() == targets.max():
        return predictions.new_tensor(float("nan"))
    return binary_auroc(predictions, targets.long())


def _binary_ece(predictions, targets, num_bins=15):
    predictions = predictions.float().reshape(-1)
    targets = targets.float().reshape(-1)
    boundaries = torch.linspace(
        0.0, 1.0, num_bins + 1,
        device=predictions.device, dtype=predictions.dtype,
    )
    ece = predictions.new_tensor(0.0)
    for index in range(num_bins):
        lower, upper = boundaries[index], boundaries[index + 1]
        if index == 0:
            in_bin = (predictions >= lower) & (predictions <= upper)
        else:
            in_bin = (predictions > lower) & (predictions <= upper)
        if in_bin.any():
            fraction = in_bin.float().mean()
            confidence = predictions[in_bin].mean()
            accuracy = targets[in_bin].mean()
            ece = ece + fraction * (confidence - accuracy).abs()
    return ece


class CxrLightningBase(pl.LightningModule):
    """Shared optimization and long-tail multi-label evaluation for CXR models."""

    def __init__(
        self, lr, classes, weight_decay=1e-4, warmup_steps=0,
        total_steps: Optional[int] = None, warmup_ratio=0.0,
        tune_thresholds=True, threshold_min=0.05,
        threshold_max=0.95, threshold_steps=19,
    ):
        super().__init__()
        self.lr = float(lr)
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError("lr must be a positive finite number")
        self.classes = list(classes)
        self.num_classes = len(classes)
        if self.num_classes != 26:
            raise ValueError("CXR-LT model and shot groups expect exactly 26 classes")
        if len(set(self.classes)) != self.num_classes:
            raise ValueError("class names must be unique")
        self.weight_decay = float(weight_decay)
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight_decay must be a non-negative finite number")
        self.warmup_steps = None if warmup_steps is None else int(warmup_steps)
        self.total_steps = None if total_steps is None else int(total_steps)
        self.warmup_ratio = float(warmup_ratio)
        if self.total_steps is not None and self.total_steps <= 0:
            raise ValueError("total_steps must be positive when explicitly set")
        if self.warmup_steps is not None and self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must satisfy 0 <= warmup_ratio < 1")
        self.tune_thresholds = bool(tune_thresholds)
        self.threshold_min = float(threshold_min)
        self.threshold_max = float(threshold_max)
        self.threshold_steps = int(threshold_steps)
        if not (0.0 < self.threshold_min < self.threshold_max < 1.0):
            raise ValueError("threshold range must satisfy 0 < min < max < 1")
        if self.threshold_steps < 2:
            raise ValueError("threshold_steps must be at least 2")
        self.register_buffer("decision_thresholds", torch.full((self.num_classes,), 0.5))
        self.register_buffer("thresholds_fitted", torch.tensor(False))
        self.validation_step_outputs = []
        self.test_step_outputs = []

    def set_checkpoint_metadata(
        self, model_variant, loss_type, compatible_variants=(),
    ):
        self.model_variant = str(model_variant)
        self.compatible_model_variants = {
            self.model_variant, *(str(item) for item in compatible_variants)
        }
        self.loss_type = str(loss_type).lower().replace("-", "_")
        self.hparams["model_variant"] = self.model_variant
        self.hparams["loss_type"] = self.loss_type
        self.hparams["class_names"] = list(self.classes)
        self.hparams["loss_config_schema"] = 2

    def on_load_checkpoint(self, checkpoint):
        """Migrate checkpoints created before validation thresholds were stored."""
        hyperparameters = checkpoint.get("hyper_parameters", {})
        saved_variant = hyperparameters.get("model_variant")
        saved_loss = hyperparameters.get("loss_type")
        if saved_loss is None:
            old_loss_args = hyperparameters.get("loss_init_args", {})
            if isinstance(old_loss_args, dict):
                saved_loss = old_loss_args.get("type")
        saved_classes = hyperparameters.get("class_names")
        if saved_classes is None:
            saved_classes = hyperparameters.get("classes")
        if (
            saved_variant is not None
            and saved_variant not in self.compatible_model_variants
        ):
            raise ValueError(
                f"checkpoint model variant is {saved_variant!r}, but the requested "
                f"model is {self.model_variant!r}"
            )
        if (
            saved_loss is not None
            and str(saved_loss).lower().replace("-", "_") != self.loss_type
        ):
            raise ValueError(
                f"checkpoint loss is {saved_loss!r}, but the requested loss is "
                f"{self.loss_type!r}"
            )
        if saved_classes is not None and list(saved_classes) != self.classes:
            raise ValueError("checkpoint class names/order do not match the current config")
        if saved_classes is None:
            warnings.warn(
                "legacy checkpoint has no class-order metadata; verify that the "
                "26-class config order matches training",
                stacklevel=2,
            )
        saved_resolved_loss = hyperparameters.get("resolved_loss")
        current_resolved_loss = getattr(
            getattr(self, "criterion", None), "resolved_config", None
        )
        strict_loss_config = int(hyperparameters.get("loss_config_schema", 1)) >= 2

        def resolved_config_matches(saved, current):
            if saved is None or current is None:
                return True
            saved, current = dict(saved), dict(current)
            if strict_loss_config:
                return saved == current
            # Schema 1 did not serialize source class counts/total size. Every
            # field it did serialize must still agree; shared count inputs are
            # checked separately below.
            return all(current.get(name) == value for name, value in saved.items())

        saved_loss_init = hyperparameters.get("loss_init_args", {})
        current_loss_init = self.hparams.get("loss_init_args", {})
        for name in ("class_instance_nums", "total_instance_num"):
            saved_value = saved_loss_init.get(name)
            current_value = current_loss_init.get(name)
            if saved_value is not None and current_value is not None:
                if name == "class_instance_nums":
                    saved_value = [float(value) for value in saved_value]
                    current_value = [float(value) for value in current_value]
                else:
                    saved_value = float(saved_value)
                    current_value = float(current_value)
                if saved_value != current_value:
                    raise ValueError(
                        f"checkpoint {name} does not match the current config"
                    )

        if not resolved_config_matches(saved_resolved_loss, current_resolved_loss):
            raise ValueError(
                "checkpoint resolved loss hyperparameters do not match the "
                "current loss implementation/config"
            )
        saved_resolved_htb = hyperparameters.get("resolved_htb_loss")
        current_htb = getattr(self, "htb", None)
        current_resolved_htb = getattr(current_htb, "resolved_config", None)
        if strict_loss_config:
            htb_matches = resolved_config_matches(
                saved_resolved_htb, current_resolved_htb
            )
        else:
            # Schema 1 recorded only the inner MFM criterion, not the HTB
            # gamma/epsilon wrapper. Compare that legacy shape explicitly.
            current_inner_htb = getattr(
                getattr(current_htb, "criterion", None), "resolved_config", None
            )
            htb_matches = resolved_config_matches(
                saved_resolved_htb, current_inner_htb
            )
            saved_gamma = hyperparameters.get("htb_gamma")
            if saved_gamma is not None and current_htb is not None:
                htb_matches = htb_matches and (
                    float(saved_gamma) == float(current_htb.gamma)
                )
        if not htb_matches:
            raise ValueError(
                "checkpoint resolved HTB loss hyperparameters do not match the "
                "current implementation/config"
            )
        saved_objective = hyperparameters.get("resolved_objective")
        current_objective = self.hparams.get("resolved_objective")
        if (
            saved_objective is not None
            and current_objective is not None
            and dict(saved_objective) != dict(current_objective)
        ):
            raise ValueError(
                "checkpoint objective weights do not match the current config"
            )
        if saved_objective is None and current_objective is not None:
            for name in ("lambda_m", "lambda_b", "htb_gamma"):
                saved_value = hyperparameters.get(name)
                current_value = current_objective.get(name)
                if (
                    saved_value is not None
                    and current_value is not None
                    and float(saved_value) != float(current_value)
                ):
                    raise ValueError(
                        f"checkpoint {name} does not match the current config"
                    )

        state_dict = checkpoint.setdefault("state_dict", {})
        if "decision_thresholds" not in state_dict:
            state_dict["decision_thresholds"] = self.decision_thresholds.clone()
            warnings.warn(
                "checkpoint has no validation-tuned thresholds; fixed 0.5 metrics "
                "remain valid, but run validate and save a calibrated checkpoint "
                "before reporting *_valopt test metrics",
                stacklevel=2,
            )
        if "thresholds_fitted" not in state_dict:
            old_fitted = state_dict.pop("thresholds_calibrated", None)
            state_dict["thresholds_fitted"] = (
                old_fitted if old_fitted is not None else self.thresholds_fitted.clone()
            )

    def shared_step(self, batch, phase):
        raise NotImplementedError

    def inference_logits(self, image):
        """Return the balanced logits used for evaluation and prediction."""
        raise NotImplementedError

    def on_fit_start(self):
        """Fail before training when loss statistics and the split diverge."""
        datamodule = self.trainer.datamodule
        actual_count = getattr(datamodule, "train_instance_num", None)
        actual_class_counts = getattr(datamodule, "train_class_counts", None)
        configured = self.hparams.get("loss_init_args", {})
        expected_count = configured.get("total_instance_num")
        expected_class_counts = configured.get("class_instance_nums")
        if actual_count is None or actual_class_counts is None:
            raise ValueError(
                "official loss comparisons require a fixed, non-pseudo-label "
                "training split with auditable class counts"
            )
        if expected_count is not None and int(expected_count) != int(actual_count):
            raise ValueError(
                "loss total_instance_num does not match the resolved training "
                f"split: configured={expected_count}, actual={actual_count}"
            )
        if (
            expected_class_counts is not None
            and [int(value) for value in expected_class_counts]
            != [int(value) for value in actual_class_counts]
        ):
            raise ValueError(
                "loss class_instance_nums do not match the resolved training split"
            )

    def training_step(self, batch, batch_idx):
        result = self.shared_step(batch, "train")
        self.log("loss", result["loss"].detach(), prog_bar=True, on_step=True)
        self.log(
            "train_loss", result["loss"].detach(),
            prog_bar=False, on_step=False, on_epoch=True, sync_dist=True,
        )
        for name, value in result.get("loss_parts", {}).items():
            self.log(
                f"train_{name}", value, on_step=False, on_epoch=True, sync_dist=True
            )
        loss_parts = result.get("loss_parts", {})
        if "loss_m" in loss_parts and "loss_b" in loss_parts:
            loss_ratio = loss_parts["loss_m"] / loss_parts["loss_b"].clamp_min(1e-12)
            self.log(
                "train_loss_m_to_b_ratio", loss_ratio,
                on_step=False, on_epoch=True, sync_dist=True,
            )
        return result["loss"]

    def validation_step(self, batch, batch_idx):
        result = self.shared_step(batch, "val")
        self.log("val_loss", result["loss"].detach(), prog_bar=True, sync_dist=True)
        self.validation_step_outputs.append(result)

    def on_validation_epoch_end(self):
        self._log_epoch_metrics(self.validation_step_outputs, "val")
        self.validation_step_outputs.clear()

    def test_step(self, batch, batch_idx):
        result = self.shared_step(batch, "test")
        self.log("test_loss", result["loss"].detach(), prog_bar=True, sync_dist=True)
        self.test_step_outputs.append(result)

    def on_test_epoch_end(self):
        self._log_epoch_metrics(self.test_step_outputs, "test")
        self.test_step_outputs.clear()

    def predict_step(self, batch, batch_idx):
        image, label = batch
        if image.ndim == 4:
            prediction = torch.sigmoid(self.inference_logits(image).float())
            flipped = torch.sigmoid(
                self.inference_logits(image.flip(-1)).float()
            )
            return (prediction + flipped) / 2.0
        if image.ndim != 5:
            raise ValueError(
                f"predict expects [B,C,H,W] or [B,V,C,H,W], got {tuple(image.shape)}"
            )

        batch_size, num_views = image.shape[:2]
        flat_image = image.flatten(0, 1)
        valid_view = flat_image.abs().sum(dim=(1, 2, 3)) > 0
        flat_probability = image.new_zeros(
            (batch_size * num_views, self.num_classes), dtype=torch.float32
        )
        if valid_view.any():
            valid_image = flat_image[valid_view]
            prediction = torch.sigmoid(
                self.inference_logits(valid_image).float()
            )
            flipped = torch.sigmoid(
                self.inference_logits(valid_image.flip(-1)).float()
            )
            flat_probability[valid_view] = (prediction + flipped) / 2.0
        probability = flat_probability.view(batch_size, num_views, self.num_classes)
        view_count = valid_view.view(batch_size, num_views).sum(dim=1, keepdim=True)
        return probability.sum(dim=1) / view_count.clamp_min(1)

    def _evaluation_dataloader(self, prefix):
        dataloaders = (
            self.trainer.val_dataloaders
            if prefix == "val"
            else self.trainer.test_dataloaders
        )
        if isinstance(dataloaders, (list, tuple)):
            return dataloaders[0] if len(dataloaders) == 1 else None
        return dataloaders

    def _gather_outputs(self, outputs, prefix):
        predictions = torch.cat([item["pred"] for item in outputs]).float()
        targets = torch.cat([item["label"] for item in outputs]).bool()
        if self.trainer.world_size > 1:
            predictions = self.all_gather(predictions)
            targets = self.all_gather(targets.to(torch.uint8)).bool()
            dataloader = self._evaluation_dataloader(prefix)
            sampler = getattr(dataloader, "sampler", None)
            if (
                dataloader is not None
                and isinstance(sampler, DistributedSampler)
                and not sampler.drop_last
            ):
                dataset_size = len(dataloader.dataset)
                local_size = predictions.size(1)
                rank = torch.arange(
                    self.trainer.world_size, device=predictions.device
                )[:, None]
                local_position = torch.arange(
                    local_size, device=predictions.device
                )[None, :]
                valid = rank + local_position * self.trainer.world_size < dataset_size
                predictions = predictions[valid]
                targets = targets[valid]
            else:
                predictions = predictions.flatten(0, 1)
                targets = targets.flatten(0, 1)
        return predictions, targets

    def _classification_counts(self, predictions, targets, indices=None, thresholds=0.5):
        if not torch.is_tensor(thresholds):
            thresholds = predictions.new_tensor(float(thresholds))
        else:
            thresholds = thresholds.to(device=predictions.device, dtype=predictions.dtype)
        if indices is not None:
            predictions = predictions[:, indices]
            targets = targets[:, indices]
            if thresholds.ndim > 0:
                thresholds = thresholds[indices]
        predicted = predictions >= thresholds
        tp = (predicted & targets).sum(dim=0).float()
        fp = (predicted & ~targets).sum(dim=0).float()
        fn = (~predicted & targets).sum(dim=0).float()
        tn = (~predicted & ~targets).sum(dim=0).float()
        return tp, fp, fn, tn

    def _group_metrics(
        self, predictions, targets, ap_scores, auc_scores, indices, thresholds=0.5,
    ):
        tp, fp, fn, tn = self._classification_counts(
            predictions, targets, indices, thresholds
        )
        class_precision = _safe_divide(tp, tp + fp)
        class_recall = _safe_divide(tp, tp + fn)
        class_f1 = _safe_divide(2.0 * class_precision * class_recall, class_precision + class_recall)
        class_specificity = _safe_divide(tn, tn + fp)
        balanced_accuracy = 0.5 * (class_recall + class_specificity)
        overall_precision = _safe_divide(tp.sum(), tp.sum() + fp.sum())
        overall_recall = _safe_divide(tp.sum(), tp.sum() + fn.sum())
        overall_f1 = _safe_divide(
            2.0 * overall_precision * overall_recall,
            overall_precision + overall_recall,
        )
        class_precision_mean = class_precision.mean()
        class_recall_mean = class_recall.mean()
        group_predictions = predictions[:, indices].reshape(-1)
        group_targets = targets[:, indices].reshape(-1)
        return {
            "ap": _nanmean([ap_scores[i] for i in indices]),
            "auroc": _nanmean([auc_scores[i] for i in indices]),
            "cp": class_precision_mean,
            "cr": class_recall_mean,
            "cf1": _safe_divide(
                2.0 * class_precision_mean * class_recall_mean,
                class_precision_mean + class_recall_mean,
            ),
            "macro_f1": class_f1.mean(),
            "balanced_accuracy": balanced_accuracy.mean(),
            "micro_ap": _safe_ap(group_predictions, group_targets),
            "micro_auroc": _safe_auc(group_predictions, group_targets),
            "op": overall_precision,
            "or": overall_recall,
            "of1": overall_f1,
            "valid_ap_classes": torch.isfinite(
                torch.stack([ap_scores[i] for i in indices])
            ).sum().float(),
            "valid_auc_classes": torch.isfinite(
                torch.stack([auc_scores[i] for i in indices])
            ).sum().float(),
        }

    def _top_k_metrics(self, predictions, targets, k):
        k = min(k, predictions.size(1))
        indices = predictions.topk(k, dim=1).indices
        hits = targets.gather(1, indices).float().sum(dim=1)
        precision = (hits / k).mean()
        positive_count = targets.sum(dim=1).float()
        valid = positive_count > 0
        recall = (hits[valid] / positive_count[valid]).mean() if valid.any() else hits.new_tensor(0.0)
        return precision, recall

    @torch.no_grad()
    def _find_validation_thresholds(self, predictions, targets):
        grid = torch.linspace(
            self.threshold_min,
            self.threshold_max,
            self.threshold_steps,
            device=predictions.device,
            dtype=predictions.dtype,
        )
        thresholds = predictions.new_full((self.num_classes,), 0.5)
        for index in range(self.num_classes):
            class_targets = targets[:, index]
            if class_targets.sum() == 0 or (~class_targets).sum() == 0:
                continue
            class_predictions = predictions[:, index, None] >= grid[None, :]
            tp = (class_predictions & class_targets[:, None]).sum(dim=0).float()
            fp = (class_predictions & ~class_targets[:, None]).sum(dim=0).float()
            fn = (~class_predictions & class_targets[:, None]).sum(dim=0).float()
            f1 = _safe_divide(2.0 * tp, 2.0 * tp + fp + fn)
            best = f1 == f1.max()
            distance = (grid - 0.5).abs().masked_fill(~best, torch.inf)
            thresholds[index] = grid[distance.argmin()]
        return thresholds

    def _valopt_metrics(self, predictions, targets, prefix, thresholds):
        tp, fp, fn, _ = self._classification_counts(
            predictions, targets, thresholds=thresholds
        )
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2.0 * precision * recall, precision + recall)
        overall_precision = _safe_divide(tp.sum(), tp.sum() + fp.sum())
        overall_recall = _safe_divide(tp.sum(), tp.sum() + fn.sum())
        overall_f1 = _safe_divide(
            2.0 * overall_precision * overall_recall,
            overall_precision + overall_recall,
        )
        metrics = {
            f"{prefix}_precision_macro_valopt": precision.mean(),
            f"{prefix}_recall_macro_valopt": recall.mean(),
            f"{prefix}_f1_macro_valopt": f1.mean(),
            f"{prefix}_precision_micro_valopt": overall_precision,
            f"{prefix}_recall_micro_valopt": overall_recall,
            f"{prefix}_f1_micro_valopt": overall_f1,
            f"{prefix}_threshold_mean": thresholds.mean(),
            f"{prefix}_threshold_min": thresholds.min(),
            f"{prefix}_threshold_max": thresholds.max(),
        }
        for group_name, indices in SHOT_GROUPS.items():
            group_tp, group_fp, group_fn, _ = self._classification_counts(
                predictions, targets, indices, thresholds
            )
            group_precision = _safe_divide(group_tp, group_tp + group_fp)
            group_recall = _safe_divide(group_tp, group_tp + group_fn)
            group_f1 = _safe_divide(
                2.0 * group_precision * group_recall,
                group_precision + group_recall,
            )
            group_op = _safe_divide(group_tp.sum(), group_tp.sum() + group_fp.sum())
            group_or = _safe_divide(group_tp.sum(), group_tp.sum() + group_fn.sum())
            metrics[f"{prefix}_{group_name}_f1_macro_valopt"] = group_f1.mean()
            metrics[f"{prefix}_{group_name}_f1_micro_valopt"] = _safe_divide(
                2.0 * group_op * group_or, group_op + group_or
            )
        for index, class_name in enumerate(self.classes):
            safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", class_name).strip("_")
            metrics[f"{prefix}_class/{safe_name}_f1_valopt"] = f1[index]
            metrics[f"{prefix}_class/{safe_name}_threshold"] = thresholds[index]
        return metrics

    def _calibration_metrics(self, predictions, targets, prefix):
        squared_error = (predictions - targets.float()).square()
        class_brier = squared_error.mean(dim=0)
        positive_count = targets.sum(dim=0).float()
        negative_count = (~targets).sum(dim=0).float()
        nan = class_brier.new_full(class_brier.shape, float("nan"))
        positive_brier = torch.where(
            positive_count > 0,
            (squared_error * targets).sum(dim=0) / positive_count.clamp_min(1.0),
            nan,
        )
        negative_brier = torch.where(
            negative_count > 0,
            (squared_error * ~targets).sum(dim=0) / negative_count.clamp_min(1.0),
            nan,
        )
        balanced_brier = 0.5 * (positive_brier + negative_brier)
        class_ece = torch.stack([
            _binary_ece(predictions[:, index], targets[:, index])
            for index in range(self.num_classes)
        ])
        metrics = {
            f"{prefix}_brier_micro": squared_error.mean(),
            f"{prefix}_brier_positive_macro": _nanmean(list(positive_brier)),
            f"{prefix}_brier_negative_macro": _nanmean(list(negative_brier)),
            f"{prefix}_brier_balanced_macro": _nanmean(list(balanced_brier)),
            f"{prefix}_ece_macro": class_ece.mean(),
            f"{prefix}_ece_micro": _binary_ece(predictions, targets),
        }
        for group_name, indices in SHOT_GROUPS.items():
            metrics[f"{prefix}_{group_name}_brier"] = class_brier[indices].mean()
            metrics[f"{prefix}_{group_name}_brier_positive"] = _nanmean(
                list(positive_brier[indices])
            )
            metrics[f"{prefix}_{group_name}_brier_negative"] = _nanmean(
                list(negative_brier[indices])
            )
            metrics[f"{prefix}_{group_name}_brier_balanced"] = _nanmean(
                list(balanced_brier[indices])
            )
            metrics[f"{prefix}_{group_name}_ece"] = class_ece[indices].mean()
        return (
            metrics, class_brier, positive_brier, negative_brier,
            balanced_brier, class_ece,
        )

    def _log_epoch_metrics(self, outputs, prefix):
        if not outputs:
            return
        predictions, targets = self._gather_outputs(outputs, prefix)
        ap_scores, auc_scores = [], []
        for index in range(self.num_classes):
            ap_scores.append(_safe_ap(predictions[:, index], targets[:, index]))
            auc_scores.append(_safe_auc(predictions[:, index], targets[:, index]))

        tp, fp, fn, tn = self._classification_counts(
            predictions, targets, thresholds=0.5
        )
        class_precision = _safe_divide(tp, tp + fp)
        class_recall = _safe_divide(tp, tp + fn)
        class_f1 = _safe_divide(2.0 * class_precision * class_recall, class_precision + class_recall)
        class_specificity = _safe_divide(tn, tn + fp)
        balanced_accuracy = 0.5 * (class_recall + class_specificity)
        class_precision_mean = class_precision.mean()
        class_recall_mean = class_recall.mean()
        class_f1_from_pr = _safe_divide(
            2.0 * class_precision_mean * class_recall_mean,
            class_precision_mean + class_recall_mean,
        )
        overall_precision = _safe_divide(tp.sum(), tp.sum() + fp.sum())
        overall_recall = _safe_divide(tp.sum(), tp.sum() + fn.sum())
        overall_f1 = _safe_divide(
            2.0 * overall_precision * overall_recall,
            overall_precision + overall_recall,
        )

        predicted = predictions >= 0.5
        sample_tp = (predicted & targets).sum(dim=1).float()
        sample_fp = (predicted & ~targets).sum(dim=1).float()
        sample_fn = (~predicted & targets).sum(dim=1).float()
        sample_f1 = _safe_divide(2.0 * sample_tp, 2.0 * sample_tp + sample_fp + sample_fn).mean()

        metrics = {
            f"{prefix}_ap": _nanmean(ap_scores),
            f"{prefix}_map_macro": _nanmean(ap_scores),
            f"{prefix}_auroc": _nanmean(auc_scores),
            f"{prefix}_mauroc_macro": _nanmean(auc_scores),
            f"{prefix}_micro_ap": _safe_ap(predictions.reshape(-1), targets.reshape(-1)),
            f"{prefix}_micro_auroc": _safe_auc(predictions.reshape(-1), targets.reshape(-1)),
            f"{prefix}_cp": class_precision_mean,
            f"{prefix}_precision_macro_0p5": class_precision_mean,
            f"{prefix}_cr": class_recall_mean,
            f"{prefix}_recall_macro_0p5": class_recall_mean,
            f"{prefix}_specificity_macro_0p5": class_specificity.mean(),
            f"{prefix}_cf1": class_f1_from_pr,
            f"{prefix}_macro_f1": class_f1.mean(),
            f"{prefix}_f1_macro_0p5": class_f1.mean(),
            f"{prefix}_balanced_accuracy_macro_0p5": balanced_accuracy.mean(),
            f"{prefix}_op": overall_precision,
            f"{prefix}_precision_micro_0p5": overall_precision,
            f"{prefix}_or": overall_recall,
            f"{prefix}_recall_micro_0p5": overall_recall,
            f"{prefix}_of1": overall_f1,
            f"{prefix}_f1_micro_0p5": overall_f1,
            f"{prefix}_sample_f1": sample_f1,
            f"{prefix}_exact_match": (predicted == targets).all(dim=1).float().mean(),
            f"{prefix}_hamming_loss": (predicted != targets).float().mean(),
            f"{prefix}_valid_ap_classes": torch.isfinite(
                torch.stack(ap_scores)
            ).sum().float(),
            f"{prefix}_valid_auc_classes": torch.isfinite(
                torch.stack(auc_scores)
            ).sum().float(),
        }

        group_results = {}
        for group_name, indices in SHOT_GROUPS.items():
            result = self._group_metrics(
                predictions, targets, ap_scores, auc_scores, indices, thresholds=0.5
            )
            group_results[group_name] = result
            for metric_name, value in result.items():
                metrics[f"{prefix}_{group_name}_{metric_name}"] = value
            metrics[f"{prefix}_{group_name}_map"] = result["ap"]
            metrics[f"{prefix}_{group_name}_mauroc"] = result["auroc"]
            metrics[f"{prefix}_{group_name}_f1_macro_0p5"] = result["macro_f1"]
            metrics[f"{prefix}_{group_name}_f1_micro_0p5"] = result["of1"]
        metrics[f"{prefix}_shot_avg_ap"] = torch.stack(
            [group_results[name]["ap"] for name in SHOT_GROUPS]
        ).mean()
        metrics[f"{prefix}_head_tail_ap_gap"] = (
            group_results["head"]["ap"] - group_results["tail"]["ap"]
        )

        (
            calibration, class_brier, positive_brier, negative_brier,
            balanced_brier, class_ece,
        ) = self._calibration_metrics(predictions, targets, prefix)
        metrics.update(calibration)

        for k in (1, 3, 5):
            precision_at_k, recall_at_k = self._top_k_metrics(predictions, targets, k)
            metrics[f"{prefix}_p_at_{k}"] = precision_at_k
            metrics[f"{prefix}_r_at_{k}"] = recall_at_k

        for index, class_name in enumerate(self.classes):
            safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", class_name).strip("_")
            metrics[f"{prefix}_class/{safe_name}_ap"] = ap_scores[index]
            metrics[f"{prefix}_class/{safe_name}_auroc"] = auc_scores[index]
            metrics[f"{prefix}_class/{safe_name}_f1_0p5"] = class_f1[index]
            metrics[f"{prefix}_class/{safe_name}_brier"] = class_brier[index]
            metrics[f"{prefix}_class/{safe_name}_brier_positive"] = positive_brier[index]
            metrics[f"{prefix}_class/{safe_name}_brier_negative"] = negative_brier[index]
            metrics[f"{prefix}_class/{safe_name}_brier_balanced"] = balanced_brier[index]
            metrics[f"{prefix}_class/{safe_name}_ece"] = class_ece[index]

        if self.tune_thresholds:
            if prefix == "val":
                tuned = self._find_validation_thresholds(predictions, targets)
                if not self.trainer.sanity_checking:
                    self.decision_thresholds.copy_(tuned.to(self.decision_thresholds))
                    self.thresholds_fitted.fill_(True)
                thresholds = tuned
            elif bool(self.thresholds_fitted.item()):
                thresholds = self.decision_thresholds.to(
                    device=predictions.device, dtype=predictions.dtype
                )
            else:
                thresholds = None
                if self.trainer.is_global_zero:
                    warnings.warn(
                        "test checkpoint has no validation-tuned thresholds; "
                        "skipping *_valopt metrics",
                        stacklevel=2,
                    )
            if thresholds is not None:
                metrics.update(
                    self._valopt_metrics(predictions, targets, prefix, thresholds)
                )

        self.log_dict(metrics, prog_bar=False, sync_dist=False)
        if self.trainer.is_global_zero:
            print(
                f"[{prefix.upper()}] mAP={metrics[f'{prefix}_ap']:.5f} "
                f"mAUC={metrics[f'{prefix}_auroc']:.5f} "
                f"OF1={metrics[f'{prefix}_of1']:.5f} "
                f"H/M/T mAP="
                f"{metrics[f'{prefix}_head_ap']:.5f}/"
                f"{metrics[f'{prefix}_medium_ap']:.5f}/"
                f"{metrics[f'{prefix}_tail_ap']:.5f}"
            )
            if f"{prefix}_f1_macro_valopt" in metrics:
                print(
                    f"[{prefix.upper()}-VALOPT] "
                    f"macro-F1={metrics[f'{prefix}_f1_macro_valopt']:.5f} "
                    f"micro-F1={metrics[f'{prefix}_f1_micro_valopt']:.5f} "
                    f"threshold(mean/min/max)="
                    f"{metrics[f'{prefix}_threshold_mean']:.3f}/"
                    f"{metrics[f'{prefix}_threshold_min']:.3f}/"
                    f"{metrics[f'{prefix}_threshold_max']:.3f}"
                )

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        estimated_steps = int(self.trainer.estimated_stepping_batches)
        total_steps = self.total_steps or estimated_steps
        if total_steps <= 0:
            raise RuntimeError("trainer estimated no optimizer steps")
        warmup_steps = self.warmup_steps
        if warmup_steps is None:
            warmup_steps = round(total_steps * self.warmup_ratio)
        if warmup_steps >= total_steps:
            raise ValueError("warmup_steps must be smaller than total training steps")
        self.hparams["resolved_optimizer"] = {
            "class": "AdamW",
            "lr": self.lr,
            "weight_decay": self.weight_decay,
        }
        self.hparams["resolved_scheduler"] = {
            "class": "cosine_with_warmup",
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "estimated_steps": estimated_steps,
        }
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, warmup_steps, total_steps
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
