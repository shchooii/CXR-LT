import torch
from typing import Any, Dict, Optional

from model.cxr_base import CxrLightningBase
from model.layers import Backbone
from model.loss import get_loss


class CxrModel(CxrLightningBase):
    """Single-backbone Basic model."""

    def __init__(
        self, lr, classes, loss_init_args: Dict[str, Any],
        timm_init_args: Dict[str, Any], loss_type="bce",
        loss_kwargs: Optional[Dict[str, Any]] = None,
        weight_decay=1e-4, warmup_steps=None, total_steps=None,
        warmup_ratio=0.03,
        tune_thresholds=True, threshold_min=0.05, threshold_max=0.95,
        threshold_steps=19,
    ):
        super().__init__(
            lr, classes, weight_decay, warmup_steps, total_steps, warmup_ratio,
            tune_thresholds, threshold_min, threshold_max, threshold_steps,
        )
        self.save_hyperparameters(ignore=["classes"])
        self.set_checkpoint_metadata(
            "basic", loss_type, compatible_variants=("baseline",)
        )
        self.backbone = Backbone(timm_init_args)
        main_loss_args = dict(loss_init_args)
        overlap = main_loss_args.keys() & (loss_kwargs or {}).keys()
        if overlap:
            raise ValueError(
                f"loss_kwargs duplicates shared loss_init_args: {sorted(overlap)}"
            )
        main_loss_args.update(loss_kwargs or {})
        self.criterion = get_loss(type=loss_type, **main_loss_args)
        self.hparams["resolved_loss"] = dict(self.criterion.resolved_config)

    def forward(self, image):
        return self.backbone(image)

    def inference_logits(self, image):
        return self(image)

    def shared_step(self, batch, phase):
        image, label = batch
        label = label.float()
        logits = self.inference_logits(image)
        loss = self.criterion(logits, label)
        return {
            "loss": loss,
            "pred": torch.sigmoid(logits.float()).detach(),
            "label": label.detach(),
        }
