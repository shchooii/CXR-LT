import torch
import math
from typing import Any, Dict, Optional

from model.cxr_base import CxrLightningBase, HEAD_IDX
from model.layers import Backbone2
from model.loss import HeadTailBalancerLoss, get_loss
from model.ml_decoder import MLDecoder


class CxrModelCOMICS(CxrLightningBase):
    """COMIC-S: one shared backbone with head, tail, and balanced heads."""

    def __init__(
        self, lr, classes, loss_init_args: Dict[str, Any],
        timm_init_args: Dict[str, Any], loss_type="bce",
        loss_kwargs: Optional[Dict[str, Any]] = None,
        lambda_m=1.0, lambda_b=1.0, htb_gamma=2.0,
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
        self.set_checkpoint_metadata("comic-s", loss_type)
        self.lambda_m = float(lambda_m)
        self.lambda_b = float(lambda_b)
        if not math.isfinite(self.lambda_m) or self.lambda_m < 0.0:
            raise ValueError("lambda_m must be a non-negative finite number")
        if not math.isfinite(self.lambda_b) or self.lambda_b < 0.0:
            raise ValueError("lambda_b must be a non-negative finite number")
        if self.lambda_m == 0.0 and self.lambda_b == 0.0:
            raise ValueError("lambda_m and lambda_b cannot both be zero")

        head_indices = list(HEAD_IDX)
        tail_indices = [i for i in range(self.num_classes) if i not in head_indices]
        self.register_buffer("head_idx", torch.tensor(head_indices, dtype=torch.long))
        self.register_buffer("tail_idx", torch.tensor(tail_indices, dtype=torch.long))

        self.backbone = Backbone2(timm_init_args)
        self.head_classifier = MLDecoder(
            num_classes=len(head_indices), initial_num_features=768
        )
        self.tail_classifier = MLDecoder(
            num_classes=len(tail_indices), initial_num_features=768
        )
        self.balanced_classifier = MLDecoder(
            num_classes=self.num_classes, initial_num_features=768
        )
        main_loss_args = dict(loss_init_args)
        overlap = main_loss_args.keys() & (loss_kwargs or {}).keys()
        if overlap:
            raise ValueError(
                f"loss_kwargs duplicates shared loss_init_args: {sorted(overlap)}"
            )
        main_loss_args.update(loss_kwargs or {})
        self.criterion = get_loss(type=loss_type, **main_loss_args)
        self.hparams["resolved_loss"] = dict(self.criterion.resolved_config)
        htb_criterion = get_loss(
            type="mfm",
            class_instance_nums=loss_init_args["class_instance_nums"],
            total_instance_num=loss_init_args.get("total_instance_num"),
            reduction="none",
        )
        self.htb = HeadTailBalancerLoss(htb_criterion, gamma=htb_gamma)
        self.htb.resolved_config = {
            "class": self.htb.__class__.__name__,
            "gamma": self.htb.gamma,
            "eps": self.htb.eps,
            "criterion": dict(htb_criterion.resolved_config),
        }
        self.hparams["resolved_htb_loss"] = dict(self.htb.resolved_config)
        self.hparams["resolved_objective"] = {
            "lambda_m": self.lambda_m,
            "lambda_b": self.lambda_b,
            "htb_gamma": self.htb.gamma,
        }

    def _scatter(self, logits, indices):
        output = logits.new_zeros(logits.size(0), self.num_classes)
        output.index_copy_(1, indices, logits)
        return output

    def forward(self, image):
        features = self.backbone(image)
        head = self._scatter(self.head_classifier(features), self.head_idx)
        tail = self._scatter(self.tail_classifier(features), self.tail_idx)
        balanced = self.balanced_classifier(features)
        return head, tail, balanced

    def inference_logits(self, image):
        return self(image)[2]

    def shared_step(self, batch, phase):
        image, label = batch
        label = label.float()
        head, tail, balanced = self(image)
        modification_loss = self.criterion(balanced, label)
        balance_loss = self.htb(head, tail, balanced, label)
        loss = self.lambda_m * modification_loss + self.lambda_b * balance_loss
        return {
            "loss": loss,
            "loss_parts": {
                "loss_m": modification_loss.detach(),
                "loss_b": balance_loss.detach(),
            },
            "pred": torch.sigmoid(balanced.float()).detach(),
            "label": label.detach(),
        }
