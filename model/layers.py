import os
from pathlib import Path

import timm
import torch.nn as nn

from model.ml_decoder import MLDecoder
from positional_encodings.torch_encodings import PositionalEncoding2D, Summer


def _apply_2d_positional_encoding(features, positional_encoding):
    """Apply a channels-last 2D positional encoder to NCHW features."""
    if features.ndim != 4:
        raise ValueError(
            "2D positional encoding expects NCHW features, "
            f"got shape {tuple(features.shape)}"
        )
    features_nhwc = features.permute(0, 2, 3, 1)
    encoded_nhwc = positional_encoding(features_nhwc)
    return encoded_nhwc.permute(0, 3, 1, 2).contiguous()


def _create_timm_model(timm_init_args):
    init_args = dict(timm_init_args)
    disable_pretrained = os.environ.get("CXR_DISABLE_PRETRAINED", "0")
    if disable_pretrained.strip().lower() in {"1", "true", "yes", "on"}:
        init_args["pretrained"] = False
    elif init_args.get("pretrained", False):
        checkpoint = os.environ.get("CXR_BACKBONE_CHECKPOINT")
        if not checkpoint:
            raise RuntimeError(
                "pretrained training requires the pinned backbone artifact; "
                "use run_experiment.sh or set CXR_BACKBONE_CHECKPOINT after "
                "scripts/prepare_backbone.py verifies it"
            )
        # Do not dereference the Hugging Face snapshot symlink: timm uses the
        # `.safetensors` suffix to choose its non-pickle loader.
        checkpoint = Path(checkpoint).expanduser().absolute()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"backbone checkpoint does not exist: {checkpoint}")
        overlay = dict(init_args.get("pretrained_cfg_overlay") or {})
        overlay["file"] = str(checkpoint)
        init_args["pretrained_cfg_overlay"] = overlay
    return timm.create_model(**init_args)


class Backbone(nn.Module):
    """Single-backbone feature extractor and MLDecoder classifier."""

    def __init__(self, timm_init_args):
        super().__init__()
        self.model = _create_timm_model(timm_init_args)
        self.model.head = nn.Identity()
        self.pos_encoding = Summer(PositionalEncoding2D(768))
        self.head = MLDecoder(num_classes=26, initial_num_features=768)

    def forward(self, image):
        features = self.model(image)
        features = _apply_2d_positional_encoding(features, self.pos_encoding)
        return self.head(features)


class Backbone2(nn.Module):
    """Shared spatial feature extractor used by COMIC-S."""

    def __init__(self, timm_init_args):
        super().__init__()
        self.model = _create_timm_model(timm_init_args)
        self.model.head = nn.Identity()
        self.pos_encoding = Summer(PositionalEncoding2D(768))

    def forward(self, image):
        features = self.model(image)
        return _apply_2d_positional_encoding(features, self.pos_encoding)
