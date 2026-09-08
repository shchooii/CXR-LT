"""Unified multi-label losses used by all CXR model variants.

Every loss accepts logits and binary targets shaped ``[batch, classes]`` and
returns a scalar by default. There is no external ``weighted`` switch: a loss
uses class frequency only when that weighting is intrinsic to its definition.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_REDUCTIONS = {"none", "mean", "sum"}


def _validate_reduction(reduction):
    if not isinstance(reduction, str) or reduction not in _REDUCTIONS:
        raise ValueError(f"invalid reduction {reduction!r}")


def _finite_float(name, value):
    """Return a Python float while rejecting booleans and non-finite values."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _nonnegative_float(name, value):
    value = _finite_float(name, value)
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _positive_float(name, value):
    value = _finite_float(name, value)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value


def _closed_open_unit_float(name, value):
    value = _finite_float(name, value)
    if not 0.0 <= value < 1.0:
        raise ValueError(f"{name} must be in [0, 1)")
    return value


def _open_unit_float(name, value):
    value = _finite_float(name, value)
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1)")
    return value


def _validated_class_counts(class_instance_nums):
    """Return validated FP64 counts before any lossy buffer conversion."""
    try:
        counts = torch.as_tensor(class_instance_nums, dtype=torch.float64)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(
            "class_instance_nums must be a non-empty positive finite 1D sequence"
        ) from exc
    if (
        counts.ndim != 1
        or counts.numel() == 0
        or not bool(torch.isfinite(counts).all().item())
        or bool(torch.any(counts <= 0).item())
    ):
        raise ValueError(
            "class_instance_nums must be a non-empty positive finite 1D sequence"
        )
    return counts.detach().clone()


def _class_counts_tensor(class_instance_nums):
    """Validate class counts before deriving any frequency-based buffers."""
    counts = _validated_class_counts(class_instance_nums).to(dtype=torch.float32)
    if not bool(torch.isfinite(counts).all().item()):
        raise ValueError("class_instance_nums are outside the supported numeric range")
    return counts


def _canonical_counts(class_instance_nums):
    """Create a stable, JSON/YAML-safe representation of source class counts."""
    counts = _validated_class_counts(class_instance_nums).to(device="cpu")
    return [int(value) if value.is_integer() else value for value in counts.tolist()]


def _reduce(loss, reduction):
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


class BinaryCrossEntropyLoss(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        _validate_reduction(reduction)
        self.reduction = reduction

    def forward(self, logits, targets):
        return F.binary_cross_entropy_with_logits(
            logits.float(), targets.float(), reduction=self.reduction
        )


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction="mean"):
        super().__init__()
        _validate_reduction(reduction)
        self.gamma = _nonnegative_float("gamma", gamma)
        self.alpha = None
        if alpha is not None:
            self.alpha = _finite_float("alpha", alpha)
            if not 0.0 <= self.alpha <= 1.0:
                raise ValueError("alpha must be in [0, 1]")
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        loss = (1.0 - pt).pow(self.gamma) * bce
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            loss = alpha_t * loss
        return _reduce(loss, self.reduction)


class HillLoss(nn.Module):
    """Hill loss for multi-label learning with missing labels."""

    def __init__(self, lamb=1.5, margin=1.0, gamma=2.0, eps=1e-8, reduction="mean"):
        super().__init__()
        _validate_reduction(reduction)
        self.lamb = _finite_float("lamb", lamb)
        if self.lamb < 1.0:
            raise ValueError("lamb must be at least 1")
        self.margin = _nonnegative_float("margin", margin)
        self.gamma = _nonnegative_float("gamma", gamma)
        self.eps = _open_unit_float("eps", eps)
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        pred_pos = torch.sigmoid(logits - self.margin)
        pred_neg = torch.sigmoid(logits)
        focal_weight = ((1.0 - pred_pos) * targets + (1.0 - targets)).pow(self.gamma)
        positive = targets * torch.log(pred_pos.clamp_min(self.eps))
        negative = (1.0 - targets) * -(self.lamb - pred_neg) * pred_neg.square()
        return _reduce(-(positive + negative) * focal_weight, self.reduction)


class AsymmetricLoss(nn.Module):
    def __init__(
        self, gamma_neg=4.0, gamma_pos=1.0, clip=0.05, eps=1e-8,
        reduction="mean",
    ):
        super().__init__()
        _validate_reduction(reduction)
        self.gamma_neg = _nonnegative_float("gamma_neg", gamma_neg)
        self.gamma_pos = _nonnegative_float("gamma_pos", gamma_pos)
        self.clip = _closed_open_unit_float("clip", clip)
        self.eps = _open_unit_float("eps", eps)
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        pos_prob = torch.sigmoid(logits)
        neg_prob = 1.0 - pos_prob
        if self.clip > 0:
            neg_prob = (neg_prob + self.clip).clamp(max=1.0)

        loss = targets * torch.log(pos_prob.clamp_min(self.eps))
        loss = loss + (1.0 - targets) * torch.log(neg_prob.clamp_min(self.eps))
        with torch.no_grad():
            pt = pos_prob * targets + neg_prob * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            weight = (1.0 - pt).clamp_min(0.0).pow(gamma)
        return _reduce(-loss * weight, self.reduction)


class AsymmetricPolynomialLoss(nn.Module):
    def __init__(
        self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8,
        epsilon_pos=1.0, epsilon_neg=0.0, epsilon_pos_pow=-2.5,
        reduction="mean",
    ):
        super().__init__()
        _validate_reduction(reduction)
        self.gamma_neg = _nonnegative_float("gamma_neg", gamma_neg)
        self.gamma_pos = _nonnegative_float("gamma_pos", gamma_pos)
        self.clip = _closed_open_unit_float("clip", clip)
        self.eps = _open_unit_float("eps", eps)
        # These polynomial coefficients intentionally permit either sign, but
        # NaN/Inf would poison the objective immediately.
        self.epsilon_pos = _finite_float("epsilon_pos", epsilon_pos)
        self.epsilon_neg = _finite_float("epsilon_neg", epsilon_neg)
        self.epsilon_pos_pow = _finite_float("epsilon_pos_pow", epsilon_pos_pow)
        self.detach_focal_weight = True
        self.reduction = reduction

    def _polynomial_terms(self, logits, targets):
        pos_prob = torch.sigmoid(logits)
        neg_prob = 1.0 - pos_prob
        if self.clip > 0:
            neg_prob = (neg_prob + self.clip).clamp(max=1.0)
        pos = targets * (
            torch.log(pos_prob.clamp_min(self.eps))
            + self.epsilon_pos * (1.0 - pos_prob)
            + 0.5 * self.epsilon_pos_pow * (1.0 - pos_prob).square()
        )
        neg = (1.0 - targets) * (
            torch.log(neg_prob.clamp_min(self.eps))
            + self.epsilon_neg * neg_prob
        )
        return pos_prob, neg_prob, pos, neg

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        pos_prob, neg_prob, pos, neg = self._polynomial_terms(logits, targets)
        with torch.no_grad():
            pt = pos_prob * targets + neg_prob * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            weight = (1.0 - pt).clamp_min(0.0).pow(gamma)
        return _reduce(-(pos + neg) * weight, self.reduction)


class RobustAsymmetricLoss(AsymmetricPolynomialLoss):
    """RAL from "Robust Asymmetric Loss for Multi-Label Long-Tailed Learning"."""

    def __init__(self, lamb=1.5, **kwargs):
        super().__init__(**kwargs)
        self.lamb = _finite_float("lamb", lamb)
        if self.lamb < 1.0:
            raise ValueError("lamb must be at least 1")
        self.detach_focal_weight = False

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        raw_prob = torch.sigmoid(logits)
        pos_prob, neg_prob, pos, neg = self._polynomial_terms(logits, targets)
        hill = (self.lamb - raw_prob) * raw_prob.square() * (self.lamb - neg_prob)
        neg = neg * hill
        # The released RAL training configuration keeps gradients through its
        # asymmetric focal modifier (unlike the common ASL implementation).
        pt = pos_prob * targets + neg_prob * (1.0 - targets)
        gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
        weight = (1.0 - pt).clamp_min(0.0).pow(gamma)
        return _reduce(-(pos + neg) * weight, self.reduction)


class MultiGrainedFocalLoss(nn.Module):
    """COMIC multi-grained focal modifier without reflective label correction."""

    def __init__(
        self, class_instance_nums, gamma_neg=4.0, gamma_pos=0.0,
        clip=0.05, eps=1e-8, reduction="mean",
    ):
        super().__init__()
        _validate_reduction(reduction)
        counts = _class_counts_tensor(class_instance_nums)
        self.gamma_neg = _nonnegative_float("gamma_neg", gamma_neg)
        self.gamma_pos = _nonnegative_float("gamma_pos", gamma_pos)
        self.clip = _closed_open_unit_float("clip", clip)
        self.eps = _open_unit_float("eps", eps)
        probability = counts / counts.sum()
        probability = probability / probability.max()
        class_weight = (-torch.log(probability.clamp_min(self.eps)) + 1.0).pow(
            1.0 / 6.0
        )
        self.register_buffer("class_weight", class_weight)
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        pos_prob = torch.sigmoid(logits)
        neg_prob = 1.0 - pos_prob
        if self.clip > 0:
            neg_prob = (neg_prob + self.clip).clamp(max=1.0)
        weight = self.class_weight.to(device=logits.device, dtype=logits.dtype)
        loss = targets * torch.log(pos_prob.clamp_min(self.eps))
        loss = loss + (1.0 - targets) * torch.log(neg_prob.clamp_min(self.eps))
        with torch.no_grad():
            pt = pos_prob * targets + neg_prob * (1.0 - targets)
            gamma = self.gamma_pos * targets + (self.gamma_neg + weight) * (1.0 - targets)
            focal_weight = (1.0 - pt).clamp_min(0.0).pow(gamma)
        return _reduce(-loss * weight * focal_weight, self.reduction)


class HeadTailBalancerLoss(nn.Module):
    """Balance head/tail predictions around the balanced prediction."""

    def __init__(self, criterion, gamma=2.0, eps=1e-8):
        super().__init__()
        if not isinstance(criterion, nn.Module):
            raise ValueError("criterion must be a torch.nn.Module")
        self.criterion = criterion
        self.gamma = _nonnegative_float("gamma", gamma)
        eps = _positive_float("eps", eps)
        if eps >= 0.5:
            raise ValueError("eps must be smaller than 0.5")
        # 1 - 1e-8 rounds to 1.0 in FP32 and makes logit(1) infinite.
        self.eps = max(eps, 1e-6)

    def forward(self, head_logits, tail_logits, balanced_logits, targets):
        with torch.no_grad():
            head_difficulty = self.criterion(head_logits, targets).pow(self.gamma)
            tail_difficulty = self.criterion(tail_logits, targets).pow(self.gamma)
            denominator = head_difficulty + tail_difficulty + self.eps
            head_weight = head_difficulty / denominator
            tail_weight = tail_difficulty / denominator

        balanced_prob = torch.sigmoid(balanced_logits.float())
        head_prob = torch.sigmoid(head_logits.float()) * balanced_prob
        tail_prob = torch.sigmoid(tail_logits.float()) * balanced_prob
        head_fused_logits = torch.logit(head_prob.clamp(self.eps, 1.0 - self.eps))
        tail_fused_logits = torch.logit(tail_prob.clamp(self.eps, 1.0 - self.eps))
        head_loss = self.criterion(head_fused_logits, targets)
        tail_loss = self.criterion(tail_fused_logits, targets)
        return (head_weight * head_loss + tail_weight * tail_loss).mean()


class ClassBalancedLoss(nn.Module):
    """Effective-number class-balanced BCE."""

    def __init__(self, class_instance_nums, beta=0.9999, reduction="mean", eps=1e-8):
        super().__init__()
        _validate_reduction(reduction)
        counts = _class_counts_tensor(class_instance_nums)
        self.beta = _closed_open_unit_float("beta", beta)
        self.eps = _open_unit_float("eps", eps)
        effective_weight = (1.0 - self.beta) / (
            1.0 - self.beta ** counts
        ).clamp_min(self.eps)
        effective_weight = effective_weight / effective_weight.mean()
        self.register_buffer("class_weight", effective_weight)
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.float()
        weight = self.class_weight.to(device=logits.device, dtype=logits.dtype)
        loss = F.binary_cross_entropy_with_logits(
            logits, targets.float(), reduction="none"
        ) * weight
        return _reduce(loss, self.reduction)


class DistributionBalancedLoss(nn.Module):
    """Distribution-Balanced loss with rebalancing, focal, and logit regularization."""

    def __init__(
        self, class_instance_nums, total_instance_num, map_alpha=0.1,
        map_beta=10.0, map_gamma=0.2, focal_gamma=2.0,
        balance_param=2.0, neg_scale=2.0, init_bias=0.05,
        reduction="mean", eps=1e-8,
    ):
        super().__init__()
        _validate_reduction(reduction)
        frequency = _class_counts_tensor(class_instance_nums)
        self.total_instance_num = _positive_float(
            "total_instance_num", total_instance_num
        )
        if bool(torch.any(frequency >= self.total_instance_num).item()):
            raise ValueError("total_instance_num must exceed every class count")
        self.map_alpha = _nonnegative_float("map_alpha", map_alpha)
        self.map_beta = _positive_float("map_beta", map_beta)
        self.map_gamma = _nonnegative_float("map_gamma", map_gamma)
        self.focal_gamma = _nonnegative_float("focal_gamma", focal_gamma)
        self.balance_param = _positive_float("balance_param", balance_param)
        self.neg_scale = _positive_float("neg_scale", neg_scale)
        self.init_bias = _nonnegative_float("init_bias", init_bias)
        self.eps = _open_unit_float("eps", eps)
        self.register_buffer("frequency", frequency)
        self.register_buffer("frequency_inverse", frequency.reciprocal())
        prior_bias = -torch.log(self.total_instance_num / frequency - 1.0)
        self.register_buffer(
            "prior_bias", prior_bias * self.init_bias / self.neg_scale
        )
        self.reduction = reduction

    def _rebalance_weight(self, targets):
        repeat_rate = (targets * self.frequency_inverse).sum(dim=1, keepdim=True)
        positive_weight = self.frequency_inverse.unsqueeze(0) / repeat_rate.clamp_min(self.eps)
        return torch.sigmoid(
            self.map_beta * (positive_weight - self.map_gamma)
        ) + self.map_alpha

    def _negative_scale(self, logits, targets):
        return logits.new_full((logits.size(1),), self.neg_scale)

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        weight = self._rebalance_weight(targets)
        negative_scale = self._negative_scale(logits, targets).clamp_min(self.eps)
        regularized_logits = logits + self.prior_bias.to(logits.dtype)
        regularized_logits = (
            regularized_logits * targets
            + regularized_logits * (1.0 - targets) * negative_scale
        )
        weight = weight * targets + weight * (1.0 - targets) / negative_scale
        bce = F.binary_cross_entropy_with_logits(
            regularized_logits, targets, reduction="none"
        )
        pt = torch.exp(-F.binary_cross_entropy_with_logits(
            regularized_logits, targets, reduction="none"
        ))
        loss = self.balance_param * (1.0 - pt).pow(self.focal_gamma) * bce * weight
        return _reduce(loss, self.reduction)


class ProbabilityGuidedLoss(DistributionBalancedLoss):
    """PG loss: DB reweighting + probability rebalancing + adaptive focal.

    This is a repaired, device-agnostic port of the paper's PR/APAF equations
    and the official COCO-LT configuration.  The public reference file contains
    syntax errors and undefined variables, so the implementation follows the
    stated equations instead of copying that file literally.
    """

    def __init__(
        self, class_instance_nums, total_instance_num, map_alpha=0.1,
        map_beta=10.0, map_gamma=0.2, focal_gamma=2.0,
        balance_param=2.0, neg_scale=2.0, init_bias=0.05,
        positive_logit_scale=2.0, negative_logit_scale=4.0,
        positive_weight_scale=1.0, negative_weight_scale=2.0,
        adaptive_min=0.25, adaptive_max=4.0, group_fraction=0.3,
        reduction="mean", eps=1e-8,
    ):
        positive_logit_scale = _positive_float(
            "positive_logit_scale", positive_logit_scale
        )
        negative_logit_scale = _positive_float(
            "negative_logit_scale", negative_logit_scale
        )
        positive_weight_scale = _positive_float(
            "positive_weight_scale", positive_weight_scale
        )
        negative_weight_scale = _positive_float(
            "negative_weight_scale", negative_weight_scale
        )
        adaptive_min = _positive_float("adaptive_min", adaptive_min)
        adaptive_max = _positive_float("adaptive_max", adaptive_max)
        group_fraction = _finite_float("group_fraction", group_fraction)
        if not 0.0 < group_fraction < 0.5:
            raise ValueError("group_fraction must be between 0 and 0.5")
        if adaptive_min > adaptive_max:
            raise ValueError("adaptive_min must not exceed adaptive_max")
        super().__init__(
            class_instance_nums=class_instance_nums,
            total_instance_num=total_instance_num,
            map_alpha=map_alpha,
            map_beta=map_beta,
            map_gamma=map_gamma,
            focal_gamma=focal_gamma,
            balance_param=balance_param,
            neg_scale=neg_scale,
            init_bias=init_bias,
            reduction=reduction,
            eps=eps,
        )
        self.positive_logit_scale = positive_logit_scale
        self.negative_logit_scale = negative_logit_scale
        self.positive_weight_scale = positive_weight_scale
        self.negative_weight_scale = negative_weight_scale
        self.adaptive_min = adaptive_min
        self.adaptive_max = adaptive_max
        self.group_fraction = group_fraction

        # PGL replaces an undefined per-class probability with the mean of its
        # head/medium/tail group.  Frequency ranking makes that rule portable.
        order = torch.argsort(self.frequency, descending=True)
        edge_size = max(1, int(round(order.numel() * group_fraction)))
        if 2 * edge_size >= order.numel():
            raise ValueError("too few classes for three probability groups")
        self._probability_groups = (
            tuple(order[:edge_size].tolist()),
            tuple(order[edge_size:-edge_size].tolist()),
            tuple(order[-edge_size:].tolist()),
        )

    @torch.no_grad()
    def _class_confidence(self, logits, targets):
        probability = torch.sigmoid(logits.float())
        positive_count = targets.sum(dim=0)
        negative_count = (1.0 - targets).sum(dim=0)
        positive = (probability * targets).sum(dim=0) / positive_count.clamp_min(1.0)
        negative = (
            (1.0 - probability) * (1.0 - targets)
        ).sum(dim=0) / negative_count.clamp_min(1.0)
        positive_valid = positive_count > 0
        negative_valid = negative_count > 0

        for group in self._probability_groups:
            indices = torch.as_tensor(group, device=logits.device)
            group_positive_valid = positive_valid[indices]
            group_negative_valid = negative_valid[indices]
            if group_positive_valid.any():
                positive_fallback = positive[indices][group_positive_valid].mean()
                positive[indices] = torch.where(
                    group_positive_valid, positive[indices], positive_fallback
                )
            else:
                # Paper Eq. 7: if the whole frequency group has no positive in
                # this batch, set each missing p+_i to its own p-_i (ratio 1).
                positive[indices] = torch.where(
                    group_negative_valid,
                    negative[indices],
                    positive.new_tensor(0.5),
                )
            if group_negative_valid.any():
                negative_fallback = negative[indices][group_negative_valid].mean()
            elif group_positive_valid.any():
                negative_fallback = positive[indices][group_positive_valid].mean()
            else:
                negative_fallback = negative.new_tensor(0.5)
            negative[indices] = torch.where(
                group_negative_valid, negative[indices], negative_fallback
            )
        return positive.clamp_min(self.eps), negative.clamp_min(self.eps)

    def forward(self, logits, targets):
        targets = targets.float()
        positive_confidence, negative_confidence = self._class_confidence(
            logits, targets
        )
        confidence_ratio = (
            negative_confidence / positive_confidence
        ).clamp(self.adaptive_min, self.adaptive_max)

        # APR controls the negative logit growth; APAF uses reciprocal focal
        # exponents for positive and negative labels (paper Eq. 8 and Eq. 10).
        negative_logit_scale = self.negative_logit_scale * confidence_ratio
        regularized_logits = logits.float() + self.prior_bias.float()
        regularized_logits = (
            targets * regularized_logits * self.positive_logit_scale
            + (1.0 - targets) * regularized_logits * negative_logit_scale
        )

        rebalance_weight = self._rebalance_weight(targets).float()
        rebalance_weight = (
            targets * rebalance_weight / self.positive_weight_scale
            + (1.0 - targets) * rebalance_weight / self.negative_weight_scale
        )
        bce = F.binary_cross_entropy_with_logits(
            regularized_logits, targets, reduction="none"
        )
        pt = torch.exp(-bce)
        positive_gamma = self.focal_gamma / confidence_ratio
        negative_gamma = self.focal_gamma * confidence_ratio
        focal_gamma = targets * positive_gamma + (1.0 - targets) * negative_gamma
        loss = (
            self.balance_param
            * (1.0 - pt).pow(focal_gamma)
            * bce
            * rebalance_weight
        )
        return _reduce(loss, self.reduction)


class DistributionallyRobustLoss(nn.Module):
    """Official DR objective, evaluated in log-space for numerical stability."""

    def __init__(self, gamma1=5.0, gamma2=10.0, reduction="mean"):
        super().__init__()
        _validate_reduction(reduction)
        self.gamma1 = _positive_float("gamma1", gamma1)
        self.gamma2 = _positive_float("gamma2", gamma2)
        self.reduction = reduction

    def forward(self, logits, targets):
        targets = targets.bool()
        scores = logits.float()
        positive = (-scores * self.gamma1).masked_fill(~targets, -torch.inf)
        negative_rank = (scores * self.gamma1).masked_fill(targets, -torch.inf)
        negative_robust = (scores * self.gamma2).masked_fill(targets, -torch.inf)
        pair_term = torch.logsumexp(positive, dim=0) + torch.logsumexp(
            negative_rank, dim=0
        )
        robust_term = torch.logsumexp(negative_robust, dim=0)
        zero = torch.zeros_like(pair_term)
        loss = torch.logsumexp(torch.stack([zero, pair_term, robust_term]), dim=0)
        return _reduce(loss, self.reduction)


LOSS_REGISTRY = {
    "bce": BinaryCrossEntropyLoss,
    "hill": HillLoss,
    "focal": FocalLoss,
    "asl": AsymmetricLoss,
    "apl": AsymmetricPolynomialLoss,
    "ral": RobustAsymmetricLoss,
    "mfm": MultiGrainedFocalLoss,
    "cb": ClassBalancedLoss,
    "db": DistributionBalancedLoss,
    "pgl": ProbabilityGuidedLoss,
    "dr": DistributionallyRobustLoss,
}


# Explicit source-configuration fields keep checkpoint metadata reproducible.
# In particular, frequency-derived tensors live in ``module._buffers`` and are
# neither suitable nor sufficient substitutes for the class counts that built
# them.
_LOSS_CONFIG_FIELDS = {
    "bce": ("reduction",),
    "hill": ("lamb", "margin", "gamma", "eps", "reduction"),
    "focal": ("gamma", "alpha", "reduction"),
    "asl": ("gamma_neg", "gamma_pos", "clip", "eps", "reduction"),
    "apl": (
        "gamma_neg", "gamma_pos", "clip", "eps", "epsilon_pos",
        "epsilon_neg", "epsilon_pos_pow", "reduction",
    ),
    "ral": (
        "lamb", "gamma_neg", "gamma_pos", "clip", "eps", "epsilon_pos",
        "epsilon_neg", "epsilon_pos_pow", "reduction",
    ),
    "mfm": (
        "class_instance_nums", "gamma_neg", "gamma_pos", "clip", "eps",
        "reduction",
    ),
    "cb": ("class_instance_nums", "beta", "reduction", "eps"),
    "db": (
        "class_instance_nums", "total_instance_num", "map_alpha", "map_beta",
        "map_gamma", "focal_gamma", "balance_param", "neg_scale",
        "init_bias", "reduction", "eps",
    ),
    "pgl": (
        "class_instance_nums", "total_instance_num", "map_alpha", "map_beta",
        "map_gamma", "focal_gamma", "balance_param", "neg_scale",
        "init_bias", "positive_logit_scale", "negative_logit_scale",
        "positive_weight_scale", "negative_weight_scale", "adaptive_min",
        "adaptive_max", "group_fraction", "reduction", "eps",
    ),
    "dr": ("gamma1", "gamma2", "reduction"),
}


def get_loss(type, class_instance_nums=None, total_instance_num=None, reduction="mean", **kwargs):
    """Build a configured multi-label loss."""
    if not isinstance(type, str):
        raise ValueError("loss type must be a string")
    key = type.lower().replace("-", "_")
    if key not in LOSS_REGISTRY:
        choices = ", ".join(LOSS_REGISTRY)
        raise ValueError(f"unknown loss type {type!r}; choose one of: {choices}")
    canonical_counts = None
    if key in {"mfm", "cb", "db", "pgl"}:
        if class_instance_nums is None:
            raise ValueError(f"{key} requires class_instance_nums")
        canonical_counts = _canonical_counts(class_instance_nums)
        kwargs["class_instance_nums"] = canonical_counts
    if key in {"db", "pgl"}:
        if total_instance_num is None:
            raise ValueError(f"{key} requires total_instance_num")
        kwargs["total_instance_num"] = total_instance_num
    criterion = LOSS_REGISTRY[key](reduction=reduction, **kwargs)
    resolved = {"type": key, "class": criterion.__class__.__name__}
    for name in _LOSS_CONFIG_FIELDS[key]:
        if name == "class_instance_nums":
            # This is the canonical factory input, not a derived weight buffer.
            value = list(canonical_counts)
        else:
            value = getattr(criterion, name)
        if value is not None and not isinstance(value, (bool, int, float, str, list)):
            raise TypeError(f"resolved loss setting {name!r} is not serializable")
        resolved[name] = value
    criterion.resolved_config = resolved
    return criterion


# Clear aliases used by the COMIC-S objective and external imports.
APLLoss = AsymmetricPolynomialLoss
RALLoss = RobustAsymmetricLoss
PGLoss = ProbabilityGuidedLoss
DRLoss = DistributionallyRobustLoss
