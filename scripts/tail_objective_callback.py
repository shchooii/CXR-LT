"""Validation-only constrained tail objective for ML4H hyperparameter search.

The callback is intentionally outside the training model implementation.  It
combines metrics that the frozen model already logs and runs before
ModelCheckpoint.  A candidate/epoch is feasible when its validation head AP
is no more than the predeclared margin below the same-model BCE baseline.
Feasible points are ranked by tail AP.  If none are feasible, the smallest
head violation wins; exact ties are left to the tuner's stable candidate ID.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from lightning.pytorch.callbacks import Callback


POLICY_VERSION = "constrained_tail_v1"
RUNG_MATCHED_POLICY_VERSION = "constrained_tail_rung_matched_v2"


def constrained_tail_score(
    tail_ap: float,
    head_ap: float,
    *,
    head_baseline: float,
    head_margin: float,
) -> tuple[float, bool, float]:
    """Return ``(score, feasible, violation)`` for maximization.

    Feasible scores equal tail AP.  Infeasible scores are below -1 and ordered
    by the head constraint violation. AP values are bounded to [0, 1], so no
    infeasible score can outrank a feasible score.
    """

    values = {
        "tail_ap": tail_ap,
        "head_ap": head_ap,
        "head_baseline": head_baseline,
        "head_margin": head_margin,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
    tail_ap = float(tail_ap)
    head_ap = float(head_ap)
    head_baseline = float(head_baseline)
    head_margin = float(head_margin)
    if not 0.0 <= tail_ap <= 1.0 or not 0.0 <= head_ap <= 1.0:
        raise ValueError("validation AP values must be within [0, 1]")
    if not 0.0 <= head_baseline <= 1.0:
        raise ValueError("head_baseline must be within [0, 1]")
    if not 0.0 <= head_margin <= head_baseline:
        raise ValueError("head_margin must be within [0, head_baseline]")

    floor = head_baseline - head_margin
    violation = max(0.0, floor - head_ap)
    feasible = violation == 0.0
    score = tail_ap if feasible else -1.0 - violation
    return score, feasible, violation


def _finite_scalar(value: Any, name: str) -> tuple[float, torch.Tensor | None]:
    tensor = value if isinstance(value, torch.Tensor) else None
    if tensor is not None:
        if tensor.numel() != 1:
            raise RuntimeError(f"{name} must be scalar")
        value = tensor.detach().float().cpu().item()
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise RuntimeError(f"missing or non-finite validation metric: {name}")
    return float(value), tensor


class ConstrainedTailObjectiveCallback(Callback):
    """Log the scalar constrained-tail objective before checkpoint selection."""

    def __init__(
        self,
        objective_metric: str = "val_tail_map",
        constraint_metric: str = "val_head_map",
        valid_classes_metric: str = "val_tail_valid_ap_classes",
        expected_valid_classes: int = 8,
        head_baseline: float = 0.6,
        head_baselines_by_budget: dict[str, float] | None = None,
        head_margin: float = 0.01,
        output_metric: str = "val_tail_head_constrained",
    ) -> None:
        super().__init__()
        for name, value in (
            ("objective_metric", objective_metric),
            ("constraint_metric", constraint_metric),
            ("valid_classes_metric", valid_classes_metric),
            ("output_metric", output_metric),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        self.head_baselines_by_budget: dict[int, float] | None = None
        if head_baselines_by_budget is not None:
            if not isinstance(head_baselines_by_budget, dict) or not head_baselines_by_budget:
                raise ValueError("head_baselines_by_budget must be a non-empty mapping")
            parsed: dict[int, float] = {}
            for raw_budget, raw_baseline in head_baselines_by_budget.items():
                try:
                    budget = int(raw_budget)
                except (TypeError, ValueError) as exc:
                    raise ValueError("head baseline budget must be a positive integer") from exc
                if budget <= 0 or str(budget) != str(raw_budget):
                    raise ValueError("head baseline budget must be a canonical positive integer")
                constrained_tail_score(
                    0.0,
                    float(raw_baseline),
                    head_baseline=float(raw_baseline),
                    head_margin=head_margin,
                )
                parsed[budget] = float(raw_baseline)
            if tuple(sorted(parsed)) != tuple(parsed):
                raise ValueError("head baseline budgets must be in increasing order")
            self.head_baselines_by_budget = parsed
            head_baseline = parsed[max(parsed)]
        else:
            # Validate legacy/static arguments using valid dummy AP values.
            constrained_tail_score(
                0.0,
                head_baseline,
                head_baseline=head_baseline,
                head_margin=head_margin,
            )
        if (
            not isinstance(expected_valid_classes, int)
            or isinstance(expected_valid_classes, bool)
            or expected_valid_classes <= 0
        ):
            raise ValueError("expected_valid_classes must be a positive integer")
        self.objective_metric = objective_metric
        self.constraint_metric = constraint_metric
        self.valid_classes_metric = valid_classes_metric
        self.expected_valid_classes = expected_valid_classes
        self.head_baseline = float(head_baseline)
        self.head_margin = float(head_margin)
        self.output_metric = output_metric

    def _reference(self, training_epoch: int) -> tuple[int, float]:
        """Return the first declared BCE reference rung covering this epoch."""

        if training_epoch <= 0:
            raise RuntimeError("training epoch must be positive")
        if self.head_baselines_by_budget is None:
            return training_epoch, self.head_baseline
        for budget, baseline in self.head_baselines_by_budget.items():
            if training_epoch <= budget:
                return budget, baseline
        raise RuntimeError(
            f"no BCE head reference covers training epoch {training_epoch}"
        )

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        tail_ap, tail_tensor = _finite_scalar(
            metrics.get(self.objective_metric), self.objective_metric
        )
        head_ap, head_tensor = _finite_scalar(
            metrics.get(self.constraint_metric), self.constraint_metric
        )
        valid_classes, _ = _finite_scalar(
            metrics.get(self.valid_classes_metric), self.valid_classes_metric
        )
        if valid_classes != float(self.expected_valid_classes):
            raise RuntimeError(
                f"{self.valid_classes_metric}={valid_classes}, expected "
                f"{self.expected_valid_classes}"
            )
        training_epoch = int(trainer.current_epoch) + 1
        reference_budget, head_baseline = self._reference(training_epoch)
        score, feasible, violation = constrained_tail_score(
            tail_ap,
            head_ap,
            head_baseline=head_baseline,
            head_margin=self.head_margin,
        )
        reference = tail_tensor if tail_tensor is not None else head_tensor
        device = None if reference is None else reference.device
        metrics[self.output_metric] = torch.tensor(score, dtype=torch.float32, device=device)
        metrics[f"{self.output_metric}_feasible"] = torch.tensor(
            1.0 if feasible else 0.0, dtype=torch.float32, device=device
        )
        metrics[f"{self.output_metric}_head_violation"] = torch.tensor(
            violation, dtype=torch.float32, device=device
        )
        metrics[f"{self.output_metric}_head_baseline"] = torch.tensor(
            head_baseline, dtype=torch.float32, device=device
        )
        metrics[f"{self.output_metric}_head_floor"] = torch.tensor(
            head_baseline - self.head_margin, dtype=torch.float32, device=device
        )
        metrics[f"{self.output_metric}_reference_budget"] = torch.tensor(
            float(reference_budget), dtype=torch.float32, device=device
        )
