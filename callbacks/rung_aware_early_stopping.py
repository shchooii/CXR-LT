"""Early stopping whose state can be reset at a halving promotion boundary."""

from __future__ import annotations

import os
from typing import Any

from lightning.pytorch.callbacks import EarlyStopping


class RungAwareEarlyStopping(EarlyStopping):
    """Preserve state for retries but start a fresh patience window on promotion.

    ``tune.py`` labels checkpoint resumes with ``CXR_HPO_RESUME_KIND``.  A
    same-rung retry restores the callback exactly, while a promoted trial may
    reset its patience/best-score state.  Optimizer, scheduler, and model state
    still resume from the parent's ``last.ckpt`` in both cases.
    """

    def __init__(
        self,
        monitor: str,
        min_delta: float = 0.0,
        patience: int = 3,
        mode: str = "min",
        check_finite: bool = True,
        reset_on_promotion: bool = True,
    ) -> None:
        self.configured_min_delta = float(min_delta)
        self.reset_on_promotion = bool(reset_on_promotion)
        self.restored_from_checkpoint = False
        self.reset_for_promotion = False
        self.stop_reason: str | None = None
        self._trainer = None
        self._terminal_retry_pending = False
        super().__init__(
            monitor=monitor,
            min_delta=min_delta,
            patience=patience,
            mode=mode,
            strict=True,
            check_finite=check_finite,
            check_on_train_epoch_end=False,
        )

    def setup(self, trainer, pl_module, stage: str) -> None:
        self._trainer = trainer

    def _reassert_terminal_retry(self, trainer) -> None:
        if self._terminal_retry_pending:
            trainer.should_stop = True

    def on_fit_start(self, trainer, pl_module) -> None:
        self._trainer = trainer
        self._reassert_terminal_retry(trainer)

    @property
    def state_key(self) -> str:
        """Bind every behavior-changing setting into checkpoint identity."""

        return self._generate_state_key(
            monitor=self.monitor,
            mode=self.mode,
            patience=self.patience,
            min_delta=self.configured_min_delta,
            check_finite=self.check_finite,
            reset_on_promotion=self.reset_on_promotion,
        )

    def _evaluate_stopping_criteria(self, current):
        should_stop, reason = super()._evaluate_stopping_criteria(current)
        if should_stop:
            self.stop_reason = reason
        return should_stop, reason

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state.update(
            stop_reason=self.stop_reason,
            reset_for_promotion=self.reset_for_promotion,
        )
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        resume_kind = os.environ.get("CXR_HPO_RESUME_KIND", "").strip().lower()
        if self.reset_on_promotion and resume_kind == "promotion":
            self.reset_for_promotion = True
            self.restored_from_checkpoint = False
            self.stop_reason = None
            self._terminal_retry_pending = False
            return
        super().load_state_dict(state_dict)
        self.restored_from_checkpoint = True
        self.reset_for_promotion = bool(
            state_dict.get("reset_for_promotion", False)
        )
        raw_reason = state_dict.get("stop_reason")
        self.stop_reason = raw_reason if isinstance(raw_reason, str) else None
        self._terminal_retry_pending = bool(
            resume_kind == "retry"
            and isinstance(raw_reason, str)
            and raw_reason.strip()
        )
        if self._trainer is not None:
            self._reassert_terminal_retry(self._trainer)
