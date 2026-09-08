#!/usr/bin/env python3
"""Run the validation-only ML4H'26 tuning campaign through one-shot testing.

The campaign is deliberately a small, fail-closed state machine.  It waits for
the four externally launched Wave-1 studies, derives later grids only from
their validation winners, runs each wave on its assigned GPUs, freezes six
final winners, and only then invokes ``run_tuned_tests.py``.

No test metric is opened or used by this module.  The test runner owns test
execution and aggregation after the immutable ``frozen_winners`` record has
been persisted.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import yaml

try:  # Importable both from the repository and as a direct script.
    from scripts.run_matrix import (
        ConfigurationError,
        REPOSITORY_ROOT,
        _atomic_json_write,
        _utc_now,
        exclusive_file_lock,
        training_source_fingerprint,
    )
    from scripts.tune import (
        _config_digest,
        constrained_selection_details,
        generate_candidates,
        load_search_space,
    )
except ModuleNotFoundError:  # pragma: no cover - direct CLI import path
    from run_matrix import (  # type: ignore
        ConfigurationError,
        REPOSITORY_ROOT,
        _atomic_json_write,
        _utc_now,
        exclusive_file_lock,
        training_source_fingerprint,
    )
    from tune import (  # type: ignore
        _config_digest,
        constrained_selection_details,
        generate_candidates,
        load_search_space,
    )


SCHEMA_VERSION = 1
SEED = 42
METRIC_NAME = "val_map_macro"
COMMON_COMPUTE: dict[str, Any] = {
    "data.dataloader_init_args.batch_size": 20,
    "trainer.accumulate_grad_batches": 1,
    "model.total_steps": 238020,
}
OPTIMIZER_KEYS = ("model.lr", "model.weight_decay", "model.warmup_ratio")
COMIC_KEYS = ("model.lambda_m", "model.lambda_b", "model.htb_gamma")
LOSS_PREFIX = "model.loss_kwargs."
WAVE2_BUDGETS = [3, 6, 12, 20]
FINAL_BUDGETS = [20]
PHYSICAL_GPUS = frozenset({"4", "5", "6", "7"})
FINAL_PAIRS = frozenset(
    (model, loss)
    for model in ("basic", "comic-s")
    for loss in ("bce", "apl", "ral")
)

CAMPAIGN_ROOT = REPOSITORY_ROOT / "save/orchestration/tuning/ml4h26"
GENERATED_ROOT = CAMPAIGN_ROOT / "generated"
EVALUATION_ROOT = REPOSITORY_ROOT / "save/orchestration/evaluation/ml4h26-tuned"


class StudyIncomplete(RuntimeError):
    """A well-formed tuning state has not selected a final winner yet."""


@dataclasses.dataclass(frozen=True)
class ParentSpec:
    key: str
    gpu: str
    model: str
    loss: str
    state_path: Path
    config_path: Path
    seed: int = SEED


@dataclasses.dataclass(frozen=True)
class ValidationWinner:
    state_path: Path
    state_sha256: str
    config_path: Path
    config_digest: str
    study_name: str
    model: str
    loss: str
    seed: int
    candidate_id: str
    metric: float
    budget: int
    parameters: Mapping[str, Any]
    validation_metric: str = METRIC_NAME
    selection_policy: Mapping[str, Any] | None = None
    selection_details: Mapping[str, Any] | None = None

    def frozen_record(self) -> dict[str, Any]:
        return {
            "state_path": str(self.state_path),
            "state_sha256": self.state_sha256,
            "config_path": str(self.config_path),
            "config_digest": self.config_digest,
            "study_name": self.study_name,
            "model": self.model,
            "loss": self.loss,
            "seed": self.seed,
            "candidate_id": self.candidate_id,
            "validation_metric": self.validation_metric,
            "validation_score": self.metric,
            "budget": self.budget,
            "parameters": dict(self.parameters),
            "selection_policy": (
                None if self.selection_policy is None else dict(self.selection_policy)
            ),
            "selection_details": (
                None if self.selection_details is None else dict(self.selection_details)
            ),
        }


@dataclasses.dataclass(frozen=True)
class TuneJob:
    key: str
    wave: str
    gpu: str
    model: str
    loss: str
    config_path: Path
    state_path: Path
    seed: int = SEED

    def command(self, python: Path, *, retry_running: bool = False,
                retry_failed: bool = False) -> list[str]:
        command = [
            str(python),
            str(REPOSITORY_ROOT / "scripts/tune.py"),
            "--config",
            str(self.config_path),
            "--model",
            self.model,
            "--loss",
            self.loss,
            "--gpus",
            self.gpu,
            "--seed",
            str(self.seed),
            "--state",
            str(self.state_path),
        ]
        if retry_running:
            command.append("--retry-running")
        if retry_failed:
            command.append("--retry-failed")
        return command


def _job_gpu_ids(job: TuneJob) -> tuple[str, ...]:
    """Return the physical worker GPUs assigned to one tuner process."""

    gpu_ids = tuple(part.strip() for part in job.gpu.split(","))
    if (
        not gpu_ids
        or any(not gpu for gpu in gpu_ids)
        or len(gpu_ids) != len(set(gpu_ids))
        or not set(gpu_ids).issubset(PHYSICAL_GPUS)
    ):
        raise ConfigurationError(
            f"{job.wave}/{job.key} has invalid GPU worker pool {job.gpu!r}; "
            "only unique GPUs 4-7 are allowed"
        )
    return gpu_ids


def parent_specs(root: Path = REPOSITORY_ROOT) -> tuple[ParentSpec, ...]:
    state_root = root / "save/orchestration/tuning/ml4h26"
    grid_root = root / "tuning/grids"
    return (
        ParentSpec(
            "basic_bce_optimizer", "4", "basic", "bce",
            state_root / "wave1b-basic-bce-optimizer.json",
            grid_root / "ml4h26_basic_bce_optimizer.yaml",
        ),
        ParentSpec(
            "comic_bce_model", "6", "comic-s", "bce",
            state_root / "wave1b-comic-bce-model.json",
            grid_root / "ml4h26_comic_bce_model.yaml",
        ),
        ParentSpec(
            "comic_ral_loss", "7", "comic-s", "ral",
            state_root / "wave1b-comic-ral-loss1.json",
            grid_root / "ml4h26_comic_ral_loss1.yaml",
        ),
        ParentSpec(
            "comic_apl_loss", "5", "comic-s", "apl",
            state_root / "wave1b-comic-apl-loss1.json",
            grid_root / "ml4h26_comic_apl_loss1.yaml",
        ),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ConfigurationError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except FileNotFoundError as exc:
        raise StudyIncomplete(f"state does not exist yet: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"cannot read state {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigurationError(f"state root must be a mapping: {path}")
    return value


def _finite_metric(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ConfigurationError(f"{field} must be a finite validation metric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{field} must be a finite validation metric") from exc
    if not math.isfinite(number):
        raise ConfigurationError(f"{field} must be a finite validation metric")
    return number


def _same_number(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    return left == right


def _require_parameter(parameters: Mapping[str, Any], name: str) -> Any:
    if name not in parameters:
        raise ConfigurationError(f"validation winner is missing required parameter {name}")
    return parameters[name]


def _assert_parameters(parameters: Mapping[str, Any], expected: Mapping[str, Any],
                       label: str) -> None:
    for name, value in expected.items():
        actual = _require_parameter(parameters, name)
        if not _same_number(actual, value):
            raise ConfigurationError(
                f"{label} has unexpected {name}: {actual!r} != {value!r}"
            )


def load_validation_winner(
    spec: ParentSpec,
    *,
    current_source_fingerprint: str | None = None,
    metric_name: str = METRIC_NAME,
    require_selection_policy: bool = False,
) -> ValidationWinner:
    """Validate and return a study winner without opening any test artifact."""

    state_path = spec.state_path.expanduser().resolve()
    config_path = spec.config_path.expanduser().resolve()
    config = load_search_space(config_path)
    if config["metric"] != {"name": metric_name, "mode": "max"}:
        raise ConfigurationError(
            f"{config_path} does not maximize required validation metric {metric_name}"
        )
    selection_policy = config.get("selection_policy")
    if require_selection_policy and not isinstance(selection_policy, dict):
        raise ConfigurationError(f"{config_path} has no constrained selection policy")
    expected_digest = _config_digest(config)
    expected_candidates = generate_candidates(config, spec.model, spec.loss)
    expected_candidate_rows = [
        {"candidate_id": candidate.candidate_id, "parameters": dict(candidate.parameters)}
        for candidate in expected_candidates
    ]

    state = _load_json(state_path)
    if state.get("schema_version") != 1:
        raise ConfigurationError(f"unsupported tuning state schema: {state_path}")
    identity = state.get("identity")
    if not isinstance(identity, dict):
        raise ConfigurationError(f"tuning state has no identity: {state_path}")
    expected_identity = {
        "study_name": config["study"]["name"],
        "config_digest": expected_digest,
        "model": spec.model,
        "loss": spec.loss,
        "training_seed": spec.seed,
        "candidate_count": len(expected_candidates),
        "strategy": "grid",
    }
    for name, value in expected_identity.items():
        if identity.get(name) != value:
            raise ConfigurationError(
                f"{state_path}: identity.{name}={identity.get(name)!r}, expected {value!r}"
            )
    if require_selection_policy:
        if identity.get("metric") != config["metric"]:
            raise ConfigurationError(f"{state_path}: identity.metric differs from config")
        if identity.get("selection_policy") != selection_policy:
            raise ConfigurationError(
                f"{state_path}: identity.selection_policy differs from config"
            )
    source_fingerprint = identity.get("training_source_fingerprint")
    if not isinstance(source_fingerprint, str) or not source_fingerprint:
        raise ConfigurationError(f"{state_path}: missing training source fingerprint")
    if (
        current_source_fingerprint is not None
        and source_fingerprint != current_source_fingerprint
    ):
        raise ConfigurationError(
            f"{state_path}: training source fingerprint differs from current source"
        )
    if state.get("candidates") != expected_candidate_rows:
        raise ConfigurationError(f"{state_path}: candidate set differs from source grid")

    budgets = list(config["successive_halving"]["budgets"])
    rungs = state.get("rungs")
    if not isinstance(rungs, dict) or set(rungs) != {str(item) for item in budgets}:
        raise ConfigurationError(f"{state_path}: rung budgets differ from source grid")
    final_budget = budgets[-1]
    best = state.get("best")
    if best is None:
        raise StudyIncomplete(f"study has not selected a validation winner: {state_path}")
    if not isinstance(best, dict):
        raise ConfigurationError(f"{state_path}: invalid best record")
    candidate_id = best.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ConfigurationError(f"{state_path}: best has no candidate_id")
    if best.get("budget") != final_budget:
        raise ConfigurationError(f"{state_path}: best is not from epoch {final_budget}")
    best_metric = _finite_metric(best.get("metric"), f"{state_path}.best.metric")
    selection_details = best.get("selection_details")
    if require_selection_policy:
        if not isinstance(selection_details, dict):
            raise ConfigurationError(
                f"{state_path}: constrained winner has no raw selection details"
            )
        if selection_details.get("scalar_metric") != metric_name:
            raise ConfigurationError(
                f"{state_path}: constrained winner details use another metric"
            )
        if not math.isclose(
            _finite_metric(
                selection_details.get("scalar_value"),
                f"{state_path}.best.selection_details.scalar_value",
            ),
            best_metric,
            rel_tol=0.0,
            abs_tol=1e-7,
        ):
            raise ConfigurationError(
                f"{state_path}: constrained winner raw details differ from best metric"
            )
        raw_source = selection_details.get("source")
        source_sha256 = selection_details.get("source_sha256")
        if not isinstance(raw_source, str) or not isinstance(source_sha256, str):
            raise ConfigurationError(f"{state_path}: constrained source provenance is missing")
        source_path = Path(raw_source).expanduser().resolve()
        try:
            source_path.relative_to((REPOSITORY_ROOT / "save").resolve())
        except ValueError as exc:
            raise ConfigurationError(
                f"{state_path}: constrained source is outside local save tree"
            ) from exc
        if (
            source_path.name != "summary.json"
            or any("test" in part.lower() for part in source_path.parts)
            or not source_path.is_file()
            or _sha256_file(source_path) != source_sha256
        ):
            raise ConfigurationError(f"{state_path}: constrained source/hash is invalid")
        source_payload = _load_json(source_path)
        if (
            source_payload.get("status") != "completed"
            or source_payload.get("monitor") != metric_name
            or source_payload.get("mode") != "max"
        ):
            raise ConfigurationError(
                f"{state_path}: constrained source is not a completed validation summary"
            )
        verified_details = constrained_selection_details(
            str(source_path), selection_policy=selection_policy
        )
        if verified_details is None:
            raise ConfigurationError(f"{state_path}: cannot verify constrained details")
        for name in (
            "objective_value", "constraint_value", "head_baseline", "head_margin",
            "head_floor", "feasible", "head_violation", "scalar_metric",
            "scalar_value", "valid_classes", "source_sha256",
        ):
            if selection_details.get(name) != verified_details.get(name):
                raise ConfigurationError(
                    f"{state_path}: constrained detail {name} differs from source"
                )

    final_rung = rungs[str(final_budget)]
    if not isinstance(final_rung, dict):
        raise ConfigurationError(f"{state_path}: final rung is invalid")
    final_ids = final_rung.get("candidate_ids")
    trials = final_rung.get("trials")
    if (
        not isinstance(final_ids, list)
        or not final_ids
        or len(final_ids) != len(set(final_ids))
        or not isinstance(trials, dict)
    ):
        raise ConfigurationError(f"{state_path}: final rung selection is invalid")
    candidate_by_id = {
        row["candidate_id"]: row for row in expected_candidate_rows
    }
    scores: dict[str, float] = {}
    for final_id in final_ids:
        if final_id not in candidate_by_id:
            raise ConfigurationError(f"{state_path}: final rung has unknown candidate")
        trial_id = f"{final_id}-e{final_budget}"
        trial = trials.get(trial_id)
        if not isinstance(trial, dict) or trial.get("status") != "completed":
            raise StudyIncomplete(f"final validation trial is incomplete: {trial_id}")
        if trial.get("candidate_id") != final_id or trial.get("budget") != final_budget:
            raise ConfigurationError(f"{state_path}: inconsistent final trial {trial_id}")
        if trial.get("parameters") != candidate_by_id[final_id]["parameters"]:
            raise ConfigurationError(f"{state_path}: final trial parameters changed")
        scores[final_id] = _finite_metric(
            trial.get("metric"), f"{state_path}.{trial_id}.metric"
        )
    ranked_id = sorted(final_ids, key=lambda item: (-scores[item], item))[0]
    if candidate_id != ranked_id:
        raise ConfigurationError(f"{state_path}: state.best is not validation winner")
    if not math.isclose(best_metric, scores[candidate_id], rel_tol=0.0, abs_tol=1e-12):
        raise ConfigurationError(f"{state_path}: best metric differs from final trial")

    parameters = candidate_by_id[candidate_id]["parameters"]
    return ValidationWinner(
        state_path=state_path,
        state_sha256=_sha256_file(state_path),
        config_path=config_path,
        config_digest=expected_digest,
        study_name=identity["study_name"],
        model=spec.model,
        loss=spec.loss,
        seed=spec.seed,
        candidate_id=candidate_id,
        metric=best_metric,
        budget=final_budget,
        parameters=dict(parameters),
        validation_metric=metric_name,
        selection_policy=(
            None if selection_policy is None else dict(selection_policy)
        ),
        selection_details=(
            None if selection_details is None else dict(selection_details)
        ),
    )


def _provenance(wave: str, parents: Sequence[ValidationWinner]) -> dict[str, Any]:
    return {
        "campaign": "ml4h26-tuned-v1",
        "wave": wave,
        "selection_metric": METRIC_NAME,
        "selection_mode": "max",
        "test_access": "forbidden",
        "parents": [
            {
                "state_path": str(item.state_path),
                "state_sha256": item.state_sha256,
                "candidate_id": item.candidate_id,
                "validation_score": item.metric,
            }
            for item in parents
        ],
    }


def _choice(values: Sequence[Any], model: str, loss: str) -> dict[str, Any]:
    return {"type": "choice", "values": list(values), "when": {"model": model, "loss": loss}}


def _grid_config(
    *,
    study_name: str,
    wave: str,
    model: str,
    loss: str,
    budgets: Sequence[int],
    fixed_parameters: Mapping[str, Any],
    parameters: Mapping[str, Mapping[str, Any]],
    parents: Sequence[ValidationWinner],
) -> dict[str, Any]:
    size = 1
    for spec in parameters.values():
        size *= len(spec["values"])
    return {
        "schema_version": 1,
        "provenance": _provenance(wave, parents),
        "study": {
            "name": study_name,
            "strategy": "grid",
            "max_grid_size": size,
            "state_dir": "save/orchestration/tuning/ml4h26",
        },
        "metric": {"name": METRIC_NAME, "mode": "max"},
        "successive_halving": {
            "budgets": list(budgets),
            "reduction_factor": 3,
        },
        "fixed_parameters": dict(fixed_parameters),
        "parameters": dict(parameters),
    }


def build_wave2_configs(
    winners: Mapping[str, ValidationWinner],
) -> dict[str, dict[str, Any]]:
    basic = winners["basic_bce_optimizer"]
    comic = winners["comic_bce_model"]
    ral = winners["comic_ral_loss"]
    apl = winners["comic_apl_loss"]
    for label, winner in winners.items():
        _assert_parameters(winner.parameters, COMMON_COMPUTE, label)

    basic_fixed = {
        **COMMON_COMPUTE,
        "model.lr": _require_parameter(basic.parameters, "model.lr"),
        "model.weight_decay": _require_parameter(basic.parameters, "model.weight_decay"),
    }
    comic_fixed = {
        **COMMON_COMPUTE,
        "model.warmup_ratio": 0.03,
        "model.lambda_m": _require_parameter(comic.parameters, "model.lambda_m"),
        "model.lambda_b": _require_parameter(comic.parameters, "model.lambda_b"),
        "model.htb_gamma": _require_parameter(comic.parameters, "model.htb_gamma"),
    }
    _assert_parameters(comic_fixed, {"model.lambda_b": 1.0}, "comic model winner")

    shared_loss_fixed = {
        **COMMON_COMPUTE,
        "model.lr": 3.0e-5,
        "model.weight_decay": 1.0e-4,
        "model.warmup_ratio": 0.03,
        "model.lambda_m": comic_fixed["model.lambda_m"],
        "model.lambda_b": comic_fixed["model.lambda_b"],
        "model.htb_gamma": comic_fixed["model.htb_gamma"],
        "model.loss_kwargs.gamma_pos": 0.0,
        "model.loss_kwargs.clip": 0.05,
    }
    ral_fixed = {
        **shared_loss_fixed,
        "model.loss_kwargs.lamb": _require_parameter(
            ral.parameters, "model.loss_kwargs.lamb"
        ),
        "model.loss_kwargs.gamma_neg": _require_parameter(
            ral.parameters, "model.loss_kwargs.gamma_neg"
        ),
    }
    apl_fixed = {
        **shared_loss_fixed,
        "model.loss_kwargs.gamma_neg": _require_parameter(
            apl.parameters, "model.loss_kwargs.gamma_neg"
        ),
        "model.loss_kwargs.gamma_pos": _require_parameter(
            apl.parameters, "model.loss_kwargs.gamma_pos"
        ),
    }
    return {
        "basic_bce": _grid_config(
            study_name="ml4h26-wave2-basic-bce-warmup-v1",
            wave="wave2",
            model="basic",
            loss="bce",
            budgets=WAVE2_BUDGETS,
            fixed_parameters=basic_fixed,
            parameters={
                "model.warmup_ratio": _choice([0.0, 0.03, 0.1], "basic", "bce")
            },
            parents=[basic],
        ),
        "comic_bce": _grid_config(
            study_name="ml4h26-wave2-comic-bce-optimizer-v1",
            wave="wave2",
            model="comic-s",
            loss="bce",
            budgets=WAVE2_BUDGETS,
            fixed_parameters=comic_fixed,
            parameters={
                "model.lr": _choice([3.0e-5, 6.0e-5, 1.0e-4], "comic-s", "bce"),
                "model.weight_decay": _choice(
                    [1.0e-5, 1.0e-4, 1.0e-3], "comic-s", "bce"
                ),
            },
            parents=[comic],
        ),
        "comic_ral": _grid_config(
            study_name="ml4h26-wave2-comic-ral-epsilon-v1",
            wave="wave2",
            model="comic-s",
            loss="ral",
            budgets=WAVE2_BUDGETS,
            fixed_parameters=ral_fixed,
            parameters={
                "model.loss_kwargs.epsilon_pos": _choice(
                    [0.5, 1.0, 2.0], "comic-s", "ral"
                ),
                "model.loss_kwargs.epsilon_pos_pow": _choice(
                    [-3.0, -2.5, -2.0], "comic-s", "ral"
                ),
            },
            parents=[ral, comic],
        ),
        "comic_apl": _grid_config(
            study_name="ml4h26-wave2-comic-apl-epsilon-v1",
            wave="wave2",
            model="comic-s",
            loss="apl",
            budgets=WAVE2_BUDGETS,
            fixed_parameters=apl_fixed,
            parameters={
                "model.loss_kwargs.epsilon_pos": _choice(
                    [0.5, 1.0, 2.0], "comic-s", "apl"
                ),
                "model.loss_kwargs.epsilon_pos_pow": _choice(
                    [-3.0, -2.5, -2.0], "comic-s", "apl"
                ),
            },
            parents=[apl, comic],
        ),
    }


def _only_loss_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    selected = {
        name: value for name, value in parameters.items() if name.startswith(LOSS_PREFIX)
    }
    if not selected:
        raise ConfigurationError("loss refinement winner contains no loss_kwargs")
    return selected


def _one_candidate_config(
    *,
    model: str,
    loss: str,
    parameters: Mapping[str, Any],
    parents: Sequence[ValidationWinner],
) -> dict[str, Any]:
    if model == "basic" and any(name in parameters for name in COMIC_KEYS):
        raise ConfigurationError(f"COMIC-only objective parameter leaked into basic/{loss}")
    if "model.lr" not in parameters:
        raise ConfigurationError("fresh final candidate has no learning rate")
    fixed = dict(parameters)
    lr = fixed.pop("model.lr")
    return _grid_config(
        study_name=f"ml4h26-wave3-{model}-{loss}-final-v1",
        wave="wave3",
        model=model,
        loss=loss,
        budgets=FINAL_BUDGETS,
        fixed_parameters=fixed,
        parameters={"model.lr": _choice([lr], model, loss)},
        parents=parents,
    )


def build_wave3_configs(
    winners: Mapping[str, ValidationWinner],
) -> dict[str, dict[str, Any]]:
    basic_bce = winners["basic_bce"]
    comic_bce = winners["comic_bce"]
    comic_ral = winners["comic_ral"]
    comic_apl = winners["comic_apl"]
    for label, winner in winners.items():
        _assert_parameters(winner.parameters, COMMON_COMPUTE, label)
    selected_comic_objective = {
        name: _require_parameter(comic_bce.parameters, name)
        for name in COMIC_KEYS
    }
    for label, loss_winner in (("comic_ral", comic_ral), ("comic_apl", comic_apl)):
        _assert_parameters(loss_winner.parameters, selected_comic_objective, label)

    basic_base = {
        **COMMON_COMPUTE,
        **{
            name: _require_parameter(basic_bce.parameters, name)
            for name in OPTIMIZER_KEYS
        },
    }
    comic_base = {
        **COMMON_COMPUTE,
        **{
            name: _require_parameter(comic_bce.parameters, name)
            for name in (*OPTIMIZER_KEYS, *COMIC_KEYS)
        },
    }
    loss_parameters = {
        "ral": _only_loss_parameters(comic_ral.parameters),
        "apl": _only_loss_parameters(comic_apl.parameters),
    }
    configs = {
        "basic_ral": _one_candidate_config(
            model="basic", loss="ral",
            parameters={**basic_base, **loss_parameters["ral"]},
            parents=[basic_bce, comic_ral],
        ),
        "basic_apl": _one_candidate_config(
            model="basic", loss="apl",
            parameters={**basic_base, **loss_parameters["apl"]},
            parents=[basic_bce, comic_apl],
        ),
        "comic_ral": _one_candidate_config(
            model="comic-s", loss="ral",
            parameters={**comic_base, **loss_parameters["ral"]},
            parents=[comic_bce, comic_ral],
        ),
        "comic_apl": _one_candidate_config(
            model="comic-s", loss="apl",
            parameters={**comic_base, **loss_parameters["apl"]},
            parents=[comic_bce, comic_apl],
        ),
    }
    # The paired Basic/COMIC experiments must differ only in model objective
    # and optimizer choices, never in their selected loss hyperparameters.
    for loss in ("ral", "apl"):
        basic_params = {
            **configs[f"basic_{loss}"]["fixed_parameters"],
            "model.lr": configs[f"basic_{loss}"]["parameters"]["model.lr"]["values"][0],
        }
        comic_params = {
            **configs[f"comic_{loss}"]["fixed_parameters"],
            "model.lr": configs[f"comic_{loss}"]["parameters"]["model.lr"]["values"][0],
        }
        if _only_loss_parameters(basic_params) != _only_loss_parameters(comic_params):
            raise ConfigurationError(f"basic/comic {loss} loss parameters diverged")
        if any(name in basic_params for name in COMIC_KEYS):
            raise ConfigurationError(f"COMIC parameter leaked into basic/{loss}")
    return configs


def render_yaml(config: Mapping[str, Any]) -> str:
    return yaml.safe_dump(
        dict(config), sort_keys=False, default_flow_style=False, allow_unicode=True
    )


def atomic_write_once(path: Path, content: str) -> None:
    """Create an audit file atomically, accepting only an identical rerun."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            existing = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigurationError(f"cannot read generated config {path}: {exc}") from exc
        if existing != content:
            raise ConfigurationError(f"generated config already exists with different content: {path}")
        return
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        # Refuse to replace a file that appeared while the temporary file was written.
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ConfigurationError(
                    f"generated config concurrently created with different content: {path}"
                )
            Path(temporary_name).unlink()
            temporary_name = None
            return
        try:
            # A hard link publishes the complete temporary inode without ever
            # replacing an audit file created by another process.
            os.link(temporary_name, path)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != content:
                raise ConfigurationError(
                    f"generated config concurrently created with different content: {path}"
                )
        Path(temporary_name).unlink()
        temporary_name = None
    finally:
        if temporary_name is not None:
            with contextlib.suppress(FileNotFoundError):
                Path(temporary_name).unlink()


class CampaignState:
    def __init__(
        self,
        path: Path,
        log_path: Path,
        *,
        readonly: bool = False,
        campaign_id: str = "ml4h26-tuned-v1",
    ):
        self.path = path
        self.log_path = log_path
        self.readonly = readonly
        self._lock = threading.Lock()
        if path.exists():
            self._data = _load_json(path)
            if self._data.get("schema_version") != SCHEMA_VERSION:
                raise ConfigurationError(f"unsupported campaign state schema: {path}")
            if self._data.get("identity") != {
                "campaign": campaign_id, "seed": SEED
            }:
                raise ConfigurationError(f"campaign state identity differs: {path}")
        else:
            self._data = {
                "schema_version": SCHEMA_VERSION,
                "identity": {"campaign": campaign_id, "seed": SEED},
                "created_at": _utc_now(),
                "updated_at": _utc_now(),
                "stages": {},
                "frozen_winners": None,
                "test": {"status": "pending"},
                "events": [],
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._data))

    def event(self, kind: str, message: str, **fields: Any) -> None:
        record = {"at": _utc_now(), "kind": kind, "message": message, **fields}
        if self.readonly:
            print(f"[{record['at']}] {kind}: {message}", flush=True)
            return
        with self._lock:
            self._data["updated_at"] = record["at"]
            self._data["events"].append(record)
            _atomic_json_write(self.path, self._data)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        print(f"[{record['at']}] {kind}: {message}", flush=True)

    def set_stage_job(self, wave: str, key: str, **fields: Any) -> None:
        if self.readonly:
            return
        with self._lock:
            stages = self._data.setdefault("stages", {})
            stage = stages.setdefault(wave, {"jobs": {}})
            jobs = stage.setdefault("jobs", {})
            previous = jobs.get(key, {})
            jobs[key] = {**previous, **fields, "updated_at": _utc_now()}
            stage["updated_at"] = _utc_now()
            self._data["updated_at"] = _utc_now()
            _atomic_json_write(self.path, self._data)

    def set_stage_status(self, wave: str, status: str) -> None:
        if self.readonly:
            return
        with self._lock:
            stage = self._data.setdefault("stages", {}).setdefault(wave, {"jobs": {}})
            stage["status"] = status
            stage["updated_at"] = _utc_now()
            self._data["updated_at"] = _utc_now()
            _atomic_json_write(self.path, self._data)

    def freeze(self, winners: Sequence[ValidationWinner]) -> None:
        records = [winner.frozen_record() for winner in winners]
        if self.readonly:
            return
        with self._lock:
            existing = self._data.get("frozen_winners")
            if existing is not None and existing != records:
                raise ConfigurationError("final validation winners changed after freezing")
            self._data["frozen_winners"] = records
            self._data["frozen_at"] = self._data.get("frozen_at", _utc_now())
            self._data["updated_at"] = _utc_now()
            _atomic_json_write(self.path, self._data)

    def set_test(self, **fields: Any) -> None:
        if self.readonly:
            return
        with self._lock:
            previous = self._data.get("test", {})
            self._data["test"] = {**previous, **fields, "updated_at": _utc_now()}
            self._data["updated_at"] = _utc_now()
            _atomic_json_write(self.path, self._data)


def _pid_start_ticks(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()[21]
    except (OSError, IndexError):
        return None


def _recorded_process_alive(record: Mapping[str, Any]) -> bool:
    pid = record.get("pid")
    start_ticks = record.get("pid_start_ticks")
    if not isinstance(pid, int) or pid <= 0 or not isinstance(start_ticks, str):
        return False
    return _pid_start_ticks(pid) == start_ticks


def _state_retry_flags(path: Path) -> tuple[bool, bool]:
    if not path.exists():
        return False, False
    state = _load_json(path)
    statuses = {
        trial.get("status")
        for rung in state.get("rungs", {}).values()
        if isinstance(rung, dict)
        for trial in rung.get("trials", {}).values()
        if isinstance(trial, dict)
    }
    return "running" in statuses, "failed" in statuses


def tuning_state_lock_held(state_path: Path) -> bool:
    """Check a tune.py flock without creating, truncating, or otherwise altering it."""

    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    if not lock_path.is_file():
        return False
    try:
        import fcntl
        # ``LOCK_EX`` requires a writable descriptor on this platform.  ``r+``
        # neither creates nor truncates the existing tune.py lock file.
        with lock_path.open("r+", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError as exc:
        raise ConfigurationError(f"cannot inspect tuning lock {lock_path}: {exc}") from exc
    return False


def gpu_usage(gpu: str, *, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> tuple[list[tuple[int, int]], int]:
    compute = run(
        [
            "nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        cwd=REPOSITORY_ROOT, text=True, capture_output=True, check=False,
    )
    memory = run(
        [
            "nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        cwd=REPOSITORY_ROOT, text=True, capture_output=True, check=False,
    )
    if compute.returncode != 0 or memory.returncode != 0:
        details = (compute.stderr or memory.stderr or "unknown nvidia-smi failure").strip()
        raise ConfigurationError(f"cannot inspect GPU {gpu}: {details}")
    processes: list[tuple[int, int]] = []
    for raw_line in compute.stdout.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("no running"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            raise ConfigurationError(f"unexpected GPU {gpu} compute row: {line!r}")
        try:
            processes.append((int(parts[0]), int(parts[1])))
        except ValueError as exc:
            raise ConfigurationError(f"unexpected GPU {gpu} compute row: {line!r}") from exc
    try:
        used_memory = int(memory.stdout.strip())
    except ValueError as exc:
        raise ConfigurationError(f"unexpected GPU {gpu} memory value: {memory.stdout!r}") from exc
    return processes, used_memory


class Campaign:
    def __init__(self, arguments: argparse.Namespace):
        self.args = arguments
        self.state = CampaignState(
            arguments.campaign_state,
            arguments.campaign_log,
            readonly=arguments.dry_run,
            campaign_id=getattr(arguments, "campaign_id", "ml4h26-tuned-v1"),
        )
        self.selection_metric = getattr(arguments, "selection_metric", METRIC_NAME)
        self.require_selection_policy = getattr(
            arguments, "require_selection_policy", False
        )
        self.source_fingerprint = training_source_fingerprint()
        self.environment = os.environ.copy()
        data_dir = self.environment.get("CXR_DATA_DIR", "").strip()
        if not data_dir:
            raise ConfigurationError("CXR_DATA_DIR is required")
        resolved_data = Path(data_dir).expanduser().resolve()
        if not resolved_data.is_dir():
            raise ConfigurationError(f"CXR_DATA_DIR is not a directory: {resolved_data}")
        self.environment["CXR_DATA_DIR"] = str(resolved_data)
        self.environment.setdefault("CXR_USE_WANDB", "1")
        if self.environment["CXR_USE_WANDB"] not in {"0", "1"}:
            raise ConfigurationError("CXR_USE_WANDB must be 0 or 1")
        self.environment.setdefault("WANDB_MODE", "online")
        self._deadline = (
            None if arguments.timeout_seconds == 0
            else time.monotonic() + arguments.timeout_seconds
        )

    def _sleep(self) -> None:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise ConfigurationError("campaign wait timeout expired")
        time.sleep(self.args.poll_seconds)

    def load_winner(self, spec: ParentSpec) -> ValidationWinner:
        return load_validation_winner(
            spec,
            current_source_fingerprint=self.source_fingerprint,
            metric_name=getattr(self, "selection_metric", METRIC_NAME),
            require_selection_policy=getattr(
                self, "require_selection_policy", False
            ),
        )

    def wait_for_gpus(self, gpus: Sequence[str], wave: str) -> None:
        last_busy: dict[str, tuple[tuple[tuple[int, int], ...], int]] | None = None
        while True:
            busy: dict[str, tuple[tuple[tuple[int, int], ...], int]] = {}
            for gpu in sorted(set(gpus), key=int):
                processes, used_memory = gpu_usage(gpu)
                if processes or used_memory > self.args.gpu_memory_threshold_mib:
                    busy[gpu] = (tuple(processes), used_memory)
            if not busy:
                self.state.event("gpus_ready", f"{wave}: GPUs {','.join(gpus)} are idle")
                return
            if busy != last_busy:
                self.state.event("gpus_wait", f"{wave}: waiting for GPU compute/memory", busy=busy)
                last_busy = busy
            self._sleep()

    def wait_for_winners(
        self, specs: Sequence[ParentSpec], wave: str
    ) -> dict[str, ValidationWinner]:
        last_waiting: tuple[str, ...] | None = None
        processes: dict[str, tuple[ParentSpec, subprocess.Popen[Any], Any]] = {}
        recovery_failures: dict[str, int] = {}
        try:
            while True:
                for key, (spec, process, handle) in list(processes.items()):
                    returncode = process.poll()
                    if returncode is None:
                        continue
                    handle.close()
                    del processes[key]
                    self.state.set_stage_job(
                        wave, key,
                        status="recovery_exited" if returncode == 0 else "recovery_failed",
                        returncode=returncode, ended_at=_utc_now(),
                    )
                    # A competing external watcher can win the tune-state lock
                    # after our idle check.  Defer judgement until the lock and
                    # validation state are inspected below.  Even exit 0 must
                    # have produced a validation winner.
                    recovery_failures[key] = returncode

                winners: dict[str, ValidationWinner] = {}
                waiting: list[str] = []
                for spec in specs:
                    lock_held = tuning_state_lock_held(spec.state_path)
                    try:
                        selected = self.load_winner(spec)
                    except StudyIncomplete as exc:
                        retry_running, has_failed = _state_retry_flags(spec.state_path)
                        if has_failed and not self.args.retry_failed:
                            raise ConfigurationError(
                                f"{spec.state_path} has failed trials; rerun campaign "
                                "with --retry-failed"
                            )
                        if spec.key in processes:
                            waiting.append(f"{spec.key}: campaign recovery is running")
                            continue
                        if lock_held:
                            self.state.set_stage_job(
                                wave, spec.key, status="external_running", gpu=spec.gpu,
                                state_path=str(spec.state_path),
                            )
                            waiting.append(f"{spec.key}: external tuner owns state lock")
                            continue
                        if spec.key in recovery_failures:
                            raise ConfigurationError(
                                f"{spec.key} recovery exited {recovery_failures[spec.key]} "
                                "without a validation winner or external lock"
                            )
                        recovery_job = TuneJob(
                            spec.key, wave, spec.gpu, spec.model, spec.loss,
                            spec.config_path, spec.state_path, spec.seed,
                        )
                        command = recovery_job.command(
                            self.args.python,
                            retry_running=retry_running,
                            retry_failed=has_failed and self.args.retry_failed,
                        )
                        if self.args.dry_run:
                            waiting.append(
                                f"{spec.key}: would recover on GPU {spec.gpu}: "
                                f"{shlex.join(command)}"
                            )
                            continue
                        gpu_processes, used_memory = gpu_usage(spec.gpu)
                        if (
                            gpu_processes
                            or used_memory > self.args.gpu_memory_threshold_mib
                        ):
                            waiting.append(
                                f"{spec.key}: GPU {spec.gpu} busy "
                                f"pids={gpu_processes} memory={used_memory} MiB"
                            )
                            continue
                        # Close the lock/GPU observation-to-launch race by
                        # relying on tune.py's own exclusive state lock.  If an
                        # external watcher wins, its lock is adopted next poll.
                        if training_source_fingerprint() != self.source_fingerprint:
                            raise ConfigurationError(
                                f"training source changed before recovering {spec.key}"
                            )
                        log_path = self.args.job_log_root / f"{wave}-recovery-{spec.key}.log"
                        log_path.parent.mkdir(parents=True, exist_ok=True)
                        handle = log_path.open("a", encoding="utf-8")
                        handle.write(f"\n[{_utc_now()}] $ {shlex.join(command)}\n")
                        handle.flush()
                        process = subprocess.Popen(
                            command, cwd=REPOSITORY_ROOT, env=self.environment,
                            stdout=handle, stderr=subprocess.STDOUT, text=True,
                        )
                        processes[spec.key] = (spec, process, handle)
                        self.state.set_stage_job(
                            wave, spec.key, status="recovery_running", gpu=spec.gpu,
                            model=spec.model, loss=spec.loss,
                            config_path=str(spec.config_path),
                            state_path=str(spec.state_path), command=command,
                            pid=process.pid, pid_start_ticks=_pid_start_ticks(process.pid),
                            log_path=str(log_path), started_at=_utc_now(),
                        )
                        self.state.event(
                            "recovery_started",
                            f"{wave}/{spec.key} resumed on idle GPU {spec.gpu}",
                            pid=process.pid,
                        )
                        waiting.append(f"{spec.key}: recovery launched on GPU {spec.gpu}")
                        continue

                    if lock_held or spec.key in processes:
                        # ``best`` is written immediately before tuner exit.
                        # Wait for lock/process release before starting Wave 2.
                        waiting.append(f"{spec.key}: winner written; waiting for tuner exit")
                        continue
                    recovery_failures.pop(spec.key, None)
                    winners[spec.key] = selected
                    self.state.set_stage_job(
                        wave, spec.key, status="completed", gpu=spec.gpu,
                        winner=selected.frozen_record(), state_path=str(spec.state_path),
                    )

                if len(winners) == len(specs) and not processes:
                    self.state.set_stage_status(wave, "parents_validated")
                    return winners
                marker = tuple(waiting)
                if marker != last_waiting:
                    self.state.event(
                        "waiting", f"{wave}: {len(waiting)} studies incomplete",
                        reasons=waiting,
                    )
                    last_waiting = marker
                if self.args.dry_run:
                    raise StudyIncomplete("; ".join(waiting))
                self._sleep()
        finally:
            for _, process, handle in processes.values():
                # Never terminate a training process merely because the
                # supervisor was interrupted or timed out.
                if process.poll() is not None:
                    handle.close()

    def _write_configs(self, configs: Mapping[str, Mapping[str, Any]], wave: str) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        for key, config in configs.items():
            path = self.args.generated_root / f"{wave}-{key.replace('_', '-')}.yaml"
            content = render_yaml(config)
            if self.args.dry_run:
                print(f"[DRY-RUN] generate {path}\n{content}")
            else:
                atomic_write_once(path, content)
                # Re-parse with the production tuner before recording it.
                load_search_space(path)
            paths[key] = path
        return paths

    def _winner_for_job(self, job: TuneJob) -> ValidationWinner:
        return self.load_winner(
            ParentSpec(
                job.key,
                job.gpu,
                job.model,
                job.loss,
                job.state_path,
                job.config_path,
                job.seed,
            )
        )

    def run_jobs(self, jobs: Sequence[TuneJob]) -> dict[str, ValidationWinner]:
        if not jobs:
            raise ConfigurationError("a campaign wave must contain at least one job")
        wave = jobs[0].wave
        assigned_gpus = [gpu for job in jobs for gpu in _job_gpu_ids(job)]
        require_full_wave = getattr(self, "require_full_gpu_wave", True)
        if (
            len(assigned_gpus) != len(set(assigned_gpus))
            or (require_full_wave and set(assigned_gpus) != PHYSICAL_GPUS)
        ):
            requirement = (
                "non-overlapping worker pools covering GPUs 4-7"
                if require_full_wave
                else "non-overlapping worker pools using only GPUs 4-7"
            )
            raise ConfigurationError(f"{wave} must map {requirement}")
        completed: dict[str, ValidationWinner] = {}
        pending: list[TuneJob] = []
        snapshot = self.state.snapshot()
        stage_records = snapshot.get("stages", {}).get(wave, {}).get("jobs", {})
        for job in jobs:
            try:
                completed[job.key] = self._winner_for_job(job)
                self.state.set_stage_job(wave, job.key, status="completed", gpu=job.gpu,
                                         state_path=str(job.state_path))
                continue
            except StudyIncomplete:
                pass
            record = stage_records.get(job.key, {}) if isinstance(stage_records, dict) else {}
            if record.get("status") == "running" and _recorded_process_alive(record):
                # A previous campaign process still owns this job.  Do not duplicate it.
                while _recorded_process_alive(record):
                    self._sleep()
                try:
                    completed[job.key] = self._winner_for_job(job)
                    self.state.set_stage_job(wave, job.key, status="completed", gpu=job.gpu,
                                             state_path=str(job.state_path))
                    continue
                except StudyIncomplete:
                    pass
            pending.append(job)

        if not pending:
            self.state.set_stage_status(wave, "completed")
            return completed
        if self.args.dry_run:
            for job in pending:
                print(f"[DRY-RUN gpu={job.gpu}] {shlex.join(job.command(self.args.python))}")
            raise StudyIncomplete(f"{wave} has {len(pending)} pending jobs")

        self.wait_for_gpus(
            [gpu for job in pending for gpu in _job_gpu_ids(job)], wave
        )
        # A detached predecessor may have completed while we were waiting for
        # its GPU.  Re-read validation state before deciding to launch.
        still_pending: list[TuneJob] = []
        for job in pending:
            try:
                completed[job.key] = self._winner_for_job(job)
                self.state.set_stage_job(
                    wave, job.key, status="completed", gpu=job.gpu,
                    state_path=str(job.state_path),
                )
            except StudyIncomplete:
                still_pending.append(job)
        pending = still_pending
        if not pending:
            self.state.set_stage_status(wave, "completed")
            return completed
        if training_source_fingerprint() != self.source_fingerprint:
            raise ConfigurationError(f"training source changed before launching {wave}")
        processes: dict[str, tuple[TuneJob, subprocess.Popen[Any], Any]] = {}
        for job in pending:
            retry_running, has_failed = _state_retry_flags(job.state_path)
            if has_failed and not self.args.retry_failed:
                raise ConfigurationError(
                    f"{job.state_path} has failed trials; rerun campaign with --retry-failed"
                )
            command = job.command(
                self.args.python,
                retry_running=retry_running,
                retry_failed=has_failed and self.args.retry_failed,
            )
            log_path = self.args.job_log_root / f"{job.wave}-{job.key}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("a", encoding="utf-8")
            handle.write(f"\n[{_utc_now()}] $ {shlex.join(command)}\n")
            handle.flush()
            process = subprocess.Popen(
                command,
                cwd=REPOSITORY_ROOT,
                env=self.environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self.state.set_stage_job(
                wave, job.key, status="running", gpu=job.gpu,
                model=job.model, loss=job.loss, config_path=str(job.config_path),
                state_path=str(job.state_path), command=command, pid=process.pid,
                pid_start_ticks=_pid_start_ticks(process.pid), log_path=str(log_path),
                started_at=_utc_now(),
            )
            self.state.event("job_started", f"{wave}/{job.key} started on GPU {job.gpu}", pid=process.pid)
            processes[job.key] = (job, process, handle)

        failures: list[str] = []
        while processes:
            for key, (job, process, handle) in list(processes.items()):
                returncode = process.poll()
                if returncode is None:
                    continue
                handle.close()
                del processes[key]
                if returncode != 0:
                    failures.append(f"{job.key} exited {returncode}")
                    self.state.set_stage_job(wave, job.key, status="failed", returncode=returncode,
                                             ended_at=_utc_now())
                    self.state.event("job_failed", f"{wave}/{job.key} exited {returncode}")
                    continue
                try:
                    completed[job.key] = self._winner_for_job(job)
                except StudyIncomplete as exc:
                    failures.append(f"{job.key} exited 0 without winner: {exc}")
                    self.state.set_stage_job(wave, job.key, status="failed", returncode=returncode,
                                             failure=str(exc), ended_at=_utc_now())
                    continue
                self.state.set_stage_job(wave, job.key, status="completed", returncode=returncode,
                                         winner=completed[job.key].frozen_record(), ended_at=_utc_now())
                self.state.event("job_completed", f"{wave}/{job.key} validation winner selected")
            if processes:
                self._sleep()
        if failures:
            self.state.set_stage_status(wave, "failed")
            raise ConfigurationError("; ".join(failures))
        self.state.set_stage_status(wave, "completed")
        return completed

    def _wave2_jobs(self, paths: Mapping[str, Path]) -> tuple[TuneJob, ...]:
        return (
            TuneJob("basic_bce", "wave2", "4", "basic", "bce", paths["basic_bce"],
                    CAMPAIGN_ROOT / "wave2-basic-bce-final.json"),
            TuneJob("comic_bce", "wave2", "6", "comic-s", "bce", paths["comic_bce"],
                    CAMPAIGN_ROOT / "wave2-comic-bce-final.json"),
            TuneJob("comic_ral", "wave2", "7", "comic-s", "ral", paths["comic_ral"],
                    CAMPAIGN_ROOT / "wave2-comic-ral-epsilon.json"),
            TuneJob("comic_apl", "wave2", "5", "comic-s", "apl", paths["comic_apl"],
                    CAMPAIGN_ROOT / "wave2-comic-apl-epsilon.json"),
        )

    def _wave3_jobs(self, paths: Mapping[str, Path]) -> tuple[TuneJob, ...]:
        return (
            TuneJob("basic_ral", "wave3", "4", "basic", "ral", paths["basic_ral"],
                    CAMPAIGN_ROOT / "wave3-basic-ral-final.json"),
            TuneJob("basic_apl", "wave3", "6", "basic", "apl", paths["basic_apl"],
                    CAMPAIGN_ROOT / "wave3-basic-apl-final.json"),
            TuneJob("comic_ral", "wave3", "7", "comic-s", "ral", paths["comic_ral"],
                    CAMPAIGN_ROOT / "wave3-comic-ral-final.json"),
            TuneJob("comic_apl", "wave3", "5", "comic-s", "apl", paths["comic_apl"],
                    CAMPAIGN_ROOT / "wave3-comic-apl-final.json"),
        )

    def run_tests(
        self,
        winners: Sequence[ValidationWinner],
        *,
        selection_winners: Sequence[ValidationWinner] | None = None,
        expected_seeds: Sequence[int] = (SEED,),
        evaluation_launcher: Path | None = None,
    ) -> None:
        """Open test only after the complete frozen model/loss/seed factorial.

        ``selection_winners`` are the six seed-42 HPO records frozen in the
        campaign state.  Additional ``winners`` may be clean fixed-HP seed
        replications, but every requested seed must contain the exact same 2x3
        model/loss factorial before any test command can be constructed.
        """

        seeds = tuple(expected_seeds)
        if (
            not seeds
            or len(seeds) != len(set(seeds))
            or any(
                isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
                for seed in seeds
            )
        ):
            raise ConfigurationError("final tests require distinct non-negative seeds")
        expected = {
            (model, loss, seed)
            for seed in seeds
            for model, loss in FINAL_PAIRS
        }
        triples = [(winner.model, winner.loss, winner.seed) for winner in winners]
        if len(triples) != len(expected) or set(triples) != expected:
            raise ConfigurationError(
                "final tests require exactly one state for every "
                "basic/comic-s x bce/apl/ral x requested seed cell"
            )
        if len({winner.state_path for winner in winners}) != len(winners):
            raise ConfigurationError("final tests require distinct tuning states")
        frozen_selection = tuple(
            winners if selection_winners is None else selection_winners
        )
        selection_cells = {
            (winner.model, winner.loss, winner.seed) for winner in frozen_selection
        }
        expected_selection = {
            (model, loss, SEED) for model, loss in FINAL_PAIRS
        }
        allow_distinct_selection = getattr(
            self, "allow_distinct_selection_states", False
        )
        if (
            len(frozen_selection) != len(FINAL_PAIRS)
            or selection_cells != expected_selection
            or (
                not allow_distinct_selection
                and not {winner.state_path for winner in frozen_selection}.issubset(
                    {winner.state_path for winner in winners}
                )
            )
        ):
            raise ConfigurationError(
                "campaign freeze requires the six seed-42 HPO winners"
            )
        if training_source_fingerprint() != self.source_fingerprint:
            raise ConfigurationError("training source changed before final winner freeze")
        self.state.freeze(frozen_selection)
        final_paths = [winner.state_path for winner in winners]
        plan_command = [
            str(self.args.python),
            str(REPOSITORY_ROOT / "scripts/run_tuned_tests.py"),
            *(str(path) for path in final_paths),
            "--gpus", "4,6,7,5",
            "--state-dir", str(self.args.evaluation_root),
            "--wandb", "--wandb-mode", "online",
        ]
        if evaluation_launcher is not None:
            launcher_path = evaluation_launcher.expanduser().resolve()
            if not self.args.dry_run and not launcher_path.is_file():
                raise ConfigurationError(
                    f"dedicated evaluation launcher does not exist: {launcher_path}"
                )
            plan_command.extend(["--launcher", str(launcher_path)])
        selection_metric = getattr(self, "selection_metric", METRIC_NAME)
        if selection_metric != METRIC_NAME:
            plan_command.extend(["--selection-metric", selection_metric])
        if selection_metric == "val_tail_head_constrained" and len(seeds) > 1:
            plan_command.extend(
                ["--require-tail-factorial-seeds", ",".join(str(seed) for seed in seeds)]
            )
        test_record = self.state.snapshot().get("test", {})
        if test_record.get("status") == "completed":
            recorded_plan = test_record.get("plan_command", test_record.get("command"))
            if recorded_plan != plan_command:
                raise ConfigurationError("completed final-test command differs from frozen plan")
            required_outputs = ["state.json", "results.csv", "results.md"]
            if len(seeds) > 1:
                required_outputs.extend(
                    ["results_aggregate.csv", "results_aggregate.md"]
                )
            for filename in required_outputs:
                if not (self.args.evaluation_root / filename).is_file():
                    raise ConfigurationError(
                        f"completed final test is missing {self.args.evaluation_root / filename}"
                    )
            return
        if test_record.get("status") == "running" and _recorded_process_alive(test_record):
            while _recorded_process_alive(test_record):
                self._sleep()

        if self.args.dry_run:
            print(f"[DRY-RUN TEST] {shlex.join(plan_command)}")
            return
        existing_evaluation_files = (
            list(self.args.evaluation_root.iterdir())
            if self.args.evaluation_root.is_dir()
            else []
        )
        if existing_evaluation_files and not test_record.get("command"):
            raise ConfigurationError(
                f"dedicated evaluation directory is not empty: {self.args.evaluation_root}"
            )
        self.wait_for_gpus(("4", "6", "7", "5"), "final_test")
        command = list(plan_command)
        if test_record.get("status") == "failed":
            if not self.args.retry_failed:
                raise ConfigurationError("final test failed; rerun with --retry-failed")
            command.append("--retry-failed")
        elif test_record.get("status") == "running":
            # The recorded PID is gone and all GPUs were observed idle.
            command.append("--retry-running")
        log_path = self.args.job_log_root / "final-test.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n[{_utc_now()}] $ {shlex.join(command)}\n")
            handle.flush()
            process = subprocess.Popen(
                command, cwd=REPOSITORY_ROOT, env=self.environment,
                stdout=handle, stderr=subprocess.STDOUT, text=True,
            )
            self.state.set_test(
                status="running", plan_command=plan_command, command=command, pid=process.pid,
                pid_start_ticks=_pid_start_ticks(process.pid), started_at=_utc_now(),
                frozen_state_paths=[str(path) for path in final_paths], log_path=str(log_path),
            )
            returncode = process.wait()
        if returncode != 0:
            self.state.set_test(status="failed", returncode=returncode, ended_at=_utc_now())
            self.state.event("test_failed", f"final one-shot test runner exited {returncode}")
            raise ConfigurationError(f"final test runner exited {returncode}")
        required_outputs = ["state.json", "results.csv", "results.md"]
        if len(seeds) > 1:
            required_outputs.extend(["results_aggregate.csv", "results_aggregate.md"])
        for filename in required_outputs:
            if not (self.args.evaluation_root / filename).is_file():
                self.state.set_test(
                    status="failed", returncode=returncode,
                    failure=f"missing {filename}", ended_at=_utc_now(),
                )
                raise ConfigurationError(
                    f"final test runner did not create {self.args.evaluation_root / filename}"
                )
        self.state.set_test(status="completed", returncode=returncode, ended_at=_utc_now())
        self.state.event("test_completed", "final one-shot test runner exited 0")

    def run(self) -> int:
        parents = self.wait_for_winners(parent_specs(), "wave1")
        wave2_configs = build_wave2_configs(parents)
        wave2_paths = self._write_configs(wave2_configs, "wave2")
        wave2 = self.run_jobs(self._wave2_jobs(wave2_paths))

        wave3_configs = build_wave3_configs(wave2)
        wave3_paths = self._write_configs(wave3_configs, "wave3")
        wave3 = self.run_jobs(self._wave3_jobs(wave3_paths))

        # Frozen order is also the order passed to the one-shot test runner.
        final_winners = (
            wave2["basic_bce"],
            wave2["comic_bce"],
            wave3["basic_ral"],
            wave3["basic_apl"],
            wave3["comic_ral"],
            wave3["comic_apl"],
        )
        self.run_tests(final_winners)
        return 0


def print_status(path: Path) -> int:
    if not path.is_file():
        print(f"campaign state does not exist: {path}")
        return 3
    state = _load_json(path)
    print(json.dumps(state, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-state", type=Path, default=CAMPAIGN_ROOT / "campaign.json")
    parser.add_argument("--campaign-log", type=Path, default=CAMPAIGN_ROOT / "campaign.jsonl")
    parser.add_argument("--generated-root", type=Path, default=GENERATED_ROOT)
    parser.add_argument("--job-log-root", type=Path, default=CAMPAIGN_ROOT / "logs/campaign")
    parser.add_argument("--evaluation-root", type=Path, default=EVALUATION_ROOT)
    parser.add_argument("--python", type=Path, default=Path(sys.executable).resolve())
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--timeout-seconds", type=float, default=0.0,
                        help="0 waits indefinitely")
    parser.add_argument("--gpu-memory-threshold-mib", type=int, default=1024)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        for name in ("campaign_state", "campaign_log", "generated_root", "job_log_root", "evaluation_root", "python"):
            path = getattr(arguments, name).expanduser()
            setattr(arguments, name, path if path.is_absolute() else (REPOSITORY_ROOT / path).resolve())
        if arguments.status:
            return print_status(arguments.campaign_state)
        if arguments.poll_seconds <= 0:
            raise ConfigurationError("--poll-seconds must be positive")
        if arguments.timeout_seconds < 0:
            raise ConfigurationError("--timeout-seconds cannot be negative")
        if arguments.gpu_memory_threshold_mib < 0:
            raise ConfigurationError("--gpu-memory-threshold-mib cannot be negative")
        if not arguments.python.is_file():
            raise ConfigurationError(f"Python executable does not exist: {arguments.python}")
        if arguments.dry_run:
            return Campaign(arguments).run()
        arguments.campaign_state.parent.mkdir(parents=True, exist_ok=True)
        lock_path = arguments.campaign_state.with_suffix(arguments.campaign_state.suffix + ".lock")
        with exclusive_file_lock(lock_path):
            return Campaign(arguments).run()
    except StudyIncomplete as exc:
        print(f"[WAITING] {exc}", file=sys.stderr)
        return 3
    except ConfigurationError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
