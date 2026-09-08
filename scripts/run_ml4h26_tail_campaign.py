#!/usr/bin/env python3
"""Run the GPU-4--7 ML4H tail campaign through frozen one-shot tests.

Selection is validation-only: maximize tail AP subject to a predeclared
one-point absolute head-AP margin.  Wave 1 uses historical validation BCE
anchors.  After tuned batch-20 BCE anchors are selected, Wave 2b rebuilds the
constraint separately for Basic and COMIC-S from those selected epochs.  The
six seed-42 HP winners are then frozen and trained cleanly at seeds 3407 and
9137 before all 18 checkpoints are globally frozen and tested exactly once.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    from scripts.run_matrix import (
        ConfigurationError,
        REPOSITORY_ROOT,
        exclusive_file_lock,
    )
    from scripts.run_ml4h26_campaign import (
        COMIC_KEYS,
        COMMON_COMPUTE,
        FINAL_PAIRS,
        OPTIMIZER_KEYS,
        SEED,
        Campaign,
        ParentSpec,
        StudyIncomplete,
        TuneJob,
        ValidationWinner,
        atomic_write_once,
        load_validation_winner,
        _load_json,
        _pid_start_ticks,
        _recorded_process_alive,
        _require_parameter,
        _sha256_file,
        _utc_now,
        print_status,
        render_yaml,
    )
    from scripts.tune import load_search_space
except ModuleNotFoundError:  # pragma: no cover - direct CLI import path
    from run_matrix import (  # type: ignore
        ConfigurationError,
        REPOSITORY_ROOT,
        exclusive_file_lock,
    )
    from run_ml4h26_campaign import (  # type: ignore
        COMIC_KEYS,
        COMMON_COMPUTE,
        FINAL_PAIRS,
        OPTIMIZER_KEYS,
        SEED,
        Campaign,
        ParentSpec,
        StudyIncomplete,
        TuneJob,
        ValidationWinner,
        atomic_write_once,
        load_validation_winner,
        _load_json,
        _pid_start_ticks,
        _recorded_process_alive,
        _require_parameter,
        _sha256_file,
        _utc_now,
        print_status,
        render_yaml,
    )
    from tune import load_search_space  # type: ignore


TAIL_METRIC = "val_tail_head_constrained"
TAIL_CAMPAIGN_ID = "ml4h26-tail-locked-post-exploratory-v2-final"
LEGACY_STAGE_A_ROOT = REPOSITORY_ROOT / "save/orchestration/tuning/ml4h26-tail"
TAIL_ROOT = REPOSITORY_ROOT / "save/orchestration/tuning/ml4h26-tail-v2-final"
TAIL_GENERATED_ROOT = TAIL_ROOT / "generated"
TAIL_EVALUATION_ROOT = (
    REPOSITORY_ROOT / "save/orchestration/evaluation/ml4h26-tail-v2-final-tuned"
)
TAIL_EVALUATION_LAUNCHER = REPOSITORY_ROOT / "scripts/eval_frozen_predictions.sh"
DEADLINE_KST = dt.datetime(2026, 9, 3, 23, 59, 59, tzinfo=dt.timezone(dt.timedelta(hours=9)))
BUDGETS = [3, 6, 12, 20]
HEAD_MARGIN = 0.01
SENSITIVITY_MARGINS = [0.0, 0.005, 0.01]
FINAL_SEEDS = (SEED, 3407, 9137)
PAIRED_BOOTSTRAP_REPLICATES = 1000
PAIRED_BOOTSTRAP_SEED = 260903
PAIRED_BOOTSTRAP_OUTPUT = "paired-bootstrap"
PAIRED_BOOTSTRAP_FILES = (
    "point_estimates.csv",
    "paired_deltas.csv",
    "paired_deltas.md",
    "bootstrap_replicates.npz",
    "paired_results.json",
)
LABEL_ONLY_PREFLIGHT = TAIL_ROOT / "label-only-zero-positive-preflight.json"
LABEL_COLUMNS = (
    "Atelectasis", "Calcification of the Aorta", "Cardiomegaly", "Consolidation",
    "Edema", "Emphysema", "Enlarged Cardiomediastinum", "Fibrosis", "Fracture",
    "Hernia", "Infiltration", "Lung Lesion", "Lung Opacity", "Mass", "No Finding",
    "Nodule", "Pleural Effusion", "Pleural Other", "Pleural Thickening",
    "Pneumomediastinum", "Pneumonia", "Pneumoperitoneum", "Pneumothorax",
    "Subcutaneous Emphysema", "Support Devices", "Tortuous Aorta",
)
SHOT_INDICES = {
    "head": (0, 2, 4, 12, 14, 16, 20, 24),
    "medium": (1, 3, 5, 6, 8, 9, 10, 13, 15, 22),
    "tail": (7, 11, 17, 18, 19, 21, 23, 25),
}


def tail_parent_specs(root: Path = REPOSITORY_ROOT) -> tuple[ParentSpec, ...]:
    state_root = root / "save/orchestration/tuning/ml4h26-tail"
    grid_root = root / "tuning/grids"
    return (
        ParentSpec(
            "basic_bce_optimizer", "4", "basic", "bce",
            state_root / "wave1-basic-bce-optimizer.json",
            grid_root / "ml4h26_tail_basic_bce_optimizer.yaml",
        ),
        ParentSpec(
            "comic_bce_model", "6", "comic-s", "bce",
            state_root / "wave1-comic-bce-model.json",
            grid_root / "ml4h26_tail_comic_bce_model.yaml",
        ),
    )


def _choice(values: Sequence[Any], model: str, loss: str) -> dict[str, Any]:
    return {
        "type": "choice",
        "values": list(values),
        "when": {"model": model, "loss": loss},
    }


def _parent_record(winner: ValidationWinner) -> dict[str, Any]:
    return {
        "state_path": str(winner.state_path),
        "state_sha256": winner.state_sha256,
        "candidate_id": winner.candidate_id,
        "validation_metric": winner.validation_metric,
        "validation_score": winner.metric,
        "selection_details": (
            None
            if winner.selection_details is None
            else dict(winner.selection_details)
        ),
    }


def tail_grid_config(
    *,
    name: str,
    wave: str,
    model: str,
    loss: str,
    fixed: Mapping[str, Any],
    parameters: Mapping[str, Mapping[str, Any]],
    policy: Mapping[str, Any],
    parents: Sequence[ValidationWinner],
) -> dict[str, Any]:
    size = math.prod(len(spec["values"]) for spec in parameters.values())
    return {
        "schema_version": 1,
        "provenance": {
            "campaign": TAIL_CAMPAIGN_ID,
            "wave": wave,
            "selection_source": "validation_only",
            "test_access": "forbidden",
            "hard_deadline_kst": DEADLINE_KST.isoformat(),
            "parents": [_parent_record(winner) for winner in parents],
        },
        "study": {
            "name": name,
            "strategy": "grid",
            "max_grid_size": size,
            "state_dir": "save/orchestration/tuning/ml4h26-tail-v2-final",
        },
        "metric": {"name": TAIL_METRIC, "mode": "max"},
        "selection_policy": copy.deepcopy(dict(policy)),
        "successive_halving": {
            "budgets": list(BUDGETS),
            "reduction_factor": 3,
        },
        "fixed_parameters": dict(fixed),
        "parameters": dict(parameters),
    }


def macro_grid_config(
    *, name: str, wave: str, model: str, fixed: Mapping[str, Any],
    parameters: Mapping[str, Mapping[str, Any]],
    parents: Sequence[ValidationWinner] = (),
) -> dict[str, Any]:
    size = math.prod(len(spec["values"]) for spec in parameters.values())
    return {
        "schema_version": 1,
        "provenance": {
            "campaign": TAIL_CAMPAIGN_ID,
            "wave": wave,
            "selection_source": "validation_only",
            "selection_rule": "maximize_val_map_macro_only",
            "test_access": "forbidden",
            "hard_deadline_kst": DEADLINE_KST.isoformat(),
            "parents": [_parent_record(parent) for parent in parents],
        },
        "study": {
            "name": name, "strategy": "grid", "max_grid_size": size,
            "state_dir": "save/orchestration/tuning/ml4h26-tail-v2-final",
        },
        "metric": {"name": "val_map_macro", "mode": "max"},
        "successive_halving": {
            "budgets": list(BUDGETS), "reduction_factor": 3,
        },
        "fixed_parameters": dict(fixed),
        "parameters": dict(parameters),
    }


def _policy_from_winner(winner: ValidationWinner) -> dict[str, Any]:
    policy = winner.selection_policy
    if not isinstance(policy, Mapping):
        raise ConfigurationError(f"{winner.state_path}: winner has no tail policy")
    return copy.deepcopy(dict(policy))


def _selected_head(winner: ValidationWinner) -> float:
    details = winner.selection_details
    if not isinstance(details, Mapping):
        raise ConfigurationError(f"{winner.state_path}: winner has no selected-epoch metrics")
    value = details.get("constraint_value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{winner.state_path}: selected head AP is invalid")
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ConfigurationError(f"{winner.state_path}: selected head AP is outside [0,1]")
    return value


def _optimizer(winner: ValidationWinner, *, comic: bool) -> dict[str, Any]:
    keys = (*OPTIMIZER_KEYS, *COMIC_KEYS) if comic else OPTIMIZER_KEYS
    return {name: _require_parameter(winner.parameters, name) for name in keys}


def build_stage_a1_configs() -> dict[str, dict[str, Any]]:
    """Start fresh BCE-only backbone tuning with official validation mAP."""

    return {
        "basic_bce": macro_grid_config(
            name="ml4h26-tail-v2-final-stage-a1-basic-bce-optimizer",
            wave="stage-a1", model="basic",
            fixed={**COMMON_COMPUTE, "model.warmup_ratio": 0.03},
            parameters={
                "model.lr": _choice([3e-5, 6e-5, 1e-4], "basic", "bce"),
                "model.weight_decay": _choice([1e-5, 1e-4, 1e-3], "basic", "bce"),
            },
        ),
        "comic_bce": macro_grid_config(
            name="ml4h26-tail-v2-final-stage-a1-comic-bce-model",
            wave="stage-a1", model="comic-s",
            fixed={
                **COMMON_COMPUTE, "model.lr": 3e-5,
                "model.weight_decay": 1e-4, "model.warmup_ratio": 0.03,
                "model.lambda_b": 1.0,
            },
            parameters={
                "model.lambda_m": _choice([0.5, 1.0, 2.0], "comic-s", "bce"),
                "model.htb_gamma": _choice([1.0, 2.0, 3.0], "comic-s", "bce"),
            },
        ),
    }


def build_stage_a2_configs(
    winners: Mapping[str, ValidationWinner],
) -> dict[str, dict[str, Any]]:
    basic = winners["basic_bce"]
    comic = winners["comic_bce"]
    basic_optimizer = {
        "model.lr": _require_parameter(basic.parameters, "model.lr"),
        "model.weight_decay": _require_parameter(basic.parameters, "model.weight_decay"),
    }
    comic_fixed = {
        **COMMON_COMPUTE,
        "model.warmup_ratio": 0.03,
        **{name: _require_parameter(comic.parameters, name) for name in COMIC_KEYS},
    }
    return {
        "basic_bce": macro_grid_config(
            name="ml4h26-tail-v2-stage-a2-basic-bce-warmup", wave="stage-a2",
            model="basic",
            fixed={**COMMON_COMPUTE, **basic_optimizer},
            parameters={"model.warmup_ratio": _choice([0.0, 0.03, 0.1], "basic", "bce")},
            parents=[basic],
        ),
        "comic_bce": macro_grid_config(
            name="ml4h26-tail-v2-stage-a2-comic-bce-optimizer", wave="stage-a2",
            model="comic-s", fixed=comic_fixed,
            parameters={
                "model.lr": _choice([3e-5, 6e-5, 1e-4], "comic-s", "bce"),
                "model.weight_decay": _choice([1e-5, 1e-4, 1e-3], "comic-s", "bce"),
            },
            parents=[comic],
        ),
    }


def build_stage_a3_config(comic: ValidationWinner) -> dict[str, dict[str, Any]]:
    return {
        "comic_bce": macro_grid_config(
            name="ml4h26-tail-v2-stage-a3-comic-bce-warmup",
            wave="stage-a3", model="comic-s",
            fixed={
                **COMMON_COMPUTE,
                **{
                    name: _require_parameter(comic.parameters, name)
                    for name in ("model.lr", "model.weight_decay", *COMIC_KEYS)
                },
            },
            parameters={
                "model.warmup_ratio": _choice([0.0, 0.03, 0.1], "comic-s", "bce")
            },
            parents=[comic],
        )
    }


def _loss_primary(winner: ValidationWinner, loss: str) -> dict[str, Any]:
    if loss == "ral":
        keys = (
            "model.loss_kwargs.lamb",
            "model.loss_kwargs.gamma_neg",
            "model.loss_kwargs.gamma_pos",
            "model.loss_kwargs.clip",
        )
    elif loss == "apl":
        keys = (
            "model.loss_kwargs.gamma_neg",
            "model.loss_kwargs.gamma_pos",
            "model.loss_kwargs.clip",
        )
    else:  # pragma: no cover - internal contract
        raise AssertionError(loss)
    return {name: _require_parameter(winner.parameters, name) for name in keys}


def _rung_reference(winner: ValidationWinner, output_path: Path) -> dict[str, Any]:
    """Freeze BCE head AP at the exact endpoint of each SH rung."""

    state = _load_json(winner.state_path)
    references: dict[str, Any] = {}
    for budget in BUDGETS:
        trial_id = f"{winner.candidate_id}-e{budget}"
        trial = state.get("rungs", {}).get(str(budget), {}).get("trials", {}).get(trial_id)
        if not isinstance(trial, Mapping) or trial.get("status") != "completed":
            raise ConfigurationError(f"missing completed BCE winner rung: {trial_id}")
        raw_source = trial.get("metric_source")
        if not isinstance(raw_source, str):
            raise ConfigurationError(f"BCE rung has no validation source: {trial_id}")
        summary_path = Path(raw_source).expanduser().resolve()
        metrics_path = summary_path.parent / "metrics.jsonl"
        manifest_path = summary_path.parent / "manifest.json"
        if not metrics_path.is_file() or not manifest_path.is_file():
            raise ConfigurationError(f"BCE rung provenance is incomplete: {trial_id}")
        manifest = _load_json(manifest_path)
        if manifest.get("status") != "completed" or manifest.get("auto_test") is not False:
            raise ConfigurationError(f"BCE rung is not validation-only: {trial_id}")
        endpoint = []
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("epoch") == budget - 1:
                endpoint.append(record)
        if len(endpoint) != 1:
            raise ConfigurationError(f"BCE rung endpoint is ambiguous: {trial_id}")
        metrics = endpoint[0].get("metrics", endpoint[0])
        head = metrics.get("val_head_map")
        if (
            isinstance(head, bool) or not isinstance(head, (int, float))
            or not math.isfinite(float(head)) or not 0.0 <= float(head) <= 1.0
            or metrics.get("val_head_valid_ap_classes") != 8.0
            or metrics.get("val_tail_valid_ap_classes") != 8.0
        ):
            raise ConfigurationError(f"invalid BCE head endpoint: {trial_id}")
        references[str(budget)] = {
            "epoch": budget - 1,
            "head_map": float(head),
            "metrics_path": str(metrics_path),
            "metrics_sha256": _sha256_file(metrics_path),
            "manifest_path": str(manifest_path),
            "manifest_sha256": _sha256_file(manifest_path),
        }
    payload = {
        "schema_version": 1,
        "status": "completed",
        "protocol": "rung_matched_bce_v1",
        "model": winner.model,
        "loss": "bce",
        "seed": SEED,
        "selection_metric": winner.validation_metric,
        "candidate_id": winner.candidate_id,
        "budgets": list(BUDGETS),
        "state_path": str(winner.state_path.resolve()),
        "state_sha256": winner.state_sha256,
        "references": references,
    }
    atomic_write_once(output_path, json.dumps(payload, indent=2, sort_keys=False) + "\n")
    return _load_json(output_path)


def rung_matched_policy(winner: ValidationWinner, reference_path: Path) -> dict[str, Any]:
    reference = _rung_reference(winner, reference_path)
    baselines = {
        key: float(reference["references"][key]["head_map"])
        for key in map(str, BUDGETS)
    }
    return {
        "type": "constrained_tail_rung_matched_v2",
        "objective_metric": "val_tail_map",
        "constraint_metric": "val_head_map",
        "scalar_metric": TAIL_METRIC,
        "mode": "max",
        "head_margin": HEAD_MARGIN,
        "head_baselines_by_budget": baselines,
        "head_floors_by_budget": {
            key: value - HEAD_MARGIN for key, value in baselines.items()
        },
        "fallback": "min_head_violation",
        "valid_classes_metric": "val_tail_valid_ap_classes",
        "expected_valid_classes": 8,
        "sensitivity_margins": list(SENSITIVITY_MARGINS),
        "baseline_source": {
            "path": str(reference_path.resolve()),
            "sha256": _sha256_file(reference_path),
            "split": "validation",
            "monitor": winner.validation_metric,
            "metric": "val_head_map",
            "model": winner.model,
            "loss": "bce",
            "seed": SEED,
            "state_path": str(winner.state_path.resolve()),
            "state_sha256": winner.state_sha256,
        },
        "callback_sha256": _sha256_file(
            REPOSITORY_ROOT / "scripts/tail_objective_callback.py"
        ),
    }


def build_primary_configs(
    anchors: Mapping[str, ValidationWinner], policies: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {}
    for model in ("basic", "comic-s"):
        anchor = anchors[model]
        policy = policies[model]
        base = {**COMMON_COMPUTE, **_optimizer(anchor, comic=model == "comic-s")}
        for loss in ("ral", "apl"):
            fixed = {
                **base,
                "model.loss_kwargs.clip": 0.05,
                "model.loss_kwargs.epsilon_pos": 1.0,
                "model.loss_kwargs.epsilon_pos_pow": -2.5,
            }
            key = f"{'comic' if model == 'comic-s' else 'basic'}_{loss}"
            if loss == "ral":
                fixed["model.loss_kwargs.gamma_pos"] = 0.0
                parameters = {
                    "model.loss_kwargs.lamb": _choice([1.0, 1.5, 2.0], model, loss),
                    "model.loss_kwargs.gamma_neg": _choice([2.0, 4.0, 6.0], model, loss),
                }
            else:
                parameters = {
                    "model.loss_kwargs.gamma_neg": _choice([2.0, 4.0, 6.0], model, loss),
                    "model.loss_kwargs.gamma_pos": _choice([0.0, 0.5, 1.0], model, loss),
                }
            configs[key] = tail_grid_config(
                name=f"ml4h26-tail-v2-stage-b-{model}-{loss}-primary",
                wave="stage-b", model=model, loss=loss, fixed=fixed,
                parameters=parameters, policy=policy, parents=[anchor],
            )
    return configs


def _parameter_digest(parameters: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        dict(parameters), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_epsilon_configs(
    anchors: Mapping[str, ValidationWinner],
    primary: Mapping[str, ValidationWinner],
) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {}
    for model in ("basic", "comic-s"):
        for loss in ("ral", "apl"):
            key = f"{'comic' if model == 'comic-s' else 'basic'}_{loss}"
            source = primary[key]
            fixed = {
                **COMMON_COMPUTE,
                **_optimizer(anchors[model], comic=model == "comic-s"),
                **_loss_primary(source, loss),
            }
            configs[key] = tail_grid_config(
                name=f"ml4h26-tail-v2-stage-c-{model}-{loss}-epsilon",
                wave="stage-c", model=model, loss=loss, fixed=fixed,
                parameters={
                    "model.loss_kwargs.epsilon_pos": _choice([0.5, 1.0, 2.0], model, loss),
                    "model.loss_kwargs.epsilon_pos_pow": _choice([-3.0, -2.5, -2.0], model, loss),
                },
                policy=_policy_from_winner(source), parents=[anchors[model], source],
            )
    return configs


def build_final_configs(
    winners: Sequence[ValidationWinner],
    policies: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build six one-candidate clean-fit configs for all three frozen seeds."""

    by_pair: dict[tuple[str, str], ValidationWinner] = {}
    for winner in winners:
        key = (winner.model, winner.loss)
        if key in by_pair:
            raise ConfigurationError(f"duplicate frozen HPO pair: {key}")
        by_pair[key] = winner
    if set(by_pair) != FINAL_PAIRS or len(winners) != len(FINAL_PAIRS):
        raise ConfigurationError("replication requires the frozen 2x3 HPO factorial")

    configs: dict[str, dict[str, Any]] = {}
    for model, loss in sorted(FINAL_PAIRS):
        winner = by_pair[(model, loss)]
        if winner.seed != SEED or winner.budget != 20:
            raise ConfigurationError(
                f"replication source must be a seed-{SEED}, 20-epoch HPO winner: "
                f"{model}/{loss}"
            )
        if winner.validation_metric != TAIL_METRIC and loss != "bce":
            raise ConfigurationError(f"final source uses another metric: {model}/{loss}")
        policy = copy.deepcopy(dict(policies[model]))
        baseline_source = policy.get("baseline_source")
        if (
            not isinstance(baseline_source, Mapping)
            or baseline_source.get("seed") != SEED
            or baseline_source.get("model") != model
        ):
            raise ConfigurationError(
                f"final policy is not bound to frozen seed-42 {model} BCE validation"
            )
        parameters = dict(winner.parameters)
        if "model.lr" not in parameters:
            raise ConfigurationError(f"frozen {model}/{loss} parameters have no model.lr")
        learning_rate = parameters.pop("model.lr")
        key = f"{'comic' if model == 'comic-s' else 'basic'}_{loss}"
        config = tail_grid_config(
            name=f"ml4h26-tail-v2-final-{model}-{loss}-frozen",
            wave="final-fit",
            model=model,
            loss=loss,
            fixed=parameters,
            parameters={"model.lr": _choice([learning_rate], model, loss)},
            policy=policy,
            parents=[winner],
        )
        config["successive_halving"] = {
            "budgets": [20],
            "reduction_factor": 2,
        }
        config["provenance"].update(
            {
                "stage": "fixed_hyperparameter_clean_fit",
                "hpo_seed": SEED,
                "final_seeds": list(FINAL_SEEDS),
                "hyperparameters_frozen": True,
                "frozen_hyperparameters_sha256": _parameter_digest(
                    winner.parameters
                ),
                "checkpoint_selection": {
                    "algorithm": "constrained_tail_rung_matched_v2",
                    "metric": TAIL_METRIC,
                    "policy_source": "frozen_seed42_hpo_winner",
                    "head_floor_adapts_per_replicate_seed": False,
                    "head_floors_by_budget": policy["head_floors_by_budget"],
                    "test_access": "forbidden_until_all_18_fits_frozen",
                },
            }
        )
        configs[key] = config
    return configs


def validate_paired_bootstrap_outputs(output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()
    missing = [name for name in PAIRED_BOOTSTRAP_FILES if not (output_dir / name).is_file()]
    if missing:
        raise ConfigurationError(
            "paired bootstrap is missing required outputs: " + ", ".join(missing)
        )
    payload = _load_json(output_dir / "paired_results.json")
    analysis = payload.get("analysis")
    inputs = payload.get("inputs")
    zero_positive = payload.get("zero_positive_audit")
    if payload.get("schema_version") != 1 or payload.get("status") != "completed":
        raise ConfigurationError("paired_results.json is not a completed schema-v1 result")
    confidence = analysis.get("confidence_level") if isinstance(analysis, Mapping) else None
    margin = (
        analysis.get("head_preservation_margin_absolute_map")
        if isinstance(analysis, Mapping)
        else None
    )
    if not isinstance(analysis, Mapping) or (
        analysis.get("bootstrap_replicates") != PAIRED_BOOTSTRAP_REPLICATES
        or analysis.get("random_seed") != PAIRED_BOOTSTRAP_SEED
        or analysis.get("resampling_unit") != "subject_id"
        or analysis.get("paired") is not True
        or analysis.get("test_used_for_selection") is not False
        or not isinstance(analysis.get("zero_positive_rule"), str)
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isclose(float(confidence), 0.95, rel_tol=0.0, abs_tol=1e-12)
        or isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isclose(float(margin), HEAD_MARGIN, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ConfigurationError("paired bootstrap analysis protocol differs")
    if not isinstance(inputs, list) or len(inputs) != 18:
        raise ConfigurationError("paired bootstrap must bind exactly 18 prediction inputs")
    if (
        not isinstance(zero_positive, Mapping)
        or zero_positive.get("replicates") != PAIRED_BOOTSTRAP_REPLICATES
        or not isinstance(zero_positive.get("affected_replicates_any_class"), int)
        or not isinstance(zero_positive.get("classes"), list)
        or len(zero_positive["classes"]) != 26
    ):
        raise ConfigurationError("paired bootstrap zero-positive audit is incomplete")
    observed = []
    for record in inputs:
        if not isinstance(record, Mapping):
            raise ConfigurationError("paired bootstrap input provenance is invalid")
        observed.append((record.get("model"), record.get("loss"), record.get("seed")))
        manifest = record.get("prediction_manifest")
        manifest_sha = record.get("prediction_manifest_sha256")
        if not isinstance(manifest, str) or not isinstance(manifest_sha, str):
            raise ConfigurationError("paired bootstrap input lacks manifest provenance")
        manifest_path = Path(manifest).expanduser().resolve()
        try:
            manifest_path.relative_to(output_dir.parent)
        except ValueError as exc:
            raise ConfigurationError(
                "paired bootstrap input manifest is outside the evaluation root"
            ) from exc
        if (
            not manifest_path.is_file()
            or _sha256_file(manifest_path) != manifest_sha
            or not isinstance(record.get("checkpoint_sha256"), str)
            or len(record["checkpoint_sha256"]) != 64
        ):
            raise ConfigurationError("paired bootstrap input manifest changed")
    expected = {
        (model, loss, seed)
        for model, loss in FINAL_PAIRS
        for seed in FINAL_SEEDS
    }
    if len(observed) != len(expected) or set(observed) != expected:
        raise ConfigurationError("paired bootstrap inputs are not the frozen 2x3x3 factorial")
    for name in ("sample_count", "subject_count"):
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigurationError(f"paired bootstrap {name} is invalid")
    bootstrap_path = Path(str(payload.get("bootstrap_replicates", ""))).expanduser().resolve()
    if (
        bootstrap_path != (output_dir / "bootstrap_replicates.npz").resolve()
        or not bootstrap_path.is_file()
        or payload.get("bootstrap_replicates_sha256") != _sha256_file(bootstrap_path)
    ):
        raise ConfigurationError("paired bootstrap replicate bundle/hash differs")
    return payload


def label_only_bootstrap_preflight(
    test_csv: Path, output_path: Path | None,
) -> dict[str, Any]:
    """Freeze zero-positive feasibility without reading any model prediction."""

    test_csv = test_csv.expanduser().resolve()
    if not test_csv.is_file():
        raise ConfigurationError(f"test label CSV does not exist: {test_csv}")
    frame = pd.read_csv(test_csv, usecols=["subject_id", *LABEL_COLUMNS])
    if tuple(name for name in frame.columns if name != "subject_id") != LABEL_COLUMNS:
        raise ConfigurationError("test label columns/order differ from CXR-LT 2023")
    labels = frame.loc[:, LABEL_COLUMNS].fillna(0).to_numpy() > 0
    subjects, codes = np.unique(frame["subject_id"].to_numpy(), return_inverse=True)
    subject_positive = np.zeros((len(subjects), len(LABEL_COLUMNS)), dtype=np.uint8)
    for index in range(len(LABEL_COLUMNS)):
        subject_positive[:, index] = np.bincount(
            codes, weights=labels[:, index], minlength=len(subjects)
        ) > 0
    seed_generator = np.random.default_rng(PAIRED_BOOTSTRAP_SEED)
    replicate_seeds = seed_generator.integers(
        0, np.iinfo(np.int64).max,
        size=PAIRED_BOOTSTRAP_REPLICATES, dtype=np.int64,
    )
    missing = np.zeros(
        (PAIRED_BOOTSTRAP_REPLICATES, len(LABEL_COLUMNS)), dtype=bool
    )
    for replicate, raw_seed in enumerate(replicate_seeds):
        generator = np.random.default_rng(int(raw_seed))
        selected = generator.integers(0, len(subjects), size=len(subjects))
        weights = np.bincount(selected, minlength=len(subjects))
        missing[replicate] = (weights[:, None] * subject_positive).sum(axis=0) == 0
    groups = {"overall": tuple(range(26)), **SHOT_INDICES}
    finite = {
        name: {
            "finite_replicates": int(np.count_nonzero(~missing[:, indices].any(axis=1))),
            "finite_fraction": float(np.mean(~missing[:, indices].any(axis=1))),
        }
        for name, indices in groups.items()
    }
    payload = {
        "schema_version": 1,
        "status": "completed",
        "access_scope": "test_labels_only_no_predictions",
        "test_csv": str(test_csv),
        "test_csv_sha256": _sha256_file(test_csv),
        "bootstrap_replicates": PAIRED_BOOTSTRAP_REPLICATES,
        "random_seed": PAIRED_BOOTSTRAP_SEED,
        "patient_count": int(len(subjects)),
        "image_count": int(len(frame)),
        "minimum_required_finite_fraction": 0.9,
        "finite_by_metric_class_set": finite,
        "classes": [
            {
                "class_index": index,
                "class_name": name,
                "positive_patients": int(subject_positive[:, index].sum()),
                "zero_positive_replicates": int(missing[:, index].sum()),
            }
            for index, name in enumerate(LABEL_COLUMNS)
        ],
        "rule": (
            "fixed class set; an aggregate mAP replicate is undefined if any "
            "included class has zero positive sampled patients"
        ),
    }
    if any(record["finite_fraction"] < 0.9 for record in finite.values()):
        raise ConfigurationError(
            "label-only bootstrap preflight fails the predeclared 90% finite rule"
        )
    if output_path is None:
        return payload
    atomic_write_once(output_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return _load_json(output_path)


class TailCampaign(Campaign):
    require_full_gpu_wave = False
    allow_distinct_selection_states = True

    def load_winner(self, spec: ParentSpec) -> ValidationWinner:
        if self.args.dry_run and not spec.config_path.is_file():
            raise StudyIncomplete(f"dry-run config is not materialized: {spec.config_path}")
        config = load_search_space(spec.config_path)
        metric = config["metric"]["name"]
        return load_validation_winner(
            spec,
            current_source_fingerprint=self.source_fingerprint,
            metric_name=metric,
            require_selection_policy=metric == TAIL_METRIC,
        )

    def _sleep(self) -> None:
        if dt.datetime.now(DEADLINE_KST.tzinfo) >= DEADLINE_KST:
            raise ConfigurationError(
                f"hard experiment deadline reached: {DEADLINE_KST.isoformat()}"
            )
        super()._sleep()

    def _stage_a1_jobs(self, paths: Mapping[str, Path]) -> tuple[TuneJob, ...]:
        return (
            TuneJob("basic_bce", "stage-a1", "4,7", "basic", "bce", paths["basic_bce"],
                    TAIL_ROOT / "stage-a1-basic-bce-optimizer.json"),
            TuneJob("comic_bce", "stage-a1", "5,6", "comic-s", "bce", paths["comic_bce"],
                    TAIL_ROOT / "stage-a1-comic-bce-model.json"),
        )

    def _stage_a2_jobs(self, paths: Mapping[str, Path]) -> tuple[TuneJob, ...]:
        return (
            TuneJob("basic_bce", "stage-a2", "4,7", "basic", "bce", paths["basic_bce"],
                    TAIL_ROOT / "stage-a2-basic-bce-warmup.json"),
            TuneJob("comic_bce", "stage-a2", "5,6", "comic-s", "bce", paths["comic_bce"],
                    TAIL_ROOT / "stage-a2-comic-bce-optimizer.json"),
        )

    def _stage_a3_jobs(self, paths: Mapping[str, Path]) -> tuple[TuneJob, ...]:
        return (
            TuneJob("comic_bce", "stage-a3", "4,5,6,7", "comic-s", "bce", paths["comic_bce"],
                    TAIL_ROOT / "stage-a3-comic-bce-warmup.json"),
        )

    def _loss_jobs(self, paths: Mapping[str, Path], wave: str) -> tuple[TuneJob, ...]:
        return (
            TuneJob("basic_ral", wave, "4", "basic", "ral", paths["basic_ral"],
                    TAIL_ROOT / f"{wave}-basic-ral.json"),
            TuneJob("basic_apl", wave, "5", "basic", "apl", paths["basic_apl"],
                    TAIL_ROOT / f"{wave}-basic-apl.json"),
            TuneJob("comic_ral", wave, "6", "comic-s", "ral", paths["comic_ral"],
                    TAIL_ROOT / f"{wave}-comic-ral.json"),
            TuneJob("comic_apl", wave, "7", "comic-s", "apl", paths["comic_apl"],
                    TAIL_ROOT / f"{wave}-comic-apl.json"),
        )

    def _final_job_waves(
        self, paths: Mapping[str, Path]
    ) -> tuple[tuple[TuneJob, ...], ...]:
        """Return five waves containing all 18 clean frozen-HP fits."""

        state_root = TAIL_ROOT / "final-fits"

        def job(
            *, key: str, wave: str, gpu: str, pair: str, model: str,
            loss: str, seed: int,
        ) -> TuneJob:
            return TuneJob(
                key,
                wave,
                gpu,
                model,
                loss,
                paths[pair],
                state_root / f"seed-{seed}-{pair.replace('_', '-')}.json",
                seed,
            )

        cells = [
            (seed, model, loss)
            for seed in FINAL_SEEDS
            for model in ("basic", "comic-s")
            for loss in ("bce", "ral", "apl")
        ]
        waves: list[tuple[TuneJob, ...]] = []
        gpus = ("4", "5", "6", "7")
        for start in range(0, len(cells), len(gpus)):
            wave_number = start // len(gpus) + 1
            jobs = []
            for gpu, (seed, model, loss) in zip(gpus, cells[start:start + 4]):
                prefix = "comic" if model == "comic-s" else "basic"
                pair = f"{prefix}_{loss}"
                jobs.append(job(
                    key=f"s{seed}_{pair}", wave=f"final-fit-{wave_number}",
                    gpu=gpu, pair=pair, model=model, loss=loss, seed=seed,
                ))
            waves.append(tuple(jobs))
        return tuple(waves)

    def run_paired_bootstrap(self) -> None:
        """Run CPU-only paired inference statistics from the 18 frozen NPZs."""

        evaluation_state = self.args.evaluation_root / "state.json"
        output_dir = self.args.evaluation_root / PAIRED_BOOTSTRAP_OUTPUT
        command = [
            str(self.args.python),
            str(REPOSITORY_ROOT / "scripts/paired_cluster_bootstrap.py"),
            "--evaluation-state", str(evaluation_state),
            "--output-dir", str(output_dir),
            "--replicates", str(PAIRED_BOOTSTRAP_REPLICATES),
            "--seed", str(PAIRED_BOOTSTRAP_SEED),
            "--confidence", "0.95",
            "--head-margin", str(HEAD_MARGIN),
            "--jobs", "8",
        ]
        if self.args.dry_run:
            print(f"[DRY-RUN PAIRED] {shlex.join(command)}")
            return
        if not evaluation_state.is_file():
            raise ConfigurationError(
                f"paired bootstrap requires completed evaluation state: {evaluation_state}"
            )
        script_path = REPOSITORY_ROOT / "scripts/paired_cluster_bootstrap.py"
        if not script_path.is_file():
            raise ConfigurationError(f"paired bootstrap script does not exist: {script_path}")

        test_record = self.state.snapshot().get("test", {})
        if test_record.get("status") != "completed":
            raise ConfigurationError("paired bootstrap cannot run before all tests complete")
        raw_paired = test_record.get("paired_bootstrap")
        paired_record = raw_paired if isinstance(raw_paired, Mapping) else {}
        evaluation_state_sha256 = _sha256_file(evaluation_state)
        recorded_state_sha256 = paired_record.get("evaluation_state_sha256")
        if (
            recorded_state_sha256 is not None
            and recorded_state_sha256 != evaluation_state_sha256
        ):
            raise ConfigurationError(
                "evaluation state changed after paired bootstrap was planned"
            )
        if (output_dir / "paired_results.json").is_file():
            payload = validate_paired_bootstrap_outputs(output_dir)
            recorded = paired_record.get("command")
            if recorded is not None and recorded != command:
                raise ConfigurationError("paired bootstrap command differs from completed plan")
            self.state.set_test(
                paired_bootstrap={
                    **dict(paired_record),
                    "status": "completed",
                    "command": command,
                    "output_dir": str(output_dir),
                    "evaluation_state_sha256": evaluation_state_sha256,
                    "paired_results_sha256": _sha256_file(
                        output_dir / "paired_results.json"
                    ),
                    "completed_at": payload.get("finished_at"),
                    "adopted_existing_outputs": paired_record.get("status") != "completed",
                }
            )
            return
        if paired_record.get("status") == "completed":
            raise ConfigurationError("paired bootstrap state is complete but outputs are missing")
        if paired_record.get("status") == "running" and _recorded_process_alive(paired_record):
            while _recorded_process_alive(paired_record):
                self._sleep()
            if (output_dir / "paired_results.json").is_file():
                validate_paired_bootstrap_outputs(output_dir)
                self.state.set_test(
                    paired_bootstrap={
                        **dict(paired_record),
                        "status": "completed",
                        "command": command,
                        "output_dir": str(output_dir),
                        "evaluation_state_sha256": evaluation_state_sha256,
                        "paired_results_sha256": _sha256_file(
                            output_dir / "paired_results.json"
                        ),
                        "completed_at": _utc_now(),
                    }
                )
                return
        if paired_record.get("status") == "failed" and not self.args.retry_failed:
            raise ConfigurationError(
                "paired bootstrap failed; rerun campaign with --retry-failed"
            )

        log_path = self.args.job_log_root / "paired-bootstrap.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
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
            running = {
                "status": "running",
                "command": command,
                "output_dir": str(output_dir),
                "evaluation_state_sha256": evaluation_state_sha256,
                "pid": process.pid,
                "pid_start_ticks": _pid_start_ticks(process.pid),
                "log_path": str(log_path),
                "started_at": _utc_now(),
            }
            self.state.set_test(paired_bootstrap=running)
            self.state.event(
                "paired_bootstrap_started",
                "CPU-only paired subject-cluster bootstrap started from frozen NPZs",
                pid=process.pid,
                replicates=PAIRED_BOOTSTRAP_REPLICATES,
            )
            returncode = process.wait()
        if returncode != 0:
            self.state.set_test(
                paired_bootstrap={
                    **running,
                    "status": "failed",
                    "returncode": returncode,
                    "ended_at": _utc_now(),
                }
            )
            raise ConfigurationError(f"paired bootstrap exited {returncode}")
        validate_paired_bootstrap_outputs(output_dir)
        self.state.set_test(
            paired_bootstrap={
                **running,
                "status": "completed",
                "returncode": returncode,
                "ended_at": _utc_now(),
                "paired_results_sha256": _sha256_file(
                    output_dir / "paired_results.json"
                ),
            }
        )
        self.state.event(
            "paired_bootstrap_completed",
            "paired subject-cluster bootstrap completed without test inference",
            output_dir=str(output_dir),
        )

    def run(self) -> int:
        preflight = label_only_bootstrap_preflight(
            REPOSITORY_ROOT / "data/cxr-lt-2023/test.csv",
            None if self.args.dry_run else LABEL_ONLY_PREFLIGHT,
        )
        self.state.event(
            "campaign_protocol",
            "locked post-exploratory validation-constrained tail campaign active",
            selection_metric=TAIL_METRIC,
            head_margin=HEAD_MARGIN,
            sensitivity_margins=SENSITIVITY_MARGINS,
            deadline_kst=DEADLINE_KST.isoformat(),
            label_only_bootstrap_preflight=str(LABEL_ONLY_PREFLIGHT),
            label_only_preflight_sha256=(
                None if self.args.dry_run else _sha256_file(LABEL_ONLY_PREFLIGHT)
            ),
            minimum_finite_fraction=min(
                record["finite_fraction"]
                for record in preflight["finite_by_metric_class_set"].values()
            ),
        )
        stage_a1_paths = self._write_configs(build_stage_a1_configs(), "stage-a1")
        stage_a1 = self.run_jobs(self._stage_a1_jobs(stage_a1_paths))
        stage_a2_paths = self._write_configs(
            build_stage_a2_configs(stage_a1), "stage-a2"
        )
        stage_a2 = self.run_jobs(self._stage_a2_jobs(stage_a2_paths))
        stage_a3_paths = self._write_configs(
            build_stage_a3_config(stage_a2["comic_bce"]), "stage-a3"
        )
        stage_a3 = self.run_jobs(self._stage_a3_jobs(stage_a3_paths))
        anchors = {
            "basic": stage_a2["basic_bce"],
            "comic-s": stage_a3["comic_bce"],
        }
        reference_root = self.args.generated_root / "references"
        policies = {
            model: rung_matched_policy(
                winner,
                reference_root / ("comic" if model == "comic-s" else "basic")
                / "bce_rung_reference.json",
            )
            for model, winner in anchors.items()
        }
        stage_b_paths = self._write_configs(
            build_primary_configs(anchors, policies), "stage-b"
        )
        stage_b = self.run_jobs(self._loss_jobs(stage_b_paths, "stage-b"))
        stage_c_paths = self._write_configs(
            build_epsilon_configs(anchors, stage_b), "stage-c"
        )
        stage_c = self.run_jobs(self._loss_jobs(stage_c_paths, "stage-c"))

        hpo_winners = (
            anchors["basic"], anchors["comic-s"],
            stage_c["basic_ral"], stage_c["basic_apl"],
            stage_c["comic_ral"], stage_c["comic_apl"],
        )
        pairs = {(winner.model, winner.loss) for winner in hpo_winners}
        if pairs != FINAL_PAIRS:
            raise ConfigurationError("tail campaign final set is not the 2x3 factorial")
        unmet = [
            f"{winner.model}/{winner.loss}"
            for winner in hpo_winners
            if isinstance(winner.selection_details, Mapping)
            and winner.selection_details.get("feasible") is False
        ]
        if unmet:
            self.state.event(
                "constraint_not_met",
                "infeasible loss winners will be tested as diagnostics; BCE is the accepted fallback",
                pairs=unmet,
            )
        # Freeze HPO before generating or launching any repeated-seed fit.
        # CampaignState rejects a changed winner set on every resumed run.
        self.state.freeze(hpo_winners)
        self.state.event(
            "hyperparameters_frozen",
            "six seed-42 HPO configurations frozen before 18 clean final fits",
            final_seeds=list(FINAL_SEEDS),
            checkpoint_policy=(
                "same constrained-tail algorithm and seed-42 frozen head floor; "
                "no per-seed recalibration"
            ),
            test_gate="all 18 model/loss/seed fits must be frozen",
        )
        final_paths = self._write_configs(
            build_final_configs(hpo_winners, policies), "final-fit"
        )
        final_winners: list[ValidationWinner] = []
        for jobs in self._final_job_waves(final_paths):
            final_winners.extend(self.run_jobs(jobs).values())

        hpo_by_pair = {
            (winner.model, winner.loss): dict(winner.parameters)
            for winner in hpo_winners
        }
        for winner in final_winners:
            frozen_parameters = hpo_by_pair.get((winner.model, winner.loss))
            if frozen_parameters is None or dict(winner.parameters) != frozen_parameters:
                raise ConfigurationError(
                    f"final fit changed frozen HPs: {winner.model}/{winner.loss}/"
                    f"seed-{winner.seed}"
                )
            if winner.budget != 20 or winner.seed not in FINAL_SEEDS:
                raise ConfigurationError("final fit is not a declared clean 20-epoch fit")

        all_winners = tuple(
            sorted(final_winners, key=lambda winner: (winner.seed, winner.model, winner.loss))
        )
        self.run_tests(
            all_winners,
            selection_winners=hpo_winners,
            expected_seeds=FINAL_SEEDS,
            evaluation_launcher=TAIL_EVALUATION_LAUNCHER,
        )
        self.run_paired_bootstrap()
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-state", type=Path, default=TAIL_ROOT / "campaign.json")
    parser.add_argument("--campaign-log", type=Path, default=TAIL_ROOT / "campaign.jsonl")
    parser.add_argument("--generated-root", type=Path, default=TAIL_GENERATED_ROOT)
    parser.add_argument("--job-log-root", type=Path, default=TAIL_ROOT / "logs/campaign")
    parser.add_argument("--evaluation-root", type=Path, default=TAIL_EVALUATION_ROOT)
    parser.add_argument("--python", type=Path, default=Path(sys.executable).resolve())
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--timeout-seconds", type=float, default=0.0)
    parser.add_argument("--gpu-memory-threshold-mib", type=int, default=1024)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        for name in (
            "campaign_state", "campaign_log", "generated_root", "job_log_root",
            "evaluation_root", "python",
        ):
            path = getattr(args, name).expanduser()
            setattr(
                args, name,
                path if path.is_absolute() else (REPOSITORY_ROOT / path).resolve(),
            )
        if args.status:
            return print_status(args.campaign_state)
        if args.poll_seconds <= 0 or args.timeout_seconds < 0:
            raise ConfigurationError("poll must be positive and timeout non-negative")
        if args.gpu_memory_threshold_mib < 0:
            raise ConfigurationError("GPU memory threshold cannot be negative")
        if not args.python.is_file():
            raise ConfigurationError(f"Python executable does not exist: {args.python}")
        args.campaign_id = TAIL_CAMPAIGN_ID
        args.selection_metric = TAIL_METRIC
        args.require_selection_policy = True
        if args.dry_run:
            return TailCampaign(args).run()
        args.campaign_state.parent.mkdir(parents=True, exist_ok=True)
        lock_path = args.campaign_state.with_suffix(args.campaign_state.suffix + ".lock")
        with exclusive_file_lock(lock_path):
            return TailCampaign(args).run()
    except StudyIncomplete as exc:
        print(f"[WAITING] {exc}", file=sys.stderr)
        return 3
    except ConfigurationError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
