#!/usr/bin/env python3
"""Deterministic, dependency-light successive-halving tuner.

Candidates are either sampled with :mod:`random` or enumerated from a finite
grid in a validated PyYAML search space. Promoted candidates continue from the
previous rung's ``last.ckpt`` while retaining a distinct, auditable protocol
tag for every rung.

The validation metric is discovered, in order, from a scoped sidecar JSON file,
the launcher's local summary, a best-checkpoint filename, or the trial log. If
no metric is available after a successful process, the trial remains
``awaiting_metric`` and the study stops safely; adding the sidecar and rerunning
continues without retraining it.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import shlex
import subprocess
import sys
import threading
from typing import Any, Callable, Mapping, Sequence

import yaml

try:  # Works both as ``python scripts/tune.py`` and as an imported module.
    from scripts.run_matrix import (
        ConfigurationError,
        REPOSITORY_ROOT,
        SUPPORTED_LOSSES,
        SUPPORTED_MODELS,
        _atomic_json_write,
        _utc_now,
        exclusive_file_lock,
        parse_gpus,
        resolve_resume_checkpoint,
        training_source_fingerprint,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised by direct CLI use
    from run_matrix import (  # type: ignore
        ConfigurationError,
        REPOSITORY_ROOT,
        SUPPORTED_LOSSES,
        SUPPORTED_MODELS,
        _atomic_json_write,
        _utc_now,
        exclusive_file_lock,
        parse_gpus,
        resolve_resume_checkpoint,
        training_source_fingerprint,
    )


DEFAULT_CONFIG = REPOSITORY_ROOT / "tuning" / "search_space.yaml"
STATE_SCHEMA_VERSION = 1
FLOAT_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9._-]+")
DEFAULT_METRIC_NAME = "val_map_macro"
CONSTRAINED_TAIL_POLICY = "constrained_tail_v1"
RUNG_MATCHED_TAIL_POLICY = "constrained_tail_rung_matched_v2"
CONSTRAINED_TAIL_METRIC = "val_tail_head_constrained"
LEGACY_TAIL_V1_TUNER_SHA256 = (
    "9212a063619c4ecbf3477d16010dd64d6d2ffd01b78f43a700357ca4110646ba"
)


def hpo_callbacks(
    metric_name: str = DEFAULT_METRIC_NAME,
    metric_mode: str = "max",
    selection_policy: Mapping[str, Any] | None = None,
    early_stopping: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Build callbacks that monitor exactly the metric declared by the study.

    The optional constrained-tail callback runs before ModelCheckpoint.  It
    creates the scalar used for checkpointing and successive halving from the
    raw validation head/tail AP values.  Test metrics never enter this path.
    """

    callbacks: list[dict[str, Any]] = []
    if selection_policy is not None:
        objective_args: dict[str, Any] = {
            "objective_metric": selection_policy["objective_metric"],
            "constraint_metric": selection_policy["constraint_metric"],
            "head_margin": selection_policy["head_margin"],
            "output_metric": selection_policy["scalar_metric"],
            "valid_classes_metric": selection_policy["valid_classes_metric"],
            "expected_valid_classes": selection_policy["expected_valid_classes"],
        }
        if selection_policy["type"] == RUNG_MATCHED_TAIL_POLICY:
            objective_args["head_baselines_by_budget"] = selection_policy[
                "head_baselines_by_budget"
            ]
        else:
            objective_args["head_baseline"] = selection_policy["head_baseline"]
        callbacks.append(
            {
                "class_path": (
                    (
                        "scripts.tail_objective_callback_v1."
                        if selection_policy["type"] == CONSTRAINED_TAIL_POLICY
                        else "scripts.tail_objective_callback."
                    )
                    + "ConstrainedTailObjectiveCallback"
                ),
                "init_args": objective_args,
            }
        )
    early_stopping_enabled = bool(
        early_stopping is not None and early_stopping.get("enabled") is True
    )
    callbacks.append(
        {
            "class_path": "lightning.pytorch.callbacks.ModelCheckpoint",
            "init_args": {
                "filename": f"{{epoch:02d}}-{{{metric_name}:.7f}}",
                "save_top_k": 1,
                "save_last": True,
                "monitor": metric_name,
                "mode": metric_mode,
            },
        }
    )
    if early_stopping_enabled:
        callbacks.append(
            {
                "class_path": (
                    "callbacks.rung_aware_early_stopping."
                    "RungAwareEarlyStopping"
                ),
                "init_args": {
                    "monitor": metric_name,
                    "mode": metric_mode,
                    "patience": early_stopping["patience"],
                    "min_delta": early_stopping["min_delta"],
                    "check_finite": early_stopping["check_finite"],
                    "reset_on_promotion": early_stopping[
                        "reset_on_promotion"
                    ],
                },
            }
        )
    callbacks.append(
        {
            "class_path": "callbacks.metrics_json_callback.JsonMetricsCallback",
            "init_args": {
                "monitor": metric_name,
                "mode": metric_mode,
                "endpoint_only": not early_stopping_enabled,
            },
        }
    )
    return tuple(callbacks)


HPO_CALLBACKS = hpo_callbacks()
HPO_CALLBACKS_CLI = json.dumps(HPO_CALLBACKS, sort_keys=True, separators=(",", ":"))
LAUNCHER_OWNED_PARAMETERS = {
    "model.loss_type",
    "model.loss_init_args",
    "seed_everything",
    "trainer.default_root_dir",
    "trainer.max_epochs",
    "trainer.callbacks",
    "trainer.enable_progress_bar",
    "data.datamodule_cfg.data_dir",
    "data.datamodule_cfg.split_group",
    "data.datamodule_cfg.seed",
    "data.datamodule_cfg.val_split",
}
PARAMETER_NAME_RE = re.compile(r"^(?:model|data|trainer)(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")


@dataclasses.dataclass(frozen=True)
class Candidate:
    candidate_id: str
    parameters: Mapping[str, Any]


@dataclasses.dataclass(frozen=True)
class TuningTrial:
    candidate: Candidate
    budget: int
    model: str
    loss: str
    seed: int
    study_name: str
    source_fingerprint: str = ""
    config_digest: str = ""
    metric_name: str = DEFAULT_METRIC_NAME
    metric_mode: str = "max"
    selection_policy: Mapping[str, Any] | None = None
    early_stopping: Mapping[str, Any] | None = None

    @property
    def trial_id(self) -> str:
        return f"{self.candidate.candidate_id}-e{self.budget}"

    @property
    def protocol_tag(self) -> str:
        raw = (
            f"tune-{self.study_name}-{self.model}-{self.loss}-"
            f"{self.candidate.candidate_id}-e{self.budget}"
        )
        if self.config_digest:
            raw += f"-cfg{self.config_digest[:10]}"
        if self.source_fingerprint:
            raw += f"-src{self.source_fingerprint[:10]}"
        return SAFE_TAG_RE.sub("-", raw).strip("-")

    def command(self, launcher: Path, gpu: str) -> list[str]:
        overrides = [
            f"--{name}={format_cli_value(value)}"
            for name, value in self.candidate.parameters.items()
        ]
        callbacks_cli = json.dumps(
            hpo_callbacks(
                self.metric_name,
                self.metric_mode,
                self.selection_policy,
                self.early_stopping,
            ),
            sort_keys=True,
            separators=(",", ":"),
        )
        return [
            str(launcher),
            self.model,
            self.loss,
            gpu,
            str(self.seed),
            "0",  # Test data is never touched during hyperparameter search.
            f"--trainer.max_epochs={self.budget}",
            f"--trainer.callbacks={callbacks_cli}",
            "--trainer.enable_progress_bar=false",
            *overrides,
        ]


@dataclasses.dataclass(frozen=True)
class ResumePlan:
    checkpoint: Path
    kind: str
    source_trial_id: str
    source_budget: int

    def state_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "source_trial_id": self.source_trial_id,
            "source_budget": self.source_budget,
            "checkpoint": str(self.checkpoint),
        }


def format_cli_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".12g")
    return str(value)


def load_search_space(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"cannot read search space {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError("search-space root must be a mapping")
    validate_search_space(raw)
    return raw


def _positive_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigurationError(f"{field} must be a positive integer")
    return value


def _condition_values(value: Any, field: str) -> list[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        values = list(value)
    else:
        raise ConfigurationError(f"{field} must be a string or non-empty string list")
    return values


def _is_json_scalar(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, str)):
        return not isinstance(value, str) or "\x00" not in value
    return isinstance(value, float) and math.isfinite(value)


def _is_launcher_owned(name: str) -> bool:
    return any(
        name == owned or name.startswith(owned + ".")
        for owned in LAUNCHER_OWNED_PARAMETERS
    )


def _resolve_hashed_save_artifact(
    raw_path: Any, raw_sha256: Any, *, field: str, expected_name: str | None = None,
) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise ConfigurationError(f"{field}.path is required")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    path = path.resolve()
    if any("test" in part.lower() for part in path.parts):
        raise ConfigurationError(f"test-derived {field} is forbidden")
    try:
        path.relative_to((REPOSITORY_ROOT / "save").resolve())
    except ValueError as exc:
        raise ConfigurationError(f"{field} must be under the local save tree") from exc
    if expected_name is not None and path.name != expected_name:
        raise ConfigurationError(f"{field} must be named {expected_name}")
    if (
        not path.is_file()
        or not isinstance(raw_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", raw_sha256)
        or hashlib.sha256(path.read_bytes()).hexdigest() != raw_sha256
    ):
        raise ConfigurationError(f"{field} path/hash is invalid")
    return path


def _validate_rung_matched_reference(
    selection_policy: Mapping[str, Any], budgets: Sequence[int],
) -> None:
    raw_baselines = selection_policy["head_baselines_by_budget"]
    raw_floors = selection_policy["head_floors_by_budget"]
    canonical_budgets = [str(item) for item in budgets]
    if (
        not isinstance(raw_baselines, dict)
        or not isinstance(raw_floors, dict)
        or list(raw_floors) != list(raw_baselines)
        or not set(canonical_budgets).issubset(raw_baselines)
        or any(
            not isinstance(key, str)
            or not key.isdigit()
            or int(key) <= 0
            for key in raw_baselines
        )
        or [int(key) for key in raw_baselines]
        != sorted(int(key) for key in raw_baselines)
    ):
        raise ConfigurationError(
            "rung-matched head references must be ordered and cover all study budgets"
        )
    margin = selection_policy["head_margin"]
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(float(margin))
        or not 0.0 <= float(margin) <= 1.0
    ):
        raise ConfigurationError("selection_policy.head_margin is invalid")
    baselines: dict[str, float] = {}
    for key in raw_baselines:
        baseline = raw_baselines[key]
        floor = raw_floors[key]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in (baseline, floor)
        ):
            raise ConfigurationError("rung-matched head references must be finite")
        baseline = float(baseline)
        floor = float(floor)
        if not 0.0 <= baseline <= 1.0 or not math.isclose(
            floor, baseline - float(margin), rel_tol=0.0, abs_tol=1e-12
        ):
            raise ConfigurationError("rung-matched head floor is inconsistent")
        baselines[key] = baseline

    source = selection_policy["baseline_source"]
    required_source = {
        "path", "sha256", "split", "monitor", "metric", "model", "loss",
        "seed", "state_path", "state_sha256",
    }
    if not isinstance(source, dict) or set(source) != required_source:
        raise ConfigurationError(
            "rung-matched baseline_source must be a complete validation reference"
        )
    if (
        source["split"] != "validation"
        or source["monitor"] not in {DEFAULT_METRIC_NAME, "val_tail_head_constrained"}
        or source["metric"] != "val_head_map"
        or source["model"] not in SUPPORTED_MODELS
        or source["loss"] != "bce"
        or source["seed"] != 42
    ):
        raise ConfigurationError("rung-matched source is not validation-only BCE")
    reference_path = _resolve_hashed_save_artifact(
        source["path"], source["sha256"],
        field="selection_policy.baseline_source", expected_name="bce_rung_reference.json",
    )
    state_path = _resolve_hashed_save_artifact(
        source["state_path"], source["state_sha256"],
        field="selection_policy.baseline_source.state",
    )
    try:
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError("cannot read rung-matched BCE reference") from exc
    if (
        reference.get("schema_version") != 1
        or reference.get("status") != "completed"
        or reference.get("protocol") != "rung_matched_bce_v1"
        or reference.get("model") != source["model"]
        or reference.get("loss") != "bce"
        or reference.get("seed") != 42
        or reference.get("selection_metric") != source["monitor"]
        or not isinstance(reference.get("budgets"), list)
        or not set(budgets).issubset(set(reference["budgets"]))
        or reference.get("state_path") != str(state_path)
        or reference.get("state_sha256") != source["state_sha256"]
    ):
        raise ConfigurationError("rung-matched BCE reference identity differs")
    entries = reference.get("references")
    reference_keys = [str(item) for item in reference["budgets"]]
    if (
        not isinstance(entries, dict)
        or list(entries) != reference_keys
        or list(raw_baselines) != reference_keys
        or not set(canonical_budgets).issubset(entries)
    ):
        raise ConfigurationError("rung-matched BCE reference entries differ")
    for key, budget in zip(reference_keys, reference["budgets"]):
        entry = entries[key]
        if not isinstance(entry, dict) or set(entry) != {
            "epoch", "head_map", "metrics_path", "metrics_sha256",
            "manifest_path", "manifest_sha256",
        }:
            raise ConfigurationError(f"invalid BCE reference entry for budget {budget}")
        if entry["epoch"] != budget - 1 or not math.isclose(
            float(entry["head_map"]), baselines[key], rel_tol=0.0, abs_tol=1e-7
        ):
            raise ConfigurationError(f"BCE reference value differs at budget {budget}")
        metrics_path = _resolve_hashed_save_artifact(
            entry["metrics_path"], entry["metrics_sha256"],
            field=f"BCE reference e{budget} metrics", expected_name="metrics.jsonl",
        )
        manifest_path = _resolve_hashed_save_artifact(
            entry["manifest_path"], entry["manifest_sha256"],
            field=f"BCE reference e{budget} manifest", expected_name="manifest.json",
        )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError("cannot read BCE reference manifest") from exc
        identity = manifest.get("identity")
        if (
            manifest.get("status") != "completed"
            or manifest.get("auto_test") is not False
            or manifest.get("seed") != 42
            or not isinstance(identity, dict)
            or identity.get("model") != source["model"]
            or identity.get("loss") != "bce"
            or metrics_path.parent != manifest_path.parent
        ):
            raise ConfigurationError("BCE reference manifest is inconsistent")
        matched = None
        try:
            for line in metrics_path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record.get("epoch") == budget - 1:
                    if matched is not None:
                        raise ConfigurationError(
                            f"duplicate BCE reference epoch for budget {budget}"
                        )
                    matched = record
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError("cannot read BCE reference metrics history") from exc
        metrics = matched.get("metrics") if isinstance(matched, dict) else None
        head = metrics.get("val_head_map") if isinstance(metrics, dict) else None
        if (
            isinstance(head, bool)
            or not isinstance(head, (int, float))
            or not math.isclose(float(head), baselines[key], rel_tol=0.0, abs_tol=1e-7)
        ):
            raise ConfigurationError(f"BCE reference epoch {budget} is missing or changed")


def validate_search_space(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ConfigurationError("search-space schema_version must be 1")
    study = config.get("study")
    if not isinstance(study, dict):
        raise ConfigurationError("study must be a mapping")
    if not isinstance(study.get("name"), str) or not study["name"]:
        raise ConfigurationError("study.name must be a non-empty string")
    strategy = study.get("strategy", "random")
    if strategy not in {"random", "grid"}:
        raise ConfigurationError("study.strategy must be random or grid")
    if strategy == "random":
        _positive_int(study.get("candidates"), "study.candidates")
        sampler_seed = study.get("sampler_seed")
        if not isinstance(sampler_seed, int) or isinstance(sampler_seed, bool):
            raise ConfigurationError("study.sampler_seed must be an integer")
    else:
        _positive_int(study.get("max_grid_size"), "study.max_grid_size")
        if "candidates" in study:
            _positive_int(study["candidates"], "study.candidates")
        sampler_seed = study.get("sampler_seed")
        if sampler_seed is not None and (
            not isinstance(sampler_seed, int) or isinstance(sampler_seed, bool)
        ):
            raise ConfigurationError("study.sampler_seed must be an integer")
    if not isinstance(study.get("state_dir"), str) or not study["state_dir"]:
        raise ConfigurationError("study.state_dir must be a path string")

    metric = config.get("metric")
    if not isinstance(metric, dict):
        raise ConfigurationError("metric must be a mapping")
    if (
        not isinstance(metric.get("name"), str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", metric["name"])
    ):
        raise ConfigurationError("metric.name must be a safe metric identifier")
    if metric.get("mode") not in {"max", "min"}:
        raise ConfigurationError("metric.mode must be max or min")

    early_stopping = config.get("early_stopping")
    if early_stopping is not None:
        required_early_stopping = {
            "enabled",
            "patience",
            "min_delta",
            "check_finite",
            "reset_on_promotion",
        }
        if (
            not isinstance(early_stopping, dict)
            or set(early_stopping) != required_early_stopping
        ):
            raise ConfigurationError(
                "early_stopping must contain exactly enabled, patience, "
                "min_delta, check_finite, and reset_on_promotion"
            )
        for name in ("enabled", "check_finite", "reset_on_promotion"):
            if not isinstance(early_stopping[name], bool):
                raise ConfigurationError(
                    f"early_stopping.{name} must be a boolean"
                )
        patience = early_stopping["patience"]
        if (
            not isinstance(patience, int)
            or isinstance(patience, bool)
            or patience <= 0
        ):
            raise ConfigurationError(
                "early_stopping.patience must be a positive integer"
            )
        min_delta = early_stopping["min_delta"]
        if (
            isinstance(min_delta, bool)
            or not isinstance(min_delta, (int, float))
            or not math.isfinite(float(min_delta))
            or float(min_delta) < 0.0
        ):
            raise ConfigurationError(
                "early_stopping.min_delta must be finite and non-negative"
            )

    selection_policy = config.get("selection_policy")
    if selection_policy is not None:
        if not isinstance(selection_policy, dict):
            raise ConfigurationError("selection_policy must be a mapping")
        legacy_required_policy = {
            "type",
            "objective_metric",
            "constraint_metric",
            "scalar_metric",
            "mode",
            "head_baseline",
            "head_margin",
            "head_floor",
            "fallback",
            "valid_classes_metric",
            "expected_valid_classes",
            "sensitivity_margins",
            "baseline_source",
            "callback_sha256",
        }
        rung_required_policy = {
            "type",
            "objective_metric",
            "constraint_metric",
            "scalar_metric",
            "mode",
            "head_margin",
            "head_baselines_by_budget",
            "head_floors_by_budget",
            "fallback",
            "valid_classes_metric",
            "expected_valid_classes",
            "sensitivity_margins",
            "baseline_source",
            "callback_sha256",
        }
        policy_type = selection_policy.get("type")
        required_policy = (
            legacy_required_policy
            if policy_type == CONSTRAINED_TAIL_POLICY
            else rung_required_policy
            if policy_type == RUNG_MATCHED_TAIL_POLICY
            else None
        )
        if required_policy is None:
            raise ConfigurationError(
                f"unsupported selection_policy.type: {policy_type!r}"
            )
        if (
            isinstance(early_stopping, dict)
            and early_stopping["enabled"]
        ):
            raise ConfigurationError(
                "early_stopping is incompatible with exact-endpoint "
                "constrained selection policies"
            )
        if set(selection_policy) != required_policy:
            raise ConfigurationError(
                "selection_policy fields differ from the constrained-tail schema"
            )
        if selection_policy["objective_metric"] != "val_tail_map":
            raise ConfigurationError("constrained tail objective must use val_tail_map")
        if selection_policy["constraint_metric"] != "val_head_map":
            raise ConfigurationError("head constraint must use val_head_map")
        if selection_policy["scalar_metric"] != CONSTRAINED_TAIL_METRIC:
            raise ConfigurationError(
                f"selection_policy.scalar_metric must be {CONSTRAINED_TAIL_METRIC}"
            )
        if selection_policy["mode"] != "max" or metric != {
            "name": CONSTRAINED_TAIL_METRIC,
            "mode": "max",
        }:
            raise ConfigurationError(
                "constrained tail studies must maximize the declared scalar metric"
            )
        numeric: dict[str, float] = {}
        if policy_type == CONSTRAINED_TAIL_POLICY:
            for name in ("head_baseline", "head_margin", "head_floor"):
                value = selection_policy[name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ConfigurationError(f"selection_policy.{name} must be finite")
                numeric[name] = float(value)
            if not 0.0 <= numeric["head_baseline"] <= 1.0:
                raise ConfigurationError("selection_policy.head_baseline must be in [0, 1]")
            if not 0.0 <= numeric["head_margin"] <= numeric["head_baseline"]:
                raise ConfigurationError("selection_policy.head_margin is invalid")
            expected_floor = numeric["head_baseline"] - numeric["head_margin"]
            if not math.isclose(
                numeric["head_floor"], expected_floor, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ConfigurationError("selection_policy.head_floor is inconsistent")
        if selection_policy["fallback"] != "min_head_violation":
            raise ConfigurationError("selection_policy.fallback is unsupported")
        if (
            selection_policy["valid_classes_metric"]
            != "val_tail_valid_ap_classes"
            or selection_policy["expected_valid_classes"] != 8
        ):
            raise ConfigurationError("selection_policy tail valid-class rule is invalid")
        margins = selection_policy["sensitivity_margins"]
        if margins != [0.0, 0.005, 0.01]:
            raise ConfigurationError(
                "selection_policy.sensitivity_margins must be [0, .005, .010]"
            )
        if policy_type == CONSTRAINED_TAIL_POLICY:
            baseline_source = selection_policy["baseline_source"]
            required_source = {
                "path", "sha256", "manifest_path", "manifest_sha256", "split",
                "monitor", "metric", "model", "loss", "seed"
            }
            if not isinstance(baseline_source, dict) or set(baseline_source) != required_source:
                raise ConfigurationError(
                    "selection_policy.baseline_source must be a complete validation record"
                )
            if (
                baseline_source["split"] != "validation"
                or baseline_source["metric"] != "val_head_map"
                or baseline_source["loss"] != "bce"
                or baseline_source["model"] not in SUPPORTED_MODELS
                or baseline_source["seed"] != 42
            ):
                raise ConfigurationError("selection_policy.baseline_source is not a BCE validation anchor")
            source_path = _resolve_hashed_save_artifact(
                baseline_source["path"], baseline_source["sha256"],
                field="selection_policy.baseline_source", expected_name="summary.json",
            )
            try:
                source_summary = json.loads(source_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigurationError("cannot read selection-policy baseline summary") from exc
            source_metrics = source_summary.get("metrics")
            if (
                source_summary.get("status") != "completed"
                or source_summary.get("monitor") != baseline_source["monitor"]
                or source_summary.get("mode") != "max"
                or not isinstance(source_metrics, dict)
            ):
                raise ConfigurationError("selection-policy baseline is not a completed validation summary")
            source_head = source_metrics.get("val_head_map")
            if (
                isinstance(source_head, bool)
                or not isinstance(source_head, (int, float))
                or not math.isclose(
                    float(source_head), numeric["head_baseline"], rel_tol=0.0, abs_tol=1e-7
                )
                or source_metrics.get("val_head_valid_ap_classes") != 8.0
                or source_metrics.get("val_tail_valid_ap_classes") != 8.0
            ):
                raise ConfigurationError("selection-policy baseline metrics are inconsistent")
            manifest_path = _resolve_hashed_save_artifact(
                baseline_source["manifest_path"], baseline_source["manifest_sha256"],
                field="selection_policy.baseline_source.manifest",
                expected_name="manifest.json",
            )
            if manifest_path != source_path.parent / "manifest.json":
                raise ConfigurationError("baseline companion manifest path is invalid")
            try:
                source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigurationError("baseline validation summary has no valid manifest") from exc
            manifest_identity = source_manifest.get("identity")
            if (
                source_manifest.get("status") != "completed"
                or source_manifest.get("auto_test") is not False
                or source_manifest.get("seed") != baseline_source["seed"]
                or not isinstance(manifest_identity, dict)
                or manifest_identity.get("model") != baseline_source["model"]
                or manifest_identity.get("loss") != "bce"
            ):
                raise ConfigurationError("baseline manifest is not validation-only BCE provenance")
        callback_hash = selection_policy["callback_sha256"]
        callback_path = REPOSITORY_ROOT / (
            "scripts/tail_objective_callback_v1.py"
            if policy_type == CONSTRAINED_TAIL_POLICY
            else "scripts/tail_objective_callback.py"
        )
        if (
            not isinstance(callback_hash, str)
            or not re.fullmatch(r"[0-9a-f]{64}", callback_hash)
            or not callback_path.is_file()
            or hashlib.sha256(callback_path.read_bytes()).hexdigest() != callback_hash
        ):
            raise ConfigurationError(
                "selection_policy.callback_sha256 differs from the objective callback"
            )

    halving = config.get("successive_halving")
    if not isinstance(halving, dict):
        raise ConfigurationError("successive_halving must be a mapping")
    budgets = halving.get("budgets")
    if (
        not isinstance(budgets, list)
        or not budgets
        or any(
            not isinstance(budget, int)
            or isinstance(budget, bool)
            or budget <= 0
            for budget in budgets
        )
        or any(current >= following for current, following in zip(budgets, budgets[1:]))
    ):
        raise ConfigurationError(
            "successive_halving.budgets must be strictly increasing positive integers"
        )
    if (
        isinstance(early_stopping, dict)
        and early_stopping["enabled"]
        and len(budgets) > 1
    ):
        rung_spans = [budgets[0], *(
            current - previous
            for previous, current in zip(budgets, budgets[1:])
        )]
        # Every non-final rung must reach its declared boundary before
        # patience can fire. The final rung is intentionally allowed to stop.
        if any(
            span > early_stopping["patience"] + 1
            for span in rung_spans[:-1]
        ):
            raise ConfigurationError(
                "early_stopping patience is too small for a non-final rung; "
                "lower rungs must remain equal-budget comparisons"
            )
    reduction = _positive_int(
        halving.get("reduction_factor"), "successive_halving.reduction_factor"
    )
    if reduction < 2:
        raise ConfigurationError("successive_halving.reduction_factor must be >= 2")
    if (
        isinstance(selection_policy, dict)
        and selection_policy.get("type") == RUNG_MATCHED_TAIL_POLICY
    ):
        _validate_rung_matched_reference(selection_policy, budgets)

    parameters = config.get("parameters")
    if not isinstance(parameters, dict):
        raise ConfigurationError("parameters must be a mapping")

    # A grid study may intentionally contain one fixed-only control arm.  This
    # is useful for a loss such as BCE that has no loss-specific
    # hyperparameter: optimizer/compute controls remain in fixed_parameters,
    # while the explicit empty row still gives the tuner one auditable trial.
    fixed_only_grid = (
        strategy == "grid"
        and parameters == {}
        and config.get("grid_candidates") == [{}]
        and isinstance(config.get("fixed_parameters"), dict)
        and bool(config.get("fixed_parameters"))
    )
    if not parameters and not fixed_only_grid:
        raise ConfigurationError(
            "parameters must be non-empty unless this is a fixed-only grid "
            "with grid_candidates: [{}]"
        )

    fixed_parameters = config.get("fixed_parameters", {})
    if not isinstance(fixed_parameters, dict):
        raise ConfigurationError("fixed_parameters must be a mapping")
    if fixed_parameters and strategy != "grid":
        raise ConfigurationError("fixed_parameters is supported only by grid studies")
    for name, value in fixed_parameters.items():
        if (
            not isinstance(name, str)
            or not PARAMETER_NAME_RE.fullmatch(name)
            or _is_launcher_owned(name)
        ):
            raise ConfigurationError(f"unsafe or invalid fixed parameter name: {name!r}")
        if not _is_json_scalar(value):
            raise ConfigurationError(
                f"fixed_parameters.{name} must be a finite JSON scalar"
            )
        if name in parameters:
            raise ConfigurationError(
                f"fixed parameter duplicates a search parameter: {name}"
            )

    grid_candidates = config.get("grid_candidates")
    if grid_candidates is not None:
        if strategy != "grid":
            raise ConfigurationError("grid_candidates requires study.strategy=grid")
        if not isinstance(grid_candidates, list) or not grid_candidates:
            raise ConfigurationError("grid_candidates must be a non-empty list")
        if len(grid_candidates) > study["max_grid_size"]:
            raise ConfigurationError(
                "grid_candidates exceeds study.max_grid_size: "
                f"{len(grid_candidates)} > {study['max_grid_size']}"
            )
        expected_keys: set[str] | None = None
        seen_rows: set[tuple[tuple[str, str], ...]] = set()
        for index, row in enumerate(grid_candidates):
            if not isinstance(row, dict):
                raise ConfigurationError(f"grid_candidates[{index}] must be a mapping")
            keys = set(row)
            if expected_keys is None:
                expected_keys = keys
            elif keys != expected_keys:
                raise ConfigurationError("grid_candidates entries must use the same key set")
            for name, value in row.items():
                if (
                    not isinstance(name, str)
                    or not PARAMETER_NAME_RE.fullmatch(name)
                    or _is_launcher_owned(name)
                ):
                    raise ConfigurationError(
                        f"unsafe or invalid grid candidate parameter: {name!r}"
                    )
                if name in fixed_parameters:
                    raise ConfigurationError(
                        f"grid candidate duplicates a fixed parameter: {name}"
                    )
                if not _is_json_scalar(value):
                    raise ConfigurationError(
                        f"grid_candidates[{index}].{name} must be a finite JSON scalar"
                    )
            cli_identity = tuple(
                (name, format_cli_value(row[name])) for name in sorted(row)
            )
            if cli_identity in seen_rows:
                raise ConfigurationError(
                    "grid_candidates contains duplicate CLI representations"
                )
            seen_rows.add(cli_identity)

    for name, spec in parameters.items():
        if (
            not isinstance(name, str)
            or not PARAMETER_NAME_RE.fullmatch(name)
            or _is_launcher_owned(name)
        ):
            raise ConfigurationError(f"unsafe or invalid parameter name: {name!r}")
        if not isinstance(spec, dict):
            raise ConfigurationError(f"parameters.{name} must be a mapping")
        kind = spec.get("type")
        if kind == "choice":
            values = spec.get("values")
            if not isinstance(values, list) or not values:
                raise ConfigurationError(f"parameters.{name}.values must be non-empty")
            if any(not _is_json_scalar(value) for value in values):
                raise ConfigurationError(
                    f"parameters.{name}.values must be finite JSON scalars"
                )
            if strategy == "grid" and grid_candidates is None:
                cli_values = [format_cli_value(value) for value in values]
                if len(cli_values) != len(set(cli_values)):
                    raise ConfigurationError(
                        f"parameters.{name}.values has duplicate CLI representations"
                    )
        elif kind in {"uniform", "loguniform"}:
            if strategy == "grid" and grid_candidates is None:
                raise ConfigurationError(
                    f"parameters.{name} must use choice or int for Cartesian grid"
                )
            low, high = spec.get("low"), spec.get("high")
            if (
                not isinstance(low, (int, float))
                or isinstance(low, bool)
                or not isinstance(high, (int, float))
                or isinstance(high, bool)
                or not math.isfinite(float(low))
                or not math.isfinite(float(high))
                or float(low) >= float(high)
                or (kind == "loguniform" and float(low) <= 0)
            ):
                raise ConfigurationError(f"parameters.{name} has invalid bounds")
        elif kind == "int":
            low, high, step = spec.get("low"), spec.get("high"), spec.get("step", 1)
            if (
                not isinstance(low, int)
                or isinstance(low, bool)
                or not isinstance(high, int)
                or isinstance(high, bool)
                or low > high
                or not isinstance(step, int)
                or isinstance(step, bool)
                or step <= 0
            ):
                raise ConfigurationError(f"parameters.{name} has invalid integer range")
        else:
            raise ConfigurationError(f"parameters.{name}.type is unsupported: {kind!r}")

        when = spec.get("when", {})
        if not isinstance(when, dict) or set(when) - {"model", "loss"}:
            raise ConfigurationError(
                f"parameters.{name}.when supports only model and loss"
            )
        if "model" in when:
            values = _condition_values(when["model"], f"parameters.{name}.when.model")
            if set(values) - set(SUPPORTED_MODELS):
                raise ConfigurationError(f"parameters.{name} has unknown model condition")
        if "loss" in when:
            values = _condition_values(when["loss"], f"parameters.{name}.when.loss")
            if set(values) - set(SUPPORTED_LOSSES):
                raise ConfigurationError(f"parameters.{name} has unknown loss condition")

    if grid_candidates is not None:
        parameter_names = set(parameters)
        for index, row in enumerate(grid_candidates):
            unknown = set(row) - parameter_names
            if unknown:
                raise ConfigurationError(
                    f"grid_candidates[{index}] has undefined parameters: {sorted(unknown)}"
                )


def _applies(spec: Mapping[str, Any], model: str, loss: str) -> bool:
    when = spec.get("when", {})
    for dimension, selected in (("model", model), ("loss", loss)):
        if dimension in when:
            allowed = _condition_values(when[dimension], f"when.{dimension}")
            if selected not in allowed:
                return False
    return True


def _sample_value(spec: Mapping[str, Any], rng: random.Random) -> Any:
    kind = spec["type"]
    if kind == "choice":
        return spec["values"][rng.randrange(len(spec["values"]))]
    if kind == "uniform":
        value = rng.uniform(float(spec["low"]), float(spec["high"]))
        return float(format(value, ".12g"))
    if kind == "loguniform":
        value = math.exp(
            rng.uniform(math.log(float(spec["low"])), math.log(float(spec["high"])))
        )
        return float(format(value, ".12g"))
    if kind == "int":
        values = list(range(spec["low"], spec["high"] + 1, spec.get("step", 1)))
        return values[rng.randrange(len(values))]
    raise AssertionError(f"validated parameter kind became invalid: {kind}")


def _candidate(
    model: str,
    loss: str,
    parameters: Mapping[str, Any],
    *,
    sort_parameters: bool = False,
) -> Candidate:
    ordered_parameters = (
        dict(sorted(parameters.items())) if sort_parameters else dict(parameters)
    )
    identity = json.dumps(
        {"model": model, "loss": loss, "parameters": ordered_parameters},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    candidate_id = f"trial-{hashlib.sha256(identity).hexdigest()[:12]}"
    return Candidate(candidate_id, ordered_parameters)


def _grid_values(name: str, spec: Mapping[str, Any]) -> tuple[Any, ...]:
    if spec["type"] == "choice":
        return tuple(spec["values"])
    if spec["type"] == "int":
        return tuple(range(spec["low"], spec["high"] + 1, spec.get("step", 1)))
    raise ConfigurationError(f"parameters.{name} must use choice or int for grid")


def _grid_candidates(
    config: Mapping[str, Any], model: str, loss: str
) -> list[Candidate]:
    applicable = {
        name: spec
        for name, spec in config["parameters"].items()
        if _applies(spec, model, loss)
    }
    fixed = dict(config.get("fixed_parameters", {}))
    explicit = config.get("grid_candidates")
    max_grid_size = int(config["study"]["max_grid_size"])

    if explicit is not None:
        candidates: list[Candidate] = []
        seen: set[tuple[tuple[str, str], ...]] = set()
        for index, row in enumerate(explicit):
            inapplicable = set(row) - set(applicable)
            if inapplicable:
                raise ConfigurationError(
                    f"grid_candidates[{index}] has parameters inapplicable to "
                    f"{model}/{loss}: {sorted(inapplicable)}"
                )
            parameters = {**fixed, **row}
            cli_identity = tuple(
                (name, format_cli_value(parameters[name]))
                for name in sorted(parameters)
            )
            if cli_identity in seen:
                raise ConfigurationError(
                    "grid_candidates contains duplicate merged CLI representations"
                )
            seen.add(cli_identity)
            candidates.append(
                _candidate(model, loss, parameters, sort_parameters=True)
            )
        return candidates

    axes = [
        (name, _grid_values(name, spec))
        for name, spec in sorted(applicable.items())
    ]
    grid_size = math.prod(len(values) for _, values in axes)
    if grid_size > max_grid_size:
        dimensions = " x ".join(
            f"{name}={len(values)}" for name, values in axes
        ) or "fixed-only=1"
        raise ConfigurationError(
            f"Cartesian grid size {grid_size} exceeds study.max_grid_size "
            f"{max_grid_size} ({dimensions})"
        )
    names = [name for name, _ in axes]
    return [
        _candidate(
            model,
            loss,
            {**fixed, **dict(zip(names, values))},
            sort_parameters=True,
        )
        for values in itertools.product(*(values for _, values in axes))
    ]


def generate_candidates(
    config: Mapping[str, Any],
    model: str,
    loss: str,
    *,
    count: int | None = None,
    sampler_seed: int | None = None,
) -> list[Candidate]:
    """Generate conditional random candidates or enumerate a finite grid."""
    validate_search_space(config)
    if model not in SUPPORTED_MODELS:
        raise ConfigurationError(f"unsupported model: {model}")
    if loss not in SUPPORTED_LOSSES:
        raise ConfigurationError(f"unsupported loss: {loss}")
    selection_policy = config.get("selection_policy")
    if (
        isinstance(selection_policy, dict)
        and selection_policy["baseline_source"]["model"] != model
    ):
        raise ConfigurationError(
            "selection_policy baseline model differs from the requested study model"
        )
    strategy = config["study"].get("strategy", "random")
    if strategy == "grid":
        if count is not None or sampler_seed is not None:
            raise ConfigurationError(
                "--candidates and --sampler-seed cannot override a grid study"
            )
        return _grid_candidates(config, model, loss)

    candidate_count = config["study"]["candidates"] if count is None else count
    _positive_int(candidate_count, "candidate count")
    base_seed = config["study"]["sampler_seed"] if sampler_seed is None else sampler_seed
    if not isinstance(base_seed, int) or isinstance(base_seed, bool):
        raise ConfigurationError("sampler seed must be an integer")
    seed_material = f"{base_seed}\0{model}\0{loss}".encode("utf-8")
    derived_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:16], "big")
    rng = random.Random(derived_seed)
    applicable = [
        (name, spec)
        for name, spec in config["parameters"].items()
        if _applies(spec, model, loss)
    ]
    candidates: list[Candidate] = []
    seen: set[str] = set()
    max_attempts = max(100, candidate_count * 100)
    for _ in range(max_attempts):
        parameters = {name: _sample_value(spec, rng) for name, spec in applicable}
        canonical = json.dumps(parameters, sort_keys=True, separators=(",", ":"))
        if canonical in seen:
            continue
        seen.add(canonical)
        candidates.append(_candidate(model, loss, parameters))
        if len(candidates) == candidate_count:
            return candidates
    raise ConfigurationError(
        f"could generate only {len(candidates)} unique candidates; "
        "reduce study.candidates or expand the search space"
    )


def halving_counts(initial_count: int, reduction_factor: int, rung_count: int) -> list[int]:
    _positive_int(initial_count, "initial count")
    if reduction_factor < 2:
        raise ConfigurationError("reduction factor must be >= 2")
    _positive_int(rung_count, "rung count")
    counts = [initial_count]
    for _ in range(1, rung_count):
        counts.append(max(1, math.ceil(counts[-1] / reduction_factor)))
    return counts


def promote_candidates(
    candidate_ids: Sequence[str],
    scores: Mapping[str, float],
    *,
    reduction_factor: int,
    mode: str,
) -> list[str]:
    if set(candidate_ids) - set(scores):
        missing = sorted(set(candidate_ids) - set(scores))
        raise ConfigurationError(f"cannot promote without scores: {missing}")
    reverse = mode == "max"
    ranked = sorted(
        candidate_ids,
        key=lambda candidate_id: (
            -scores[candidate_id] if reverse else scores[candidate_id],
            candidate_id,
        ),
    )
    keep = max(1, math.ceil(len(ranked) / reduction_factor))
    return ranked[:keep]


class TuningState:
    """Atomic state for candidate parameters, rung membership, and metrics."""

    def __init__(
        self,
        path: Path,
        *,
        identity: Mapping[str, Any],
        candidates: Sequence[Candidate],
        budgets: Sequence[int],
    ):
        self.path = path
        self._lock = threading.Lock()
        self._identity = dict(identity)
        if path.exists():
            try:
                with path.open(encoding="utf-8") as handle:
                    self._data = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigurationError(f"cannot read tuning state {path}: {exc}") from exc
            self._validate_existing(candidates, budgets)
        else:
            self._data = {
                "schema_version": STATE_SCHEMA_VERSION,
                "identity": self._identity,
                "candidates": [
                    {"candidate_id": item.candidate_id, "parameters": dict(item.parameters)}
                    for item in candidates
                ],
                "rungs": {
                    str(budget): {
                        "budget": budget,
                        "candidate_ids": (
                            [item.candidate_id for item in candidates]
                            if index == 0
                            else []
                        ),
                        "trials": {},
                    }
                    for index, budget in enumerate(budgets)
                },
                "best": None,
            }

    def _validate_existing(
        self, candidates: Sequence[Candidate], budgets: Sequence[int]
    ) -> None:
        if self._data.get("schema_version") != STATE_SCHEMA_VERSION:
            raise ConfigurationError(f"unsupported tuning state schema in {self.path}")
        if self._data.get("identity") != self._identity:
            raise ConfigurationError(
                f"tuning state identity differs from this invocation: {self.path}"
            )
        expected_candidates = [
            {"candidate_id": item.candidate_id, "parameters": dict(item.parameters)}
            for item in candidates
        ]
        if self._data.get("candidates") != expected_candidates:
            raise ConfigurationError(f"candidate set differs from tuning state: {self.path}")
        rungs = self._data.get("rungs")
        if not isinstance(rungs, dict) or set(rungs) != {str(item) for item in budgets}:
            raise ConfigurationError(f"rung budgets differ from tuning state: {self.path}")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._data))

    def persist(self) -> None:
        with self._lock:
            _atomic_json_write(self.path, self._data)

    def set_rung_candidates(self, budget: int, candidate_ids: Sequence[str]) -> None:
        with self._lock:
            rung = self._data["rungs"][str(budget)]
            existing = rung["candidate_ids"]
            if existing and existing != list(candidate_ids):
                raise ConfigurationError(f"rung {budget} promotion set already differs")
            rung["candidate_ids"] = list(candidate_ids)
            _atomic_json_write(self.path, self._data)

    def trial_status(self, budget: int, trial_id: str) -> str | None:
        with self._lock:
            record = self._data["rungs"][str(budget)]["trials"].get(trial_id)
            return None if record is None else record.get("status")

    def update_trial(self, trial: TuningTrial, status: str, **fields: Any) -> None:
        with self._lock:
            trials = self._data["rungs"][str(trial.budget)]["trials"]
            previous = trials.get(trial.trial_id, {})
            trials[trial.trial_id] = {
                **previous,
                "trial_id": trial.trial_id,
                "candidate_id": trial.candidate.candidate_id,
                "budget": trial.budget,
                "parameters": dict(trial.candidate.parameters),
                "status": status,
                "created_at": previous.get("created_at", _utc_now()),
                "updated_at": _utc_now(),
                **fields,
            }
            _atomic_json_write(self.path, self._data)

    def set_best(
        self, candidate_id: str, metric: float, budget: int, **fields: Any
    ) -> None:
        with self._lock:
            self._data["best"] = {
                "candidate_id": candidate_id,
                "metric": metric,
                "budget": budget,
                "updated_at": _utc_now(),
                **fields,
            }
            _atomic_json_write(self.path, self._data)


def _trial_launch_spec(
    trial: TuningTrial,
    launcher: Path,
    gpu: str,
    *,
    resume_checkpoint: Path | None = None,
    resume_kind: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    command = trial.command(launcher, gpu)
    study_label = SAFE_TAG_RE.sub("-", trial.study_name).strip("-")
    environment = {
        "CXR_PROTOCOL_TAG": trial.protocol_tag,
        "CXR_WANDB_STAGE": "tune",
        "CXR_WANDB_GROUP": (
            f"cxrlt-v2__tune__{study_label}__{trial.model}__{trial.loss}__"
            f"s{trial.seed}__cfg-{trial.config_digest[:10] or 'none'}__"
            f"src-{trial.source_fingerprint[:10] or 'none'}"
        ),
        "CXR_WANDB_RUN_LABEL": trial.candidate.candidate_id,
        "CXR_WANDB_BUDGET": f"e{trial.budget}",
        "CXR_WANDB_JOB_TYPE": f"tune-e{trial.budget}",
    }
    if resume_checkpoint is not None:
        command.append(f"--ckpt_path={resume_checkpoint}")
        environment["CXR_ALLOW_EXISTING_RUN"] = "1"
        if resume_kind not in {"retry", "promotion"}:
            raise ConfigurationError(
                "checkpoint resume kind must be retry or promotion"
            )
        environment["CXR_HPO_RESUME_KIND"] = resume_kind
    elif resume_kind is not None:
        raise ConfigurationError("resume kind requires a checkpoint")
    return command, environment


def _resolve_resume_plan(
    trial: TuningTrial,
    *,
    previous_status: str | None,
    parent_budget: int | None,
    repository_root: Path,
) -> ResumePlan | None:
    """Prefer a current-rung retry, then require the promoted parent's last.ckpt."""
    if previous_status in {"failed", "running"}:
        checkpoint = resolve_resume_checkpoint(
            repository_root,
            model=trial.model,
            loss=trial.loss,
            protocol_tag=trial.protocol_tag,
            seed=trial.seed,
        )
        if checkpoint is not None:
            return ResumePlan(
                checkpoint=checkpoint,
                kind="retry",
                source_trial_id=trial.trial_id,
                source_budget=trial.budget,
            )

    if parent_budget is None:
        return None
    if parent_budget >= trial.budget:
        raise ConfigurationError(
            f"parent budget {parent_budget} must be smaller than {trial.budget}"
        )
    parent = dataclasses.replace(trial, budget=parent_budget)
    checkpoint = resolve_resume_checkpoint(
        repository_root,
        model=parent.model,
        loss=parent.loss,
        protocol_tag=parent.protocol_tag,
        seed=parent.seed,
    )
    if checkpoint is None or checkpoint.name != "last.ckpt":
        found = "none" if checkpoint is None else str(checkpoint)
        raise ConfigurationError(
            f"promoted trial {trial.trial_id} requires {parent.trial_id}/last.ckpt; "
            f"resolved {found}"
        )
    return ResumePlan(
        checkpoint=checkpoint,
        kind="promotion",
        source_trial_id=parent.trial_id,
        source_budget=parent_budget,
    )


def _display_command(
    trial: TuningTrial,
    launcher: Path,
    gpu: str,
    *,
    resume_checkpoint: Path | None = None,
    resume_kind: str | None = None,
) -> str:
    command, environment = _trial_launch_spec(
        trial,
        launcher,
        gpu,
        resume_checkpoint=resume_checkpoint,
        resume_kind=resume_kind,
    )
    environment_text = shlex.join(
        [f"{name}={value}" for name, value in environment.items()]
    )
    return f"{environment_text} {shlex.join(command)}"


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def early_stopping_summary_details(
    trial: TuningTrial,
    source: str | Path | None,
    *,
    score: float | None = None,
) -> dict[str, Any] | None:
    """Validate actual-budget and stop provenance for an early-stopped trial."""

    policy = trial.early_stopping
    if policy is None or source is None:
        return None
    path = Path(source)
    if path.name != "summary.json":
        return None
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(summary, dict)
        or summary.get("status") != "completed"
        or summary.get("monitor") != trial.metric_name
        or summary.get("mode") != trial.metric_mode
        or summary.get("selection_scope") != "best_validation"
        or summary.get("requested_max_epochs") != trial.budget
    ):
        return None
    best_score = _finite_float(summary.get("best_score"))
    if best_score is None or (
        score is not None
        and not math.isclose(best_score, score, rel_tol=0.0, abs_tol=1e-12)
    ):
        return None
    best_epoch = summary.get("best_epoch")
    last_epoch = summary.get("last_epoch")
    actual_epochs = summary.get("actual_epochs")
    if (
        not isinstance(best_epoch, int)
        or isinstance(best_epoch, bool)
        or not isinstance(last_epoch, int)
        or isinstance(last_epoch, bool)
        or not isinstance(actual_epochs, int)
        or isinstance(actual_epochs, bool)
        or best_epoch < 0
        or last_epoch < best_epoch
        or actual_epochs != last_epoch + 1
        or actual_epochs > trial.budget
    ):
        return None
    checkpoint = summary.get("best_checkpoint")
    if not isinstance(checkpoint, str) or not Path(checkpoint).is_file():
        return None
    recorded_policy = summary.get("early_stopping")
    if not isinstance(recorded_policy, dict):
        return None
    for name in ("monitor", "mode", "patience", "check_finite", "reset_on_promotion"):
        expected = (
            trial.metric_name
            if name == "monitor"
            else trial.metric_mode
            if name == "mode"
            else policy[name]
        )
        if recorded_policy.get(name) != expected:
            return None
    recorded_delta = _finite_float(recorded_policy.get("min_delta"))
    if recorded_delta is None or not math.isclose(
        recorded_delta,
        float(policy["min_delta"]),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        return None
    stopped_early = summary.get("stopped_early")
    if not isinstance(stopped_early, bool):
        return None
    triggered = recorded_policy.get("triggered")
    if not isinstance(triggered, bool):
        return None
    stop_reason = summary.get("stop_reason")
    if triggered and isinstance(stop_reason, str) and "not finite" in stop_reason:
        return None
    if stopped_early:
        if not triggered or actual_epochs >= trial.budget:
            return None
    elif actual_epochs != trial.budget:
        return None
    return {
        "requested_budget": trial.budget,
        "actual_epochs": actual_epochs,
        "last_epoch": last_epoch,
        "best_epoch": best_epoch,
        "best_checkpoint": str(Path(checkpoint).resolve()),
        "stopped_early": stopped_early,
        "early_stopping_triggered": triggered,
        "stop_reason": stop_reason if isinstance(stop_reason, str) else None,
        "resume_kind": summary.get("resume_kind"),
    }


def discover_metric(
    trial: TuningTrial,
    *,
    metric_name: str,
    metric_mode: str,
    repository_root: Path,
    metric_dir: Path,
    log_path: Path,
) -> tuple[float | None, str | None]:
    """Find a finite score without contacting W&B or another service."""
    sidecar = metric_dir / f"{trial.trial_id}.json"
    if (
        trial.selection_policy is None
        and trial.early_stopping is None
        and sidecar.is_file()
    ):
        try:
            with sidecar.open(encoding="utf-8") as handle:
                value = json.load(handle)
            if isinstance(value, dict):
                value = value.get(metric_name)
            score = _finite_float(value)
            if score is not None:
                return score, str(sidecar)
        except (OSError, json.JSONDecodeError):
            pass

    # The repository's JsonMetricsCallback writes this service-independent
    # summary into the launcher's deterministic run directory.  Prefer it over
    # inferring a rounded score from a checkpoint filename.
    summary_root = repository_root / "save"
    summary_glob = (
        f"**/protocol_{trial.protocol_tag}/**/seed_{trial.seed}/summary.json"
    )
    summary_scores: list[tuple[float, Path]] = []
    if summary_root.is_dir():
        for summary_path in summary_root.glob(summary_glob):
            try:
                with summary_path.open(encoding="utf-8") as handle:
                    summary = json.load(handle)
            except (OSError, json.JSONDecodeError):
                continue
            if trial.selection_policy is not None and (
                summary.get("status") != "completed"
                or summary.get("monitor") != metric_name
                or summary.get("mode") != metric_mode
            ):
                continue
            if trial.early_stopping is not None and (
                summary.get("status") != "completed"
                or summary.get("monitor") != metric_name
                or summary.get("mode") != metric_mode
            ):
                continue
            if summary.get("monitor") not in {None, metric_name}:
                continue
            score = _finite_float(summary.get("best_score"))
            if score is None and isinstance(summary.get("metrics"), dict):
                score = _finite_float(summary["metrics"].get(metric_name))
            if (
                score is not None
                and trial.early_stopping is not None
                and early_stopping_summary_details(
                    trial, summary_path, score=score
                )
                is None
            ):
                continue
            if score is not None:
                summary_scores.append((score, summary_path))
    if summary_scores:
        key = lambda item: item[0]
        score, summary_path = (
            max(summary_scores, key=key)
            if metric_mode == "max"
            else min(summary_scores, key=key)
        )
        return score, str(summary_path)

    if trial.selection_policy is not None or trial.early_stopping is not None:
        # The constrained objective is accepted only from the auditable JSON
        # summary. Manual sidecars, rounded checkpoint names, and logs cannot
        # establish the required raw validation head/tail provenance.
        return None, None

    metric_re = re.compile(rf"(?:^|-){re.escape(metric_name)}=({FLOAT_PATTERN})(?:-|\.ckpt|$)")
    checkpoint_root = repository_root / "save"
    checkpoint_glob = (
        f"**/protocol_{trial.protocol_tag}/**/seed_{trial.seed}/checkpoints/*.ckpt"
    )
    checkpoint_scores: list[tuple[float, Path]] = []
    if checkpoint_root.is_dir():
        for checkpoint in checkpoint_root.glob(checkpoint_glob):
            match = metric_re.search(checkpoint.name)
            score = None if match is None else _finite_float(match.group(1))
            if score is not None:
                checkpoint_scores.append((score, checkpoint))
    if checkpoint_scores:
        key = (lambda item: item[0])
        score, checkpoint = (
            max(checkpoint_scores, key=key)
            if metric_mode == "max"
            else min(checkpoint_scores, key=key)
        )
        return score, str(checkpoint)

    if log_path.is_file():
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        log_re = re.compile(
            rf"{re.escape(metric_name)}\s*(?:=|:|\|)\s*({FLOAT_PATTERN})"
        )
        values = [
            score
            for match in log_re.finditer(text)
            if (score := _finite_float(match.group(1))) is not None
        ]
        if values:
            return (max(values) if metric_mode == "max" else min(values)), str(log_path)
    return None, None


def constrained_selection_details(
    source: str | None,
    *,
    selection_policy: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate and return the raw head/tail values behind a scalar score."""

    if selection_policy is None or source is None:
        return None
    path = Path(source)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    metrics = payload.get("metrics") if isinstance(payload, dict) else None
    if not isinstance(metrics, dict):
        # A manual sidecar may be the metrics mapping itself.
        metrics = payload if isinstance(payload, dict) else None
    if not isinstance(metrics, dict):
        return None

    policy_type = selection_policy.get("type")
    required = [
        selection_policy["objective_metric"],
        selection_policy["constraint_metric"],
        selection_policy["valid_classes_metric"],
        selection_policy["scalar_metric"],
        f"{selection_policy['scalar_metric']}_feasible",
        f"{selection_policy['scalar_metric']}_head_violation",
    ]
    if policy_type == RUNG_MATCHED_TAIL_POLICY:
        required.extend(
            (
                f"{selection_policy['scalar_metric']}_head_baseline",
                f"{selection_policy['scalar_metric']}_head_floor",
                f"{selection_policy['scalar_metric']}_reference_budget",
            )
        )
    values: dict[str, float] = {}
    for name in required:
        value = _finite_float(metrics.get(name))
        if value is None:
            return None
        values[name] = value
    tail = values[selection_policy["objective_metric"]]
    head = values[selection_policy["constraint_metric"]]
    valid_classes = values[selection_policy["valid_classes_metric"]]
    if not 0.0 <= tail <= 1.0 or not 0.0 <= head <= 1.0:
        raise ConfigurationError(f"constrained validation AP is outside [0, 1]: {path}")
    if valid_classes != float(selection_policy["expected_valid_classes"]):
        raise ConfigurationError(
            f"constrained tail valid-class count is not "
            f"{selection_policy['expected_valid_classes']}: {path}"
        )
    reference_budget: int | None = None
    training_epoch: int | None = None
    if policy_type == RUNG_MATCHED_TAIL_POLICY:
        raw_best_epoch = payload.get("best_epoch")
        if (
            not isinstance(raw_best_epoch, int)
            or isinstance(raw_best_epoch, bool)
            or raw_best_epoch < 0
        ):
            raise ConfigurationError(
                f"rung-matched constrained summary has no best_epoch: {path}"
            )
        training_epoch = raw_best_epoch + 1
        reference_budget = next(
            (
                int(raw_budget)
                for raw_budget in selection_policy["head_baselines_by_budget"]
                if training_epoch <= int(raw_budget)
            ),
            None,
        )
        if reference_budget is None:
            raise ConfigurationError(
                f"no rung-matched BCE reference covers epoch {training_epoch}: {path}"
            )
        baseline = float(
            selection_policy["head_baselines_by_budget"][str(reference_budget)]
        )
        floor = float(selection_policy["head_floors_by_budget"][str(reference_budget)])
        for field, expected in (
            (f"{selection_policy['scalar_metric']}_head_baseline", baseline),
            (f"{selection_policy['scalar_metric']}_head_floor", floor),
            (f"{selection_policy['scalar_metric']}_reference_budget", reference_budget),
        ):
            if not math.isclose(
                values[field], float(expected), rel_tol=1e-6, abs_tol=1e-7
            ):
                raise ConfigurationError(
                    f"rung-matched reference field {field} differs: {path}"
                )
    else:
        baseline = float(selection_policy["head_baseline"])
        floor = float(selection_policy["head_floor"])
    feasible = head >= floor
    violation = max(0.0, floor - head)
    expected_score = tail if feasible else -1.0 - violation
    scalar = values[selection_policy["scalar_metric"]]
    if not math.isclose(scalar, expected_score, rel_tol=1e-6, abs_tol=1e-7):
        raise ConfigurationError(
            f"constrained objective does not match raw validation metrics: {path}"
        )
    if not math.isclose(
        values[f"{selection_policy['scalar_metric']}_feasible"],
        1.0 if feasible else 0.0,
        rel_tol=0.0,
        abs_tol=1e-7,
    ) or not math.isclose(
        values[f"{selection_policy['scalar_metric']}_head_violation"],
        violation,
        rel_tol=1e-6,
        abs_tol=1e-7,
    ):
        raise ConfigurationError(
            f"constrained feasibility fields are inconsistent: {path}"
        )
    return {
        "objective_metric": selection_policy["objective_metric"],
        "objective_value": tail,
        "constraint_metric": selection_policy["constraint_metric"],
        "constraint_value": head,
        "head_baseline": baseline,
        "head_margin": float(selection_policy["head_margin"]),
        "head_floor": floor,
        "feasible": feasible,
        "head_violation": violation,
        "scalar_metric": selection_policy["scalar_metric"],
        "scalar_value": scalar,
        "valid_classes_metric": selection_policy["valid_classes_metric"],
        "valid_classes": int(valid_classes),
        "source": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        **(
            {}
            if reference_budget is None
            else {
                "reference_budget": reference_budget,
                "training_epoch": training_epoch,
                "baseline_source_sha256": selection_policy["baseline_source"]["sha256"],
            }
        ),
    }


def _recover_constrained_selection_details(
    *,
    score: float,
    direct_source: str | None,
    selection_policy: Mapping[str, Any] | None,
    lineage: Mapping[str, Any] | None = None,
    snapshot: Mapping[str, Any] | None = None,
    prior_details: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Use direct raw metrics, or a verified equal-score resume ancestor."""

    if selection_policy is None:
        return None
    direct = constrained_selection_details(
        direct_source, selection_policy=selection_policy
    )
    if direct is not None:
        if not math.isclose(
            float(direct["scalar_value"]), score, rel_tol=0.0, abs_tol=1e-7
        ):
            raise ConfigurationError(
                "discovered constrained score differs from its raw validation summary"
            )
        return direct

    ancestors: list[Mapping[str, Any]] = []
    if isinstance(prior_details, Mapping):
        ancestors.append(prior_details)
    if isinstance(lineage, Mapping) and isinstance(snapshot, Mapping):
        source_budget = lineage.get("source_budget")
        source_trial_id = lineage.get("source_trial_id")
        source_record = (
            snapshot.get("rungs", {})
            .get(str(source_budget), {})
            .get("trials", {})
            .get(source_trial_id, {})
        )
        if isinstance(source_record, Mapping):
            details = source_record.get("selection_details")
            if isinstance(details, Mapping):
                ancestors.append(details)
    for details in ancestors:
        ancestor_score = _finite_float(details.get("scalar_value"))
        source = details.get("source")
        source_sha = details.get("source_sha256")
        if (
            ancestor_score is None
            or not math.isclose(ancestor_score, score, rel_tol=0.0, abs_tol=1e-7)
            or not isinstance(source, str)
            or not isinstance(source_sha, str)
        ):
            continue
        source_path = Path(source)
        if (
            not source_path.is_file()
            or hashlib.sha256(source_path.read_bytes()).hexdigest() != source_sha
        ):
            continue
        verified = constrained_selection_details(
            source, selection_policy=selection_policy
        )
        if verified is not None and math.isclose(
            float(verified["scalar_value"]), score, rel_tol=0.0, abs_tol=1e-7
        ):
            return {
                **verified,
                "inherited_by_resume": True,
                "current_metric_source": direct_source,
            }
    return None


def pending_trials(
    trials: Sequence[TuningTrial],
    *,
    state: TuningState,
    retry_failed: bool = False,
    retry_running: bool = False,
) -> list[TuningTrial]:
    """Select exactly the trials a real or dry-run invocation would launch."""
    pending: list[TuningTrial] = []
    for trial in trials:
        status = state.trial_status(trial.budget, trial.trial_id)
        if status in {"completed", "awaiting_metric"}:
            continue
        if status == "failed" and not retry_failed:
            continue
        if status == "running" and not retry_running:
            continue
        pending.append(trial)
    return pending


def launch_trials(
    trials: Sequence[TuningTrial],
    *,
    gpus: Sequence[str],
    launcher: Path,
    repository_root: Path,
    state: TuningState,
    log_dir: Path,
    metric_dir: Path,
    metric_name: str,
    metric_mode: str,
    parent_budget: int | None = None,
    retry_failed: bool = False,
    retry_running: bool = False,
    process_runner: Callable[..., Any] = subprocess.run,
) -> list[str]:
    """Launch pending trials with one sequential queue consumer per GPU."""
    pending = pending_trials(
        trials,
        state=state,
        retry_failed=retry_failed,
        retry_running=retry_running,
    )
    if not pending:
        return []

    log_dir.mkdir(parents=True, exist_ok=True)
    work_queue: queue.Queue[TuningTrial] = queue.Queue()
    for trial in pending:
        work_queue.put(trial)
    print_lock = threading.Lock()
    errors_lock = threading.Lock()
    worker_errors: list[str] = []

    def worker(gpu: str) -> None:
        while True:
            try:
                trial = work_queue.get_nowait()
            except queue.Empty:
                return
            try:
                previous_status = state.trial_status(trial.budget, trial.trial_id)
                previous_snapshot = state.snapshot()
                previous_record = (
                    previous_snapshot["rungs"][str(trial.budget)]["trials"].get(
                        trial.trial_id, {}
                    )
                )
                prior_selection_details = previous_record.get("selection_details")
                resume_plan = _resolve_resume_plan(
                    trial,
                    previous_status=previous_status,
                    parent_budget=parent_budget,
                    repository_root=repository_root,
                )
                resume_checkpoint = (
                    None if resume_plan is None else resume_plan.checkpoint
                )
                command, environment_overrides = _trial_launch_spec(
                    trial,
                    launcher,
                    gpu,
                    resume_checkpoint=resume_checkpoint,
                    resume_kind=(
                        None if resume_plan is None else resume_plan.kind
                    ),
                )
                log_path = log_dir / f"{trial.trial_id}.log"
                state.update_trial(
                    trial,
                    "running",
                    gpu=gpu,
                    command=command,
                    protocol_tag=trial.protocol_tag,
                    log=str(log_path),
                    started_at=_utc_now(),
                    finished_at=None,
                    return_code=None,
                    error=None,
                    metric=None,
                    metric_source=None,
                    selection_details=None,
                    early_stopping_details=None,
                    lineage=(
                        None
                        if resume_plan is None
                        else resume_plan.state_payload()
                    ),
                )
                with print_lock:
                    print(f"[START gpu={gpu}] {trial.trial_id}")
                return_code = 1
                error: str | None = None
                try:
                    # Truncate on explicit retry so old metrics cannot win the
                    # current attempt's max/min search.
                    with log_path.open("w", encoding="utf-8") as log_handle:
                        display_command = _display_command(
                            trial,
                            launcher,
                            gpu,
                            resume_checkpoint=resume_checkpoint,
                            resume_kind=(
                                None if resume_plan is None else resume_plan.kind
                            ),
                        )
                        log_handle.write(
                            f"[{_utc_now()}] {display_command}\n"
                        )
                        log_handle.flush()
                        environment = os.environ.copy()
                        environment.update(environment_overrides)
                        completed = process_runner(
                            command,
                            cwd=repository_root,
                            env=environment,
                            stdout=log_handle,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )
                        return_code = int(completed.returncode)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"

                fields: dict[str, Any] = {
                    "return_code": return_code,
                    "finished_at": _utc_now(),
                    "error": error,
                    "metric": None,
                    "metric_source": None,
                }
                if return_code != 0 or error is not None:
                    status = "failed"
                else:
                    score, source = discover_metric(
                        trial,
                        metric_name=metric_name,
                        metric_mode=metric_mode,
                        repository_root=repository_root,
                        metric_dir=metric_dir,
                        log_path=log_path,
                    )
                    if score is None:
                        status = "awaiting_metric"
                    else:
                        details = _recover_constrained_selection_details(
                            score=score,
                            direct_source=source,
                            selection_policy=trial.selection_policy,
                            lineage=(
                                None
                                if resume_plan is None
                                else resume_plan.state_payload()
                            ),
                            snapshot=state.snapshot(),
                            prior_details=(
                                prior_selection_details
                                if isinstance(prior_selection_details, Mapping)
                                else None
                            ),
                        )
                        if trial.selection_policy is not None and details is None:
                            status = "failed"
                            fields.update(
                                error=(
                                    "constrained metric lacks verified raw validation "
                                    "head/tail/feasibility provenance"
                                )
                            )
                        else:
                            early_details = early_stopping_summary_details(
                                trial, source, score=score
                            )
                            if (
                                trial.early_stopping is not None
                                and early_details is None
                            ):
                                status = "failed"
                                fields.update(
                                    error=(
                                        "early-stopped metric lacks verified actual "
                                        "epoch/checkpoint provenance"
                                    )
                                )
                            else:
                                status = "completed"
                                fields.update(
                                    metric=score,
                                    metric_source=source,
                                    selection_details=details,
                                    early_stopping_details=early_details,
                                )
                state.update_trial(trial, status, **fields)
                with print_lock:
                    print(f"[{status.upper()} gpu={gpu}] {trial.trial_id}")
            except Exception as exc:
                message = f"{trial.trial_id}: {type(exc).__name__}: {exc}"
                with errors_lock:
                    worker_errors.append(message)
                with print_lock:
                    print(f"[ORCHESTRATOR-ERROR gpu={gpu}] {message}")
            finally:
                work_queue.task_done()

    workers = [
        threading.Thread(target=worker, args=(gpu,), daemon=False)
        for gpu in gpus[: min(len(gpus), len(pending))]
    ]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    return worker_errors


def _candidate_lookup(candidates: Sequence[Candidate]) -> dict[str, Candidate]:
    return {candidate.candidate_id: candidate for candidate in candidates}


def trials_for_ids(
    candidate_ids: Sequence[str],
    candidates: Mapping[str, Candidate],
    *,
    budget: int,
    model: str,
    loss: str,
    seed: int,
    study_name: str,
    source_fingerprint: str = "",
    config_digest: str = "",
    metric_name: str = DEFAULT_METRIC_NAME,
    metric_mode: str = "max",
    selection_policy: Mapping[str, Any] | None = None,
    early_stopping: Mapping[str, Any] | None = None,
) -> list[TuningTrial]:
    return [
        TuningTrial(
            candidate=candidates[candidate_id],
            budget=budget,
            model=model,
            loss=loss,
            seed=seed,
            study_name=study_name,
            source_fingerprint=source_fingerprint,
            config_digest=config_digest,
            metric_name=metric_name,
            metric_mode=metric_mode,
            selection_policy=selection_policy,
            early_stopping=early_stopping,
        )
        for candidate_id in candidate_ids
    ]


def study_metric_dir(state: TuningState) -> Path:
    """Return the collision-free manual metric sidecar directory."""
    return state.path.parent / "metrics" / state.path.stem


def _refresh_waiting_metrics(
    trials: Sequence[TuningTrial],
    *,
    state: TuningState,
    metric_name: str,
    metric_mode: str,
    repository_root: Path,
    metric_dir: Path,
    log_dir: Path,
) -> None:
    for trial in trials:
        if state.trial_status(trial.budget, trial.trial_id) != "awaiting_metric":
            continue
        score, source = discover_metric(
            trial,
            metric_name=metric_name,
            metric_mode=metric_mode,
            repository_root=repository_root,
            metric_dir=metric_dir,
            log_path=log_dir / f"{trial.trial_id}.log",
        )
        if score is not None:
            early_details = early_stopping_summary_details(
                trial, source, score=score
            )
            snapshot = state.snapshot()
            record = snapshot["rungs"][str(trial.budget)]["trials"].get(
                trial.trial_id, {}
            )
            details = _recover_constrained_selection_details(
                score=score,
                direct_source=source,
                selection_policy=trial.selection_policy,
                lineage=record.get("lineage") if isinstance(record, Mapping) else None,
                snapshot=snapshot,
                prior_details=(
                    record.get("selection_details")
                    if isinstance(record, Mapping)
                    and isinstance(record.get("selection_details"), Mapping)
                    else None
                ),
            )
            if trial.selection_policy is not None and details is None:
                raise ConfigurationError(
                    f"{trial.trial_id} lacks verified constrained validation details"
                )
            state.update_trial(
                trial,
                "completed",
                metric=score,
                metric_source=source,
                selection_details=details,
                early_stopping_details=early_details,
                metric_recorded_at=_utc_now(),
            )


def _overlay_waiting_metrics(
    snapshot: dict[str, Any],
    trials: Sequence[TuningTrial],
    *,
    metric_name: str,
    metric_mode: str,
    repository_root: Path,
    metric_dir: Path,
    log_dir: Path,
) -> None:
    """Add newly discoverable metrics to a dry-run snapshot without writing."""
    for trial in trials:
        trials_by_id = snapshot["rungs"][str(trial.budget)]["trials"]
        record = trials_by_id.get(trial.trial_id)
        if not record or record.get("status") != "awaiting_metric":
            continue
        score, source = discover_metric(
            trial,
            metric_name=metric_name,
            metric_mode=metric_mode,
            repository_root=repository_root,
            metric_dir=metric_dir,
            log_path=log_dir / f"{trial.trial_id}.log",
        )
        if score is not None:
            early_details = early_stopping_summary_details(
                trial, source, score=score
            )
            details = _recover_constrained_selection_details(
                score=score,
                direct_source=source,
                selection_policy=trial.selection_policy,
                lineage=record.get("lineage") if isinstance(record, Mapping) else None,
                snapshot=snapshot,
                prior_details=(
                    record.get("selection_details")
                    if isinstance(record.get("selection_details"), Mapping)
                    else None
                ),
            )
            record.update(
                status=(
                    "failed"
                    if trial.selection_policy is not None and details is None
                    else "completed"
                ),
                metric=score,
                metric_source=source,
                selection_details=details,
                early_stopping_details=early_details,
            )


def _rung_scores(
    snapshot: Mapping[str, Any],
    budget: int,
    candidate_ids: Sequence[str],
    *,
    selection_policy: Mapping[str, Any] | None = None,
) -> tuple[dict[str, float], list[str], list[str]]:
    trials = snapshot["rungs"][str(budget)]["trials"]
    scores: dict[str, float] = {}
    missing: list[str] = []
    failed: list[str] = []
    for candidate_id in candidate_ids:
        trial_id = f"{candidate_id}-e{budget}"
        record = trials.get(trial_id, {})
        if (
            record.get("status") == "completed"
            and _finite_float(record.get("metric")) is not None
            and (
                selection_policy is None
                or isinstance(record.get("selection_details"), Mapping)
            )
        ):
            scores[candidate_id] = float(record["metric"])
        elif record.get("status") == "completed" and selection_policy is not None:
            failed.append(trial_id)
        elif record.get("status") == "failed":
            failed.append(trial_id)
        else:
            missing.append(trial_id)
    return scores, missing, failed


def run_study(
    config: Mapping[str, Any],
    *,
    model: str,
    loss: str,
    seed: int,
    candidates: Sequence[Candidate],
    gpus: Sequence[str],
    launcher: Path,
    repository_root: Path,
    state: TuningState,
    dry_run: bool = False,
    retry_failed: bool = False,
    retry_running: bool = False,
    process_runner: Callable[..., Any] = subprocess.run,
) -> int:
    if not gpus:
        raise ConfigurationError("at least one GPU worker is required")
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if not candidate_ids or len(candidate_ids) != len(set(candidate_ids)):
        raise ConfigurationError("candidate set must be non-empty and unique")
    budgets = list(config["successive_halving"]["budgets"])
    reduction = int(config["successive_halving"]["reduction_factor"])
    study_name = config["study"]["name"]
    metric_name = config["metric"]["name"]
    metric_mode = config["metric"]["mode"]
    configured_early_stopping = config.get("early_stopping")

    def early_stopping_for_budget(budget: int) -> Mapping[str, Any] | None:
        """Use one callback identity across rungs; promotion resets patience."""

        if (
            isinstance(configured_early_stopping, Mapping)
            and configured_early_stopping.get("enabled") is True
        ):
            return configured_early_stopping
        return None

    source_fingerprint = str(
        state.snapshot()["identity"].get("training_source_fingerprint", "")
    )
    config_digest = str(state.snapshot()["identity"].get("config_digest", ""))
    state_root = state.path.parent
    log_dir = state_root / "logs" / state.path.stem
    # Candidate IDs intentionally describe hyperparameters rather than a
    # training seed. Scope manual sidecars to the full state identity.
    metric_dir = study_metric_dir(state)
    candidate_by_id = _candidate_lookup(candidates)

    if dry_run:
        snapshot = state.snapshot()
        current_ids = [candidate.candidate_id for candidate in candidates]
        planned: list[TuningTrial] = []
        planned_parent_budget: int | None = None
        current_budget = budgets[0]
        blocked_status = ""
        for index, budget in enumerate(budgets):
            current_budget = budget
            if index > 0:
                previous_budget = budgets[index - 1]
                scores, missing, failed = _rung_scores(
                    snapshot,
                    previous_budget,
                    current_ids,
                    selection_policy=config.get("selection_policy"),
                )
                if missing or failed:
                    blocked_status = "previous rung is incomplete"
                    break
                current_ids = promote_candidates(
                    current_ids,
                    scores,
                    reduction_factor=reduction,
                    mode=metric_mode,
                )
            trials = trials_for_ids(
                current_ids,
                candidate_by_id,
                budget=budget,
                model=model,
                loss=loss,
                seed=seed,
                study_name=study_name,
                source_fingerprint=source_fingerprint,
                config_digest=config_digest,
                metric_name=metric_name,
                metric_mode=metric_mode,
                selection_policy=config.get("selection_policy"),
                early_stopping=early_stopping_for_budget(budget),
            )
            _overlay_waiting_metrics(
                snapshot,
                trials,
                metric_name=metric_name,
                metric_mode=metric_mode,
                repository_root=repository_root,
                metric_dir=metric_dir,
                log_dir=log_dir,
            )
            scores, missing, failed = _rung_scores(
                snapshot,
                budget,
                current_ids,
                selection_policy=config.get("selection_policy"),
            )
            if missing or failed:
                planned_parent_budget = budgets[index - 1] if index > 0 else None
                planned = pending_trials(
                    trials,
                    state=state,
                    retry_failed=retry_failed,
                    retry_running=retry_running,
                )
                if not planned:
                    if failed:
                        blocked_status = "failed trials require a fresh study identity"
                    else:
                        blocked_status = "trials are running or awaiting metrics"
                break
        for index, trial in enumerate(planned):
            gpu = gpus[index % len(gpus)]
            previous_status = state.trial_status(trial.budget, trial.trial_id)
            resume_plan = _resolve_resume_plan(
                trial,
                previous_status=previous_status,
                parent_budget=planned_parent_budget,
                repository_root=repository_root,
            )
            resume_checkpoint = (
                None if resume_plan is None else resume_plan.checkpoint
            )
            print(
                f"[DRY-RUN gpu={gpu}] "
                f"{_display_command(trial, launcher, gpu, resume_checkpoint=resume_checkpoint, resume_kind=(None if resume_plan is None else resume_plan.kind))}"
            )
        if blocked_status:
            print(f"[BLOCKED] epoch={current_budget}: {blocked_status}")
        counts = halving_counts(len(candidates), reduction, len(budgets))
        allocation = ", ".join(
            f"e{budget}:{count}" for budget, count in zip(budgets, counts)
        )
        print(f"[HALVING] projected allocation {allocation}")
        return 0

    state.persist()
    current_ids = [candidate.candidate_id for candidate in candidates]
    for index, budget in enumerate(budgets):
        if index > 0:
            previous_budget = budgets[index - 1]
            previous_snapshot = state.snapshot()
            scores, missing, failed = _rung_scores(
                previous_snapshot,
                previous_budget,
                current_ids,
                selection_policy=config.get("selection_policy"),
            )
            if failed:
                print(f"[BLOCKED] failed trials: {', '.join(failed)}", file=sys.stderr)
                return 1
            if missing:
                print(
                    f"[WAITING] add validation metric sidecars under {metric_dir}: "
                    f"{', '.join(missing)}",
                    file=sys.stderr,
                )
                return 3
            current_ids = promote_candidates(
                current_ids,
                scores,
                reduction_factor=reduction,
                mode=metric_mode,
            )
            state.set_rung_candidates(budget, current_ids)

        trials = trials_for_ids(
            current_ids,
            candidate_by_id,
            budget=budget,
            model=model,
            loss=loss,
            seed=seed,
            study_name=study_name,
            source_fingerprint=source_fingerprint,
            config_digest=config_digest,
            metric_name=metric_name,
            metric_mode=metric_mode,
            selection_policy=config.get("selection_policy"),
            early_stopping=early_stopping_for_budget(budget),
        )
        _refresh_waiting_metrics(
            trials,
            state=state,
            metric_name=metric_name,
            metric_mode=metric_mode,
            repository_root=repository_root,
            metric_dir=metric_dir,
            log_dir=log_dir,
        )
        worker_errors = launch_trials(
            trials,
            gpus=gpus,
            launcher=launcher,
            repository_root=repository_root,
            state=state,
            log_dir=log_dir,
            metric_dir=metric_dir,
            metric_name=metric_name,
            metric_mode=metric_mode,
            parent_budget=budgets[index - 1] if index > 0 else None,
            retry_failed=retry_failed,
            retry_running=retry_running,
            process_runner=process_runner,
        )
        if worker_errors:
            print(
                "[BLOCKED] orchestrator worker errors: " + "; ".join(worker_errors),
                file=sys.stderr,
            )
            return 1
        snapshot = state.snapshot()
        scores, missing, failed = _rung_scores(
            snapshot,
            budget,
            current_ids,
            selection_policy=config.get("selection_policy"),
        )
        if failed:
            print(f"[BLOCKED] failed trials: {', '.join(failed)}", file=sys.stderr)
            return 1
        if missing:
            print(
                f"[WAITING] {len(missing)} trial(s) need {metric_name}; "
                f"write JSON sidecars to {metric_dir} and rerun",
                file=sys.stderr,
            )
            return 3

    final_scores, _, _ = _rung_scores(
        state.snapshot(),
        budgets[-1],
        current_ids,
        selection_policy=config.get("selection_policy"),
    )
    best_id = promote_candidates(
        current_ids,
        final_scores,
        reduction_factor=max(2, len(current_ids)),
        mode=metric_mode,
    )[0]
    best_details = None
    best_early_stopping_details = None
    snapshot = state.snapshot()
    for budget in budgets:
        record = snapshot["rungs"][str(budget)]["trials"].get(
            f"{best_id}-e{budget}", {}
        )
        if (
            _finite_float(record.get("metric")) is not None
            and math.isclose(
                float(record["metric"]),
                final_scores[best_id],
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            and isinstance(record.get("selection_details"), dict)
        ):
            best_details = record["selection_details"]
            break
    final_record = snapshot["rungs"][str(budgets[-1])]["trials"].get(
        f"{best_id}-e{budgets[-1]}", {}
    )
    if isinstance(final_record.get("early_stopping_details"), dict):
        best_early_stopping_details = final_record["early_stopping_details"]
    state.set_best(
        best_id,
        final_scores[best_id],
        budgets[-1],
        selection_details=best_details,
        early_stopping_details=best_early_stopping_details,
    )
    print(
        f"[BEST] {best_id} {metric_name}={final_scores[best_id]:.8g} "
        f"budget={budgets[-1]}"
    )
    return 0


def print_status(state: TuningState) -> None:
    snapshot = state.snapshot()
    print(
        f"study={snapshot['identity']['study_name']} "
        f"model={snapshot['identity']['model']} loss={snapshot['identity']['loss']}"
    )
    for budget, rung in sorted(
        snapshot["rungs"].items(), key=lambda item: int(item[0])
    ):
        counts: dict[str, int] = {}
        for record in rung["trials"].values():
            status = record.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
        summary = " ".join(f"{key}={counts[key]}" for key in sorted(counts)) or "not_started"
        print(f"epoch={budget} selected={len(rung['candidate_ids'])} {summary}")
    if snapshot.get("best"):
        print(f"best={json.dumps(snapshot['best'], sort_keys=True)}")


def _config_digest(config: Mapping[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _resolve_path(raw: str | Path, repository_root: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else repository_root / path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--loss", required=True, choices=SUPPORTED_LOSSES)
    parser.add_argument("--gpus", default="0", help="comma-separated GPU worker IDs")
    parser.add_argument("--seed", type=int, default=42, help="training seed")
    parser.add_argument("--sampler-seed", type=int)
    parser.add_argument("--candidates", type=int)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="retry failed trials, resuming an unambiguous local checkpoint",
    )
    parser.add_argument(
        "--retry-running",
        action="store_true",
        help="retry trials marked running after confirming the old process died",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.seed < 0:
            raise ConfigurationError("--seed must be non-negative")
        config = load_search_space(args.config)
        gpus = parse_gpus(args.gpus)
        candidates = generate_candidates(
            config,
            args.model,
            args.loss,
            count=args.candidates,
            sampler_seed=args.sampler_seed,
        )
        study = config["study"]
        strategy = study.get("strategy", "random")
        sampler_seed = None
        if strategy == "random":
            sampler_seed = (
                study["sampler_seed"]
                if args.sampler_seed is None
                else args.sampler_seed
            )
        state_dir = _resolve_path(study["state_dir"], REPOSITORY_ROOT)
        source_fingerprint = training_source_fingerprint()
        config_digest = _config_digest(config)
        state_path = args.state or (
            state_dir
            / (
                f"{study['name']}-{args.model}-{args.loss}-s{args.seed}-"
                f"cfg{config_digest[:10]}-src{source_fingerprint[:10]}.json"
            )
        )
        identity: dict[str, Any] = {
            "study_name": study["name"],
            "config_digest": config_digest,
            "model": args.model,
            "loss": args.loss,
            "training_seed": args.seed,
            "candidate_count": len(candidates),
            "training_source_fingerprint": source_fingerprint,
        }
        if config.get("early_stopping") is not None:
            identity["early_stopping"] = dict(config["early_stopping"])
            identity["tuner_sha256"] = hashlib.sha256(
                Path(__file__).resolve().read_bytes()
            ).hexdigest()
        if config.get("selection_policy") is not None:
            identity["metric"] = dict(config["metric"])
            identity["selection_policy"] = dict(config["selection_policy"])
            identity["tuner_sha256"] = hashlib.sha256(
                Path(__file__).resolve().read_bytes()
            ).hexdigest()
            # The locked Stage-A v1 studies were interrupted only to revise the
            # downstream protocol.  Resume them with their byte-identical v1
            # objective callback while retaining the original state identity.
            # This exception is deliberately exact and cannot adopt another
            # legacy state or a v2/rung-matched policy.
            if (
                config["selection_policy"].get("type") == CONSTRAINED_TAIL_POLICY
                and state_path.is_file()
            ):
                try:
                    existing = json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ConfigurationError(f"cannot read legacy tuning state: {state_path}") from exc
                existing_identity = existing.get("identity")
                if (
                    isinstance(existing_identity, dict)
                    and existing_identity.get("tuner_sha256")
                    == LEGACY_TAIL_V1_TUNER_SHA256
                ):
                    identity["tuner_sha256"] = LEGACY_TAIL_V1_TUNER_SHA256
        if strategy == "random":
            identity["sampler_seed"] = sampler_seed
        else:
            identity["strategy"] = "grid"
        launcher = REPOSITORY_ROOT / "run_experiment.sh"

        def invoke() -> int:
            # Construct after taking the process lock so the in-memory snapshot
            # cannot be stale relative to another orchestrator.
            state = TuningState(
                state_path,
                identity=identity,
                candidates=candidates,
                budgets=config["successive_halving"]["budgets"],
            )
            if args.status:
                print_status(state)
                return 0
            if not args.dry_run and not launcher.is_file():
                raise ConfigurationError(f"launcher does not exist: {launcher}")
            return run_study(
                config,
                model=args.model,
                loss=args.loss,
                seed=args.seed,
                candidates=candidates,
                gpus=gpus,
                launcher=launcher,
                repository_root=REPOSITORY_ROOT,
                state=state,
                dry_run=args.dry_run,
                retry_failed=args.retry_failed,
                retry_running=args.retry_running,
            )

        if args.dry_run or args.status:
            return invoke()
        lock_path = state_path.with_suffix(state_path.suffix + ".lock")
        with exclusive_file_lock(lock_path):
            return invoke()
    except ConfigurationError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
