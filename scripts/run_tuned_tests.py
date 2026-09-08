#!/usr/bin/env python3
"""Test validation-selected hyperparameter-tuning winners exactly once.

Each input is a ``scripts/tune.py`` state JSON.  A state becomes eligible only
after ``best`` names a completed candidate in the largest-budget rung.  The
winner and checkpoint are determined entirely from validation records before
any test metrics are read.  Completed winners are then evaluated by a GPU
worker queue and collected in durable JSON, CSV, and Markdown outputs.

Promoted trials use a different run directory at each rung.  Consequently the
selected checkpoint is taken from the *first* rung at which the winning
candidate reached its final all-rung validation score, rather than blindly
using the final-rung directory.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

try:  # Importable both as a module and as ``python scripts/run_tuned_tests.py``.
    from scripts.run_sweep_tests import (
        ConfigurationError,
        DEFAULT_EVALUATION_ROOT,
        DEFAULT_LAUNCHER,
        METRIC_COLUMNS,
        REPOSITORY_ROOT,
        _atomic_json,
        _atomic_text,
        _completed_metrics,
        _load_json,
        _sha256_file,
        _utc_now,
        _wandb_url,
        exclusive_lock,
        parse_gpus as _parse_gpus,
    )
except ModuleNotFoundError:  # pragma: no cover - direct CLI import path
    from run_sweep_tests import (  # type: ignore
        ConfigurationError,
        DEFAULT_EVALUATION_ROOT,
        DEFAULT_LAUNCHER,
        METRIC_COLUMNS,
        REPOSITORY_ROOT,
        _atomic_json,
        _atomic_text,
        _completed_metrics,
        _load_json,
        _sha256_file,
        _utc_now,
        _wandb_url,
        exclusive_lock,
        parse_gpus as _parse_gpus,
    )


DEFAULT_STATE_DIR = REPOSITORY_ROOT / "save/orchestration/evaluation/tuned-test"
STATE_SCHEMA_VERSION = 1
TUNING_STATE_SCHEMA_VERSION = 1
TERMINAL_EVALUATION_STATUSES = {"completed", "failed"}
TAIL_FINAL_PAIRS = {
    (model, loss)
    for model in ("basic", "comic-s")
    for loss in ("bce", "apl", "ral")
}
EVALUATION_PARAMETER_RE = re.compile(
    r"^model\.(?:loss_kwargs\.[A-Za-z_][A-Za-z0-9_.]*|lambda_m|lambda_b|htb_gamma)$"
)
TRAINING_ONLY_PARAMETERS = frozenset(
    {
        "model.lr",
        "model.total_steps",
        "model.warmup_ratio",
        "model.warmup_steps",
        "model.weight_decay",
        "trainer.accumulate_grad_batches",
    }
)
SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9._-]+")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SUPPORTED_MODELS = {"basic", "comic-s"}
SUPPORTED_LOSSES = {
    "bce",
    "hill",
    "focal",
    "asl",
    "apl",
    "ral",
    "mfm",
    "cb",
    "db",
    "pgl",
    "dr",
}
ALLOWED_EVALUATION_GPUS = frozenset({"2", "3", "4", "5", "6", "7"})
EXPECTED_SELECTION_POLICY = {
    "source": "validation_only",
    "metric": "val_map_macro",
    "mode": "max",
    "test_metrics_used_for_selection": False,
}
SUPPORTED_SELECTION_METRICS = {
    "val_map_macro",
    "val_tail_head_constrained",
}
SUPPORTED_EVALUATION_SPLITS = {"test", "development"}

try:
    from scripts.evaluation_schedule import legacy_evaluation_disabled
except ModuleNotFoundError:  # direct script execution
    from evaluation_schedule import legacy_evaluation_disabled


def expected_selection_policy(metric_name: str) -> dict[str, Any]:
    if metric_name not in SUPPORTED_SELECTION_METRICS:
        raise ConfigurationError(f"unsupported validation selection metric: {metric_name}")
    return {
        "source": "validation_only",
        "metric": metric_name,
        "mode": "max",
        "test_metrics_used_for_selection": False,
    }


class StudyIncomplete(RuntimeError):
    """A syntactically valid tuning state has not selected its winner yet."""


def parse_gpus(raw: str) -> tuple[str, ...]:
    """Parse a GPU pool restricted to the dedicated evaluation GPUs 2--7."""

    gpus = _parse_gpus(raw)
    unsupported = sorted(set(gpus) - ALLOWED_EVALUATION_GPUS, key=int)
    if unsupported:
        raise ConfigurationError(
            "tuned evaluation may use only physical GPU IDs 2,3,4,5,6,7; got "
            + ",".join(unsupported)
        )
    return gpus


def parse_required_tail_seeds(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    try:
        seeds = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    except ValueError as exc:
        raise ConfigurationError(
            "--require-tail-factorial-seeds must be comma-separated integers"
        ) from exc
    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or any(seed < 0 for seed in seeds)
    ):
        raise ConfigurationError(
            "--require-tail-factorial-seeds must contain distinct non-negative seeds"
        )
    return seeds


def validate_tail_factorial(
    jobs: Sequence[TunedEvaluationJob], seeds: Sequence[int]
) -> None:
    expected = {
        (model, loss, seed)
        for model, loss in TAIL_FINAL_PAIRS
        for seed in seeds
    }
    observed = [(job.model, job.loss, job.seed) for job in jobs]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ConfigurationError(
            "tail evaluation requires exactly one frozen state for every "
            "basic/comic-s x bce/apl/ral x declared seed cell"
        )


def _resolve(path: str | Path, root: Path = REPOSITORY_ROOT) -> Path:
    candidate = Path(path).expanduser()
    return (candidate if candidate.is_absolute() else root / candidate).resolve()


def _finite_float(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ConfigurationError(f"{field} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ConfigurationError(f"{field} must be a finite number")
    return number


def _same_score(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)


def _format_cli_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigurationError("candidate parameters must be finite")
        return format(value, ".12g")
    if isinstance(value, (int, str)) and not isinstance(value, bool):
        return str(value)
    raise ConfigurationError(
        f"candidate parameter values must be JSON scalars, got {type(value).__name__}"
    )


def evaluation_args(parameters: Mapping[str, Any], *, model: str) -> tuple[str, ...]:
    """Preserve the frozen batch size and inference-safe model arguments.

    Batch shape can change BF16 rounding and threshold-boundary decisions.
    Optimizer/scheduler settings do not configure frozen inference.
    """

    if not isinstance(parameters, Mapping):
        raise ConfigurationError("winner candidate parameters must be a mapping")
    arguments: list[str] = []
    for name in sorted(parameters):
        if not isinstance(name, str):
            raise ConfigurationError("candidate parameter names must be strings")
        if name == "data.dataloader_init_args.batch_size":
            value = parameters[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ConfigurationError("evaluation batch size must be a positive integer")
            arguments.append(f"--{name}={value}")
            continue
        if name in TRAINING_ONLY_PARAMETERS:
            # Validate the frozen scalar even though it has no role in
            # standalone inference and therefore must not reach the launcher.
            _format_cli_value(parameters[name])
            continue
        if not EVALUATION_PARAMETER_RE.fullmatch(name):
            raise ConfigurationError(
                "candidate parameter is neither inference-safe nor an approved "
                f"training-only setting: {name}"
            )
        if model != "comic-s" and name in {
            "model.lambda_m",
            "model.lambda_b",
            "model.htb_gamma",
        }:
            raise ConfigurationError(
                f"COMIC-S objective parameter is invalid for model {model}: {name}"
            )
        arguments.append(f"--{name}={_format_cli_value(parameters[name])}")
    return tuple(arguments)


def _path_is_within(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


@dataclasses.dataclass(frozen=True)
class RungRun:
    budget: int
    metric: float
    metric_source: Path
    protocol: str
    run_dir: Path
    manifest_path: Path
    manifest: Mapping[str, Any]
    summary_path: Path
    summary: Mapping[str, Any]
    checkpoint: Path


@dataclasses.dataclass(frozen=True)
class TunedEvaluationJob:
    source_state: Path
    source_state_sha256: str
    study_name: str
    config_digest: str
    candidate_id: str
    model: str
    loss: str
    seed: int
    final_budget: int
    selected_rung_budget: int
    validation_metric: str
    validation_score: float
    parameters: Mapping[str, Any]
    data_dir: Path
    run_dir: Path
    manifest_path: Path
    checkpoint: Path
    checkpoint_sha256: str
    evaluation_split: str
    metrics_path: Path
    extra_args: tuple[str, ...]
    selection_details: Mapping[str, Any] | None = None

    @property
    def evaluation_batch_size(self) -> int:
        return int(self.parameters.get("data.dataloader_init_args.batch_size", 20))

    @property
    def winner_signature(self) -> str:
        payload = {
            "source_state": str(self.source_state),
            "study_name": self.study_name,
            "config_digest": self.config_digest,
            "candidate_id": self.candidate_id,
            "model": self.model,
            "loss": self.loss,
            "seed": self.seed,
            "final_budget": self.final_budget,
            "selected_rung_budget": self.selected_rung_budget,
            "validation_metric": self.validation_metric,
            "validation_score": self.validation_score,
            "selection_details": (
                None
                if self.selection_details is None
                else dict(self.selection_details)
            ),
            "parameters": dict(self.parameters),
            "checkpoint_sha256": self.checkpoint_sha256,
            "extra_args": list(self.extra_args),
            "evaluation_batch_size": self.evaluation_batch_size,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def job_id(self) -> str:
        candidate = SAFE_LABEL_RE.sub("-", self.candidate_id).strip("-") or "winner"
        return (
            f"tuned-{self.evaluation_split}-{self.model}-{self.loss}-s{self.seed}-{candidate}-"
            f"{self.winner_signature[:12]}"
        )

    def command(self, launcher: Path, gpu: str) -> list[str]:
        return [
            str(launcher),
            self.model,
            self.loss,
            str(self.checkpoint),
            gpu,
            self.evaluation_split,
            *self.extra_args,
        ]

    def environment(self, *, use_wandb: bool, wandb_mode: str) -> dict[str, str]:
        environment = os.environ.copy()
        environment.update(
            CXR_DATA_DIR=str(self.data_dir),
            CXR_USE_WANDB="1" if use_wandb else "0",
            CXR_WANDB_CHECKPOINT_SHA256=self.checkpoint_sha256,
            CXR_EVALUATION_SPLIT=self.evaluation_split,
        )
        if not use_wandb:
            return environment

        study = SAFE_LABEL_RE.sub("-", self.study_name).strip("-") or "study"
        training_run = self.job_id
        environment.update(
            WANDB_MODE=wandb_mode,
            WANDB_NAME=(
                f"tuned-{self.evaluation_split}__{self.model}__{self.loss}__s{self.seed}__"
                f"ckpt-{self.checkpoint_sha256[:12]}"
                f"__batch-{self.evaluation_batch_size}"
            ),
            WANDB_RUN_GROUP=f"cxrlt-v2__tuned-{self.evaluation_split}__{study}",
            WANDB_JOB_TYPE=f"tuned-{self.evaluation_split}",
            WANDB_TAGS=(
                f"cxr-lt,v2,stage-tuned-{self.evaluation_split},"
                f"mode-{self.evaluation_split},model-{self.model},"
                f"loss-{self.loss},seed-{self.seed},candidate-{self.candidate_id},"
                f"checkpoint-{self.checkpoint_sha256[:12]}"
            ),
            CXR_WANDB_STAGE=f"tuned-{self.evaluation_split}",
            CXR_WANDB_GROUP=f"cxrlt-v2__tuned-{self.evaluation_split}__{study}",
            CXR_WANDB_RUN_LABEL=self.winner_signature[:12],
            CXR_WANDB_JOB_TYPE=f"tuned-{self.evaluation_split}",
            CXR_WANDB_TRAINING_RUN=training_run,
        )
        return environment


def _matching_run(
    repository_root: Path,
    *,
    model: str,
    loss: str,
    protocol: str,
    seed: int,
) -> tuple[Path, Path, dict[str, Any]]:
    base = (
        repository_root
        / "save/cxrlt-v2"
        / model
        / loss
        / f"protocol_{protocol}"
    )
    matches: list[tuple[Path, Path, dict[str, Any]]] = []
    for manifest_path in sorted(base.glob(f"trial_*/seed_{seed}/manifest.json")):
        manifest = _load_json(manifest_path)
        identity = manifest.get("identity")
        if not isinstance(identity, dict):
            continue
        if (
            manifest.get("status") == "completed"
            and manifest.get("seed") == seed
            and identity.get("model") == model
            and identity.get("loss") == loss
            and identity.get("protocol") == protocol
        ):
            matches.append((manifest_path.parent, manifest_path, manifest))
    if len(matches) != 1:
        raise ConfigurationError(
            f"expected one completed run for {model}/{loss}/seed-{seed}/{protocol}, "
            f"found {len(matches)}"
        )
    return matches[0]


def _candidate_record(state: Mapping[str, Any], candidate_id: str) -> Mapping[str, Any]:
    candidates = state.get("candidates")
    if not isinstance(candidates, list):
        raise ConfigurationError("tuning state has no candidates list")
    matches = [
        candidate
        for candidate in candidates
        if isinstance(candidate, dict) and candidate.get("candidate_id") == candidate_id
    ]
    if len(matches) != 1:
        raise ConfigurationError(
            f"expected one candidate record for {candidate_id}, found {len(matches)}"
        )
    parameters = matches[0].get("parameters")
    if not isinstance(parameters, dict):
        raise ConfigurationError(f"candidate {candidate_id} has no parameters mapping")
    return matches[0]


def _rung_budgets(state: Mapping[str, Any]) -> list[int]:
    rungs = state.get("rungs")
    if not isinstance(rungs, dict) or not rungs:
        raise ConfigurationError("tuning state has no rungs mapping")
    budgets: list[int] = []
    for key, rung in rungs.items():
        try:
            budget = int(key)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"invalid tuning rung key: {key!r}") from exc
        if budget <= 0 or str(budget) != str(key) or not isinstance(rung, dict):
            raise ConfigurationError(f"invalid tuning rung: {key!r}")
        if rung.get("budget") != budget:
            raise ConfigurationError(f"rung {budget} has inconsistent budget field")
        budgets.append(budget)
    return sorted(budgets)


def _validate_candidate_arguments(
    manifest: Mapping[str, Any], parameters: Mapping[str, Any]
) -> None:
    identity = manifest.get("identity")
    extra_args = identity.get("extra_args") if isinstance(identity, dict) else None
    if not isinstance(extra_args, list) or not all(isinstance(item, str) for item in extra_args):
        raise ConfigurationError("training manifest has invalid identity.extra_args")
    actual = set(extra_args)
    missing = [
        f"--{name}={_format_cli_value(value)}"
        for name, value in parameters.items()
        if f"--{name}={_format_cli_value(value)}" not in actual
    ]
    if missing:
        raise ConfigurationError(
            "training manifest does not contain frozen winner parameters: "
            + ", ".join(sorted(missing))
        )


def _discover_rung_run(
    state_path: Path,
    *,
    rung: Mapping[str, Any],
    budget: int,
    candidate_id: str,
    parameters: Mapping[str, Any],
    model: str,
    loss: str,
    seed: int,
    repository_root: Path,
    selection_metric: str = "val_map_macro",
    parent_budget: int | None = None,
) -> RungRun:
    trial_id = f"{candidate_id}-e{budget}"
    trials = rung.get("trials")
    record = trials.get(trial_id) if isinstance(trials, dict) else None
    if not isinstance(record, dict):
        raise StudyIncomplete(f"{state_path}: winner trial {trial_id} is not recorded")
    if record.get("status") != "completed":
        raise StudyIncomplete(
            f"{state_path}: winner trial {trial_id} is {record.get('status', 'incomplete')}"
        )
    if record.get("candidate_id") != candidate_id or record.get("budget") != budget:
        raise ConfigurationError(f"{state_path}: inconsistent trial identity {trial_id}")
    if record.get("parameters") != dict(parameters):
        raise ConfigurationError(f"{state_path}: parameters differ in trial {trial_id}")
    lineage = record.get("lineage")
    if parent_budget is None:
        if lineage is not None and (
            not isinstance(lineage, dict)
            or lineage.get("kind") != "retry"
            or lineage.get("source_trial_id") != trial_id
            or lineage.get("source_budget") != budget
        ):
            raise ConfigurationError(f"{state_path}: invalid first-rung lineage in {trial_id}")
    elif not isinstance(lineage, dict) or lineage.get("kind") not in {
        "promotion",
        "retry",
    }:
        raise ConfigurationError(f"{state_path}: missing promotion lineage in {trial_id}")
    elif lineage.get("kind") == "promotion" and (
        lineage.get("source_trial_id") != f"{candidate_id}-e{parent_budget}"
        or lineage.get("source_budget") != parent_budget
    ):
        raise ConfigurationError(f"{state_path}: invalid promotion lineage in {trial_id}")
    elif lineage.get("kind") == "retry" and (
        lineage.get("source_trial_id") != trial_id
        or lineage.get("source_budget") != budget
    ):
        raise ConfigurationError(f"{state_path}: invalid retry lineage in {trial_id}")
    if isinstance(lineage, dict):
        raw_lineage_checkpoint = lineage.get("checkpoint")
        if not isinstance(raw_lineage_checkpoint, str):
            raise ConfigurationError(f"{state_path}: lineage has no checkpoint in {trial_id}")
        lineage_checkpoint = _resolve(raw_lineage_checkpoint, repository_root)
        if not lineage_checkpoint.is_file() or "test" in lineage_checkpoint.name.lower():
            raise ConfigurationError(
                f"{state_path}: invalid lineage checkpoint in {trial_id}: "
                f"{lineage_checkpoint}"
            )
        if lineage.get("kind") == "promotion" and lineage_checkpoint.name != "last.ckpt":
            raise ConfigurationError(
                f"{state_path}: promotion does not resume last.ckpt in {trial_id}"
            )
    metric = _finite_float(record.get("metric"), f"{trial_id}.metric")
    protocol = record.get("protocol_tag")
    if not isinstance(protocol, str) or not protocol:
        raise ConfigurationError(f"{state_path}: {trial_id} has no protocol_tag")
    raw_metric_source = record.get("metric_source")
    if not isinstance(raw_metric_source, str) or not raw_metric_source:
        raise ConfigurationError(f"{state_path}: {trial_id} has no metric_source")
    metric_source = _resolve(raw_metric_source, repository_root)
    if "test" in metric_source.name.lower():
        raise ConfigurationError(
            f"{state_path}: test-derived metric source is forbidden: {metric_source}"
        )
    if not metric_source.is_file():
        raise ConfigurationError(
            f"{state_path}: validation metric source does not exist: {metric_source}"
        )
    if not SAFE_ID_RE.fullmatch(protocol):
        raise ConfigurationError(f"{state_path}: unsafe protocol_tag: {protocol!r}")

    run_dir, manifest_path, manifest = _matching_run(
        repository_root,
        model=model,
        loss=loss,
        protocol=protocol,
        seed=seed,
    )
    if manifest.get("auto_test") is not False:
        raise ConfigurationError(
            f"tuning run must have auto_test=false before winner selection: {manifest_path}"
        )
    _validate_candidate_arguments(manifest, parameters)

    summary_path = run_dir / "summary.json"
    summary = _load_json(summary_path)
    if summary.get("status") != "completed":
        raise ConfigurationError(f"validation summary is incomplete: {summary_path}")
    if summary.get("monitor") != selection_metric or summary.get("mode") != "max":
        raise ConfigurationError(
            f"winner selection must use max {selection_metric}: {summary_path}"
        )
    summary_score = _finite_float(
        summary.get("best_score"), f"{summary_path}.best_score"
    )
    if not _same_score(metric, summary_score):
        raise ConfigurationError(
            f"trial metric {metric} differs from validation summary {summary_score}: "
            f"{summary_path}"
        )

    raw_checkpoint = summary.get("best_checkpoint")
    if not isinstance(raw_checkpoint, str) or not raw_checkpoint:
        raise ConfigurationError(f"validation summary has no best_checkpoint: {summary_path}")
    checkpoint = _resolve(raw_checkpoint, repository_root)
    if not checkpoint.is_file():
        raise ConfigurationError(f"validation-best checkpoint does not exist: {checkpoint}")
    return RungRun(
        budget=budget,
        metric=metric,
        metric_source=metric_source,
        protocol=protocol,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
        summary_path=summary_path,
        summary=summary,
        checkpoint=checkpoint,
    )


def discover_tuned_job(
    state_path: Path,
    *,
    repository_root: Path = REPOSITORY_ROOT,
    evaluation_root: Path = DEFAULT_EVALUATION_ROOT,
    selection_metric: str = "val_map_macro",
    evaluation_split: str = "test",
) -> TunedEvaluationJob:
    """Freeze one completed study's validation winner into an evaluation job."""

    if evaluation_split not in SUPPORTED_EVALUATION_SPLITS:
        raise ConfigurationError(
            f"unsupported evaluation split: {evaluation_split}"
        )

    state_path = state_path.expanduser().resolve()
    if not state_path.is_file():
        raise StudyIncomplete(f"tuning state does not exist yet: {state_path}")
    state = _load_json(state_path)
    if state.get("schema_version") != TUNING_STATE_SCHEMA_VERSION:
        raise ConfigurationError(f"unsupported tuning state schema: {state_path}")
    identity = state.get("identity")
    if not isinstance(identity, dict):
        raise ConfigurationError(f"tuning state has no identity: {state_path}")
    try:
        study_name = identity["study_name"]
        config_digest = identity["config_digest"]
        model = identity["model"]
        loss = identity["loss"]
        raw_seed = identity["training_seed"]
    except KeyError as exc:
        raise ConfigurationError(f"invalid tuning identity: {state_path}") from exc
    if (
        not isinstance(study_name, str)
        or not study_name
        or not isinstance(config_digest, str)
        or not config_digest
        or not isinstance(model, str)
        or not isinstance(loss, str)
        or not isinstance(raw_seed, int)
        or isinstance(raw_seed, bool)
        or raw_seed < 0
    ):
        raise ConfigurationError(f"invalid tuning identity values: {state_path}")
    seed = raw_seed
    if selection_metric not in SUPPORTED_SELECTION_METRICS:
        raise ConfigurationError(f"unsupported validation selection metric: {selection_metric}")
    raw_selection_policy = identity.get("selection_policy")
    if selection_metric == "val_map_macro":
        if identity.get("metric") not in (None, {"name": "val_map_macro", "mode": "max"}):
            raise ConfigurationError(f"tuning identity uses another metric: {state_path}")
        selection_details = None
    else:
        if identity.get("metric") != {"name": selection_metric, "mode": "max"}:
            raise ConfigurationError(f"tuning identity metric differs: {state_path}")
        if not isinstance(raw_selection_policy, dict):
            raise ConfigurationError(f"constrained tuning identity has no policy: {state_path}")
        raw_best_for_policy = state.get("best")
        raw_details = (
            raw_best_for_policy.get("selection_details")
            if isinstance(raw_best_for_policy, dict)
            else None
        )
        if not isinstance(raw_details, dict):
            raise ConfigurationError(f"constrained winner has no raw details: {state_path}")
        raw_detail_source = raw_details.get("source")
        if not isinstance(raw_detail_source, str):
            raise ConfigurationError(f"constrained winner has no source: {state_path}")
        detail_source = _resolve(raw_detail_source, repository_root)
        try:
            detail_source.relative_to((repository_root / "save").resolve())
        except ValueError as exc:
            raise ConfigurationError(
                f"constrained source is outside local save tree: {state_path}"
            ) from exc
        if (
            detail_source.name != "summary.json"
            or any("test" in part.lower() for part in detail_source.parts)
            or not detail_source.is_file()
            or raw_details.get("source_sha256") != _sha256_file(detail_source)
        ):
            raise ConfigurationError(f"constrained source/hash is invalid: {state_path}")
        detail_payload = _load_json(detail_source)
        if (
            detail_payload.get("status") != "completed"
            or detail_payload.get("monitor") != selection_metric
            or detail_payload.get("mode") != "max"
        ):
            raise ConfigurationError(
                f"constrained source is not a completed validation summary: {state_path}"
            )
        try:
            from scripts.tune import constrained_selection_details
        except ModuleNotFoundError:  # pragma: no cover - direct CLI import path
            from tune import constrained_selection_details  # type: ignore
        verified_details = constrained_selection_details(
            raw_details.get("source"), selection_policy=raw_selection_policy
        )
        if verified_details is None:
            raise ConfigurationError(f"cannot verify constrained winner details: {state_path}")
        if raw_details.get("source_sha256") != verified_details["source_sha256"]:
            raise ConfigurationError(f"constrained winner source hash differs: {state_path}")
        for name in (
            "objective_value", "constraint_value", "head_baseline", "head_margin",
            "head_floor", "feasible", "head_violation", "scalar_metric",
            "scalar_value", "valid_classes",
        ):
            if raw_details.get(name) != verified_details.get(name):
                raise ConfigurationError(
                    f"constrained winner detail {name} differs: {state_path}"
                )
        selection_details = dict(verified_details)
    if model not in SUPPORTED_MODELS or loss not in SUPPORTED_LOSSES:
        raise ConfigurationError(f"unsupported tuned model/loss {model}/{loss}: {state_path}")

    budgets = _rung_budgets(state)
    final_budget = budgets[-1]
    best = state.get("best")
    if best is None:
        raise StudyIncomplete(f"tuning state has not selected best yet: {state_path}")
    if not isinstance(best, dict):
        raise ConfigurationError(f"invalid best record: {state_path}")
    candidate_id = best.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ConfigurationError(f"best record has no candidate_id: {state_path}")
    if not SAFE_ID_RE.fullmatch(candidate_id):
        raise ConfigurationError(f"unsafe best candidate_id: {candidate_id!r}")
    if best.get("budget") != final_budget:
        raise ConfigurationError(
            f"best candidate is not from final budget {final_budget}: {state_path}"
        )
    best_score = _finite_float(best.get("metric"), f"{state_path}.best.metric")
    if selection_details is not None and not _same_score(
        _finite_float(
            selection_details.get("scalar_value"),
            f"{state_path}.best.selection_details.scalar_value",
        ),
        best_score,
    ):
        raise ConfigurationError(
            f"constrained winner details differ from state.best: {state_path}"
        )
    candidate = _candidate_record(state, candidate_id)
    parameters = candidate["parameters"]

    rungs = state["rungs"]
    final_rung = rungs[str(final_budget)]
    final_ids = final_rung.get("candidate_ids")
    if not isinstance(final_ids, list) or candidate_id not in final_ids:
        raise ConfigurationError(
            f"best candidate is not selected in final rung: {state_path}"
        )
    if not final_ids or len(final_ids) != len(set(final_ids)):
        raise ConfigurationError(f"final rung has invalid candidate_ids: {state_path}")
    final_scores: dict[str, float] = {}
    final_trials = final_rung.get("trials")
    if not isinstance(final_trials, dict):
        raise ConfigurationError(f"final rung has no trials mapping: {state_path}")
    previous_budget = budgets[-2] if len(budgets) > 1 else None
    for final_id in final_ids:
        final_trial = final_trials.get(f"{final_id}-e{final_budget}")
        if not isinstance(final_trial, dict) or final_trial.get("status") != "completed":
            raise StudyIncomplete(
                f"{state_path}: final trial {final_id}-e{final_budget} is incomplete"
            )
        final_scores[final_id] = _finite_float(
            final_trial.get("metric"), f"{final_id}-e{final_budget}.metric"
        )
        final_candidate = _candidate_record(state, final_id)
        _discover_rung_run(
            state_path,
            rung=final_rung,
            budget=final_budget,
            candidate_id=final_id,
            parameters=final_candidate["parameters"],
            model=model,
            loss=loss,
            seed=seed,
            repository_root=repository_root,
            selection_metric=selection_metric,
            parent_budget=previous_budget,
        )
    validation_winner = sorted(
        final_ids, key=lambda final_id: (-final_scores[final_id], final_id)
    )[0]
    if validation_winner != candidate_id:
        raise ConfigurationError(
            f"state.best is not the final-rung validation winner: {state_path}"
        )
    if not _same_score(final_scores[candidate_id], best_score):
        raise ConfigurationError(
            f"state.best metric differs from the final winner trial: {state_path}"
        )

    winner_runs: list[RungRun] = []
    for index, budget in enumerate(budgets):
        rung = rungs[str(budget)]
        candidate_ids = rung.get("candidate_ids")
        if not isinstance(candidate_ids, list):
            raise ConfigurationError(f"rung {budget} has invalid candidate_ids")
        if candidate_id not in candidate_ids:
            raise ConfigurationError(
                f"final winner is absent from predecessor rung {budget}: {state_path}"
            )
        winner_runs.append(
            _discover_rung_run(
                state_path,
                rung=rung,
                budget=budget,
                candidate_id=candidate_id,
                parameters=parameters,
                model=model,
                loss=loss,
                seed=seed,
                repository_root=repository_root,
                selection_metric=selection_metric,
                parent_budget=budgets[index - 1] if index > 0 else None,
            )
        )
    if not winner_runs or winner_runs[-1].budget != final_budget:
        raise ConfigurationError(f"winner has no completed final-rung run: {state_path}")

    previous_score: float | None = None
    for run in winner_runs:
        if previous_score is not None and run.metric + 1e-12 < previous_score:
            raise ConfigurationError(
                f"winner validation score decreased across resumed rungs at e{run.budget}"
            )
        previous_score = run.metric
    if not _same_score(winner_runs[-1].metric, best_score):
        raise ConfigurationError(
            f"final winner trial metric differs from state.best: {state_path}"
        )

    endpoint_only = (
        study_name.startswith("ml4h26-tail-v2-final-")
        and study_name.endswith("-frozen")
        and budgets == [20]
        and len(state.get("candidates", [])) == 1
    )
    if endpoint_only:
        # Stage E has no best-epoch choice: every cell is evaluated at the
        # completed epoch-20 endpoint, matching the HPO endpoint estimand.
        selected = winner_runs[-1]
        evaluation_checkpoint = (selected.run_dir / "checkpoints/last.ckpt").resolve()
        metrics_history = selected.run_dir / "metrics.jsonl"
        if not evaluation_checkpoint.is_file() or not metrics_history.is_file():
            raise ConfigurationError(
                f"final clean fit has no epoch-20 last.ckpt/metrics history: {state_path}"
            )
        endpoint_records = 0
        try:
            for line in metrics_history.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                endpoint_records += int(record.get("epoch") == 19)
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(
                f"cannot verify final epoch-20 endpoint: {metrics_history}"
            ) from exc
        if endpoint_records != 1:
            raise ConfigurationError(
                f"final fit must contain exactly one epoch-20 metric record: {metrics_history}"
            )
    else:
        # HPO studies retain their validation-best checkpoint behavior.
        selected = next(run for run in winner_runs if _same_score(run.metric, best_score))
        evaluation_checkpoint = selected.checkpoint
    selected_checkpoint_dir = (selected.run_dir / "checkpoints").resolve()
    if not _path_is_within(evaluation_checkpoint, selected_checkpoint_dir):
        raise ConfigurationError(
            f"selected evaluation checkpoint is outside its run: {evaluation_checkpoint}"
        )

    raw_data_dirs = [run.manifest.get("data_dir") for run in winner_runs]
    if any(not isinstance(value, str) or not value for value in raw_data_dirs):
        raise ConfigurationError(f"winner manifest has no data_dir: {state_path}")
    data_dirs = {
        _resolve(value, repository_root)
        for value in raw_data_dirs
        if isinstance(value, str)
    }
    if len(data_dirs) != 1:
        raise ConfigurationError(f"winner rungs use different data directories: {state_path}")
    data_dir = next(iter(data_dirs))
    if not data_dir.is_dir():
        raise ConfigurationError(f"training data directory does not exist: {data_dir}")

    checkpoint_sha256 = _sha256_file(evaluation_checkpoint)
    metrics_path = (
        evaluation_root
        / model
        / loss
        / evaluation_split
        / f"checkpoint_{checkpoint_sha256}"
        / f"batch_{parameters.get('data.dataloader_init_args.batch_size', 20)}"
        / "test_metrics.json"
    )
    return TunedEvaluationJob(
        source_state=state_path,
        source_state_sha256=_sha256_file(state_path),
        study_name=study_name,
        config_digest=config_digest,
        candidate_id=candidate_id,
        model=model,
        loss=loss,
        seed=seed,
        final_budget=final_budget,
        selected_rung_budget=selected.budget,
        validation_metric=selection_metric,
        validation_score=best_score,
        parameters=dict(parameters),
        data_dir=data_dir,
        run_dir=selected.run_dir,
        manifest_path=selected.manifest_path,
        checkpoint=evaluation_checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        evaluation_split=evaluation_split,
        metrics_path=metrics_path,
        extra_args=evaluation_args(parameters, model=model),
        selection_details=selection_details,
    )


def discover_tuned_jobs(
    state_paths: Sequence[Path],
    *,
    repository_root: Path = REPOSITORY_ROOT,
    evaluation_root: Path = DEFAULT_EVALUATION_ROOT,
    selection_metric: str = "val_map_macro",
    evaluation_split: str = "test",
) -> tuple[list[TunedEvaluationJob], dict[Path, str]]:
    jobs: list[TunedEvaluationJob] = []
    incomplete: dict[Path, str] = {}
    seen_paths: set[Path] = set()
    seen_signatures: dict[str, Path] = {}
    seen_checkpoints: dict[tuple[str, str, str], Path] = {}
    for raw_path in state_paths:
        state_path = raw_path.expanduser().resolve()
        if state_path in seen_paths:
            raise ConfigurationError(f"duplicate tuning state input: {state_path}")
        seen_paths.add(state_path)
        try:
            job = discover_tuned_job(
            state_path,
            repository_root=repository_root,
            evaluation_root=evaluation_root,
            selection_metric=selection_metric,
            evaluation_split=evaluation_split,
            )
        except StudyIncomplete as exc:
            incomplete[state_path] = str(exc)
            continue
        previous = seen_signatures.get(job.winner_signature)
        if previous is not None:
            raise ConfigurationError(
                f"duplicate frozen winner in {previous} and {state_path}"
            )
        seen_signatures[job.winner_signature] = state_path
        evaluation_key = (job.model, job.loss, job.checkpoint_sha256)
        previous_checkpoint = seen_checkpoints.get(evaluation_key)
        if previous_checkpoint is not None:
            raise ConfigurationError(
                "multiple tuning states resolve to the same evaluation checkpoint: "
                f"{previous_checkpoint} and {state_path}"
            )
        seen_checkpoints[evaluation_key] = state_path
        jobs.append(job)
    jobs.sort(key=lambda job: (job.model, job.loss, job.seed, str(job.source_state)))
    return jobs, incomplete


class TunedEvaluationState:
    """Thread-safe, atomic state for one-shot winner tests."""

    def __init__(
        self,
        path: Path,
        *,
        selection_metric: str = "val_map_macro",
        evaluation_split: str = "test",
    ):
        if evaluation_split not in SUPPORTED_EVALUATION_SPLITS:
            raise ConfigurationError(
                f"unsupported evaluation split: {evaluation_split}"
            )
        self.path = path
        self._lock = threading.Lock()
        required_policy = expected_selection_policy(selection_metric)
        if path.exists():
            self._data = _load_json(path)
            if self._data.get("schema_version") != STATE_SCHEMA_VERSION:
                raise ConfigurationError(f"unsupported tuned-test state schema: {path}")
        else:
            self._data = {
                "schema_version": STATE_SCHEMA_VERSION,
                "evaluation_split": evaluation_split,
                "selection_policy": required_policy,
                "frozen_sources": {},
                "runs": {},
            }
        recorded_split = self._data.get("evaluation_split", "test")
        if recorded_split != evaluation_split:
            raise ConfigurationError(
                f"evaluation state belongs to split {recorded_split!r}, not "
                f"{evaluation_split!r}: {path}"
            )
        self._data["evaluation_split"] = recorded_split
        if self._data.get("selection_policy") != required_policy:
            raise ConfigurationError(
                f"tuned-test state has an invalid selection_policy: {path}"
            )
        if not isinstance(self._data.get("runs"), dict):
            raise ConfigurationError(f"tuned-test state has no runs mapping: {path}")
        self._backfill_and_validate_frozen_sources()

    @staticmethod
    def _source_key(source_state: str | Path) -> str:
        return str(Path(source_state).expanduser().resolve())

    def _backfill_and_validate_frozen_sources(self) -> None:
        """Load old state safely while preserving one winner per source state."""

        frozen_sources = self._data.setdefault("frozen_sources", {})
        if not isinstance(frozen_sources, dict):
            raise ConfigurationError(
                f"tuned-test state has no frozen_sources mapping: {self.path}"
            )

        normalized: dict[str, dict[str, Any]] = {}
        for raw_source, record in frozen_sources.items():
            if not isinstance(raw_source, str) or not isinstance(record, dict):
                raise ConfigurationError(
                    f"tuned-test state has an invalid frozen source: {self.path}"
                )
            source = self._source_key(raw_source)
            signature = record.get("winner_signature")
            source_sha256 = record.get("source_state_sha256")
            if not isinstance(signature, str) or not isinstance(source_sha256, str):
                raise ConfigurationError(
                    f"tuned-test state has incomplete frozen provenance: {source}"
                )
            existing = normalized.get(source)
            if existing is not None and (
                existing.get("winner_signature") != signature
                or existing.get("source_state_sha256") != source_sha256
            ):
                raise ConfigurationError(
                    f"tuned-test state freezes multiple winners for {source}"
                )
            normalized[source] = dict(record, source_state=source)

        # Schema-v1 state files created before frozen_sources was added can be
        # reconstructed from their durable run records. Conflicting historical
        # records fail closed instead of choosing whichever one was read last.
        for record in self._data["runs"].values():
            if not isinstance(record, dict):
                continue
            raw_source = record.get("source_state")
            signature = record.get("winner_signature")
            source_sha256 = record.get("source_state_sha256")
            if not all(
                isinstance(value, str) and value
                for value in (raw_source, signature, source_sha256)
            ):
                raise ConfigurationError(
                    f"tuned-test run lacks frozen source provenance: {self.path}"
                )
            source = self._source_key(raw_source)
            existing = normalized.get(source)
            if existing is not None and (
                existing.get("winner_signature") != signature
                or existing.get("source_state_sha256") != source_sha256
            ):
                raise ConfigurationError(
                    f"tuned-test state contains multiple winners for {source}"
                )
            if existing is None:
                normalized[source] = {
                    "source_state": source,
                    "source_state_sha256": source_sha256,
                    "winner_signature": signature,
                    "job_id": record.get("job_id"),
                    "checkpoint_sha256": record.get("checkpoint_sha256"),
                    "candidate_id": record.get("candidate_id"),
                    "frozen_at": record.get("created_at"),
                }
        self._data["frozen_sources"] = normalized

    def freeze_jobs(self, jobs: Sequence[TunedEvaluationJob]) -> None:
        """Atomically freeze exactly one state hash and winner per source path."""

        prepared: list[tuple[TunedEvaluationJob, str]] = []
        seen_sources: set[str] = set()
        for job in jobs:
            source = self._source_key(job.source_state)
            if source in seen_sources:
                raise ConfigurationError(f"duplicate frozen source state: {source}")
            seen_sources.add(source)
            current_sha256 = _sha256_file(job.source_state)
            if current_sha256 != job.source_state_sha256:
                raise ConfigurationError(
                    f"tuning state changed while freezing its winner: {source}"
                )
            prepared.append((job, source))

        with self._lock:
            frozen_sources = self._data["frozen_sources"]
            for job, source in prepared:
                existing = frozen_sources.get(source)
                if existing is None:
                    continue
                if (
                    existing.get("winner_signature") != job.winner_signature
                    or existing.get("source_state_sha256")
                    != job.source_state_sha256
                ):
                    raise ConfigurationError(
                        "tuning state is already frozen to a different winner or "
                        f"content hash: {source}"
                    )

            changed = False
            for job, source in prepared:
                if source in frozen_sources:
                    continue
                frozen_sources[source] = {
                    "source_state": source,
                    "source_state_sha256": job.source_state_sha256,
                    "winner_signature": job.winner_signature,
                    "job_id": job.job_id,
                    "checkpoint_sha256": job.checkpoint_sha256,
                    "candidate_id": job.candidate_id,
                    "frozen_at": _utc_now(),
                }
                changed = True
            if changed:
                _atomic_json(self.path, self._data)

    def _assert_frozen_locked(self, job: TunedEvaluationJob) -> None:
        source = self._source_key(job.source_state)
        frozen = self._data["frozen_sources"].get(source)
        if not isinstance(frozen, dict):
            raise ConfigurationError(
                f"winner is not frozen before evaluation: {source}"
            )
        if (
            frozen.get("winner_signature") != job.winner_signature
            or frozen.get("source_state_sha256") != job.source_state_sha256
        ):
            raise ConfigurationError(
                f"frozen winner provenance differs for tuning state: {source}"
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._data))

    def status(self, job_id: str) -> str | None:
        with self._lock:
            record = self._data["runs"].get(job_id)
            return None if record is None else record.get("status")

    def update(self, job: TunedEvaluationJob, status: str, **fields: Any) -> None:
        with self._lock:
            if job.evaluation_split != self._data["evaluation_split"]:
                raise ConfigurationError(
                    f"job split {job.evaluation_split!r} differs from state split "
                    f"{self._data['evaluation_split']!r}"
                )
            self._assert_frozen_locked(job)
            previous = self._data["runs"].get(job.job_id, {})
            old_signature = previous.get("winner_signature")
            if old_signature is not None and old_signature != job.winner_signature:
                raise ConfigurationError(f"frozen winner changed for {job.job_id}")
            record = {
                **previous,
                "job_id": job.job_id,
                "winner_signature": job.winner_signature,
                "source_state": str(job.source_state),
                "source_state_sha256": job.source_state_sha256,
                "study_name": job.study_name,
                "config_digest": job.config_digest,
                "candidate_id": job.candidate_id,
                "model": job.model,
                "loss": job.loss,
                "seed": job.seed,
                "final_budget": job.final_budget,
                "selected_rung_budget": job.selected_rung_budget,
                "validation_metric": job.validation_metric,
                "validation_score": job.validation_score,
                "selection_details": (
                    None
                    if job.selection_details is None
                    else dict(job.selection_details)
                ),
                # Compatibility with the established sweep result schema.
                "validation_map": job.validation_score,
                "parameters": dict(job.parameters),
                "evaluation_args": list(job.extra_args),
                "run_dir": str(job.run_dir),
                "manifest_path": str(job.manifest_path),
                "checkpoint": str(job.checkpoint),
                "checkpoint_sha256": job.checkpoint_sha256,
                "evaluation_split": job.evaluation_split,
                "metrics_path": str(job.metrics_path),
                "status": status,
                "created_at": previous.get("created_at", _utc_now()),
                "updated_at": _utc_now(),
                **fields,
            }
            self._data["runs"][job.job_id] = record
            _atomic_json(self.path, self._data)


def _validated_test_metrics(job: TunedEvaluationJob) -> dict[str, Any] | None:
    payload = _completed_metrics(job.metrics_path)
    if payload is None:
        return None
    if payload.get("evaluation_batch_size") != job.evaluation_batch_size:
        raise ConfigurationError(f"evaluation batch size missing or mismatched: {job.metrics_path}")
    if payload.get("mode") != "test":
        raise ConfigurationError(f"expected test metrics: {job.metrics_path}")
    recorded_split = payload.get("evaluation_split", payload.get("mode"))
    if recorded_split != job.evaluation_split:
        raise ConfigurationError(
            f"metrics split {recorded_split!r} differs from requested split "
            f"{job.evaluation_split!r}: {job.metrics_path}"
        )
    raw_checkpoint = payload.get("checkpoint")
    if not isinstance(raw_checkpoint, str) or not raw_checkpoint:
        raise ConfigurationError(
            f"test metrics have no checkpoint provenance: {job.metrics_path}"
        )
    if _resolve(raw_checkpoint) != job.checkpoint:
        raise ConfigurationError(
            f"test metrics checkpoint differs from frozen winner: {job.metrics_path}"
        )
    if _sha256_file(job.checkpoint) != job.checkpoint_sha256:
        raise ConfigurationError(
            f"frozen checkpoint content changed: {job.checkpoint}"
        )
    metrics = payload["metrics"]
    missing = [name for name in METRIC_COLUMNS if name not in metrics]
    if missing:
        raise ConfigurationError(
            f"test metrics are missing required values in {job.metrics_path}: "
            + ", ".join(missing)
        )
    invalid = [
        name
        for name in METRIC_COLUMNS
        if isinstance(metrics[name], bool)
        or not isinstance(metrics[name], (int, float))
        or not math.isfinite(float(metrics[name]))
    ]
    if invalid:
        raise ConfigurationError(
            f"test metrics contain non-finite/non-numeric values in {job.metrics_path}: "
            + ", ".join(invalid)
        )
    return payload


def pending_jobs(
    jobs: Sequence[TunedEvaluationJob],
    state: TunedEvaluationState,
    *,
    retry_failed: bool = False,
    retry_running: bool = False,
) -> list[TunedEvaluationJob]:
    pending: list[TunedEvaluationJob] = []
    for job in jobs:
        metrics = _validated_test_metrics(job)
        status = state.status(job.job_id)
        if metrics is not None:
            if status != "completed":
                state.update(
                    job,
                    "completed",
                    finished_at=metrics.get("finished_at"),
                    adopted_existing_metrics=True,
                    error=None,
                )
            continue
        if status == "completed":
            raise ConfigurationError(
                f"state says completed but metrics are missing: {job.metrics_path}"
            )
        if status == "failed" and not retry_failed:
            continue
        if status == "running" and not retry_running:
            continue
        pending.append(job)
    return pending


def pending_jobs_after_global_freeze(
    jobs: Sequence[TunedEvaluationJob],
    incomplete: Mapping[Path, str],
    state: TunedEvaluationState,
    *,
    retry_failed: bool = False,
    retry_running: bool = False,
) -> list[TunedEvaluationJob]:
    """Open the test set only after every requested tuning study is final."""

    if incomplete:
        return []
    state.freeze_jobs(jobs)
    return pending_jobs(
        jobs,
        state,
        retry_failed=retry_failed,
        retry_running=retry_running,
    )


def _run_jobs(
    jobs: Sequence[TunedEvaluationJob],
    *,
    gpus: Sequence[str],
    launcher: Path,
    repository_root: Path,
    evaluation_root: Path,
    state: TunedEvaluationState,
    state_dir: Path,
    use_wandb: bool,
    wandb_mode: str,
    process_runner: Callable[..., Any] = subprocess.run,
) -> None:
    work: queue.Queue[TunedEvaluationJob] = queue.Queue()
    for job in jobs:
        work.put(job)

    def worker(gpu: str) -> None:
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            log_path = state_dir / "logs" / f"{job.job_id}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            command = job.command(launcher, gpu)
            state.update(
                job,
                "running",
                gpu=gpu,
                command=command,
                log=str(log_path),
                started_at=_utc_now(),
                error=None,
            )
            print(f"[START gpu={gpu}] {job.job_id}", flush=True)
            return_code = 1
            error: str | None = None
            try:
                environment = job.environment(
                    use_wandb=use_wandb, wandb_mode=wandb_mode
                )
                environment["CXR_EVAL_OUTPUT_ROOT"] = str(evaluation_root)
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\n[{_utc_now()}] {shlex.join(command)}\n")
                    log.flush()
                    completed = process_runner(
                        command,
                        cwd=repository_root,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                return_code = int(completed.returncode)
                if return_code != 0:
                    error = f"evaluation launcher exited with code {return_code}"
                elif _validated_test_metrics(job) is None:
                    error = "launcher succeeded without a completed test_metrics.json"
            except Exception as exc:  # Every worker failure must be durable.
                error = f"{type(exc).__name__}: {exc}"

            if error is None:
                state.update(
                    job,
                    "completed",
                    gpu=gpu,
                    return_code=return_code,
                    finished_at=_utc_now(),
                    wandb_url=_wandb_url(log_path),
                    error=None,
                )
                print(f"[COMPLETED gpu={gpu}] {job.job_id}", flush=True)
            else:
                state.update(
                    job,
                    "failed",
                    gpu=gpu,
                    return_code=return_code,
                    failed_at=_utc_now(),
                    error=error,
                )
                print(f"[FAILED gpu={gpu}] {job.job_id}: {error}", flush=True)
            write_result_tables(state.snapshot(), state_dir)
            work.task_done()

    workers = [
        threading.Thread(target=worker, args=(gpu,), daemon=False)
        for gpu in gpus[: min(len(gpus), len(jobs))]
    ]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()


def _format_number(value: Any) -> str:
    return f"{value:.5f}" if isinstance(value, (int, float)) else ""


def _mean_and_sample_sd(values: Sequence[Any]) -> tuple[float | None, float | None]:
    numeric = [
        float(value)
        for value in values
        if not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    ]
    if not numeric:
        return None, None
    mean = statistics.fmean(numeric)
    return mean, statistics.stdev(numeric) if len(numeric) > 1 else None


def _write_seed_aggregate_tables(
    rows: Sequence[Mapping[str, Any]],
    state_dir: Path,
    *,
    evaluation_split: str,
) -> None:
    """Write model/loss mean and sample SD across completed random seeds."""

    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row.get("model") or ""), str(row.get("loss") or ""),
               str(row.get("evaluation_group_profile") or "legacy_8_10_8"))
        grouped.setdefault(key, []).append(row)
    metric_names = (
        "validation_map",
        "validation_tail_map",
        "validation_head_map",
        "validation_head_violation",
        *METRIC_COLUMNS,
    )
    aggregate_rows: list[dict[str, Any]] = []
    for (model, loss, group_profile), group in sorted(grouped.items()):
        completed = [row for row in group if row.get("status") == "completed"]
        seeds = sorted(
            int(row["seed"])
            for row in group
            if isinstance(row.get("seed"), int)
            and not isinstance(row.get("seed"), bool)
        )
        record: dict[str, Any] = {
            "model": model,
            "loss": loss,
            "evaluation_group_profile": group_profile,
            "n_fits": len(group),
            "n_completed": len(completed),
            "seeds": ",".join(str(seed) for seed in seeds),
            "head_constraint_met_n": sum(
                row.get("head_constraint_status") == "met" for row in completed
            ),
            "head_constraint_not_met_n": sum(
                row.get("head_constraint_status") == "not_met" for row in completed
            ),
        }
        for name in metric_names:
            mean, sample_sd = _mean_and_sample_sd(
                [row.get(name) for row in completed]
            )
            record[f"{name}_mean"] = mean
            record[f"{name}_sd"] = sample_sd
        aggregate_rows.append(record)

    fieldnames = [
        "model",
        "loss",
        "evaluation_group_profile",
        "n_fits",
        "n_completed",
        "seeds",
        "head_constraint_met_n",
        "head_constraint_not_met_n",
        *(
            field
            for name in metric_names
            for field in (f"{name}_mean", f"{name}_sd")
        ),
    ]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(aggregate_rows)
    _atomic_text(state_dir / "results_aggregate.csv", stream.getvalue())

    headers = (
        "Model",
        "Loss",
        "Evaluation groups",
        "Seeds",
        "Completed",
        "Head constraint",
        "Val tail mAP",
        "Val head mAP",
        f"{evaluation_split.title()} mAP",
        f"{evaluation_split.title()} mAUROC",
        f"{evaluation_split.title()} head mAP",
        f"{evaluation_split.title()} tail mAP",
    )

    def mean_sd(record: Mapping[str, Any], name: str) -> str:
        mean = record.get(f"{name}_mean")
        sample_sd = record.get(f"{name}_sd")
        if not isinstance(mean, (int, float)):
            return ""
        if not isinstance(sample_sd, (int, float)):
            return f"{mean:.5f}"
        return f"{mean:.5f} ± {sample_sd:.5f}"

    markdown = [
        "Mean ± sample SD across completed random-seed fits, separated by evaluation group profile. Partial operational summaries are not a complete three-seed paper matrix.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for record in aggregate_rows:
        markdown.append(
            "| "
            + " | ".join(
                (
                    str(record["model"]),
                    str(record["loss"]),
                    str(record["evaluation_group_profile"]),
                    str(record["seeds"]),
                    f"{record['n_completed']}/{record['n_fits']}",
                    (
                        f"{record['head_constraint_met_n']} met / "
                        f"{record['head_constraint_not_met_n']} not met"
                    ),
                    mean_sd(record, "validation_tail_map"),
                    mean_sd(record, "validation_head_map"),
                    mean_sd(record, "test_map_macro"),
                    mean_sd(record, "test_mauroc_macro"),
                    mean_sd(record, "test_head_map"),
                    mean_sd(record, "test_tail_map"),
                )
            )
            + " |"
        )
    _atomic_text(state_dir / "results_aggregate.md", "\n".join(markdown) + "\n")


def write_result_tables(state: Mapping[str, Any], state_dir: Path) -> None:
    """Atomically write aggregate tables with the established metric columns."""

    evaluation_split = str(state.get("evaluation_split", "test"))
    rows: list[dict[str, Any]] = []
    for record in state.get("runs", {}).values():
        if not isinstance(record, dict):
            continue
        metrics_payload = None
        metrics_path = Path(str(record.get("metrics_path", "")))
        if record.get("status") == "completed" and metrics_path.is_file():
            metrics_payload = _completed_metrics(metrics_path)
        metrics = {} if metrics_payload is None else metrics_payload["metrics"]
        details = record.get("selection_details")
        details = details if isinstance(details, dict) else {}
        feasible = details.get("feasible")
        rows.append(
            {
                "evaluation_split": evaluation_split,
                "evaluation_group_profile": (
                    metrics_payload.get("evaluation_group_profile", "legacy_8_10_8")
                    if metrics_payload is not None else "pending"
                ),
                "model": record.get("model"),
                "loss": record.get("loss"),
                "seed": record.get("seed"),
                "status": record.get("status"),
                "validation_map": record.get("validation_map"),
                "validation_metric": record.get("validation_metric"),
                "validation_tail_map": details.get("objective_value"),
                "validation_head_map": details.get("constraint_value"),
                "validation_head_floor": details.get("head_floor"),
                "validation_head_violation": details.get("head_violation"),
                "head_constraint_status": (
                    "met" if feasible is True else (
                        "not_met" if feasible is False else "not_applicable"
                    )
                ),
                **{name: metrics.get(name) for name in METRIC_COLUMNS},
                "study_name": record.get("study_name"),
                "candidate_id": record.get("candidate_id"),
                "final_budget": record.get("final_budget"),
                "selected_rung_budget": record.get("selected_rung_budget"),
                "parameters": json.dumps(
                    record.get("parameters", {}), sort_keys=True, separators=(",", ":")
                ),
                "source_state": record.get("source_state"),
                "checkpoint_sha256": record.get("checkpoint_sha256"),
                "checkpoint": record.get("checkpoint"),
                "metrics_path": record.get("metrics_path"),
                "wandb_url": record.get("wandb_url"),
                "error": record.get("error"),
            }
        )
    rows.sort(
        key=lambda row: (
            str(row["model"]),
            str(row["loss"]),
            int(row["seed"] or 0),
            str(row["study_name"]),
        )
    )

    fieldnames = [
        "evaluation_split",
        "evaluation_group_profile",
        "model",
        "loss",
        "seed",
        "status",
        "validation_map",
        "validation_metric",
        "validation_tail_map",
        "validation_head_map",
        "validation_head_floor",
        "validation_head_violation",
        "head_constraint_status",
        *METRIC_COLUMNS,
        "study_name",
        "candidate_id",
        "final_budget",
        "selected_rung_budget",
        "parameters",
        "source_state",
        "checkpoint_sha256",
        "checkpoint",
        "metrics_path",
        "wandb_url",
        "error",
    ]
    csv_stream = io.StringIO(newline="")
    writer = csv.DictWriter(csv_stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(state_dir / "results.csv", csv_stream.getvalue())

    headers = (
        "Evaluation split",
        "Model",
        "Loss",
        "Seed",
        "Status",
        "Val mAP",
        "Val tail mAP",
        "Val head mAP",
        "Head constraint",
        f"{evaluation_split.title()} mAP",
        f"{evaluation_split.title()} mAUROC",
        "F1@0.5",
        "F1 val-opt",
        "Head mAP",
        "Medium mAP",
        "Tail mAP",
        "Candidate",
        "Best rung",
        "W&B",
    )
    markdown = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        url = row.get("wandb_url")
        markdown.append(
            "| "
            + " | ".join(
                (
                    str(row.get("evaluation_split") or ""),
                    str(row.get("model") or ""),
                    str(row.get("loss") or ""),
                    str(row.get("seed") or ""),
                    str(row.get("status") or ""),
                    _format_number(row.get("validation_map")),
                    _format_number(row.get("validation_tail_map")),
                    _format_number(row.get("validation_head_map")),
                    str(row.get("head_constraint_status") or ""),
                    _format_number(row.get("test_map_macro")),
                    _format_number(row.get("test_mauroc_macro")),
                    _format_number(row.get("test_f1_macro_0p5")),
                    _format_number(row.get("test_f1_macro_valopt")),
                    _format_number(row.get("test_head_map")),
                    _format_number(row.get("test_medium_map")),
                    _format_number(row.get("test_tail_map")),
                    str(row.get("candidate_id") or ""),
                    str(row.get("selected_rung_budget") or ""),
                    f"[run]({url})" if url else "",
                )
            )
            + " |"
        )
    _atomic_text(state_dir / "results.md", "\n".join(markdown) + "\n")
    _write_seed_aggregate_tables(
        rows,
        state_dir,
        evaluation_split=evaluation_split,
    )


def _evaluations_terminal(
    jobs: Sequence[TunedEvaluationJob], state: TunedEvaluationState
) -> bool:
    return all(state.status(job.job_id) in TERMINAL_EVALUATION_STATUSES for job in jobs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tuning_states",
        metavar="TUNING_STATE",
        nargs="+",
        type=Path,
        help="one or more scripts/tune.py state JSON files",
    )
    parser.add_argument("--gpus", required=True, help="comma-separated evaluation GPUs")
    parser.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    parser.add_argument("--evaluation-root", default=str(DEFAULT_EVALUATION_ROOT))
    parser.add_argument(
        "--evaluation-split",
        default="test",
        choices=sorted(SUPPORTED_EVALUATION_SPLITS),
        help="frozen dataset split to evaluate with the test metric loop",
    )
    parser.add_argument(
        "--selection-metric",
        default="val_map_macro",
        choices=sorted(SUPPORTED_SELECTION_METRICS),
        help="validation-only metric already frozen by every input tuning state",
    )
    parser.add_argument(
        "--require-tail-factorial-seeds",
        help=(
            "comma-separated seeds requiring the exact Basic/COMIC x BCE/APL/RAL "
            "factorial before any test is opened"
        ),
    )
    parser.add_argument("--launcher", default=str(DEFAULT_LAUNCHER))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument(
        "--retry-running",
        action="store_true",
        help="retry durable running records only after confirming the old process died",
    )
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-mode", default="online", choices=("online", "offline"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        gpus = parse_gpus(arguments.gpus)
        state_paths = [_resolve(path) for path in arguments.tuning_states]
        required_tail_seeds = parse_required_tail_seeds(
            arguments.require_tail_factorial_seeds
        )
        if required_tail_seeds is not None:
            if arguments.selection_metric != "val_tail_head_constrained":
                raise ConfigurationError(
                    "tail factorial gating requires val_tail_head_constrained"
                )
            expected_count = len(TAIL_FINAL_PAIRS) * len(required_tail_seeds)
            if len(state_paths) != expected_count:
                raise ConfigurationError(
                    f"tail factorial gate requires {expected_count} state paths; "
                    f"got {len(state_paths)}"
                )
        state_dir = _resolve(arguments.state_dir)
        if legacy_evaluation_disabled(state_dir):
            print(f"[DISABLED] superseded overnight evaluation queue: {state_dir}", flush=True)
            return 0
        evaluation_root = _resolve(arguments.evaluation_root)
        launcher = _resolve(arguments.launcher)
        if not launcher.is_file():
            raise ConfigurationError(f"evaluation launcher does not exist: {launcher}")
        if arguments.poll_seconds <= 0:
            raise ConfigurationError("--poll-seconds must be positive")

        if arguments.dry_run:
            jobs, incomplete = discover_tuned_jobs(
                state_paths,
                evaluation_root=evaluation_root,
                selection_metric=arguments.selection_metric,
                evaluation_split=arguments.evaluation_split,
            )
            if required_tail_seeds is not None and not incomplete:
                validate_tail_factorial(jobs, required_tail_seeds)
            print(
                f"[DRY-RUN] frozen winners={len(jobs)} "
                f"incomplete studies={len(incomplete)}"
            )
            for index, job in enumerate(jobs):
                gpu = gpus[index % len(gpus)]
                print(
                    f"[DRY-RUN gpu={gpu}] {job.job_id}: "
                    f"{shlex.join(job.command(launcher, gpu))}"
                )
            for path, reason in incomplete.items():
                print(f"[WAITING] {path}: {reason}")
            return 3 if incomplete and not arguments.watch else 0

        state_dir.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(state_dir / ".runner.lock"):
            state = TunedEvaluationState(
                state_dir / "state.json",
                selection_metric=arguments.selection_metric,
                evaluation_split=arguments.evaluation_split,
            )
            retry_failed = arguments.retry_failed
            retry_running = arguments.retry_running
            while True:
                jobs, incomplete = discover_tuned_jobs(
                    state_paths,
                    evaluation_root=evaluation_root,
                    selection_metric=arguments.selection_metric,
                    evaluation_split=arguments.evaluation_split,
                )
                if required_tail_seeds is not None and not incomplete:
                    validate_tail_factorial(jobs, required_tail_seeds)
                pending = pending_jobs_after_global_freeze(
                    jobs,
                    incomplete,
                    state,
                    retry_failed=retry_failed,
                    retry_running=retry_running,
                )
                write_result_tables(state.snapshot(), state_dir)
                if pending:
                    _run_jobs(
                        pending,
                        gpus=gpus,
                        launcher=launcher,
                        repository_root=REPOSITORY_ROOT,
                        evaluation_root=evaluation_root,
                        state=state,
                        state_dir=state_dir,
                        use_wandb=arguments.wandb,
                        wandb_mode=arguments.wandb_mode,
                    )
                    # Retry flags apply once per invocation, never as a hot loop.
                    retry_failed = False
                    retry_running = False

                evaluations_terminal = _evaluations_terminal(jobs, state)
                terminal = not incomplete and evaluations_terminal
                if not arguments.watch or terminal:
                    if incomplete:
                        for path, reason in incomplete.items():
                            print(f"[WAITING] {path}: {reason}", file=sys.stderr)
                        return 3
                    if not evaluations_terminal:
                        print(
                            "[WAITING] durable evaluation records are still running; "
                            "use --retry-running only after confirming the old process died",
                            file=sys.stderr,
                        )
                        return 3
                    failed = any(state.status(job.job_id) == "failed" for job in jobs)
                    return 1 if failed else 0
                print(
                    f"[WATCH] winners={len(jobs)}/{len(state_paths)} "
                    f"waiting={len(incomplete)}; polling in {arguments.poll_seconds:g}s",
                    flush=True,
                )
                time.sleep(arguments.poll_seconds)
    except (ConfigurationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
