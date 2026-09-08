#!/usr/bin/env python3
"""Run the fresh 98-arm, single-rung all-loss HPO v5 campaign.

Every maintained model/loss pair gets an independent explicit-grid study.  A
pair's constructor-default center is the first row and its compact variants
follow it, so all 98 arms are trained under the same batch-20, validation-only
early-stopping protocol.  There is one e20 safety-cap rung: no arm is promoted
and no result from an older campaign is imported or replayed.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Mapping, Sequence

import yaml

try:  # Support module import and direct script execution.
    from scripts.run_matrix import (
        ConfigurationError,
        REPOSITORY_ROOT,
        SUPPORTED_LOSSES,
        SUPPORTED_MODELS,
        _utc_now,
        exclusive_file_lock,
        parse_gpus,
        training_source_fingerprint,
    )
    from scripts.tune import generate_candidates
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from run_matrix import (  # type: ignore
        ConfigurationError,
        REPOSITORY_ROOT,
        SUPPORTED_LOSSES,
        SUPPORTED_MODELS,
        _utc_now,
        exclusive_file_lock,
        parse_gpus,
        training_source_fingerprint,
    )
    from tune import generate_candidates  # type: ignore


CAMPAIGN_NAME = "cxrlt-all-loss-grid-v5"
CAMPAIGN_DEADLINE_KST = "2026-09-20T23:59:59+09:00"
CAMPAIGN_SEED = 42
DEFAULT_PLAN = REPOSITORY_ROOT / "tuning" / "all_loss_hpo_plan_v5.yaml"
DEFAULT_OUTPUT_ROOT = (
    REPOSITORY_ROOT
    / "save"
    / "orchestration"
    / "tuning"
    / "all-loss-grid-v5"
)
DEFAULT_GPUS = "4,5,6,7"
GENERATED_STATE_DIR = "save/orchestration/tuning/all-loss-grid-v5"
EXPECTED_METRIC = {"name": "val_map_macro", "mode": "max"}
EXPECTED_HALVING = {"budgets": [20], "reduction_factor": 3}
EXPECTED_EARLY_STOPPING = {
    "enabled": True,
    "patience": 5,
    "min_delta": 1.0e-4,
    "check_finite": True,
    "reset_on_promotion": False,
}
EXPECTED_FIXED_PARAMETERS = {
    "data.dataloader_init_args.batch_size": 20,
    "trainer.accumulate_grad_batches": 1,
    "model.total_steps": 238020,
    "model.lr": 3.0e-5,
    "model.weight_decay": 1.0e-4,
    "model.warmup_ratio": 0.03,
}
EXPECTED_COMIC_PARAMETERS = {
    "model.lambda_m": 1.0,
    "model.lambda_b": 1.0,
    "model.htb_gamma": 2.0,
}
EXPECTED_VARIANT_COUNTS = {
    "bce": 4,
    "hill": 4,
    "focal": 2,
    "asl": 4,
    "apl": 4,
    "ral": 4,
    "mfm": 4,
    "cb": 2,
    "db": 4,
    "pgl": 4,
    "dr": 2,
}
EXPECTED_PAIR_COUNT = len(SUPPORTED_MODELS) * len(SUPPORTED_LOSSES)
EXPECTED_DEFAULT_COUNT = EXPECTED_PAIR_COUNT
EXPECTED_VARIANT_COUNT = len(SUPPORTED_MODELS) * sum(
    EXPECTED_VARIANT_COUNTS.values()
)
EXPECTED_ARM_COUNT = EXPECTED_DEFAULT_COUNT + EXPECTED_VARIANT_COUNT
COMPUTE_PARAMETER_NAMES = {
    "data.dataloader_init_args.batch_size",
    "trainer.accumulate_grad_batches",
    "model.total_steps",
}
COMMON_OPTIMIZER_NAMES = {
    "model.lr",
    "model.weight_decay",
    "model.warmup_ratio",
}
SAFE_STUDY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclasses.dataclass(frozen=True)
class HpoJob:
    """One fresh, resumable explicit-grid study for a model/loss pair."""

    model: str
    loss: str
    seed: int
    candidate_count: int
    candidate_ids: tuple[str, ...]
    default_candidate_id: str
    config_path: Path
    config_digest: str
    source_fingerprint: str
    tuner_sha256: str
    config_text: str
    state_path: Path
    log_path: Path

    @property
    def key(self) -> str:
        return (
            f"{self.model}__{self.loss}__s{self.seed}__"
            f"cfg{self.config_digest[:12]}__src{self.source_fingerprint[:12]}__"
            f"tun{self.tuner_sha256[:12]}"
        )

    @property
    def study_name(self) -> str:
        return f"{CAMPAIGN_NAME}-{self.model}-{self.loss}"

    @property
    def expected_state_identity(self) -> dict[str, Any]:
        return {
            "study_name": self.study_name,
            "config_digest": self.config_digest,
            "model": self.model,
            "loss": self.loss,
            "training_seed": self.seed,
            "candidate_count": self.candidate_count,
            "training_source_fingerprint": self.source_fingerprint,
            "early_stopping": EXPECTED_EARLY_STOPPING,
            "tuner_sha256": self.tuner_sha256,
            "strategy": "grid",
        }

    def command(self, *, python: Path, tuner: Path, gpu: str) -> list[str]:
        return [
            str(python),
            str(tuner),
            "--config",
            str(self.config_path),
            "--model",
            self.model,
            "--loss",
            self.loss,
            "--gpus",
            gpu,
            "--seed",
            str(self.seed),
            "--state",
            str(self.state_path),
            "--retry-running",
        ]


@dataclasses.dataclass(frozen=True)
class StateStatus:
    name: str
    detail: str = ""
    best_score: float | None = None
    selected_arm: str | None = None


def _repository_path(path: Path, repository_root: Path = REPOSITORY_ROOT) -> Path:
    return path if path.is_absolute() else repository_root / path


def _mapping_digest(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _is_scalar(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, str)):
        return not isinstance(value, str) or "\x00" not in value
    return isinstance(value, float) and math.isfinite(value)


def _validate_parameter_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{field} must be a mapping")
    for name, parameter_value in value.items():
        if not isinstance(name, str) or not name:
            raise ConfigurationError(f"{field} has an invalid parameter name")
        if not _is_scalar(parameter_value):
            raise ConfigurationError(f"{field}.{name} must be a finite scalar")
    return dict(value)


def _loss_spec(plan: Mapping[str, Any], loss: str) -> dict[str, Any]:
    raw = plan["losses"][loss]
    allowed = {"default", "fixed", "variants"}
    if (
        not isinstance(raw, dict)
        or set(raw) - allowed
        or not {"default", "variants"} <= set(raw)
    ):
        raise ConfigurationError(
            f"plan.losses.{loss} must contain default, variants, and optional fixed"
        )
    default = _validate_parameter_mapping(
        raw["default"], f"plan.losses.{loss}.default"
    )
    fixed = _validate_parameter_mapping(
        raw.get("fixed", {}), f"plan.losses.{loss}.fixed"
    )
    variants = raw["variants"]
    expected_count = EXPECTED_VARIANT_COUNTS[loss]
    if not isinstance(variants, list) or len(variants) != expected_count:
        raise ConfigurationError(
            f"plan.losses.{loss}.variants must contain exactly "
            f"{expected_count} rows"
        )
    rows = [
        _validate_parameter_mapping(row, f"plan.losses.{loss}.variants[{index}]")
        for index, row in enumerate(variants)
    ]
    if not default or any(not row for row in rows):
        raise ConfigurationError(
            f"plan.losses.{loss} default and variants cannot be empty"
        )
    candidate_names = set(rows[0])
    if any(set(row) != candidate_names for row in rows[1:]):
        raise ConfigurationError(
            f"plan.losses.{loss} variant rows must use identical parameter keys"
        )
    if not candidate_names <= set(default):
        raise ConfigurationError(
            f"plan.losses.{loss} variants must be axes declared by default"
        )
    if candidate_names & set(fixed):
        raise ConfigurationError(
            f"plan.losses.{loss} fixed and variant parameters overlap"
        )
    extra_defaults = set(default) - candidate_names
    if extra_defaults - set(fixed) or any(
        default[name] != fixed[name] for name in extra_defaults
    ):
        raise ConfigurationError(
            f"plan.losses.{loss} non-axis defaults must match fixed parameters"
        )
    all_loss_names = set(default) | set(fixed)
    if all_loss_names & COMPUTE_PARAMETER_NAMES:
        raise ConfigurationError(
            f"plan.losses.{loss} cannot change campaign compute parameters"
        )
    common_changes = all_loss_names & COMMON_OPTIMIZER_NAMES
    allowed_common = {"model.lr", "model.weight_decay"} if loss == "bce" else set()
    if common_changes - allowed_common:
        raise ConfigurationError(
            f"plan.losses.{loss} cannot change common optimizer defaults"
        )
    invalid_loss_names = {
        name
        for name in all_loss_names - allowed_common
        if not name.startswith("model.loss_kwargs.")
    }
    if invalid_loss_names:
        raise ConfigurationError(
            f"plan.losses.{loss} has non-loss parameters: "
            f"{sorted(invalid_loss_names)}"
        )
    center = {name: default[name] for name in rows[0]}
    all_rows = [center, *rows]
    identities = {
        json.dumps(row, sort_keys=True, separators=(",", ":")) for row in all_rows
    }
    if len(identities) != len(all_rows):
        raise ConfigurationError(
            f"plan.losses.{loss} default/variant rows must be distinct"
        )
    return {
        "default": default,
        "fixed": fixed,
        "variants": rows,
        "candidate_rows": all_rows,
    }


def load_plan(path: Path) -> dict[str, Any]:
    """Load and lock the v5 protocol; no historical baseline is accepted."""

    try:
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"cannot read all-loss HPO plan {path}: {exc}") from exc
    required = {
        "schema_version",
        "campaign",
        "successive_halving",
        "early_stopping",
        "fixed_parameters",
        "comic_s_fixed_parameters",
        "losses",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ConfigurationError(
            "all-loss HPO v5 plan fields must be exactly: "
            + ", ".join(sorted(required))
        )
    if raw["schema_version"] != 1:
        raise ConfigurationError("all-loss HPO v5 plan schema_version must be 1")
    campaign = raw["campaign"]
    if (
        not isinstance(campaign, dict)
        or set(campaign) != {"name", "deadline_kst", "seed", "metric"}
        or campaign.get("name") != CAMPAIGN_NAME
        or not SAFE_STUDY_RE.fullmatch(str(campaign.get("name", "")))
        or campaign.get("deadline_kst") != CAMPAIGN_DEADLINE_KST
        or campaign.get("seed") != CAMPAIGN_SEED
        or campaign.get("metric") != EXPECTED_METRIC
    ):
        raise ConfigurationError("plan.campaign differs from the locked v5 campaign")
    if raw["successive_halving"] != EXPECTED_HALVING:
        raise ConfigurationError(
            f"plan.successive_halving must be {EXPECTED_HALVING}; "
            "v5 has one safety-cap rung and no promotion"
        )
    if raw["early_stopping"] != EXPECTED_EARLY_STOPPING:
        raise ConfigurationError(
            f"plan.early_stopping must be {EXPECTED_EARLY_STOPPING}"
        )
    if raw["fixed_parameters"] != EXPECTED_FIXED_PARAMETERS:
        raise ConfigurationError(
            "plan.fixed_parameters differs from the locked batch20/GA1 schedule"
        )
    if raw["comic_s_fixed_parameters"] != EXPECTED_COMIC_PARAMETERS:
        raise ConfigurationError(
            "plan.comic_s_fixed_parameters differs from the COMIC-S contract"
        )
    if not isinstance(raw["losses"], dict) or set(raw["losses"]) != set(
        SUPPORTED_LOSSES
    ):
        raise ConfigurationError("plan.losses must define every supported loss once")
    for loss in SUPPORTED_LOSSES:
        _loss_spec(raw, loss)
    return raw


def _choice_values(rows: Sequence[Mapping[str, Any]], name: str) -> list[Any]:
    values: list[Any] = []
    seen: set[str] = set()
    for row in rows:
        value = row[name]
        identity = json.dumps(value, sort_keys=True, separators=(",", ":"))
        if identity not in seen:
            values.append(value)
            seen.add(identity)
    return values


def _pair_config(plan: Mapping[str, Any], model: str, loss: str) -> dict[str, Any]:
    spec = _loss_spec(plan, loss)
    rows = spec["candidate_rows"]
    candidate_names = set(rows[0])
    fixed = dict(plan["fixed_parameters"])
    if model == "comic-s":
        fixed.update(plan["comic_s_fixed_parameters"])
    fixed.update(spec["fixed"])
    for name in candidate_names:
        fixed.pop(name, None)
    parameters = {
        name: {
            "type": "choice",
            "values": _choice_values(rows, name),
            "when": {"model": model, "loss": loss},
        }
        for name in sorted(candidate_names)
    }
    config: dict[str, Any] = {
        "schema_version": 1,
        "study": {
            "name": f"{CAMPAIGN_NAME}-{model}-{loss}",
            "strategy": "grid",
            "max_grid_size": len(rows),
            "state_dir": GENERATED_STATE_DIR,
        },
        "metric": dict(plan["campaign"]["metric"]),
        "successive_halving": {
            "budgets": list(plan["successive_halving"]["budgets"]),
            "reduction_factor": plan["successive_halving"]["reduction_factor"],
        },
        "early_stopping": dict(plan["early_stopping"]),
        "fixed_parameters": fixed,
        "parameters": parameters,
        # Order is protocol-significant: the fresh default center is row zero.
        "grid_candidates": [dict(row) for row in rows],
    }
    candidates = generate_candidates(config, model, loss)
    if len(candidates) != len(rows):
        raise ConfigurationError(
            f"generated config changed the candidate count for {model}/{loss}"
        )
    return config


def build_jobs(
    plan: Mapping[str, Any],
    output_root: Path,
    *,
    source_fingerprint: str | None = None,
    tuner_sha256: str | None = None,
) -> list[HpoJob]:
    """Build 22 isolated studies containing all 98 fresh candidate arms."""

    seed = int(plan["campaign"]["seed"])
    source_fingerprint = source_fingerprint or training_source_fingerprint()
    tuner_path = REPOSITORY_ROOT / "scripts" / "tune.py"
    if tuner_sha256 is None:
        try:
            tuner_sha256 = hashlib.sha256(tuner_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ConfigurationError(
                f"cannot fingerprint tuner {tuner_path}: {exc}"
            ) from exc
    jobs: list[HpoJob] = []
    for loss in SUPPORTED_LOSSES:
        for model in SUPPORTED_MODELS:
            config = _pair_config(plan, model, loss)
            candidates = generate_candidates(config, model, loss)
            digest = _mapping_digest(config)
            config_stem = f"{model}__{loss}__cfg{digest[:12]}"
            run_stem = (
                f"{model}__{loss}__s{seed}__cfg{digest[:12]}__"
                f"src{source_fingerprint[:12]}__tun{tuner_sha256[:12]}"
            )
            jobs.append(
                HpoJob(
                    model=model,
                    loss=loss,
                    seed=seed,
                    candidate_count=len(candidates),
                    candidate_ids=tuple(item.candidate_id for item in candidates),
                    default_candidate_id=candidates[0].candidate_id,
                    config_path=output_root / "configs" / f"{config_stem}.yaml",
                    config_digest=digest,
                    source_fingerprint=source_fingerprint,
                    tuner_sha256=tuner_sha256,
                    config_text=yaml.safe_dump(config, sort_keys=False),
                    state_path=output_root / "states" / f"{run_stem}.json",
                    log_path=output_root / "logs" / f"{run_stem}.log",
                )
            )
    if len(jobs) != EXPECTED_PAIR_COUNT:
        raise ConfigurationError("all-loss HPO v5 matrix has an unexpected size")
    if sum(job.candidate_count for job in jobs) != EXPECTED_ARM_COUNT:
        raise ConfigurationError("all-loss HPO v5 must contain exactly 98 fresh arms")
    for attribute in ("key", "config_path", "state_path", "log_path"):
        values = [getattr(job, attribute) for job in jobs]
        if len(values) != len(set(values)):
            raise ConfigurationError(f"all-loss HPO v5 {attribute} values are not unique")
    return jobs


def _atomic_text_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def materialize_configs(jobs: Sequence[HpoJob]) -> None:
    """Write immutable generated configs only for a real locked invocation."""

    for job in jobs:
        if job.config_path.is_file():
            try:
                existing = yaml.safe_load(job.config_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as exc:
                raise ConfigurationError(
                    f"cannot read generated config {job.config_path}: {exc}"
                ) from exc
            if (
                not isinstance(existing, dict)
                or _mapping_digest(existing) != job.config_digest
            ):
                raise ConfigurationError(
                    f"generated config path has different content: {job.config_path}"
                )
            continue
        _atomic_text_write(job.config_path, job.config_text)


def _trial_status_counts(payload: Mapping[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    rungs = payload.get("rungs")
    if not isinstance(rungs, Mapping):
        return counts
    for rung in rungs.values():
        if not isinstance(rung, Mapping):
            continue
        trials = rung.get("trials")
        if not isinstance(trials, Mapping):
            continue
        for record in trials.values():
            if not isinstance(record, Mapping):
                continue
            status = str(record.get("status", "unknown"))
            counts[status] = counts.get(status, 0) + 1
    return counts


def read_state_status(job: HpoJob) -> StateStatus:
    """Read only v5 state; older campaign identities cannot be adopted."""

    if not job.state_path.is_file():
        return StateStatus("not_started")
    try:
        with job.state_path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return StateStatus("invalid", f"{type(exc).__name__}: {exc}")
    if not isinstance(payload, Mapping):
        return StateStatus("invalid", "state root is not a mapping")
    if payload.get("schema_version") != 1:
        return StateStatus("invalid", "state schema_version differs")
    identity = payload.get("identity")
    if not isinstance(identity, Mapping) or dict(identity) != job.expected_state_identity:
        return StateStatus("invalid", "state identity differs from this v5 job")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or [
        row.get("candidate_id") if isinstance(row, Mapping) else None
        for row in candidates
    ] != list(job.candidate_ids):
        return StateStatus("invalid", "state candidate set differs from this v5 job")
    rungs = payload.get("rungs")
    if not isinstance(rungs, Mapping) or set(rungs) != {"20"}:
        return StateStatus("invalid", "state must contain only the e20 rung")
    rung = rungs["20"]
    if (
        not isinstance(rung, Mapping)
        or rung.get("budget") != 20
        or rung.get("candidate_ids") != list(job.candidate_ids)
        or not isinstance(rung.get("trials"), Mapping)
    ):
        return StateStatus("invalid", "e20 rung membership differs")
    counts = _trial_status_counts(payload)
    detail = " ".join(f"{name}={counts[name]}" for name in sorted(counts))
    best = payload.get("best")
    if isinstance(best, Mapping):
        candidate_id = best.get("candidate_id")
        score = best.get("metric")
        if (
            candidate_id not in job.candidate_ids
            or best.get("budget") != 20
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
            or counts != {"completed": job.candidate_count}
        ):
            return StateStatus("invalid", "completed state is internally inconsistent")
        score = float(score)
        selected_arm = (
            "default" if candidate_id == job.default_candidate_id else "variant"
        )
        detail = (
            f"{detail} best={score:.8f} selected={selected_arm} "
            f"candidate={candidate_id}"
        ).strip()
        return StateStatus(
            "completed", detail, best_score=score, selected_arm=selected_arm
        )
    if best is not None:
        return StateStatus("invalid", "state best must be null or a mapping")
    if counts.get("failed"):
        return StateStatus("failed", detail)
    if counts.get("awaiting_metric"):
        return StateStatus("awaiting_metric", detail)
    if counts.get("running"):
        return StateStatus("running", detail)
    if counts.get("completed"):
        return StateStatus("in_progress", detail)
    return StateStatus("pending", detail)


def print_status(jobs: Sequence[HpoJob]) -> None:
    statuses = [(job, read_state_status(job)) for job in jobs]
    counts: dict[str, int] = {}
    for _, status in statuses:
        counts[status.name] = counts.get(status.name, 0) + 1
    print(
        f"campaign={CAMPAIGN_NAME} planned_studies={len(jobs)} "
        f"fresh_arms={sum(job.candidate_count for job in jobs)} "
        f"default_centers={len(jobs)} "
        f"variants={sum(job.candidate_count - 1 for job in jobs)} "
        "budget=e20 early_stopping=patience5"
    )
    print(" ".join(f"{name}={counts[name]}" for name in sorted(counts)))
    for job, status in statuses:
        detail = f" ({status.detail})" if status.detail else ""
        print(
            f"{status.name:>15}  {job.model}/{job.loss} "
            f"fresh_arms={job.candidate_count} default={job.default_candidate_id}{detail}"
        )


def _summary(
    jobs: Sequence[HpoJob],
    *,
    pending: int,
    label: str,
    label_count: int,
    failures: int | None = None,
) -> str:
    fields = [
        "[SUMMARY]",
        f"campaign={CAMPAIGN_NAME}",
        f"studies={len(jobs)}",
        f"fresh_arms={sum(job.candidate_count for job in jobs)}",
        f"default_centers={len(jobs)}",
        f"variants={sum(job.candidate_count - 1 for job in jobs)}",
        f"pending_studies={pending}",
        f"skipped_completed={len(jobs) - pending}",
        f"{label}={label_count}",
    ]
    if failures is not None:
        fields.append(f"failed={failures}")
    return " ".join(fields)


def execute_jobs(
    jobs: Sequence[HpoJob],
    *,
    gpus: Sequence[str],
    python: Path,
    tuner: Path,
    repository_root: Path = REPOSITORY_ROOT,
    dry_run: bool = False,
    process_runner: Callable[..., Any] = subprocess.run,
) -> int:
    """Run one pair study per GPU, forcing online W&B in real executions."""

    if not gpus:
        raise ConfigurationError("at least one GPU worker is required")
    keys = [job.key for job in jobs]
    if len(keys) != len(set(keys)):
        raise ConfigurationError("all-loss HPO v5 selection contains duplicate jobs")
    pending: list[HpoJob] = []
    invalid: list[str] = []
    for job in jobs:
        status = read_state_status(job)
        if status.name == "completed":
            print(f"[SKIP completed] {job.model}/{job.loss}")
        elif status.name == "invalid":
            invalid.append(f"{job.model}/{job.loss}: {status.detail}")
        else:
            pending.append(job)
    if invalid:
        raise ConfigurationError(
            "refusing to launch with invalid v5 state: " + "; ".join(invalid)
        )

    if dry_run:
        for index, job in enumerate(pending):
            gpu = gpus[index % len(gpus)]
            command = job.command(python=python, tuner=tuner, gpu=gpu)
            print(f"[DRY-RUN gpu={gpu}] {shlex.join(command)}")
        print(
            _summary(
                jobs,
                pending=len(pending),
                label="planned_studies",
                label_count=len(pending),
            )
        )
        return 0

    if not tuner.is_file():
        raise ConfigurationError(f"tuner does not exist: {tuner}")
    missing_configs = [
        str(job.config_path) for job in pending if not job.config_path.is_file()
    ]
    if missing_configs:
        raise ConfigurationError(
            f"generated pair configs are missing: {', '.join(missing_configs)}"
        )
    if not pending:
        print(
            _summary(
                jobs,
                pending=0,
                label="launched_studies",
                label_count=0,
                failures=0,
            )
        )
        return 0

    work_queue: queue.Queue[HpoJob] = queue.Queue()
    for job in pending:
        work_queue.put(job)
    print_lock = threading.Lock()
    failures: list[str] = []
    failures_lock = threading.Lock()

    def worker(gpu: str) -> None:
        while True:
            try:
                job = work_queue.get_nowait()
            except queue.Empty:
                return
            try:
                return_code = 1
                error: str | None = None
                try:
                    command = job.command(python=python, tuner=tuner, gpu=gpu)
                    job.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with print_lock:
                        print(f"[START gpu={gpu}] {job.model}/{job.loss}")
                    with job.log_path.open("a", encoding="utf-8") as log_handle:
                        log_handle.write(f"\n[{_utc_now()}] {shlex.join(command)}\n")
                        log_handle.flush()
                        child_env = os.environ.copy()
                        # The tune process inherits these values, then carries
                        # them into every run_experiment.sh trial environment.
                        child_env["CXR_USE_WANDB"] = "1"
                        child_env["WANDB_MODE"] = "online"
                        child_env["WANDB_FORCE"] = "true"
                        completed = process_runner(
                            command,
                            cwd=repository_root,
                            env=child_env,
                            stdout=log_handle,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )
                        return_code = int(completed.returncode)
                except Exception as exc:  # Continue draining the remaining queue.
                    error = f"{type(exc).__name__}: {exc}"
                if return_code != 0 or error is not None:
                    with failures_lock:
                        failures.append(job.key)
                outcome = "COMPLETED" if return_code == 0 and error is None else "FAILED"
                suffix = f": {error}" if error else ""
                with print_lock:
                    print(f"[{outcome} gpu={gpu}] {job.model}/{job.loss}{suffix}")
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
    print(
        _summary(
            jobs,
            pending=len(pending),
            label="launched_studies",
            label_count=len(pending),
            failures=len(failures),
        )
    )
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default=DEFAULT_GPUS)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--seed",
        type=int,
        help=f"must match the locked v5 campaign seed {CAMPAIGN_SEED}",
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--status", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        gpus = parse_gpus(args.gpus)
        plan_path = _repository_path(args.plan)
        output_root = _repository_path(args.output_root)
        python = _repository_path(args.python)
        tuner = REPOSITORY_ROOT / "scripts" / "tune.py"
        plan = load_plan(plan_path)
        plan_seed = int(plan["campaign"]["seed"])
        seed = plan_seed if args.seed is None else args.seed
        if seed != plan_seed:
            raise ConfigurationError(f"--seed must match v5 campaign seed {plan_seed}")
        jobs = build_jobs(plan, output_root)
        if args.status:
            print_status(jobs)
            return 0

        def invoke() -> int:
            return execute_jobs(
                jobs,
                gpus=gpus,
                python=python,
                tuner=tuner,
                dry_run=args.dry_run,
            )

        if args.dry_run:
            return invoke()
        lock_path = output_root / "orchestrator.lock"
        with exclusive_file_lock(lock_path):
            materialize_configs(jobs)
            return invoke()
    except ConfigurationError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
