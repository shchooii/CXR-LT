#!/usr/bin/env python3
"""Queue manifest-defined compact grids for every maintained model/loss pair.

The completed seed-42 matrix sweep is an external incumbent: this runner
validates and reports those 22 runs, but never relaunches them or injects their
older provenance into a new tune state. Scientific variant values live only in
the YAML plan. This module renders deterministic per-pair grid configs and
leaves halving, checkpoint continuation, metrics, and durable state to
``tune.py``.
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

try:  # Support both module import and ``python scripts/run_all_loss_hpo.py``.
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


DEFAULT_PLAN = REPOSITORY_ROOT / "tuning" / "all_loss_hpo_plan_v4.yaml"
DEFAULT_OUTPUT_ROOT = (
    REPOSITORY_ROOT
    / "save"
    / "orchestration"
    / "tuning"
    / "all-loss-grid-v4"
)
DEFAULT_GPUS = "4,5,6,7"
EXPECTED_METRIC = {"name": "val_map_macro", "mode": "max"}
EXPECTED_HALVING = {"budgets": [2, 6], "reduction_factor": 3}
EXPECTED_EARLY_STOPPING = {
    "enabled": True,
    "patience": 2,
    "min_delta": 1.0e-4,
    "check_finite": True,
    "reset_on_promotion": True,
}
EXPECTED_FIXED_PARAMETERS = {
    "data.dataloader_init_args.batch_size": 4,
    "trainer.accumulate_grad_batches": 2,
    "model.total_steps": 595020,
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
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclasses.dataclass(frozen=True)
class BaselineRun:
    run_id: str
    manifest_path: Path
    summary_path: Path
    metrics_path: Path
    comparable_score: float
    comparable_stopped_epoch: int | None
    historical_best_score: float
    historical_best_checkpoint: str


@dataclasses.dataclass(frozen=True)
class HpoJob:
    """One resumable pair study and its external matrix-sweep incumbent."""

    model: str
    loss: str
    seed: int
    candidate_count: int
    baseline: BaselineRun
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
            f"cfg{self.config_digest[:12]}"
        )

    def command(self, *, python: Path, tuner: Path, gpu: str) -> list[str]:
        # The explicit grid config owns the candidate set. Passing
        # --candidates is invalid for tune.py grid studies.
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
            # A killed tuner leaves a durable running record. tune.py takes a
            # per-state lock before accepting this recovery request.
            "--retry-running",
        ]


@dataclasses.dataclass(frozen=True)
class StateStatus:
    name: str
    detail: str = ""
    variant_score: float | None = None
    selected_arm: str | None = None


@dataclasses.dataclass(frozen=True)
class ComparableScore:
    score: float
    stopped_epoch: int | None
    observed_epochs: tuple[int, ...]
    stop_reason: str | None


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


def counterfactual_comparable_score(
    epoch_scores: Mapping[int, float],
    *,
    min_delta: float = 1.0e-4,
    patience: int = 2,
    check_finite: bool = True,
) -> ComparableScore:
    """Replay the v4 two-rung early-stopping observation path.

    Epochs 0 and 1 are the complete low rung. Promotion starts a new callback
    at epoch 2, so its first finite observation always improves from ``-inf``.
    The returned score is the JSON callback's max over every observation that
    would actually have occurred, including the retained low-rung optimum.
    """

    if (
        isinstance(min_delta, bool)
        or not isinstance(min_delta, (int, float))
        or not math.isfinite(float(min_delta))
        or float(min_delta) < 0.0
        or not isinstance(patience, int)
        or isinstance(patience, bool)
        or patience <= 0
        or not isinstance(check_finite, bool)
    ):
        raise ConfigurationError("invalid counterfactual early-stopping policy")
    if set(epoch_scores) != set(range(6)):
        raise ConfigurationError(
            "counterfactual baseline requires exactly epochs 0 through 5"
        )

    observed: list[int] = []
    finite_scores: list[float] = []

    def observe(epoch: int) -> tuple[float | None, ComparableScore | None]:
        raw_score = epoch_scores[epoch]
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise ConfigurationError(f"baseline epoch {epoch} score is not numeric")
        score = float(raw_score)
        observed.append(epoch)
        if not math.isfinite(score):
            if not check_finite:
                raise ConfigurationError(
                    "non-finite baseline score cannot be ranked with check_finite=false"
                )
            if not finite_scores:
                raise ConfigurationError(
                    "baseline stopped non-finite before any comparable score"
                )
            return None, ComparableScore(
                score=max(finite_scores),
                stopped_epoch=epoch,
                observed_epochs=tuple(observed),
                stop_reason="non_finite",
            )
        finite_scores.append(score)
        return score, None

    # The complete e2 low rung is always observed. The promoted incumbent
    # starts from a new callback, so both low-rung records are retained and
    # its wait/best state is deliberately discarded.
    for epoch in (0, 1):
        _, stopped = observe(epoch)
        if stopped is not None:
            return stopped

    rung_best = -math.inf
    wait_count = 0
    for epoch in range(2, 6):
        score, stopped = observe(epoch)
        if stopped is not None:
            return stopped
        assert score is not None
        # Lightning mode=max uses: current - min_delta > best_score.
        if score - float(min_delta) > rung_best:
            rung_best = score
            wait_count = 0
        else:
            wait_count += 1
            if wait_count >= patience:
                return ComparableScore(
                    score=max(finite_scores),
                    stopped_epoch=epoch,
                    observed_epochs=tuple(observed),
                    stop_reason="patience",
                )
    return ComparableScore(
        score=max(finite_scores),
        stopped_epoch=None,
        observed_epochs=tuple(observed),
        stop_reason=None,
    )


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
    if not isinstance(raw, dict) or set(raw) - allowed or not {"default", "variants"} <= set(raw):
        raise ConfigurationError(
            f"plan.losses.{loss} must contain default, variants, and optional fixed"
        )
    default = _validate_parameter_mapping(raw["default"], f"plan.losses.{loss}.default")
    fixed = _validate_parameter_mapping(raw.get("fixed", {}), f"plan.losses.{loss}.fixed")
    variants = raw["variants"]
    expected_count = EXPECTED_VARIANT_COUNTS[loss]
    if not isinstance(variants, list) or len(variants) != expected_count:
        raise ConfigurationError(
            f"plan.losses.{loss}.variants must contain exactly {expected_count} rows"
        )
    rows = [
        _validate_parameter_mapping(row, f"plan.losses.{loss}.variants[{index}]")
        for index, row in enumerate(variants)
    ]
    if any(not row for row in rows):
        raise ConfigurationError(f"plan.losses.{loss} variants cannot be empty")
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
    if candidate_names & COMPUTE_PARAMETER_NAMES or set(fixed) & COMPUTE_PARAMETER_NAMES:
        raise ConfigurationError(
            f"plan.losses.{loss} cannot change baseline-matched compute"
        )
    common_changes = candidate_names & COMMON_OPTIMIZER_NAMES
    allowed_common = {"model.lr", "model.weight_decay"} if loss == "bce" else set()
    if common_changes - allowed_common:
        raise ConfigurationError(
            f"plan.losses.{loss} cannot change common optimizer defaults"
        )
    loss_names = (candidate_names | set(fixed)) - allowed_common
    invalid_loss_names = {
        name for name in loss_names if not name.startswith("model.loss_kwargs.")
    }
    if invalid_loss_names:
        raise ConfigurationError(
            f"plan.losses.{loss} has non-loss parameters: {sorted(invalid_loss_names)}"
        )
    identities = {
        json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows
    }
    if len(identities) != len(rows):
        raise ConfigurationError(f"plan.losses.{loss} has duplicate variant rows")
    return {"default": default, "fixed": fixed, "variants": rows}


def load_plan(path: Path) -> dict[str, Any]:
    """Load the exact v4 protocol while keeping loss values in the manifest."""

    try:
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"cannot read all-loss HPO plan {path}: {exc}") from exc
    required = {
        "schema_version",
        "campaign",
        "baseline",
        "successive_halving",
        "early_stopping",
        "fixed_parameters",
        "comic_s_fixed_parameters",
        "losses",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ConfigurationError(
            "all-loss HPO plan fields must be exactly: "
            + ", ".join(sorted(required))
        )
    if raw["schema_version"] != 1:
        raise ConfigurationError("all-loss HPO plan schema_version must be 1")
    campaign = raw["campaign"]
    if (
        not isinstance(campaign, dict)
        or set(campaign) != {"name", "deadline_kst", "seed", "metric"}
        or not isinstance(campaign["name"], str)
        or not SAFE_STUDY_RE.fullmatch(campaign["name"])
        or not isinstance(campaign["deadline_kst"], str)
        or not isinstance(campaign["seed"], int)
        or isinstance(campaign["seed"], bool)
        or campaign["seed"] < 0
        or campaign["metric"] != EXPECTED_METRIC
    ):
        raise ConfigurationError("plan.campaign differs from the v4 campaign schema")
    baseline = raw["baseline"]
    baseline_fields = {
        "root",
        "protocol",
        "config_sha256",
        "manifest_source_sha256",
    }
    if (
        not isinstance(baseline, dict)
        or set(baseline) != baseline_fields
        or not isinstance(baseline["root"], str)
        or not baseline["root"]
        or not isinstance(baseline["protocol"], str)
        or not SAFE_STUDY_RE.fullmatch(baseline["protocol"])
        or not SHA256_RE.fullmatch(str(baseline["config_sha256"]))
        or not SHA256_RE.fullmatch(str(baseline["manifest_source_sha256"]))
    ):
        raise ConfigurationError("plan.baseline differs from the v4 baseline schema")
    if raw["successive_halving"] != EXPECTED_HALVING:
        raise ConfigurationError(
            f"plan.successive_halving must be {EXPECTED_HALVING}"
        )
    if raw["early_stopping"] != EXPECTED_EARLY_STOPPING:
        raise ConfigurationError(
            f"plan.early_stopping must be {EXPECTED_EARLY_STOPPING}"
        )
    # Validation occurs once per epoch. The first rung must finish before a
    # finite patience stop is possible; promotion gives e6 a fresh window.
    if (
        raw["successive_halving"]["budgets"][0]
        > raw["early_stopping"]["patience"] + 1
        or raw["early_stopping"]["reset_on_promotion"] is not True
    ):
        raise ConfigurationError(
            "early stopping must preserve e2 and reset at promotion"
        )
    if raw["fixed_parameters"] != EXPECTED_FIXED_PARAMETERS:
        raise ConfigurationError(
            "plan.fixed_parameters differs from baseline-matched batch4/GA2 compute"
        )
    if raw["comic_s_fixed_parameters"] != EXPECTED_COMIC_PARAMETERS:
        raise ConfigurationError(
            "plan.comic_s_fixed_parameters differs from the default COMIC contract"
        )
    if not isinstance(raw["losses"], dict) or set(raw["losses"]) != set(SUPPORTED_LOSSES):
        raise ConfigurationError("plan.losses must define every supported loss once")
    for loss in SUPPORTED_LOSSES:
        _loss_spec(raw, loss)
    return raw


def load_baseline_runs(
    plan: Mapping[str, Any], *, repository_root: Path = REPOSITORY_ROOT
) -> dict[tuple[str, str], BaselineRun]:
    """Validate one completed validation-only matrix incumbent for every pair."""

    baseline = plan["baseline"]
    seed = int(plan["campaign"]["seed"])
    root = _repository_path(Path(baseline["root"]), repository_root)
    selected: dict[tuple[str, str], BaselineRun] = {}
    for model in SUPPORTED_MODELS:
        for loss in SUPPORTED_LOSSES:
            pair = (model, loss)
            run_root = root / model / loss / f"protocol_{baseline['protocol']}"
            manifests = sorted(run_root.glob(f"trial_*/seed_{seed}/manifest.json"))
            if len(manifests) != 1:
                raise ConfigurationError(
                    f"expected one baseline manifest for {model}/{loss}, found {len(manifests)}"
                )
            manifest_path = manifests[0]
            summary_path = manifest_path.with_name("summary.json")
            metrics_path = manifest_path.with_name("metrics.jsonl")
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigurationError(
                    f"cannot read baseline incumbent for {model}/{loss}: {exc}"
                ) from exc
            if not isinstance(manifest, dict) or not isinstance(summary, dict):
                raise ConfigurationError(
                    f"baseline incumbent root is invalid for {model}/{loss}"
                )
            identity = manifest.get("identity")
            historical_score = summary.get("best_score")
            historical_checkpoint = summary.get("best_checkpoint")
            if (
                manifest.get("status") != "completed"
                or manifest.get("exit_code") != 0
                or manifest.get("auto_test") is not False
                or manifest.get("seed") != seed
                or not isinstance(identity, dict)
                or identity.get("model") != model
                or identity.get("loss") != loss
                or identity.get("protocol") != baseline["protocol"]
                or identity.get("config_sha256") != baseline["config_sha256"]
                or identity.get("source_sha256")
                != baseline["manifest_source_sha256"]
                or summary.get("status") != "completed"
                or summary.get("monitor") != "val_map_macro"
                or summary.get("mode") != "max"
                or isinstance(historical_score, bool)
                or not isinstance(historical_score, (int, float))
                or not math.isfinite(float(historical_score))
                or not isinstance(historical_checkpoint, str)
                or not historical_checkpoint
            ):
                raise ConfigurationError(
                    f"baseline incumbent provenance is invalid for {model}/{loss}"
                )
            trial_id = manifest.get("trial_id")
            if not isinstance(trial_id, str) or not trial_id:
                raise ConfigurationError(
                    f"baseline incumbent has no trial_id for {model}/{loss}"
                )
            epoch_scores: dict[int, float] = {}
            try:
                with metrics_path.open(encoding="utf-8") as handle:
                    for line_number, line in enumerate(handle, start=1):
                        record = json.loads(line)
                        epoch = record.get("epoch") if isinstance(record, dict) else None
                        record_metrics = (
                            record.get("metrics") if isinstance(record, dict) else None
                        )
                        value = (
                            record_metrics.get("val_map_macro")
                            if isinstance(record_metrics, dict)
                            else None
                        )
                        if not isinstance(epoch, int) or isinstance(epoch, bool):
                            raise ConfigurationError(
                                f"invalid epoch at {metrics_path}:{line_number}"
                            )
                        if not 0 <= epoch <= 5:
                            continue
                        if (
                            epoch in epoch_scores
                            or isinstance(value, bool)
                            or not isinstance(value, (int, float))
                        ):
                            raise ConfigurationError(
                                f"invalid validation metric at {metrics_path}:{line_number}"
                            )
                        epoch_scores[epoch] = float(value)
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigurationError(
                    f"cannot read baseline budget metrics for {model}/{loss}: {exc}"
                ) from exc
            if set(epoch_scores) != set(range(6)):
                raise ConfigurationError(
                    f"baseline {model}/{loss} lacks validation epochs 0..5"
                )
            comparable = counterfactual_comparable_score(
                epoch_scores,
                min_delta=float(plan["early_stopping"]["min_delta"]),
                patience=int(plan["early_stopping"]["patience"]),
                check_finite=bool(plan["early_stopping"]["check_finite"]),
            )
            selected[pair] = BaselineRun(
                run_id=f"{baseline['protocol']}/{trial_id}/seed-{seed}",
                manifest_path=manifest_path,
                summary_path=summary_path,
                metrics_path=metrics_path,
                comparable_score=comparable.score,
                comparable_stopped_epoch=comparable.stopped_epoch,
                historical_best_score=float(historical_score),
                historical_best_checkpoint=historical_checkpoint,
            )
    return selected


def _pair_config(
    plan: Mapping[str, Any], model: str, loss: str
) -> dict[str, Any]:
    spec = _loss_spec(plan, loss)
    rows = spec["variants"]
    candidate_names = set(rows[0])
    fixed = dict(plan["fixed_parameters"])
    if model == "comic-s":
        fixed.update(plan["comic_s_fixed_parameters"])
    fixed.update(spec["fixed"])
    # BCE corners replace LR and weight decay; all other common defaults stay
    # fixed. The incumbent center itself is external and is not another row.
    for name in candidate_names:
        fixed.pop(name, None)
    parameters = {
        name: {
            "type": "choice",
            "values": [row[name] for row in rows],
            "when": {"model": model, "loss": loss},
        }
        for name in sorted(candidate_names)
    }
    config: dict[str, Any] = {
        "schema_version": 1,
        "study": {
            "name": f"{plan['campaign']['name']}-{model}-{loss}",
            "strategy": "grid",
            "max_grid_size": len(rows),
            "state_dir": "save/orchestration/tuning/all-loss-grid-v4",
        },
        "metric": dict(plan["campaign"]["metric"]),
        "successive_halving": {
            "budgets": list(plan["successive_halving"]["budgets"]),
            "reduction_factor": plan["successive_halving"]["reduction_factor"],
        },
        # tune.py must install this callback at both e2 and e6. Patience=1
        # makes the earliest e2 stop coincide with the equal-budget boundary.
        "early_stopping": dict(plan["early_stopping"]),
        "fixed_parameters": fixed,
        "parameters": parameters,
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
    baseline_runs: Mapping[tuple[str, str], BaselineRun],
    output_root: Path,
    *,
    source_fingerprint: str | None = None,
    tuner_sha256: str | None = None,
) -> list[HpoJob]:
    """Build all 22 studies with content-addressed configs, states, and logs."""

    seed = int(plan["campaign"]["seed"])
    source_fingerprint = source_fingerprint or training_source_fingerprint()
    tuner_path = REPOSITORY_ROOT / "scripts" / "tune.py"
    if tuner_sha256 is None:
        try:
            tuner_sha256 = hashlib.sha256(tuner_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ConfigurationError(f"cannot fingerprint tuner {tuner_path}: {exc}") from exc
    jobs: list[HpoJob] = []
    for loss in SUPPORTED_LOSSES:
        for model in SUPPORTED_MODELS:
            pair = (model, loss)
            if pair not in baseline_runs:
                raise ConfigurationError(f"no external incumbent for {model}/{loss}")
            config = _pair_config(plan, model, loss)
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
                    candidate_count=len(config["grid_candidates"]),
                    baseline=baseline_runs[pair],
                    config_path=output_root / "configs" / f"{config_stem}.yaml",
                    config_digest=digest,
                    source_fingerprint=source_fingerprint,
                    tuner_sha256=tuner_sha256,
                    config_text=yaml.safe_dump(config, sort_keys=False),
                    state_path=output_root / "states" / f"{run_stem}.json",
                    log_path=output_root / "logs" / f"{run_stem}.log",
                )
            )
    expected_count = len(SUPPORTED_MODELS) * len(SUPPORTED_LOSSES)
    if len(jobs) != expected_count:
        raise ConfigurationError("all-loss HPO matrix has an unexpected size")
    for attribute in ("key", "config_path", "state_path", "log_path"):
        values = [getattr(job, attribute) for job in jobs]
        if len(values) != len(set(values)):
            raise ConfigurationError(f"all-loss HPO {attribute} values are not unique")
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
    """Write immutable generated configs only for a real, locked invocation."""

    for job in jobs:
        if job.config_path.is_file():
            try:
                existing = yaml.safe_load(job.config_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as exc:
                raise ConfigurationError(
                    f"cannot read generated config {job.config_path}: {exc}"
                ) from exc
            if not isinstance(existing, dict) or _mapping_digest(existing) != job.config_digest:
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
    """Read a tune state without creating or mutating orchestration files."""

    if not job.state_path.is_file():
        return StateStatus("not_started")
    try:
        with job.state_path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return StateStatus("invalid", f"{type(exc).__name__}: {exc}")
    if not isinstance(payload, Mapping):
        return StateStatus("invalid", "state root is not a mapping")
    identity = payload.get("identity")
    expected = {
        "model": job.model,
        "loss": job.loss,
        "training_seed": job.seed,
        "candidate_count": job.candidate_count,
        "config_digest": job.config_digest,
        "training_source_fingerprint": job.source_fingerprint,
        "early_stopping": EXPECTED_EARLY_STOPPING,
        "tuner_sha256": job.tuner_sha256,
        "strategy": "grid",
    }
    if not isinstance(identity, Mapping) or any(
        identity.get(name) != value for name, value in expected.items()
    ):
        return StateStatus("invalid", "state identity differs from this job")
    counts = _trial_status_counts(payload)
    detail = " ".join(f"{name}={counts[name]}" for name in sorted(counts))
    best = payload.get("best")
    if isinstance(best, Mapping):
        variant_score = best.get("metric")
        if (
            isinstance(variant_score, bool)
            or not isinstance(variant_score, (int, float))
            or not math.isfinite(float(variant_score))
        ):
            return StateStatus("invalid", "completed state has no finite best metric")
        variant_score = float(variant_score)
        # The external incumbent wins ties: adopting a new arm requires a
        # strict validation improvement over the counterfactually observed
        # incumbent trajectory under the same two-rung early-stopping policy.
        selected_arm = (
            "variant"
            if variant_score > job.baseline.comparable_score
            else "baseline"
        )
        comparison = (
            f"variant={variant_score:.8f} "
            f"baseline_comparable={job.baseline.comparable_score:.8f} "
            f"selected={selected_arm}"
        )
        detail = f"{detail} {comparison}".strip()
        return StateStatus(
            "completed",
            detail,
            variant_score=variant_score,
            selected_arm=selected_arm,
        )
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
        f"baseline_runs_reused={len(jobs)} "
        f"planned_new_candidates={sum(job.candidate_count for job in jobs)}"
    )
    print(" ".join(f"{name}={counts[name]}" for name in sorted(counts)))
    for job, status in statuses:
        detail = f" ({status.detail})" if status.detail else ""
        stopped_epoch = (
            "budget_end"
            if job.baseline.comparable_stopped_epoch is None
            else str(job.baseline.comparable_stopped_epoch)
        )
        print(
            f"{status.name:>15}  {job.model}/{job.loss} "
            f"baseline={job.baseline.run_id} "
            f"comparable={job.baseline.comparable_score:.8f} "
            f"es_stopped_epoch={stopped_epoch} "
            f"historical_best={job.baseline.historical_best_score:.8f}{detail}"
        )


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
    """Run one tune.py process per GPU until all incomplete pairs are visited."""

    if not gpus:
        raise ConfigurationError("at least one GPU worker is required")
    keys = [job.key for job in jobs]
    if len(keys) != len(set(keys)):
        raise ConfigurationError("all-loss HPO selection contains duplicate jobs")
    pending: list[HpoJob] = []
    for job in jobs:
        status = read_state_status(job)
        if status.name == "completed":
            print(f"[SKIP completed] {job.model}/{job.loss}")
        else:
            pending.append(job)

    if dry_run:
        for index, job in enumerate(pending):
            gpu = gpus[index % len(gpus)]
            command = job.command(python=python, tuner=tuner, gpu=gpu)
            print(f"[DRY-RUN gpu={gpu}] {shlex.join(command)}")
        print(
            f"[SUMMARY] selected_pairs={len(jobs)} "
            f"reused_baselines={len(jobs)} pending_studies={len(pending)} "
            f"skipped={len(jobs) - len(pending)} "
            f"new_candidates={sum(job.candidate_count for job in jobs)}"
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
            f"[SUMMARY] selected_pairs={len(jobs)} reused_baselines={len(jobs)} "
            f"pending_studies=0 skipped={len(jobs)} "
            f"new_candidates={sum(job.candidate_count for job in jobs)}"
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
                        completed = process_runner(
                            command,
                            cwd=repository_root,
                            env=os.environ.copy(),
                            stdout=log_handle,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )
                        return_code = int(completed.returncode)
                except Exception as exc:  # retain all remaining pairs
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
        f"[SUMMARY] selected_pairs={len(jobs)} reused_baselines={len(jobs)} "
        f"launched_studies={len(pending)} failed={len(failures)} "
        f"new_candidates={sum(job.candidate_count for job in jobs)}"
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
        help="must match the external incumbent seed declared by the plan",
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
            raise ConfigurationError(
                f"--seed must match the external incumbent seed {plan_seed}"
            )
        baseline_runs = load_baseline_runs(plan)
        jobs = build_jobs(plan, baseline_runs, output_root)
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
