#!/usr/bin/env python3
"""Run the maintained model/loss matrix on a queue of GPU workers.

The launcher remains the single source of truth for the training command.  This
module only expands a validated YAML matrix, assigns one job at a time to each
GPU, and records durable status.  It deliberately uses no shell interpolation.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import hashlib
import json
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


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPOSITORY_ROOT / "experiments" / "matrix.yaml"
SUPPORTED_MODELS = ("basic", "comic-s")
SUPPORTED_LOSSES = (
    "bce",
    "hill",
    "focal",
    "cb",
    "db",
    "asl",
    "apl",
    "ral",
    "mfm",
    "pgl",
    "dr",
)
STAGES = ("smoke", "sweep", "final")
PROTOCOL_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MANIFEST_SCHEMA_VERSION = 1
DEFAULT_TRAINING_SOURCE_PATHS = (
    "config.yaml",
    "requirements.in",
    "requirements.txt",
    "environment.yml",
    "Dockerfile",
    "run_experiment.sh",
    "main.py",
    "model",
    "dataset",
    "callbacks",
    "scripts/check_environment.py",
    "scripts/prepare_backbone.py",
    "scripts/run_manifest.py",
    "artifacts/backbone.json",
)


class ConfigurationError(ValueError):
    """Raised when a matrix file or CLI selection is unsafe or ambiguous."""


@dataclasses.dataclass(frozen=True)
class MatrixJob:
    stage: str
    model: str
    loss: str
    seed: int
    auto_test: bool
    protocol_tag: str
    source_fingerprint: str
    extra_args: tuple[str, ...] = ()

    @property
    def identity_payload(self) -> dict[str, Any]:
        # A GPU is a disposable execution resource, not part of experiment
        # identity. This permits resuming the queue on different hardware.
        return {
            "stage": self.stage,
            "model": self.model,
            "loss": self.loss,
            "seed": self.seed,
            "auto_test": self.auto_test,
            "protocol_tag": self.protocol_tag,
            "source_fingerprint": self.source_fingerprint,
            "extra_args": list(self.extra_args),
        }

    @property
    def run_id(self) -> str:
        canonical = json.dumps(
            self.identity_payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()[:12]
        return f"{self.stage}-{self.model}-{self.loss}-s{self.seed}-{digest}"

    def command(self, launcher: Path, gpu: str) -> list[str]:
        """Return the exact run_experiment.sh positional contract."""
        return [
            str(launcher),
            self.model,
            self.loss,
            gpu,
            str(self.seed),
            "1" if self.auto_test else "0",
            *self.extra_args,
        ]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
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
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


@contextlib.contextmanager
def exclusive_file_lock(path: Path):
    """Hold a non-blocking process lock for one orchestrator invocation."""
    try:
        import fcntl
    except ImportError as exc:  # pragma: no cover - the project runs on Linux
        raise ConfigurationError("process locking requires fcntl") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConfigurationError(
                f"another orchestrator holds the study lock: {path}"
            ) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()} started_at={_utc_now()}\n")
        handle.flush()
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


class RunManifest:
    """Thread-safe, atomic run status manifest."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": MANIFEST_SCHEMA_VERSION, "runs": {}}
        try:
            with self.path.open(encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(
                f"cannot read manifest {self.path}: {exc}"
            ) from exc
        if data.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise ConfigurationError(
                f"unsupported manifest schema in {self.path}: "
                f"{data.get('schema_version')!r}"
            )
        if not isinstance(data.get("runs"), dict):
            raise ConfigurationError(f"manifest {self.path} has no runs mapping")
        return data

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            # JSON round-tripping provides a small, dependency-free deep copy.
            return json.loads(json.dumps(self._data))

    def status(self, run_id: str) -> str | None:
        with self._lock:
            record = self._data["runs"].get(run_id)
            return None if record is None else record.get("status")

    def update(self, job: MatrixJob, status: str, **fields: Any) -> None:
        with self._lock:
            previous = self._data["runs"].get(job.run_id, {})
            created_at = previous.get("created_at", _utc_now())
            record = {
                **previous,
                "run_id": job.run_id,
                "job": job.identity_payload,
                "status": status,
                "created_at": created_at,
                "updated_at": _utc_now(),
                **fields,
            }
            self._data["runs"][job.run_id] = record
            _atomic_json_write(self.path, self._data)


def load_matrix(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"cannot read matrix {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError("matrix root must be a mapping")
    validate_matrix(raw)
    raw["_training_source_fingerprint"] = training_source_fingerprint(
        tuple(raw["identity_paths"])
    )
    return raw


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ConfigurationError(f"cannot fingerprint identity file {path}: {exc}") from exc
    return digest.hexdigest()


def _identity_source_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ConfigurationError(f"training identity path does not exist: {path}")
    files = []
    for candidate in sorted(path.rglob("*")):
        relative_parts = candidate.relative_to(path).parts
        if any(part == "__pycache__" or part.startswith(".") for part in relative_parts):
            continue
        if candidate.is_file() and candidate.suffix not in {".pyc", ".pyo"}:
            files.append(candidate)
    return files


def training_source_fingerprint(
    paths: Sequence[str] = DEFAULT_TRAINING_SOURCE_PATHS,
    repository_root: Path = REPOSITORY_ROOT,
) -> str:
    """Hash all code, config, environment, launcher, and backbone provenance."""
    file_hashes: dict[str, str] = {}
    for raw_path in paths:
        path = Path(raw_path)
        resolved = path if path.is_absolute() else repository_root / path
        for source_file in _identity_source_files(resolved):
            try:
                identity_name = source_file.relative_to(repository_root).as_posix()
            except ValueError:
                identity_name = str(source_file)
            file_hashes[identity_name] = _sha256_file(source_file)
    canonical = json.dumps(
        file_hashes, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _string_list(value: Any, field: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "a list" if allow_empty else "a non-empty list"
        raise ConfigurationError(f"{field} must be {qualifier}")
    if any(not isinstance(item, str) or not item for item in value):
        raise ConfigurationError(f"{field} entries must be non-empty strings")
    return list(value)


def validate_matrix(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != 1:
        raise ConfigurationError("matrix schema_version must be 1")
    models = _string_list(config.get("models"), "models")
    losses = _string_list(config.get("losses"), "losses")
    if len(models) != len(set(models)) or set(models) != set(SUPPORTED_MODELS):
        raise ConfigurationError(
            f"models must contain exactly: {', '.join(SUPPORTED_MODELS)}"
        )
    if len(losses) != len(set(losses)) or set(losses) != set(SUPPORTED_LOSSES):
        raise ConfigurationError(
            f"losses must contain exactly: {', '.join(SUPPORTED_LOSSES)}"
        )
    launcher = config.get("launcher")
    state_dir = config.get("state_dir")
    if not isinstance(launcher, str) or not launcher:
        raise ConfigurationError("launcher must be a non-empty path string")
    if not isinstance(state_dir, str) or not state_dir:
        raise ConfigurationError("state_dir must be a non-empty path string")
    identity_paths = _string_list(config.get("identity_paths", []), "identity_paths")
    if len(identity_paths) != len(set(identity_paths)):
        raise ConfigurationError("identity_paths contains duplicates")
    parse_gpus(config.get("gpus", []))

    stages = config.get("stages")
    if not isinstance(stages, dict) or set(stages) != set(STAGES):
        raise ConfigurationError(f"stages must contain exactly: {', '.join(STAGES)}")
    for stage_name in STAGES:
        stage = stages[stage_name]
        if not isinstance(stage, dict):
            raise ConfigurationError(f"stages.{stage_name} must be a mapping")
        seeds = stage.get("seeds")
        if (
            not isinstance(seeds, list)
            or not seeds
            or any(
                not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
                for seed in seeds
            )
        ):
            raise ConfigurationError(
                f"stages.{stage_name}.seeds must be non-negative integers"
            )
        if len(seeds) != len(set(seeds)):
            raise ConfigurationError(f"stages.{stage_name}.seeds contains duplicates")
        protocol_tag = stage.get("protocol_tag")
        if not isinstance(protocol_tag, str) or not PROTOCOL_RE.fullmatch(protocol_tag):
            raise ConfigurationError(
                f"stages.{stage_name}.protocol_tag is not launcher-safe"
            )
        auto_test = stage.get("auto_test", False)
        if not isinstance(auto_test, bool):
            raise ConfigurationError(f"stages.{stage_name}.auto_test must be boolean")
        if stage_name != "final" and auto_test:
            raise ConfigurationError("automatic test is forbidden outside final")
        _string_list(
            stage.get("extra_args", []),
            f"stages.{stage_name}.extra_args",
            allow_empty=True,
        )
        for dimension, allowed in (("models", models), ("losses", losses)):
            if dimension in stage:
                selected = _string_list(
                    stage[dimension], f"stages.{stage_name}.{dimension}"
                )
                if len(selected) != len(set(selected)):
                    raise ConfigurationError(
                        f"stages.{stage_name}.{dimension} contains duplicates"
                    )
                unknown = set(selected) - set(allowed)
                if unknown:
                    raise ConfigurationError(
                        f"stages.{stage_name}.{dimension} has unsupported values: "
                        f"{sorted(unknown)}"
                    )


def parse_gpus(value: Any) -> list[str]:
    """Parse config lists or CLI comma-separated GPU worker identifiers."""
    if isinstance(value, str):
        raw_items = value.split(",")
        items = [item.strip() for item in raw_items]
        if any(not item for item in items):
            items = []
    elif isinstance(value, list):
        items = [str(item) for item in value]
    else:
        items = []
    if not items or any(not item.isascii() or not item.isdigit() for item in items):
        raise ConfigurationError(
            "gpus must be distinct numeric IDs; a config list entry cannot be a group"
        )
    if len(items) != len(set(items)):
        raise ConfigurationError("gpus contains duplicate worker identifiers")
    return items


def _parse_csv_selection(
    raw: str | None, allowed: Sequence[str], field: str
) -> list[str] | None:
    if raw is None:
        return None
    selected = [item.strip() for item in raw.split(",") if item.strip()]
    if not selected:
        raise ConfigurationError(f"{field} selection is empty")
    unknown = set(selected) - set(allowed)
    if unknown:
        raise ConfigurationError(f"unsupported {field}: {sorted(unknown)}")
    if len(selected) != len(set(selected)):
        raise ConfigurationError(f"{field} selection contains duplicates")
    return selected


def parse_pairs(raw_pairs: Sequence[str] | None) -> list[tuple[str, str]] | None:
    if not raw_pairs:
        return None
    parsed: list[tuple[str, str]] = []
    for raw in raw_pairs:
        try:
            model, loss = raw.split(":", 1)
        except ValueError as exc:
            raise ConfigurationError(
                f"invalid pair {raw!r}; expected MODEL:LOSS"
            ) from exc
        if model not in SUPPORTED_MODELS or loss not in SUPPORTED_LOSSES:
            raise ConfigurationError(f"unsupported pair {raw!r}")
        pair = (model, loss)
        if pair in parsed:
            raise ConfigurationError(f"duplicate pair {raw!r}")
        parsed.append(pair)
    return parsed


def build_jobs(
    config: Mapping[str, Any],
    stage_name: str,
    *,
    models: Sequence[str] | None = None,
    losses: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    pairs: Sequence[tuple[str, str]] | None = None,
    allow_test: bool = False,
) -> list[MatrixJob]:
    validate_matrix(config)
    if stage_name not in STAGES:
        raise ConfigurationError(f"unknown stage {stage_name!r}")
    if allow_test and stage_name != "final":
        raise ConfigurationError("--allow-test is valid only for the final stage")
    if stage_name == "final" and pairs is None:
        raise ConfigurationError("final stage requires at least one explicit --pair")

    stage = config["stages"][stage_name]
    stage_models = list(stage.get("models", config["models"]))
    stage_losses = list(stage.get("losses", config["losses"]))
    selected_models = stage_models if models is None else list(models)
    selected_losses = stage_losses if losses is None else list(losses)
    if len(selected_models) != len(set(selected_models)):
        raise ConfigurationError("model selection contains duplicates")
    if len(selected_losses) != len(set(selected_losses)):
        raise ConfigurationError("loss selection contains duplicates")
    if not selected_models or set(selected_models) - set(stage_models):
        raise ConfigurationError("model selection is empty or outside this stage")
    if not selected_losses or set(selected_losses) - set(stage_losses):
        raise ConfigurationError("loss selection is empty or outside this stage")

    selected_seeds = list(stage["seeds"] if seeds is None else seeds)
    if (
        not selected_seeds
        or any(
            not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
            for seed in selected_seeds
        )
    ):
        raise ConfigurationError("seeds must be non-negative integers")
    if len(selected_seeds) != len(set(selected_seeds)):
        raise ConfigurationError("seed selection contains duplicates")

    if pairs is None:
        selected_pairs = [
            (model, loss)
            for model in selected_models
            for loss in selected_losses
        ]
    else:
        if len(pairs) != len(set(pairs)):
            raise ConfigurationError("pair selection contains duplicates")
        selected_pairs = [
            (model, loss)
            for model, loss in pairs
            if model in selected_models and loss in selected_losses
        ]
        if not selected_pairs:
            raise ConfigurationError("pair selection has no jobs after filtering")

    # The config's request is necessary but never sufficient: the explicit CLI
    # acknowledgement is required before AUTO_TEST can become 1.
    auto_test = bool(stage.get("auto_test", False) and allow_test)
    source_fingerprint = str(
        config.get("_training_source_fingerprint")
        or training_source_fingerprint(tuple(config["identity_paths"]))
    )
    protocol_tag = stage["protocol_tag"]
    if stage_name == "final":
        protocol_tag += "-autotest" if auto_test else "-fit"
    protocol_tag += f"-src{source_fingerprint[:10]}"
    extra_args = tuple(str(arg) for arg in stage.get("extra_args", []))
    return [
        MatrixJob(
            stage=stage_name,
            model=model,
            loss=loss,
            seed=seed,
            auto_test=auto_test,
            protocol_tag=protocol_tag,
            source_fingerprint=source_fingerprint,
            extra_args=extra_args,
        )
        for model, loss in selected_pairs
        for seed in selected_seeds
    ]


def resolve_resume_checkpoint(
    repository_root: Path,
    *,
    model: str,
    loss: str,
    protocol_tag: str,
    seed: int,
) -> Path | None:
    """Resolve an unambiguous launcher checkpoint for an explicit retry.

    The launcher computes its ``trial_*`` component internally.  A retry may
    therefore discover that component only below the already-scoped
    model/loss/protocol/seed hierarchy.  Multiple matching run directories are
    rejected rather than guessing.  ``last.ckpt`` is authoritative when it
    exists; without it, exactly one checkpoint is required.
    """
    protocol_root = (
        repository_root
        / "save"
        / "cxrlt-v2"
        / model
        / loss
        / f"protocol_{protocol_tag}"
    )
    if not protocol_root.is_dir():
        return None
    seed_directories = sorted(
        path
        for path in protocol_root.glob(f"trial_*/seed_{seed}")
        if path.is_dir()
    )
    if len(seed_directories) > 1:
        rendered = ", ".join(str(path) for path in seed_directories)
        raise ConfigurationError(
            "retry checkpoint is ambiguous across run directories: " + rendered
        )
    if not seed_directories:
        return None

    checkpoint_directory = seed_directories[0] / "checkpoints"
    checkpoints = sorted(
        path for path in checkpoint_directory.glob("*.ckpt") if path.is_file()
    )
    if not checkpoints:
        return None
    last_checkpoint = checkpoint_directory / "last.ckpt"
    if last_checkpoint.is_file():
        selected = last_checkpoint
    elif len(checkpoints) == 1:
        selected = checkpoints[0]
    else:
        rendered = ", ".join(str(path) for path in checkpoints)
        raise ConfigurationError(
            "retry checkpoint is ambiguous because last.ckpt is absent: " + rendered
        )

    resolved_protocol_root = protocol_root.resolve()
    resolved_checkpoint = selected.resolve()
    try:
        resolved_checkpoint.relative_to(resolved_protocol_root)
    except ValueError as exc:
        raise ConfigurationError(
            f"retry checkpoint escapes its protocol directory: {selected}"
        ) from exc
    return resolved_checkpoint


def _job_launch_spec(
    job: MatrixJob,
    launcher: Path,
    gpu: str,
    *,
    resume_checkpoint: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    command = job.command(launcher, gpu)
    stage_label = job.stage
    if job.stage == "final":
        stage_label = "final-autotest" if job.auto_test else "final-fit"
    run_label = job.run_id.rsplit("-", 1)[-1]
    budget_label = "fastdev" if job.stage == "smoke" else "full"
    environment = {
        "CXR_PROTOCOL_TAG": job.protocol_tag,
        "CXR_WANDB_STAGE": stage_label,
        "CXR_WANDB_GROUP": (
            f"cxrlt-v2__matrix-{stage_label}__"
            f"src-{job.source_fingerprint[:10]}"
        ),
        "CXR_WANDB_RUN_LABEL": run_label,
        "CXR_WANDB_BUDGET": budget_label,
        "CXR_WANDB_JOB_TYPE": f"matrix-{stage_label}",
    }
    if resume_checkpoint is not None:
        command.append(f"--ckpt_path={resume_checkpoint}")
        environment["CXR_ALLOW_EXISTING_RUN"] = "1"
    return command, environment


def _display_command(
    job: MatrixJob,
    launcher: Path,
    gpu: str,
    *,
    resume_checkpoint: Path | None = None,
) -> str:
    command, environment = _job_launch_spec(
        job,
        launcher,
        gpu,
        resume_checkpoint=resume_checkpoint,
    )
    env_prefix = shlex.join(
        [f"{name}={value}" for name, value in environment.items()]
    )
    return f"{env_prefix} {shlex.join(command)}"


def execute_jobs(
    jobs: Sequence[MatrixJob],
    *,
    gpus: Sequence[str],
    launcher: Path,
    repository_root: Path,
    manifest: RunManifest,
    log_dir: Path,
    dry_run: bool = False,
    retry_failed: bool = False,
    retry_running: bool = False,
    process_runner: Callable[..., Any] = subprocess.run,
) -> int:
    """Execute jobs with exactly one sequential worker per GPU."""
    if not gpus:
        raise ConfigurationError("at least one GPU worker is required")
    run_ids = [job.run_id for job in jobs]
    if len(run_ids) != len(set(run_ids)):
        raise ConfigurationError("job selection contains duplicate run identities")

    pending: list[tuple[MatrixJob, bool]] = []
    for job in jobs:
        current = manifest.status(job.run_id)
        if current == "completed":
            print(f"[SKIP completed] {job.run_id}")
            continue
        if current == "failed":
            if not retry_failed:
                print(
                    f"[SKIP failed] {job.run_id} "
                    "(pass --retry-failed after diagnosing the failed run)"
                )
                continue
            pending.append((job, True))
            continue
        if current == "running":
            if not retry_running:
                print(
                    f"[SKIP running] {job.run_id} "
                    "(pass --retry-running after confirming the old process died)"
                )
                continue
            pending.append((job, True))
            continue
        pending.append((job, False))

    if dry_run:
        for index, (job, is_retry) in enumerate(pending):
            gpu = gpus[index % len(gpus)]
            resume_checkpoint = (
                resolve_resume_checkpoint(
                    repository_root,
                    model=job.model,
                    loss=job.loss,
                    protocol_tag=job.protocol_tag,
                    seed=job.seed,
                )
                if is_retry
                else None
            )
            print(
                f"[DRY-RUN gpu={gpu}] "
                f"{_display_command(job, launcher, gpu, resume_checkpoint=resume_checkpoint)}"
            )
        print(
            f"[SUMMARY] selected={len(jobs)} pending={len(pending)} "
            f"skipped={len(jobs) - len(pending)}"
        )
        return 0

    if not pending:
        print(f"[SUMMARY] selected={len(jobs)} pending=0 skipped={len(jobs)}")
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    work_queue: queue.Queue[tuple[MatrixJob, bool]] = queue.Queue()
    for pending_job in pending:
        work_queue.put(pending_job)
    print_lock = threading.Lock()
    failures: list[str] = []
    failures_lock = threading.Lock()
    worker_errors: list[str] = []

    def worker(gpu: str) -> None:
        while True:
            try:
                job, is_retry = work_queue.get_nowait()
            except queue.Empty:
                return
            try:
                resume_checkpoint = (
                    resolve_resume_checkpoint(
                        repository_root,
                        model=job.model,
                        loss=job.loss,
                        protocol_tag=job.protocol_tag,
                        seed=job.seed,
                    )
                    if is_retry
                    else None
                )
                command, environment_overrides = _job_launch_spec(
                    job,
                    launcher,
                    gpu,
                    resume_checkpoint=resume_checkpoint,
                )
                log_path = log_dir / f"{job.run_id}.log"
                manifest.update(
                    job,
                    "running",
                    gpu=gpu,
                    command=command,
                    log=str(log_path),
                    started_at=_utc_now(),
                    error=None,
                    return_code=None,
                    finished_at=None,
                )
                with print_lock:
                    print(f"[START gpu={gpu}] {job.run_id}")
                return_code = 1
                error: str | None = None
                try:
                    # Each retry gets a clean log so metric/error evidence never
                    # leaks forward from an older attempt.
                    with log_path.open("w", encoding="utf-8") as log_handle:
                        log_handle.write(
                            f"[{_utc_now()}] "
                            f"{_display_command(job, launcher, gpu, resume_checkpoint=resume_checkpoint)}\n"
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
                except Exception as exc:  # preserve launcher/OS failure status
                    error = f"{type(exc).__name__}: {exc}"
                status = (
                    "completed" if return_code == 0 and error is None else "failed"
                )
                fields: dict[str, Any] = {
                    "return_code": return_code,
                    "finished_at": _utc_now(),
                    "error": error,
                }
                manifest.update(job, status, **fields)
                if status == "failed":
                    with failures_lock:
                        failures.append(job.run_id)
                with print_lock:
                    print(f"[{status.upper()} gpu={gpu}] {job.run_id}")
            except Exception as exc:
                with failures_lock:
                    failures.append(job.run_id)
                    worker_errors.append(
                        f"{job.run_id}: {type(exc).__name__}: {exc}"
                    )
                with print_lock:
                    print(f"[ORCHESTRATOR-ERROR gpu={gpu}] {job.run_id}: {exc}")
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
        f"[SUMMARY] selected={len(jobs)} launched={len(pending)} "
        f"failed={len(failures)} orchestrator_errors={len(worker_errors)}"
    )
    return 1 if failures else 0


def print_status(manifest: RunManifest) -> None:
    snapshot = manifest.snapshot()
    counts: dict[str, int] = {}
    for record in snapshot["runs"].values():
        status = str(record.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    if not counts:
        print("No recorded runs.")
        return
    print(" ".join(f"{status}={counts[status]}" for status in sorted(counts)))
    for run_id, record in sorted(snapshot["runs"].items()):
        print(f"{record.get('status', 'unknown'):>9}  {run_id}")


def _parse_seed_override(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    try:
        seeds = [int(item.strip()) for item in raw.split(",") if item.strip()]
    except ValueError as exc:
        raise ConfigurationError("--seeds must be comma-separated integers") from exc
    if not seeds or any(seed < 0 for seed in seeds):
        raise ConfigurationError("--seeds must contain non-negative integers")
    if len(seeds) != len(set(seeds)):
        raise ConfigurationError("--seeds contains duplicates")
    return seeds


def _resolve_repository_path(raw: str, repository_root: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else repository_root / path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--gpus", help="comma-separated GPU worker IDs")
    parser.add_argument("--models", help="comma-separated model subset")
    parser.add_argument("--losses", help="comma-separated loss subset")
    parser.add_argument("--seeds", help="comma-separated seed override")
    parser.add_argument(
        "--pair",
        action="append",
        dest="pairs",
        metavar="MODEL:LOSS",
        help="repeat to select exact finalist pairs",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="allow AUTO_TEST=1; accepted only for the final stage",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="retry failed jobs, resuming an unambiguous local checkpoint",
    )
    parser.add_argument(
        "--retry-running",
        action="store_true",
        help="retry jobs marked running after confirming the old process died",
    )
    parser.add_argument("--manifest", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_matrix(args.config)
        models = _parse_csv_selection(args.models, config["models"], "models")
        losses = _parse_csv_selection(args.losses, config["losses"], "losses")
        seeds = _parse_seed_override(args.seeds)
        pairs = parse_pairs(args.pairs)
        gpus = parse_gpus(args.gpus if args.gpus is not None else config["gpus"])
        repository_root = REPOSITORY_ROOT
        state_dir = _resolve_repository_path(config["state_dir"], repository_root)
        manifest_path = args.manifest or state_dir / f"{args.stage}.json"
        launcher = _resolve_repository_path(config["launcher"], repository_root)

        def invoke() -> int:
            manifest = RunManifest(manifest_path)
            if args.status:
                print_status(manifest)
                return 0
            if not args.dry_run and not launcher.is_file():
                raise ConfigurationError(f"launcher does not exist: {launcher}")
            jobs = build_jobs(
                config,
                args.stage,
                models=models,
                losses=losses,
                seeds=seeds,
                pairs=pairs,
                allow_test=args.allow_test,
            )
            return execute_jobs(
                jobs,
                gpus=gpus,
                launcher=launcher,
                repository_root=repository_root,
                manifest=manifest,
                log_dir=state_dir / "logs" / args.stage,
                dry_run=args.dry_run,
                retry_failed=args.retry_failed,
                retry_running=args.retry_running,
            )

        if args.dry_run or args.status:
            return invoke()
        lock_path = manifest_path.with_suffix(manifest_path.suffix + ".lock")
        with exclusive_file_lock(lock_path):
            return invoke()
    except ConfigurationError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
