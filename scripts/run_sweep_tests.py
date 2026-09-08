#!/usr/bin/env python3
"""Evaluate completed sweep checkpoints on a pool of GPUs.

The training matrix deliberately keeps test-set access disabled.  This runner
performs the explicit post-hoc step: it waits for completed training manifests,
selects each run's validation-best checkpoint, invokes ``eval_checkpoint.sh``,
and maintains a durable state file plus CSV/Markdown result tables.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import datetime as dt
import hashlib
import io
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
import time
from typing import Any, Mapping, Sequence

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAINING_STATE = REPOSITORY_ROOT / "save/orchestration/matrix/sweep.json"
DEFAULT_MATRIX_CONFIG = REPOSITORY_ROOT / "experiments/matrix.yaml"
DEFAULT_STATE_DIR = REPOSITORY_ROOT / "save/orchestration/evaluation/sweep-test"
DEFAULT_EVALUATION_ROOT = REPOSITORY_ROOT / "save/evaluations"
DEFAULT_LAUNCHER = REPOSITORY_ROOT / "eval_checkpoint.sh"
TERMINAL_TRAINING_STATUSES = {"completed", "failed"}
TERMINAL_EVALUATION_STATUSES = {"completed", "failed"}
SCHEMA_VERSION = 1
WANDB_URL_RE = re.compile(r"https://wandb\.ai/[^\s\x1b]+")

METRIC_COLUMNS = (
    "test_map_macro",
    "test_mauroc_macro",
    "test_micro_ap",
    "test_micro_auroc",
    "test_f1_macro_0p5",
    "test_f1_micro_0p5",
    "test_f1_macro_valopt",
    "test_f1_micro_valopt",
    "test_head_map",
    "test_medium_map",
    "test_tail_map",
    "test_head_tail_ap_gap",
    "test_brier_balanced_macro",
    "test_ece_macro",
)


class ConfigurationError(ValueError):
    """Raised when experiment provenance is incomplete or ambiguous."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _resolve(path: str | Path, root: Path = REPOSITORY_ROOT) -> Path:
    candidate = Path(path).expanduser()
    return (candidate if candidate.is_absolute() else root / candidate).resolve()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigurationError(f"JSON root must be an object: {path}")
    return payload


def _atomic_text(path: Path, content: str) -> None:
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
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_text(
        path,
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_gpus(raw: str) -> tuple[str, ...]:
    gpus = tuple(part.strip() for part in raw.split(","))
    if (
        not gpus
        or any(not gpu or not gpu.isascii() or not gpu.isdigit() for gpu in gpus)
        or len(gpus) != len(set(gpus))
    ):
        raise ConfigurationError("--gpus must be distinct comma-separated numeric IDs")
    return gpus


def _safe_eval_args(arguments: Sequence[Any]) -> tuple[str, ...]:
    allowed = re.compile(
        r"^--model\.(?:loss_kwargs\.[A-Za-z0-9_.-]+|lambda_m|lambda_b|htb_gamma)="
    )
    values = tuple(str(argument) for argument in arguments)
    unsupported = [argument for argument in values if not allowed.match(argument)]
    if unsupported:
        raise ConfigurationError(
            "training overrides are not safe standalone-evaluation arguments: "
            + ", ".join(unsupported)
        )
    return values


@dataclasses.dataclass(frozen=True)
class EvaluationJob:
    training_run_id: str
    model: str
    loss: str
    seed: int
    protocol: str
    data_dir: Path
    run_dir: Path
    checkpoint: Path
    checkpoint_sha256: str
    validation_map: float | None
    metrics_path: Path
    extra_args: tuple[str, ...] = ()

    @property
    def job_id(self) -> str:
        return f"test-{self.training_run_id}-ckpt-{self.checkpoint_sha256[:12]}"

    @property
    def compact_training_id(self) -> str:
        return self.training_run_id.rsplit("-", 1)[-1]

    def command(self, launcher: Path, gpu: str) -> list[str]:
        return [
            str(launcher),
            self.model,
            self.loss,
            str(self.checkpoint),
            gpu,
            "test",
            *self.extra_args,
        ]

    def environment(self, *, use_wandb: bool, wandb_mode: str) -> dict[str, str]:
        environment = os.environ.copy()
        environment["CXR_DATA_DIR"] = str(self.data_dir)
        environment["CXR_USE_WANDB"] = "1" if use_wandb else "0"
        environment["CXR_WANDB_CHECKPOINT_SHA256"] = self.checkpoint_sha256
        if not use_wandb:
            return environment

        source_match = re.search(r"src([0-9a-fA-F]+)", self.protocol)
        source = source_match.group(1) if source_match else "unknown"
        run_label = f"{self.training_run_id}-ckpt-{self.checkpoint_sha256[:12]}"
        environment.update(
            WANDB_MODE=wandb_mode,
            WANDB_NAME=(
                f"sweep-test__{self.model}__{self.loss}__s{self.seed}__"
                f"run-{self.compact_training_id}__ckpt-{self.checkpoint_sha256[:12]}"
            ),
            WANDB_RUN_GROUP=f"cxrlt-v2__matrix-sweep-test__src-{source}",
            WANDB_JOB_TYPE="matrix-sweep-test",
            WANDB_TAGS=(
                f"cxr-lt,v2,stage-sweep-test,mode-test,model-{self.model},"
                f"loss-{self.loss},seed-{self.seed},training-run-{self.training_run_id},"
                f"checkpoint-{self.checkpoint_sha256[:12]},protocol-{self.protocol}"
            ),
            CXR_WANDB_STAGE="sweep-test",
            CXR_WANDB_GROUP=f"cxrlt-v2__matrix-sweep-test__src-{source}",
            CXR_WANDB_RUN_LABEL=run_label,
            CXR_WANDB_JOB_TYPE="matrix-sweep-test",
            CXR_WANDB_TRAINING_RUN=self.training_run_id,
        )
        return environment


def _matching_run_dir(
    repository_root: Path,
    *,
    model: str,
    loss: str,
    protocol: str,
    seed: int,
) -> tuple[Path, dict[str, Any]]:
    base = (
        repository_root
        / "save/cxrlt-v2"
        / model
        / loss
        / f"protocol_{protocol}"
    )
    matches: list[tuple[Path, dict[str, Any]]] = []
    for manifest_path in sorted(base.glob(f"trial_*/seed_{seed}/manifest.json")):
        manifest = _load_json(manifest_path)
        identity = manifest.get("identity", {})
        if (
            manifest.get("status") == "completed"
            and manifest.get("seed") == seed
            and identity.get("model") == model
            and identity.get("loss") == loss
            and identity.get("protocol") == protocol
        ):
            matches.append((manifest_path.parent, manifest))
    if len(matches) != 1:
        raise ConfigurationError(
            f"expected one completed run directory for {model}/{loss}/seed-{seed}/"
            f"{protocol}, found {len(matches)}"
        )
    return matches[0]


def discover_completed_jobs(
    training_state_path: Path,
    *,
    repository_root: Path = REPOSITORY_ROOT,
    evaluation_root: Path = DEFAULT_EVALUATION_ROOT,
) -> tuple[list[EvaluationJob], dict[str, Any]]:
    training_state = _load_json(training_state_path)
    runs = training_state.get("runs")
    if not isinstance(runs, dict):
        raise ConfigurationError(f"training state has no runs mapping: {training_state_path}")

    jobs: list[EvaluationJob] = []
    for training_run_id, record in sorted(runs.items()):
        if not isinstance(record, dict) or record.get("status") != "completed":
            continue
        identity = record.get("job")
        if not isinstance(identity, dict):
            raise ConfigurationError(f"training record has no job identity: {training_run_id}")
        try:
            model = str(identity["model"])
            loss = str(identity["loss"])
            seed = int(identity["seed"])
            protocol = str(identity["protocol_tag"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"invalid training job identity: {training_run_id}"
            ) from exc
        run_dir, manifest = _matching_run_dir(
            repository_root,
            model=model,
            loss=loss,
            protocol=protocol,
            seed=seed,
        )
        summary_path = run_dir / "summary.json"
        summary = _load_json(summary_path)
        if summary.get("status") != "completed":
            raise ConfigurationError(
                f"completed training record has incomplete summary: {summary_path}"
            )
        raw_checkpoint = summary.get("best_checkpoint")
        if not isinstance(raw_checkpoint, str) or not raw_checkpoint:
            raise ConfigurationError(f"summary has no best checkpoint: {summary_path}")
        checkpoint = _resolve(raw_checkpoint, repository_root)
        if not checkpoint.is_file():
            raise ConfigurationError(f"best checkpoint does not exist: {checkpoint}")
        data_dir = _resolve(str(manifest.get("data_dir", "")), repository_root)
        if not data_dir.is_dir():
            raise ConfigurationError(f"training data directory does not exist: {data_dir}")
        checkpoint_sha256 = _sha256_file(checkpoint)
        metrics_path = (
            evaluation_root
            / model
            / loss
            / "test"
            / f"checkpoint_{checkpoint_sha256}"
            / "test_metrics.json"
        )
        validation_map = summary.get("best_score")
        if not isinstance(validation_map, (int, float)):
            validation_map = None
        jobs.append(
            EvaluationJob(
                training_run_id=training_run_id,
                model=model,
                loss=loss,
                seed=seed,
                protocol=protocol,
                data_dir=data_dir,
                run_dir=run_dir,
                checkpoint=checkpoint,
                checkpoint_sha256=checkpoint_sha256,
                validation_map=(
                    None if validation_map is None else float(validation_map)
                ),
                metrics_path=metrics_path,
                extra_args=_safe_eval_args(identity.get("extra_args", [])),
            )
        )
    return jobs, training_state


def expected_training_jobs(matrix_config_path: Path, stage: str = "sweep") -> int:
    try:
        config = yaml.safe_load(matrix_config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"cannot read matrix config {matrix_config_path}: {exc}") from exc
    if not isinstance(config, dict) or not isinstance(config.get("stages"), dict):
        raise ConfigurationError(f"invalid matrix config: {matrix_config_path}")
    stage_config = config["stages"].get(stage)
    if not isinstance(stage_config, dict):
        raise ConfigurationError(f"matrix has no stage {stage!r}")
    models = stage_config.get("models", config.get("models"))
    losses = stage_config.get("losses", config.get("losses"))
    seeds = stage_config.get("seeds")
    if not all(isinstance(value, list) and value for value in (models, losses, seeds)):
        raise ConfigurationError(f"matrix stage {stage!r} has invalid dimensions")
    return len(models) * len(losses) * len(seeds)


class EvaluationState:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        if path.exists():
            self._data = _load_json(path)
            if self._data.get("schema_version") != SCHEMA_VERSION:
                raise ConfigurationError(f"unsupported evaluation state schema: {path}")
        else:
            self._data = {"schema_version": SCHEMA_VERSION, "runs": {}}
        if not isinstance(self._data.get("runs"), dict):
            raise ConfigurationError(f"evaluation state has no runs mapping: {path}")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._data))

    def status(self, job_id: str) -> str | None:
        with self._lock:
            record = self._data["runs"].get(job_id)
            return None if record is None else record.get("status")

    def update(self, job: EvaluationJob, status: str, **fields: Any) -> None:
        with self._lock:
            previous = self._data["runs"].get(job.job_id, {})
            record = {
                **previous,
                "job_id": job.job_id,
                "training_run_id": job.training_run_id,
                "model": job.model,
                "loss": job.loss,
                "seed": job.seed,
                "protocol": job.protocol,
                "run_dir": str(job.run_dir),
                "checkpoint": str(job.checkpoint),
                "checkpoint_sha256": job.checkpoint_sha256,
                "validation_map": job.validation_map,
                "metrics_path": str(job.metrics_path),
                "status": status,
                "created_at": previous.get("created_at", _utc_now()),
                "updated_at": _utc_now(),
                **fields,
            }
            self._data["runs"][job.job_id] = record
            _atomic_json(self.path, self._data)


def _completed_metrics(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = _load_json(path)
    if payload.get("status") != "completed" or not isinstance(payload.get("metrics"), dict):
        return None
    return payload


def _wandb_url(log_path: Path) -> str | None:
    try:
        content = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    matches = WANDB_URL_RE.findall(content)
    return matches[-1].rstrip(".,)") if matches else None


def _format_number(value: Any) -> str:
    return f"{value:.5f}" if isinstance(value, (int, float)) else ""


def write_result_tables(state: Mapping[str, Any], state_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for record in state.get("runs", {}).values():
        if not isinstance(record, dict):
            continue
        metrics_payload = None
        metrics_path = Path(str(record.get("metrics_path", "")))
        if record.get("status") == "completed" and metrics_path.is_file():
            metrics_payload = _completed_metrics(metrics_path)
        metrics = {} if metrics_payload is None else metrics_payload["metrics"]
        row = {
            "model": record.get("model"),
            "loss": record.get("loss"),
            "seed": record.get("seed"),
            "status": record.get("status"),
            "validation_map": record.get("validation_map"),
            **{name: metrics.get(name) for name in METRIC_COLUMNS},
            "training_run_id": record.get("training_run_id"),
            "checkpoint_sha256": record.get("checkpoint_sha256"),
            "checkpoint": record.get("checkpoint"),
            "metrics_path": record.get("metrics_path"),
            "wandb_url": record.get("wandb_url"),
            "error": record.get("error"),
        }
        rows.append(row)
    rows.sort(key=lambda row: (str(row["model"]), str(row["loss"]), int(row["seed"] or 0)))

    fieldnames = [
        "model",
        "loss",
        "seed",
        "status",
        "validation_map",
        *METRIC_COLUMNS,
        "training_run_id",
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
        "Model",
        "Loss",
        "Seed",
        "Status",
        "Val mAP",
        "Test mAP",
        "Test mAUROC",
        "F1@0.5",
        "F1 val-opt",
        "Head mAP",
        "Medium mAP",
        "Tail mAP",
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
                    str(row.get("model") or ""),
                    str(row.get("loss") or ""),
                    str(row.get("seed") or ""),
                    str(row.get("status") or ""),
                    _format_number(row.get("validation_map")),
                    _format_number(row.get("test_map_macro")),
                    _format_number(row.get("test_mauroc_macro")),
                    _format_number(row.get("test_f1_macro_0p5")),
                    _format_number(row.get("test_f1_macro_valopt")),
                    _format_number(row.get("test_head_map")),
                    _format_number(row.get("test_medium_map")),
                    _format_number(row.get("test_tail_map")),
                    f"[run]({url})" if url else "",
                )
            )
            + " |"
        )
    _atomic_text(state_dir / "results.md", "\n".join(markdown) + "\n")


@contextlib.contextmanager
def exclusive_lock(path: Path):
    try:
        import fcntl
    except ImportError as exc:  # pragma: no cover - Linux execution contract
        raise ConfigurationError("process locking requires fcntl") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConfigurationError(f"another sweep-test runner holds {path}") from exc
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


def _run_jobs(
    jobs: Sequence[EvaluationJob],
    *,
    gpus: Sequence[str],
    launcher: Path,
    repository_root: Path,
    evaluation_root: Path,
    state: EvaluationState,
    state_dir: Path,
    use_wandb: bool,
    wandb_mode: str,
) -> None:
    work: queue.Queue[EvaluationJob] = queue.Queue()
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
                    result = subprocess.run(
                        command,
                        cwd=repository_root,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                return_code = result.returncode
                if return_code != 0:
                    error = f"evaluation launcher exited with code {return_code}"
                elif _completed_metrics(job.metrics_path) is None:
                    error = "launcher succeeded without a completed test_metrics.json"
            except Exception as exc:  # keep every worker failure durable
                error = f"{type(exc).__name__}: {exc}"

            if error is None:
                url = _wandb_url(log_path)
                state.update(
                    job,
                    "completed",
                    gpu=gpu,
                    return_code=return_code,
                    finished_at=_utc_now(),
                    wandb_url=url,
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

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def _pending_jobs(
    jobs: Sequence[EvaluationJob],
    state: EvaluationState,
    *,
    retry_failed: bool,
) -> list[EvaluationJob]:
    pending: list[EvaluationJob] = []
    for job in jobs:
        metrics = _completed_metrics(job.metrics_path)
        if metrics is not None:
            if state.status(job.job_id) != "completed":
                state.update(job, "completed", finished_at=metrics.get("finished_at"))
            continue
        status = state.status(job.job_id)
        if status == "completed":
            raise ConfigurationError(
                f"state says completed but metrics are missing: {job.metrics_path}"
            )
        if status == "failed" and not retry_failed:
            continue
        pending.append(job)
    return pending


def _training_is_terminal(training_state: Mapping[str, Any], expected: int) -> bool:
    runs = training_state.get("runs", {})
    return (
        isinstance(runs, dict)
        and len(runs) == expected
        and all(
            isinstance(record, dict)
            and record.get("status") in TERMINAL_TRAINING_STATUSES
            for record in runs.values()
        )
    )


def _all_completed_training_evaluations_terminal(
    jobs: Sequence[EvaluationJob], state: EvaluationState
) -> bool:
    return all(state.status(job.job_id) in TERMINAL_EVALUATION_STATUSES for job in jobs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="comma-separated evaluation GPUs")
    parser.add_argument("--training-state", default=str(DEFAULT_TRAINING_STATE))
    parser.add_argument("--matrix-config", default=str(DEFAULT_MATRIX_CONFIG))
    parser.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    parser.add_argument("--evaluation-root", default=str(DEFAULT_EVALUATION_ROOT))
    parser.add_argument("--launcher", default=str(DEFAULT_LAUNCHER))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-mode", default="online", choices=("online", "offline"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        gpus = parse_gpus(arguments.gpus)
        training_state_path = _resolve(arguments.training_state)
        matrix_config_path = _resolve(arguments.matrix_config)
        state_dir = _resolve(arguments.state_dir)
        evaluation_root = _resolve(arguments.evaluation_root)
        launcher = _resolve(arguments.launcher)
        if not launcher.is_file():
            raise ConfigurationError(f"evaluation launcher does not exist: {launcher}")
        if arguments.poll_seconds <= 0:
            raise ConfigurationError("--poll-seconds must be positive")
        expected = expected_training_jobs(matrix_config_path)

        if arguments.dry_run:
            jobs, training_state = discover_completed_jobs(
                training_state_path,
                evaluation_root=evaluation_root,
            )
            print(
                f"[DRY-RUN] completed training jobs={len(jobs)} "
                f"recorded={len(training_state.get('runs', {}))} expected={expected}"
            )
            for index, job in enumerate(jobs):
                gpu = gpus[index % len(gpus)]
                print(
                    f"[DRY-RUN gpu={gpu}] {job.job_id}: "
                    f"{shlex.join(job.command(launcher, gpu))}"
                )
            return 0

        state_dir.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(state_dir / ".runner.lock"):
            state = EvaluationState(state_dir / "state.json")
            retry_failed = arguments.retry_failed
            while True:
                jobs, training_state = discover_completed_jobs(
                    training_state_path,
                    evaluation_root=evaluation_root,
                )
                pending = _pending_jobs(
                    jobs, state, retry_failed=retry_failed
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
                    # --retry-failed means one retry of failures inherited from a
                    # previous invocation, not an unbounded hot retry loop.
                    retry_failed = False

                terminal = _training_is_terminal(training_state, expected)
                evaluations_terminal = _all_completed_training_evaluations_terminal(
                    jobs, state
                )
                if not arguments.watch or (terminal and evaluations_terminal):
                    break
                print(
                    f"[WAIT] evaluated={sum(state.status(job.job_id) == 'completed' for job in jobs)} "
                    f"completed-training={len(jobs)} expected={expected}",
                    flush=True,
                )
                time.sleep(arguments.poll_seconds)

            final = state.snapshot()
            write_result_tables(final, state_dir)
            failures = [
                record
                for record in final["runs"].values()
                if record.get("status") == "failed"
            ]
            print(
                f"[RESULTS] {state_dir / 'results.csv'}\n"
                f"[TABLE] {state_dir / 'results.md'}"
            )
            return 1 if failures else 0
    except (ConfigurationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
