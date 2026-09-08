#!/usr/bin/env python3
"""Finish Basic v7, test seed-42 winners, then train two seed replicas.

Every ``tune.py`` child calls ``run_experiment.sh`` with ``AUTO_TEST=0``.
Each loss starts its seed-43/44 replicas as soon as its validation winner is
immutable.  Official test and development evaluation run independently on
GPUs 2 and 3 during overnight gaps and never gate replica training.

The existing v7 studies keep ownership of GPUs 4 (MFM), 5/6 (PGL), and 7
(DR) until their durable states are complete.  GPU 1 joins the shared worker
pool immediately; GPUs 4--7 join it as their original studies finish.  GPUs
0, 2, and 3 are deliberately excluded.  PGL is recovered only after its two
orphaned trainers release GPUs 5 and 6.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

import yaml

try:
    from scripts.evaluation_schedule import legacy_evaluation_disabled
except ModuleNotFoundError:
    from evaluation_schedule import legacy_evaluation_disabled

try:
    from scripts.run_matrix import ConfigurationError, REPOSITORY_ROOT, exclusive_file_lock
    from scripts import tune as tune_module
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from run_matrix import ConfigurationError, REPOSITORY_ROOT, exclusive_file_lock  # type: ignore
    import tune as tune_module  # type: ignore


BASE_ROOT = REPOSITORY_ROOT / "save/orchestration/tuning/all-loss-grid-v7"
OUTPUT_ROOT = REPOSITORY_ROOT / "save/orchestration/training/basic-v7-completion"
CONFIG_ROOT = OUTPUT_ROOT / "configs"
STATE_ROOT = OUTPUT_ROOT / "states"
LOG_ROOT = OUTPUT_ROOT / "logs"
CAMPAIGN_STATE = OUTPUT_ROOT / "campaign.json"
TUNER = REPOSITORY_ROOT / "scripts/tune.py"
TEST_RUNNER = REPOSITORY_ROOT / "scripts/run_tuned_tests.py"
PYTHON = REPOSITORY_ROOT / ".conda/bin/python"
EVALUATION_ROOTS = {
    "test": REPOSITORY_ROOT / "save/orchestration/evaluations/all-loss-grid-v7-completed8-remaining4",
    "development": REPOSITORY_ROOT / "save/orchestration/evaluations/all-loss-grid-v7-completed8-remaining4-development",
}
EVALUATION_OUTPUT_ROOT = REPOSITORY_ROOT / "save/evaluations"
EVALUATION_SPLITS = ("test", "development")
AUTO_EVALUATION = not legacy_evaluation_disabled()

LOSSES = ("bce", "hill", "focal", "cb", "db", "asl", "apl", "ral", "mfm", "pgl", "dr")
# Seed 42 is the completed selection run; use the next two integers for the
# preregistered independent reruns.  The transparent sequence is easier to
# audit than unexplained carry-over seeds from an unrelated campaign.
FINAL_SEEDS = (43, 44)
METRIC = {"name": "val_map_macro", "mode": "max"}
EARLY_STOPPING = {
    "enabled": True,
    "patience": 3,
    "min_delta": 1.0e-4,
    "check_finite": True,
    "reset_on_promotion": False,
}
REFINEMENTS: dict[str, tuple[dict[str, float], ...]] = {
    "asl": (
        {"model.loss_kwargs.gamma_neg": 8.0, "model.loss_kwargs.gamma_pos": 1.0},
    ),
    "hill": (
        {"model.loss_kwargs.lamb": 2.0, "model.loss_kwargs.gamma": 4.0},
    ),
    "pgl": (
        {
            "model.loss_kwargs.positive_logit_scale": 4.0,
            "model.loss_kwargs.negative_logit_scale": 8.0,
            "model.loss_kwargs.group_fraction": 0.2,
        },
    ),
}
ALLOWED_GPUS = frozenset({"1", "4", "5", "6", "7"})
EVALUATION_GPUS = ("2", "3")
EXTERNAL_GPU_OWNERS = {"4": "mfm", "5": "pgl", "6": "pgl", "7": "dr"}
RECOVERY_GPUS = {"mfm": ("4",), "pgl": ("5", "6"), "dr": ("7",)}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = handle.name
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink()
            except FileNotFoundError:
                pass


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigurationError(f"JSON root is not a mapping: {path}")
    return payload


def _digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _single_match(pattern: str) -> Path:
    matches = sorted(BASE_ROOT.glob(pattern))
    if len(matches) != 1:
        raise ConfigurationError(f"expected one match for {pattern}, got {len(matches)}")
    return matches[0]


def original_state(loss: str) -> Path:
    return _single_match(f"states/basic__{loss}__*.json")


def original_config(loss: str) -> Path:
    return _single_match(f"configs/basic__{loss}__*.yaml")


def _rung_trials(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rungs = payload.get("rungs")
    if not isinstance(rungs, Mapping) or "20" not in rungs:
        return []
    rung = rungs["20"]
    if not isinstance(rung, Mapping) or not isinstance(rung.get("trials"), Mapping):
        return []
    return [record for record in rung["trials"].values() if isinstance(record, Mapping)]


def state_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    payload = _load_json(path)
    candidates = payload.get("candidates")
    trials = _rung_trials(payload)
    best = payload.get("best")
    return bool(
        isinstance(candidates, list)
        and len(candidates) > 0
        and len(trials) == len(candidates)
        and all(record.get("status") == "completed" for record in trials)
        and isinstance(best, Mapping)
        and isinstance(best.get("candidate_id"), str)
        and isinstance(best.get("metric"), (int, float))
    )


def state_has_failed(path: Path) -> bool:
    if not path.is_file():
        return False
    return any(record.get("status") == "failed" for record in _rung_trials(_load_json(path)))


def state_has_running(path: Path) -> bool:
    if not path.is_file():
        return False
    return any(record.get("status") == "running" for record in _rung_trials(_load_json(path)))


def state_may_launch_more(path: Path) -> bool:
    """Return whether the owning tuner may still start another GPU process."""

    if not path.is_file():
        return True
    payload = _load_json(path)
    candidates = payload.get("candidates")
    trials = _rung_trials(payload)
    if not isinstance(candidates, list) or len(trials) < len(candidates):
        return True
    return any(record.get("status") == "failed" for record in trials)


def state_running_gpus(path: Path) -> set[str]:
    """Return GPUs assigned to durable running records in a tuning state."""

    if not path.is_file():
        return set()
    return {
        str(record["gpu"])
        for record in _rung_trials(_load_json(path))
        if record.get("status") == "running" and record.get("gpu") is not None
    }


def completed_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for record in _rung_trials(_load_json(path)):
        metric = record.get("metric")
        parameters = record.get("parameters")
        if record.get("status") == "completed" and isinstance(metric, (int, float)) and isinstance(parameters, Mapping):
            records.append({
                "candidate_id": record.get("candidate_id"),
                "metric": float(metric),
                "parameters": dict(parameters),
                "state": str(path),
            })
    return records


def _base_fixed(loss: str) -> dict[str, Any]:
    raw = yaml.safe_load(original_config(loss).read_text(encoding="utf-8"))
    fixed = raw.get("fixed_parameters") if isinstance(raw, Mapping) else None
    if not isinstance(fixed, Mapping):
        raise ConfigurationError(f"original config has no fixed parameters: {loss}")
    return dict(fixed)


def refinement_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for loss, rows in REFINEMENTS.items():
        base = _base_fixed(loss)
        for index, row in enumerate(rows, start=1):
            parameters = {**base, **row}
            tag = _digest(parameters)[:12]
            jobs.append({
                "kind": "refinement", "loss": loss, "index": index,
                "parameters": parameters,
                "config": CONFIG_ROOT / f"refine-{loss}-{index}-{tag}.yaml",
                "state": STATE_ROOT / f"refine-{loss}-{index}-{tag}.json",
                "log": LOG_ROOT / f"refine-{loss}-{index}-{tag}.log",
            })
    return jobs


def final_winner(loss: str, refinements: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    source = original_state(loss)
    if not state_complete(source):
        return None
    records = completed_records(source)
    if loss in REFINEMENTS:
        relevant = [job for job in refinements if job["loss"] == loss]
        if not relevant or not all(state_complete(Path(job["state"])) for job in relevant):
            return None
        for job in relevant:
            records.extend(completed_records(Path(job["state"])))
    if not records:
        return None
    return max(records, key=lambda record: (record["metric"], str(record["candidate_id"])))


def _one_candidate_config(name: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "study": {
            "name": name,
            "strategy": "grid",
            "max_grid_size": 1,
            "state_dir": str(STATE_ROOT.relative_to(REPOSITORY_ROOT)),
        },
        "metric": dict(METRIC),
        "successive_halving": {"budgets": [20], "reduction_factor": 3},
        "early_stopping": dict(EARLY_STOPPING),
        "fixed_parameters": dict(parameters),
        "parameters": {},
        "grid_candidates": [{}],
    }


def _write_config(path: Path, payload: Mapping[str, Any]) -> None:
    rendered = yaml.safe_dump(dict(payload), sort_keys=False)
    if path.is_file():
        existing = yaml.safe_load(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise ConfigurationError(f"generated config changed after freeze: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")


def seed_job(loss: str, seed: int, winner: Mapping[str, Any]) -> dict[str, Any]:
    parameters = dict(winner["parameters"])
    signature = _digest(parameters)[:12]
    return {
        "kind": "seed", "loss": loss, "seed": seed,
        "parameters": parameters,
        "winner_metric": winner["metric"],
        "winner_state": winner["state"],
        "config": CONFIG_ROOT / f"seed-{loss}-frozen-{signature}.yaml",
        "state": STATE_ROOT / f"seed-{seed}-{loss}-frozen-{signature}.json",
        "log": LOG_ROOT / f"seed-{seed}-{loss}-frozen-{signature}.log",
    }


def _gpu_free(gpu: str, memory_threshold_mib: int) -> bool:
    try:
        pids = subprocess.run(
            ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True,
        )
        memory = subprocess.run(
            ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True,
        )
    except OSError:
        return False
    if pids.returncode != 0 or memory.returncode != 0 or pids.stdout.strip():
        return False
    try:
        return int(memory.stdout.strip()) < memory_threshold_mib
    except ValueError:
        return False


def _tuner_for_state_alive(state: Path) -> bool:
    """Return whether a live tune.py parent still owns this exact state."""

    needle = str(state.resolve()).encode()
    proc = Path("/proc")
    try:
        entries = tuple(proc.iterdir())
    except OSError:
        return True  # fail closed: never launch a duplicate tuner
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes()
        except (OSError, PermissionError):
            continue
        if b"scripts/tune.py" in command and needle in command:
            return True
    return False


def _adopt_finished_running_trials(loss: str, state_path: Path) -> int:
    """Adopt completed local summaries left behind by a dead tuner parent.

    This is deliberately conservative: it only touches records still marked
    running, requires the owning tune.py process to be gone, and relies on
    tune.py's own protocol-tag, metric, and early-stopping provenance checks.
    No checkpoint is executed.
    """

    if _tuner_for_state_alive(state_path):
        return 0
    config = tune_module.load_search_space(original_config(loss))
    candidates = tune_module.generate_candidates(config, "basic", loss)
    payload = _load_json(state_path)
    identity = payload.get("identity")
    if not isinstance(identity, Mapping):
        raise ConfigurationError(f"tuning state has no identity: {state_path}")
    adopted = 0
    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    with exclusive_file_lock(lock_path):
        state = tune_module.TuningState(
            state_path,
            identity=identity,
            candidates=candidates,
            budgets=config["successive_halving"]["budgets"],
        )
        snapshot = state.snapshot()
        source_fingerprint = str(snapshot["identity"].get("training_source_fingerprint", ""))
        config_digest = str(snapshot["identity"].get("config_digest", ""))
        lookup = {candidate.candidate_id: candidate for candidate in candidates}
        candidate_ids = list(snapshot["rungs"]["20"]["candidate_ids"])
        trials = tune_module.trials_for_ids(
            candidate_ids,
            lookup,
            budget=20,
            model="basic",
            loss=loss,
            seed=42,
            study_name=config["study"]["name"],
            source_fingerprint=source_fingerprint,
            config_digest=config_digest,
            metric_name=config["metric"]["name"],
            metric_mode=config["metric"]["mode"],
            selection_policy=config.get("selection_policy"),
            early_stopping=config.get("early_stopping"),
        )
        log_dir = state_path.parent / "logs" / state_path.stem
        metric_dir = tune_module.study_metric_dir(state)
        for trial in trials:
            if state.trial_status(20, trial.trial_id) != "running":
                continue
            score, source = tune_module.discover_metric(
                trial,
                metric_name=config["metric"]["name"],
                metric_mode=config["metric"]["mode"],
                repository_root=REPOSITORY_ROOT,
                metric_dir=metric_dir,
                log_path=log_dir / f"{trial.trial_id}.log",
            )
            if score is None or source is None:
                continue
            early_details = tune_module.early_stopping_summary_details(
                trial, source, score=score
            )
            if config.get("early_stopping", {}).get("enabled") is True and early_details is None:
                continue
            state.update_trial(
                trial,
                "completed",
                return_code=0,
                finished_at=_utc_now(),
                error=None,
                metric=score,
                metric_source=source,
                selection_details=None,
                early_stopping_details=early_details,
                metric_recorded_at=_utc_now(),
                adopted_completed_output=True,
            )
            adopted += 1
    return adopted


def _command(job: Mapping[str, Any], gpu: str, *, retry: bool = False) -> list[str]:
    command = [
        str(PYTHON), str(TUNER), "--config", str(job["config"]),
        "--model", "basic", "--loss", str(job["loss"]), "--gpus", gpu,
        "--seed", str(job.get("seed", 42)), "--state", str(job["state"]),
    ]
    if retry or state_has_failed(Path(job["state"])):
        command.append("--retry-failed")
    if retry or state_has_running(Path(job["state"])):
        command.append("--retry-running")
    return command


def _campaign_snapshot() -> dict[str, Any]:
    if CAMPAIGN_STATE.is_file():
        return _load_json(CAMPAIGN_STATE)
    return {
        "schema_version": 1,
        "created_at": _utc_now(),
        "tests_enabled": True,
        "seed42_test_required_before_replicates": False,
        "replica_start_policy": "per-loss-after-winner",
        "final_seeds": list(FINAL_SEEDS),
        "refinements": REFINEMENTS,
        "frozen_winners": {},
        "events": [],
    }


def _event(campaign: dict[str, Any], event: str, **fields: Any) -> None:
    campaign.setdefault("events", []).append({"at": _utc_now(), "event": event, **fields})
    campaign["updated_at"] = _utc_now()
    _atomic_json_write(CAMPAIGN_STATE, campaign)


def _freeze_winner(campaign: dict[str, Any], loss: str, winner: Mapping[str, Any]) -> None:
    record = {
        "loss": loss,
        "metric": winner["metric"],
        "parameters": winner["parameters"],
        "parameters_sha256": _digest(winner["parameters"]),
        "source_state": winner["state"],
    }
    existing = campaign.setdefault("frozen_winners", {}).get(loss)
    if existing is not None and existing != record:
        raise ConfigurationError(f"frozen winner changed for {loss}")
    if existing is None:
        campaign["frozen_winners"][loss] = record
        _event(campaign, "winner_frozen", loss=loss, metric=winner["metric"], source=winner["state"])


def _print_status(gpus: Sequence[str]) -> None:
    refinements = refinement_jobs()
    print(f"evaluation={'automatic-overnight' if AUTO_EVALUATION else 'external-single-queue'} replica_start=per-loss-after-winner final_seeds=43,44")
    for loss in LOSSES:
        source = original_state(loss)
        status = "completed" if state_complete(source) else ("failed" if state_has_failed(source) else "running")
        winner = final_winner(loss, refinements)
        print(f"{loss:>5} original={status:>9} final_winner={'ready' if winner else 'pending'}")
    completed = 0
    total = len(LOSSES) * len(FINAL_SEEDS)
    if CAMPAIGN_STATE.is_file():
        campaign = _load_json(CAMPAIGN_STATE)
        for loss, frozen in campaign.get("frozen_winners", {}).items():
            for seed in FINAL_SEEDS:
                job = seed_job(loss, seed, {
                    "parameters": frozen["parameters"], "metric": frozen["metric"],
                    "state": frozen["source_state"],
                })
                completed += int(state_complete(Path(job["state"])))
    print(f"seed_fits={completed}/{total}")
    for evaluation_split in EVALUATION_SPLITS:
        print(
            f"seed42_{evaluation_split}="
            f"{'completed' if _evaluation_complete(evaluation_split) else 'pending'}"
        )
    print("gpu_free=" + ",".join(gpu for gpu in gpus if _gpu_free(gpu, 1024)))


def _evaluation_complete(evaluation_split: str) -> bool:
    state_path = EVALUATION_ROOTS[evaluation_split] / "state.json"
    if not state_path.is_file() or not CAMPAIGN_STATE.is_file():
        return False
    payload = _load_json(state_path)
    runs = payload.get("runs")
    frozen = _load_json(CAMPAIGN_STATE).get("frozen_winners")
    if not isinstance(runs, Mapping) or not isinstance(frozen, Mapping):
        return False
    if any(loss not in frozen for loss in LOSSES):
        return False
    for loss in LOSSES:
        winner = frozen[loss]
        if not isinstance(winner, Mapping) or not isinstance(winner.get("source_state"), str):
            return False
        expected_source = str(Path(winner["source_state"]).expanduser().resolve())
        if not any(
            isinstance(record, Mapping)
            and record.get("loss") == loss
            and record.get("status") == "completed"
            and isinstance(record.get("source_state"), str)
            and str(Path(record["source_state"]).expanduser().resolve()) == expected_source
            for record in runs.values()
        ):
            return False
    return True


def _completed_replica_states(campaign: Mapping[str, Any]) -> list[Path]:
    frozen = campaign.get("frozen_winners")
    if not isinstance(frozen, Mapping):
        return []
    states: list[Path] = []
    for loss in LOSSES:
        winner = frozen.get(loss)
        if not isinstance(winner, Mapping):
            continue
        frozen_winner = {
            "parameters": winner.get("parameters"),
            "metric": winner.get("metric"),
            "state": winner.get("source_state"),
        }
        if not isinstance(frozen_winner["parameters"], Mapping):
            continue
        for seed in FINAL_SEEDS:
            state_path = Path(seed_job(loss, seed, frozen_winner)["state"])
            if state_complete(state_path):
                states.append(state_path.resolve())
    return states


def _sources_evaluated(sources: Sequence[Path], evaluation_split: str) -> bool:
    state_path = EVALUATION_ROOTS[evaluation_split] / "state.json"
    if not sources or not state_path.is_file():
        return False
    runs = _load_json(state_path).get("runs")
    if not isinstance(runs, Mapping):
        return False
    completed_sources = {
        str(Path(record["source_state"]).expanduser().resolve())
        for record in runs.values()
        if isinstance(record, Mapping)
        and record.get("status") == "completed"
        and isinstance(record.get("source_state"), str)
    }
    return all(str(source.resolve()) in completed_sources for source in sources)


def _pending_evaluation_count(
    sources: Sequence[Path], evaluation_split: str
) -> int:
    """Count frozen sources that do not yet have a completed split result."""

    state_path = EVALUATION_ROOTS[evaluation_split] / "state.json"
    completed_sources: set[str] = set()
    if state_path.is_file():
        runs = _load_json(state_path).get("runs")
        if isinstance(runs, Mapping):
            completed_sources = {
                str(Path(record["source_state"]).expanduser().resolve())
                for record in runs.values()
                if isinstance(record, Mapping)
                and record.get("status") == "completed"
                and isinstance(record.get("source_state"), str)
            }
    return sum(str(source.resolve()) not in completed_sources for source in sources)


def _overnight_window_has_capacity(pending_count: int, gpu_count: int) -> bool:
    """Start only batches expected to finish around the 07:00 KST cutoff."""

    if pending_count <= 0 or gpu_count <= 0:
        return False
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    minutes_after_midnight = now.hour * 60 + now.minute
    if not 0 <= minutes_after_midnight < 7 * 60:
        return False
    # Existing evaluations take roughly 18--33 minutes.  Budget 35 minutes
    # per two-GPU wave plus startup, with a small allowance around 07:00.
    waves = (pending_count + gpu_count - 1) // gpu_count
    estimated_minutes = waves * 35 + 10
    remaining_minutes = 7 * 60 - minutes_after_midnight
    return estimated_minutes <= remaining_minutes + 15


def run(args: argparse.Namespace) -> int:
    gpus = tuple(item.strip() for item in args.gpus.split(",") if item.strip())
    if not gpus or len(gpus) != len(set(gpus)) or any(not gpu.isdigit() for gpu in gpus):
        raise ConfigurationError("--gpus must be unique numeric CUDA indices")
    if args.status:
        _print_status(gpus)
        return 0
    data_dir = Path(args.data_dir or os.environ.get("CXR_DATA_DIR", "")).expanduser().resolve()
    if not data_dir.is_dir():
        raise ConfigurationError("--data-dir/CXR_DATA_DIR must be an existing directory")
    if not PYTHON.is_file() or not TUNER.is_file():
        raise ConfigurationError("project Python or tune.py is missing")

    refinements = refinement_jobs()
    for job in refinements:
        _write_config(Path(job["config"]), _one_candidate_config(
            f"cxrlt-basic-v7-refine-{job['loss']}-{job['index']}", job["parameters"]
        ))
    if args.dry_run:
        for job in refinements:
            print(f"[DRY-RUN refinement] {shlex.join(_command(job, gpus[0]))}")
        ready = 0
        for loss in LOSSES:
            winner = final_winner(loss, refinements)
            if winner is None:
                continue
            for seed in FINAL_SEEDS:
                job = seed_job(loss, seed, winner)
                _write_config(Path(job["config"]), _one_candidate_config(
                    f"cxrlt-basic-v7-frozen-{loss}-{_digest(winner['parameters'])[:12]}",
                    job["parameters"],
                ))
                print(f"[DRY-RUN seed] {shlex.join(_command(job, gpus[0]))}")
                ready += 1
        print(f"[DRY-RUN] ready_seed_jobs={ready} deferred_seed_jobs={len(LOSSES) * len(FINAL_SEEDS) - ready}")
        return 0

    campaign = _campaign_snapshot()
    replica_start_policy = "per-loss-after-winner"
    if campaign.get("replica_start_policy") != replica_start_policy:
        previous_policy = campaign.get("replica_start_policy", "all-losses-after-seed42-tests")
        campaign["replica_start_policy"] = replica_start_policy
        _event(
            campaign,
            "replica_start_policy_updated",
            previous=previous_policy,
            current=replica_start_policy,
        )
    if campaign.get("final_seeds") != list(FINAL_SEEDS):
        previous_final_seeds = campaign.get("final_seeds")
        campaign["final_seeds"] = list(FINAL_SEEDS)
        _event(
            campaign,
            "final_seeds_updated_before_replica_training",
            previous=previous_final_seeds,
            current=list(FINAL_SEEDS),
            reason="transparent consecutive sequence following selection seed 42",
        )
    desired_refinements = {
        loss: [dict(parameters) for parameters in rows]
        for loss, rows in REFINEMENTS.items()
    }
    if campaign.get("refinements") != desired_refinements:
        previous_refinements = campaign.get("refinements")
        frozen_winners = campaign.setdefault("frozen_winners", {})
        invalidated_frozen_losses = []
        for loss in desired_refinements:
            relevant = [job for job in refinements if job["loss"] == loss]
            if (
                loss in frozen_winners
                and relevant
                and not all(state_complete(Path(job["state"])) for job in relevant)
            ):
                del frozen_winners[loss]
                invalidated_frozen_losses.append(loss)
        campaign["refinements"] = desired_refinements
        _event(
            campaign,
            "refinements_updated",
            previous=previous_refinements,
            current=desired_refinements,
            invalidated_frozen_losses=invalidated_frozen_losses,
        )
    if (
        campaign.get("tests_enabled") is not AUTO_EVALUATION
        or campaign.get("seed42_test_required_before_replicates") is not False
    ):
        campaign["tests_enabled"] = AUTO_EVALUATION
        campaign["seed42_test_required_before_replicates"] = False
        _event(campaign, "automatic_overnight_evaluation_policy", enabled=AUTO_EVALUATION,
               replica_gate=False)
    active: dict[str, dict[str, Any]] = {}
    env = os.environ.copy()
    env["CXR_DATA_DIR"] = str(data_dir)
    env["CXR_USE_WANDB"] = "0" if args.wandb_mode == "disabled" else "1"
    env["WANDB_MODE"] = "offline" if args.wandb_mode == "offline" else "online"
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    _event(campaign, "scheduler_started", pid=os.getpid(), gpus=list(gpus), wandb_mode=args.wandb_mode)

    while True:
        for key, record in list(active.items()):
            process: subprocess.Popen[Any] = record["process"]
            return_code = process.poll()
            if return_code is None:
                continue
            record["log_handle"].close()
            del active[key]
            _event(campaign, "process_finished", key=key, return_code=return_code, gpus=record["gpus"])

        # Recover an incomplete original study only when its old tune.py
        # parent is gone and every assigned card is genuinely free.  This
        # handles PGL's orphaned trainers and protects MFM/DR from a future
        # stale-running state without racing a healthy tuner between trials.
        for loss, assigned in RECOVERY_GPUS.items():
            source_state = original_state(loss)
            recovery_key = f"recover-{loss}"
            recovery_gpus = [gpu for gpu in assigned if gpu in gpus]
            cards_free = (
                len(recovery_gpus) == len(assigned)
                and all(_gpu_free(gpu, args.gpu_memory_threshold_mib) for gpu in recovery_gpus)
            )
            if (
                not state_complete(source_state)
                and cards_free
                and not _tuner_for_state_alive(source_state)
            ):
                adopted = _adopt_finished_running_trials(loss, source_state)
                if adopted:
                    _event(campaign, "running_outputs_adopted", loss=loss, count=adopted)
            if (
                state_complete(source_state)
                or recovery_key in active
                or len(recovery_gpus) != len(assigned)
                or _tuner_for_state_alive(source_state)
                or not cards_free
            ):
                continue
            if recovery_gpus:
                command = [
                    str(PYTHON), str(TUNER), "--config", str(original_config(loss)),
                    "--model", "basic", "--loss", loss, "--gpus", ",".join(recovery_gpus),
                    "--seed", "42", "--state", str(source_state),
                ]
                # Never restart a durable running record while failed arms
                # still need their first real fit.  On a later pass, after the
                # failed arms complete, retry-running resumes only the stale
                # records from their unambiguous last.ckpt so the state can be
                # finalized without concurrent duplication.
                if state_has_failed(source_state):
                    command.append("--retry-failed")
                elif state_has_running(source_state):
                    command.append("--retry-running")
                else:
                    continue
                log_path = LOG_ROOT / f"recover-{loss}.log"
                handle = log_path.open("a", encoding="utf-8")
                handle.write(f"\n[{_utc_now()}] {shlex.join(command)}\n"); handle.flush()
                process = subprocess.Popen(command, cwd=REPOSITORY_ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                active[recovery_key] = {
                    "process": process, "log_handle": handle, "gpus": recovery_gpus,
                    "kind": "recovery", "loss": loss,
                }
                _event(campaign, "process_started", key=recovery_key, pid=process.pid, gpus=recovery_gpus, command=command)

        reserved: set[str] = set()
        for gpu, loss in EXTERNAL_GPU_OWNERS.items():
            source_state = original_state(loss)
            # Reserve every card while the tuner can still dequeue another
            # trial.  Once its queue is exhausted, reserve only cards bound
            # to durable running records.  This closes the process-startup
            # race that caused the Hill/DR collision while returning PGL's
            # idle tail card as soon as its final trial is pinned elsewhere.
            reserve_external_gpu = (
                state_may_launch_more(source_state)
                or gpu in state_running_gpus(source_state)
            )
            if (
                gpu in gpus
                and not state_complete(source_state)
                and reserve_external_gpu
            ):
                reserved.add(gpu)
        for record in active.values():
            if (
                record.get("kind") == "recovery"
                and isinstance(record.get("loss"), str)
                and not state_may_launch_more(original_state(record["loss"]))
            ):
                # Every remaining trial has already been launched.  The
                # nvidia-smi check below continues to protect cards with a
                # live trainer while releasing an idle tail card immediately.
                continue
            reserved.update(record["gpus"])
        free = [gpu for gpu in gpus if gpu not in reserved and _gpu_free(gpu, args.gpu_memory_threshold_mib)]

        pending: list[dict[str, Any]] = []
        for job in refinements:
            if not state_complete(Path(job["state"])):
                pending.append(job)

        for loss in LOSSES:
            winner = final_winner(loss, refinements)
            if winner is None:
                continue
            _freeze_winner(campaign, loss, winner)
        all_winners_frozen = (
            AUTO_EVALUATION
            and len(campaign.get("frozen_winners", {})) == len(LOSSES)
        )

        evaluation_busy = any(
            record.get("kind") == "evaluation" for record in active.values()
        )
        frozen_state_paths = [
            Path(campaign["frozen_winners"][loss]["source_state"])
            for loss in LOSSES
        ] if all_winners_frozen else []
        for evaluation_split in EVALUATION_SPLITS:
            test_key = f"seed42-winner-{evaluation_split}"
            pending_evaluations = _pending_evaluation_count(
                frozen_state_paths, evaluation_split
            ) if frozen_state_paths else 0
            evaluation_gpus = [
                gpu for gpu in EVALUATION_GPUS
                if _gpu_free(gpu, args.gpu_memory_threshold_mib)
            ]
            if (
                not all_winners_frozen
                or pending_evaluations == 0
                or test_key in active
                or evaluation_busy
                or not evaluation_gpus
                or not _overnight_window_has_capacity(
                    pending_evaluations, len(evaluation_gpus)
                )
            ):
                continue
            evaluation_root = EVALUATION_ROOTS[evaluation_split]
            command = [
                str(PYTHON), str(TEST_RUNNER),
                *(str(path) for path in frozen_state_paths),
                "--gpus", ",".join(evaluation_gpus),
                "--state-dir", str(evaluation_root),
                "--evaluation-root", str(EVALUATION_OUTPUT_ROOT),
                "--evaluation-split", evaluation_split,
                "--wandb", "--wandb-mode", args.wandb_mode,
            ]
            if (evaluation_root / "state.json").is_file():
                command.extend(["--retry-failed", "--retry-running"])
            log_path = LOG_ROOT / f"seed42-winner-{evaluation_split}.log"
            handle = log_path.open("a", encoding="utf-8")
            handle.write(f"\n[{_utc_now()}] {shlex.join(command)}\n"); handle.flush()
            process = subprocess.Popen(
                command, cwd=REPOSITORY_ROOT, env=env,
                stdout=handle, stderr=subprocess.STDOUT,
            )
            active[test_key] = {
                "process": process, "log_handle": handle,
                "gpus": evaluation_gpus,
                "state": str(evaluation_root / "state.json"),
                "kind": "evaluation",
            }
            evaluation_busy = True
            _event(
                campaign, "process_started", key=test_key, pid=process.pid,
                gpus=evaluation_gpus, command=command,
            )

        # A loss can start its replicas as soon as its own frozen seed-42
        # checkpoint has been tested.  Other unfinished losses do not hold it
        # behind a campaign-wide evaluation barrier.
        for loss in LOSSES:
            frozen = campaign.get("frozen_winners", {}).get(loss)
            if not isinstance(frozen, Mapping):
                continue
            source_state = Path(frozen["source_state"])
            frozen_winner = {
                "parameters": frozen["parameters"],
                "metric": frozen["metric"],
                "state": frozen["source_state"],
            }
            for seed in FINAL_SEEDS:
                job = seed_job(loss, seed, frozen_winner)
                if not state_complete(Path(job["state"])):
                    _write_config(Path(job["config"]), _one_candidate_config(
                        f"cxrlt-basic-v7-frozen-{loss}-{frozen['parameters_sha256'][:12]}", job["parameters"]
                    ))
                    pending.append(job)

        active_states = {str(record.get("state")) for record in active.values() if record.get("state")}
        pending.sort(key=lambda job: (0 if job["kind"] == "refinement" else 1, str(job["loss"]), int(job.get("seed", 0))))
        launchable_pending = [
            item
            for item in pending
            if str(item["state"]) not in active_states
            and not _tuner_for_state_alive(Path(item["state"]))
        ]
        for gpu, job in zip(free, launchable_pending):
            key = f"{job['kind']}-{job['loss']}-{job.get('index', job.get('seed'))}"
            if key in active:
                continue
            command = _command(job, gpu, retry=True)
            log_path = Path(job["log"]); log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("a", encoding="utf-8")
            handle.write(f"\n[{_utc_now()}] {shlex.join(command)}\n"); handle.flush()
            process = subprocess.Popen(command, cwd=REPOSITORY_ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            active[key] = {"process": process, "log_handle": handle, "gpus": [gpu], "state": str(job["state"])}
            active_states.add(str(job["state"]))
            _event(campaign, "process_started", key=key, pid=process.pid, gpus=[gpu], command=command)

        frozen_losses = campaign.get("frozen_winners", {})
        completed_seed_jobs = 0
        for loss, frozen in frozen_losses.items():
            winner = {"parameters": frozen["parameters"], "metric": frozen["metric"], "state": frozen["source_state"]}
            completed_seed_jobs += sum(state_complete(Path(seed_job(loss, seed, winner)["state"])) for seed in FINAL_SEEDS)
        all_replica_fits_complete = (
            len(frozen_losses) == len(LOSSES)
            and completed_seed_jobs == len(LOSSES) * len(FINAL_SEEDS)
        )
        replica_states = _completed_replica_states(campaign)
        for evaluation_split in EVALUATION_SPLITS:
            replica_test_key = f"replica-{evaluation_split}"
            pending_evaluations = _pending_evaluation_count(
                replica_states, evaluation_split
            ) if AUTO_EVALUATION and replica_states else 0
            evaluation_gpus = [
                gpu for gpu in EVALUATION_GPUS
                if _gpu_free(gpu, args.gpu_memory_threshold_mib)
            ]
            if (
                pending_evaluations == 0
                or replica_test_key in active
                or evaluation_busy
                or not evaluation_gpus
                or not _overnight_window_has_capacity(
                    pending_evaluations, len(evaluation_gpus)
                )
            ):
                continue
            evaluation_root = EVALUATION_ROOTS[evaluation_split]
            command = [
                str(PYTHON), str(TEST_RUNNER),
                *(str(path) for path in replica_states),
                "--gpus", ",".join(evaluation_gpus),
                "--state-dir", str(evaluation_root),
                "--evaluation-root", str(EVALUATION_OUTPUT_ROOT),
                "--evaluation-split", evaluation_split,
                "--retry-failed", "--retry-running",
                "--wandb", "--wandb-mode", args.wandb_mode,
            ]
            log_path = LOG_ROOT / f"replica-{evaluation_split}.log"
            handle = log_path.open("a", encoding="utf-8")
            handle.write(f"\n[{_utc_now()}] {shlex.join(command)}\n"); handle.flush()
            process = subprocess.Popen(
                command, cwd=REPOSITORY_ROOT, env=env,
                stdout=handle, stderr=subprocess.STDOUT,
            )
            active[replica_test_key] = {
                "process": process, "log_handle": handle,
                "gpus": evaluation_gpus,
                "state": str(evaluation_root / "state.json"),
                "kind": "evaluation",
            }
            evaluation_busy = True
            _event(
                campaign, "process_started", key=replica_test_key,
                pid=process.pid, gpus=evaluation_gpus, command=command,
            )

        replica_tests_complete = not AUTO_EVALUATION or (
            len(replica_states) == len(LOSSES) * len(FINAL_SEEDS)
            and all(
                _sources_evaluated(replica_states, evaluation_split)
                for evaluation_split in EVALUATION_SPLITS
            )
        )
        if all_replica_fits_complete and replica_tests_complete:
            total_tests = 0 if not AUTO_EVALUATION else (
                len(LOSSES) * (1 + len(FINAL_SEEDS)) * len(EVALUATION_SPLITS)
            )
            _event(campaign, "campaign_completed", seed_fits=completed_seed_jobs, tests_run=total_tests)
            print(f"[COMPLETE] frozen_losses={len(LOSSES)} seed_fits={completed_seed_jobs} tests_run={total_tests}")
            return 0

        time.sleep(args.poll_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="1,4,5,6,7")
    parser.add_argument("--data-dir")
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--gpu-memory-threshold-mib", type=int, default=1024)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        requested_gpus = tuple(item.strip() for item in args.gpus.split(",") if item.strip())
        if any(gpu not in ALLOWED_GPUS for gpu in requested_gpus):
            raise ConfigurationError("this campaign may use only GPUs 1,4,5,6,7")
        if args.poll_seconds <= 0 or args.gpu_memory_threshold_mib <= 0:
            raise ConfigurationError("poll and memory thresholds must be positive")
        if args.dry_run or args.status:
            return run(args)
        with exclusive_file_lock(CAMPAIGN_STATE.with_suffix(".lock")):
            return run(args)
    except ConfigurationError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
