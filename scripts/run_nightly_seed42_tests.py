#!/usr/bin/env python3
"""Use GPUs 2 and 3 for frozen development/test evaluation at night.

The worker never launches training.  It starts evaluation batches only from
00:00 through 04:59 KST, leaving enough time for a normal batch to drain by
07:00. Only completed seed-43/44 replicas are eligible for development and
test; seed 42 is finished and excluded. Each batch has at most one fit per
free GPU, and each new batch rechecks the time window and GPU availability.
Completed checkpoint-identical metrics are adopted rather than recomputed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

try:
    from scripts.run_matrix import ConfigurationError, REPOSITORY_ROOT, exclusive_file_lock
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from run_matrix import ConfigurationError, REPOSITORY_ROOT, exclusive_file_lock  # type: ignore


CAMPAIGN_STATE = REPOSITORY_ROOT / "save/orchestration/training/basic-v7-completion/campaign.json"
TRAINING_STATE_DIR = REPOSITORY_ROOT / "save/orchestration/training/basic-v7-completion/states"
EVALUATION_STATE_DIRS = {
    "development": REPOSITORY_ROOT / "save/orchestration/evaluations/basic-v7-replicas-nightly/development",
    "test": REPOSITORY_ROOT / "save/orchestration/evaluations/basic-v7-replicas-nightly/test",
}
EVALUATION_OUTPUT_ROOT = REPOSITORY_ROOT / "save/evaluations"
RUNNER = REPOSITORY_ROOT / "scripts/run_tuned_tests.py"
PYTHON = REPOSITORY_ROOT / ".conda/bin/python"
LOG = EVALUATION_STATE_DIRS["test"] / "nightly-gpu2-3-runner.log"
LOCK = EVALUATION_STATE_DIRS["test"] / ".nightly-gpu2-3.lock"
LOSSES = ("bce", "hill", "focal", "cb", "db", "asl", "apl", "ral", "mfm", "pgl", "dr")
KST = ZoneInfo("Asia/Seoul")
FINAL_SEEDS = (43, 44)

try:
    from scripts import run_basic_v7_completion as training
    from scripts.run_sweep_tests import _atomic_json
except ModuleNotFoundError:
    import run_basic_v7_completion as training
    from run_sweep_tests import _atomic_json

STATUS = EVALUATION_STATE_DIRS['test'].parent / 'status.json'
ANALYSIS_PRIORITY = REPOSITORY_ROOT / 'save/orchestration/evaluations/seed42_analysis_priority.json'


def _analysis_priority_active():
    try:
        state = json.loads(ANALYSIS_PRIORITY.read_text())
        if state.get('status') != 'running':
            return False
        roles = [(int(state['pid']), b'run_analysis_prediction_exports.py')]
        roles.extend((int(row['pid']), b'export_analysis_predictions.py') for row in state.get('active', {}).values())
        for pid, role in roles:
            try:
                if role in Path(f'/proc/{pid}/cmdline').read_bytes():
                    return True
            except OSError:
                continue
        return False
    except (OSError, ValueError, KeyError):
        return False


def _load(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigurationError(f"JSON root is not a mapping: {path}")
    return payload


def _gpu_free(gpu: str, threshold_mib: int) -> bool:
    pids = subprocess.run(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=False, capture_output=True, text=True,
    )
    memory = subprocess.run(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=False, capture_output=True, text=True,
    )
    if pids.returncode != 0 or memory.returncode != 0 or pids.stdout.strip():
        return False
    try:
        return int(memory.stdout.strip()) < threshold_mib
    except ValueError:
        return False


def _frozen_sources(campaign: Mapping[str, Any]) -> list[str]:
    frozen = campaign.get("frozen_winners")
    if not isinstance(frozen, Mapping):
        return []
    sources: list[str] = []
    for loss in LOSSES:
        record = frozen.get(loss)
        if isinstance(record, Mapping) and isinstance(record.get("source_state"), str):
            sources.append(str(Path(record["source_state"]).expanduser().resolve()))
    return sources


def _completed_seed_sources(campaign: Mapping[str, Any]) -> list[str]:
    """Return finalized one-candidate states for the 22 replica fits."""

    # This derives the exact paths for seeds 43/44 from current frozen winner
    # configurations; a broad glob could adopt an obsolete or seed-42 fit.
    return [str(path) for path in training._completed_replica_states(campaign)]


def _eligible_sources(
    campaign: Mapping[str, Any],
) -> tuple[dict[str, list[str]], int, int]:
    seed42 = _frozen_sources(campaign)
    replicas = _completed_seed_sources(campaign)
    return {
        "development": replicas,
        "test": replicas,
    }, len(seed42), len(replicas)


def _all_sources_evaluated(sources: Sequence[str], evaluation_split: str) -> bool:
    state_path = EVALUATION_STATE_DIRS[evaluation_split] / "state.json"
    if not sources or not state_path.is_file():
        return False
    runs = _load(state_path).get("runs")
    if not isinstance(runs, Mapping):
        return False
    completed_sources = {
        str(Path(record["source_state"]).expanduser().resolve())
        for record in runs.values()
        if isinstance(record, Mapping)
        and record.get("status") == "completed"
        and isinstance(record.get("source_state"), str)
    }
    return all(source in completed_sources for source in sources)


def _evaluation_runner_alive(evaluation_split: str) -> bool:
    needle = str(EVALUATION_STATE_DIRS[evaluation_split].resolve()).encode()
    try:
        processes = tuple(Path("/proc").iterdir())
    except OSError:
        return True
    for process in processes:
        if not process.name.isdigit():
            continue
        try:
            command = (process / "cmdline").read_bytes()
        except (OSError, PermissionError):
            continue
        if b"scripts/run_tuned_tests.py" in command and needle in command:
            return True
    return False


def _pending_sources(sources: Sequence[str], split: str) -> list[str]:
    return [source for source in sources
            if not _all_sources_evaluated([source], split)
            and (split != 'test' or _all_sources_evaluated([source], 'development'))]


def _inside_launch_window(now: dt.datetime, latest_start_hour: int) -> bool:
    return 0 <= now.astimezone(KST).hour < latest_start_hour


def run(args: argparse.Namespace) -> int:
    for state_dir in EVALUATION_STATE_DIRS.values():
        state_dir.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(LOCK):
        while True:
            campaign = _load(CAMPAIGN_STATE)
            sources_by_split, seed42_count, replica_count = _eligible_sources(campaign)
            if (
                replica_count == len(LOSSES) * len(FINAL_SEEDS)
                and all(
                    _all_sources_evaluated(
                        sources_by_split[evaluation_split], evaluation_split
                    )
                    for evaluation_split in EVALUATION_STATE_DIRS
                )
            ):
                print(
                    "[COMPLETE] seeds 43/44 development and test completed; seed 42 excluded",
                    flush=True,
                )
                return 0

            now = dt.datetime.now(KST)
            inside_launch_window = _inside_launch_window(now, args.latest_start_hour)
            analysis_priority = _analysis_priority_active()
            _atomic_json(STATUS, {'pid': os.getpid(), 'updated_at': now.isoformat(),
                'status': 'waiting_for_seed42_analysis' if analysis_priority else 'night_window' if inside_launch_window else 'waiting_for_night',
                'seeds': list(FINAL_SEEDS), 'excluded_seeds': [42], 'gpus': ['2','3'],
                'completed_training_fits': replica_count, 'target_fits': 22,
                'launch_window_kst': f'00:00-{args.latest_start_hour:02d}:00 (end exclusive)',
                'wandb_mode': 'online', 'training_launched': False})
            if inside_launch_window and not analysis_priority:
                for evaluation_split, state_dir in EVALUATION_STATE_DIRS.items():
                    # Recheck after a development batch; its completion can cross
                    # the launch cutoff before the subsequent test batch.
                    now = dt.datetime.now(KST)
                    if not _inside_launch_window(now, args.latest_start_hour) or _analysis_priority_active():
                        break
                    sources = _pending_sources(sources_by_split[evaluation_split], evaluation_split)
                    if (
                        not sources
                        or
                        _all_sources_evaluated(sources, evaluation_split)
                        or _evaluation_runner_alive(evaluation_split)
                    ):
                        continue
                    free = [
                        gpu for gpu in ("2", "3")
                        if _gpu_free(gpu, args.gpu_memory_threshold_mib)
                    ]
                    if not free:
                        break
                    sources = sources[:len(free)]
                    command = [
                        str(PYTHON), str(RUNNER), *sources,
                        "--gpus", ",".join(free),
                        "--state-dir", str(state_dir),
                        "--evaluation-root", str(EVALUATION_OUTPUT_ROOT),
                        "--evaluation-split", evaluation_split,
                        "--retry-failed", "--retry-running",
                        "--wandb", "--wandb-mode", "online",
                    ]
                    with LOG.open("a", encoding="utf-8") as log:
                        log.write(f"\n[{now.isoformat(timespec='seconds')}] {shlex.join(command)}\n")
                        log.flush()
                        subprocess.run(
                            command, cwd=REPOSITORY_ROOT, env=os.environ.copy(),
                            stdout=log, stderr=subprocess.STDOUT, check=False,
                        )
            time.sleep(args.poll_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--latest-start-hour", type=int, default=5)
    parser.add_argument("--gpu-memory-threshold-mib", type=int, default=1024)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.poll_seconds <= 0 or args.gpu_memory_threshold_mib <= 0:
            raise ConfigurationError("poll interval and memory threshold must be positive")
        if not 1 <= args.latest_start_hour <= 6:
            raise ConfigurationError("latest start hour must be between 1 and 6 KST")
        return run(args)
    except ConfigurationError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
