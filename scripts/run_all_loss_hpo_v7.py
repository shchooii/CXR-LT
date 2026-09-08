#!/usr/bin/env python3
"""Run the fixed-optimizer, center-inclusive all-loss HPO v7 campaign.

Every arm uses batch 20, GA1, lr=3e-5, and weight_decay=1e-4. BCE is one
fixed-only control arm because it has no loss-specific hyperparameter. Each of
the other ten losses evaluates its implementation default center followed by
the compact, formula-backed v6 variants. That yields 45 arms per model.

The implementation specializes a private copy of the audited v6 scheduler so
the historical v6 module, state, configs, logs, and checkpoints remain intact.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

try:
    from scripts.run_matrix import (
        ConfigurationError,
        REPOSITORY_ROOT,
        SUPPORTED_LOSSES,
        SUPPORTED_MODELS,
        exclusive_file_lock,
        parse_gpus,
    )
    from scripts.tune import generate_candidates
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from run_matrix import (  # type: ignore
        ConfigurationError,
        REPOSITORY_ROOT,
        SUPPORTED_LOSSES,
        SUPPORTED_MODELS,
        exclusive_file_lock,
        parse_gpus,
    )
    from tune import generate_candidates  # type: ignore


def _load_private_scheduler():
    """Load v6 under an isolated module name before applying v7 constants."""

    module_name = "scripts._run_all_loss_hpo_v7_scheduler"
    path = REPOSITORY_ROOT / "scripts" / "run_all_loss_hpo_v6.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - importlib guard
        raise RuntimeError(f"cannot load scheduler base from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_scheduler = _load_private_scheduler()

CAMPAIGN_NAME = "cxrlt-all-loss-grid-v7"
CAMPAIGN_DEADLINE_KST = "2026-09-03T23:59:59+09:00"
CAMPAIGN_SEED = 42
DEFAULT_PLAN = REPOSITORY_ROOT / "tuning" / "all_loss_hpo_plan_v7.yaml"
DEFAULT_OUTPUT_ROOT = (
    REPOSITORY_ROOT
    / "save"
    / "orchestration"
    / "tuning"
    / "all-loss-grid-v7"
)
DEFAULT_GPUS = "4,5,6,7"
EXPECTED_GPUS = ("4", "5", "6", "7")
GENERATED_STATE_DIR = "save/orchestration/tuning/all-loss-grid-v7"
EXPECTED_METRIC = {"name": "val_map_macro", "mode": "max"}
EXPECTED_HALVING = {"budgets": [20], "reduction_factor": 3}
EXPECTED_EARLY_STOPPING = {
    "enabled": True,
    "patience": 3,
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
EXPECTED_LOSS_VARIANT_COUNTS = {
    "bce": 0,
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
EXPECTED_CANDIDATE_COUNTS = {
    loss: variant_count + 1
    for loss, variant_count in EXPECTED_LOSS_VARIANT_COUNTS.items()
}
EXPECTED_LOSSES_SHA256 = (
    "82024b62c2b580f5018b1e5a180a284ccfc0c43727237604d91d93730c67d45e"
)
SAFE_STUDY_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# HpoJob methods and the scheduler functions resolve these globals through the
# private module dictionary, so the public historical v6 module is untouched.
for _name, _value in {
    "CAMPAIGN_NAME": CAMPAIGN_NAME,
    "CAMPAIGN_DEADLINE_KST": CAMPAIGN_DEADLINE_KST,
    "CAMPAIGN_SEED": CAMPAIGN_SEED,
    "DEFAULT_PLAN": DEFAULT_PLAN,
    "DEFAULT_OUTPUT_ROOT": DEFAULT_OUTPUT_ROOT,
    "DEFAULT_GPUS": DEFAULT_GPUS,
    "EXPECTED_GPUS": EXPECTED_GPUS,
    "GENERATED_STATE_DIR": GENERATED_STATE_DIR,
    "EXPECTED_METRIC": EXPECTED_METRIC,
    "EXPECTED_HALVING": EXPECTED_HALVING,
    "EXPECTED_EARLY_STOPPING": EXPECTED_EARLY_STOPPING,
    "EXPECTED_FIXED_PARAMETERS": EXPECTED_FIXED_PARAMETERS,
    "EXPECTED_COMIC_PARAMETERS": EXPECTED_COMIC_PARAMETERS,
    # build_jobs uses this legacy name for its expected per-loss arm count.
    "EXPECTED_VARIANT_COUNTS": EXPECTED_CANDIDATE_COUNTS,
    "EXPECTED_VARIANT_COUNT": len(SUPPORTED_MODELS)
    * sum(EXPECTED_CANDIDATE_COUNTS.values()),
    "EXPECTED_LOSSES_SHA256": EXPECTED_LOSSES_SHA256,
}.items():
    setattr(_scheduler, _name, _value)
_scheduler.__doc__ = __doc__

HpoJob = _scheduler.HpoJob
StateStatus = _scheduler.StateStatus


def _mapping_digest(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _loss_spec(plan: Mapping[str, Any], loss: str) -> dict[str, Any]:
    """Return one center plus the documented loss-specific variant rows."""

    raw = plan["losses"][loss]
    allowed = {"default", "fixed", "variants"}
    if (
        not isinstance(raw, dict)
        or set(raw) - allowed
        or not {"default", "variants"} <= set(raw)
        or not isinstance(raw["default"], dict)
        or not isinstance(raw.get("fixed", {}), dict)
    ):
        raise ConfigurationError(
            f"plan.losses.{loss} must contain default, variants, and optional fixed"
        )
    rows = raw["variants"]
    expected_count = EXPECTED_LOSS_VARIANT_COUNTS[loss]
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ConfigurationError(
            f"plan.losses.{loss}.variants must contain exactly {expected_count} rows"
        )
    if any(not isinstance(row, dict) or not row for row in rows):
        raise ConfigurationError(f"plan.losses.{loss}.variants contains an invalid row")

    default = dict(raw["default"])
    if loss == "bce":
        if rows:
            raise ConfigurationError("BCE must be a single fixed-only center arm")
        return {
            "default": default,
            "fixed": dict(raw.get("fixed", {})),
            "variants": [],
            "default_axis": {},
            "candidate_rows": [{}],
        }

    candidate_names = set(rows[0])
    if any(set(row) != candidate_names for row in rows[1:]):
        raise ConfigurationError(
            f"plan.losses.{loss} variant rows must use identical parameter keys"
        )
    if not candidate_names <= set(default):
        raise ConfigurationError(
            f"plan.losses.{loss} variants must be axes declared by default"
        )
    default_axis = {name: default[name] for name in rows[0]}
    all_rows = [default_axis, *[dict(row) for row in rows]]
    identities = {
        json.dumps(row, sort_keys=True, separators=(",", ":")) for row in all_rows
    }
    if len(identities) != len(all_rows):
        raise ConfigurationError(
            f"plan.losses.{loss} center and variants must be unique"
        )
    return {
        "default": default,
        "fixed": dict(raw.get("fixed", {})),
        "variants": [dict(row) for row in rows],
        "default_axis": default_axis,
        "candidate_rows": all_rows,
    }


def load_plan(path: Path) -> dict[str, Any]:
    """Load and strictly validate the fixed-optimizer v7 protocol."""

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
            "all-loss HPO v7 plan fields must be exactly: "
            + ", ".join(sorted(required))
        )
    campaign = raw["campaign"]
    if raw["schema_version"] != 1:
        raise ConfigurationError("all-loss HPO v7 plan schema_version must be 1")
    if (
        not isinstance(campaign, dict)
        or set(campaign)
        != {"name", "deadline_kst", "seed", "metric", "candidate_scope"}
        or campaign.get("name") != CAMPAIGN_NAME
        or not SAFE_STUDY_RE.fullmatch(str(campaign.get("name", "")))
        or campaign.get("deadline_kst") != CAMPAIGN_DEADLINE_KST
        or campaign.get("seed") != CAMPAIGN_SEED
        or campaign.get("metric") != EXPECTED_METRIC
        or campaign.get("candidate_scope") != "center_plus_variants"
    ):
        raise ConfigurationError("plan.campaign differs from the locked v7 campaign")
    if raw["successive_halving"] != EXPECTED_HALVING:
        raise ConfigurationError(
            f"plan.successive_halving must be {EXPECTED_HALVING}; "
            "v7 has one safety-cap rung and no promotion"
        )
    if raw["early_stopping"] != EXPECTED_EARLY_STOPPING:
        raise ConfigurationError(
            f"plan.early_stopping must be {EXPECTED_EARLY_STOPPING}"
        )
    if raw["fixed_parameters"] != EXPECTED_FIXED_PARAMETERS:
        raise ConfigurationError(
            "plan.fixed_parameters must lock batch20/GA1/lr3e-5/wd1e-4"
        )
    if raw["comic_s_fixed_parameters"] != EXPECTED_COMIC_PARAMETERS:
        raise ConfigurationError(
            "plan.comic_s_fixed_parameters differs from the COMIC-S contract"
        )
    if not isinstance(raw["losses"], dict) or set(raw["losses"]) != set(
        SUPPORTED_LOSSES
    ):
        raise ConfigurationError("plan.losses must define every supported loss once")
    if _mapping_digest(raw["losses"]) != EXPECTED_LOSSES_SHA256:
        raise ConfigurationError(
            "plan.losses differs from the formula/code-backed v7 search table"
        )
    for loss in SUPPORTED_LOSSES:
        _loss_spec(raw, loss)
    return raw


def _choice_values(rows: Sequence[Mapping[str, Any]], name: str) -> list[Any]:
    values: list[Any] = []
    seen: set[str] = set()
    for row in rows:
        identity = json.dumps(row[name], sort_keys=True, separators=(",", ":"))
        if identity not in seen:
            values.append(row[name])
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

    # BCE has no loss axis. Keep its optimizer values in fixed_parameters and
    # emit one explicit empty row, supported by tune.py's fixed-only grid mode.
    if loss == "bce":
        if any(fixed.get(name) != value for name, value in spec["default"].items()):
            raise ConfigurationError("BCE center must match the fixed optimizer values")
        parameters: dict[str, Any] = {}
    else:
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
        "grid_candidates": [dict(row) for row in rows],
    }
    candidates = generate_candidates(config, model, loss)
    if len(candidates) != EXPECTED_CANDIDATE_COUNTS[loss]:
        raise ConfigurationError(
            f"generated config changed the candidate count for {model}/{loss}"
        )
    return config


_scheduler._loss_spec = _loss_spec
_scheduler.load_plan = load_plan
_scheduler._choice_values = _choice_values
_scheduler._pair_config = _pair_config


_base_read_state_status = _scheduler.read_state_status


def read_state_status(job: HpoJob) -> StateStatus:
    status = _base_read_state_status(job)
    if status.name != "completed":
        return status
    try:
        payload = json.loads(job.state_path.read_text(encoding="utf-8"))
        candidate_id = payload["best"]["candidate_id"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return StateStatus("invalid", "cannot classify selected v7 arm")
    selected = "center" if candidate_id == job.candidate_ids[0] else "variant"
    detail = status.detail.replace("selected=variant", f"selected={selected}")
    return StateStatus(status.name, detail, status.best_score, selected)


def _arm_counts(jobs: Sequence[HpoJob]) -> tuple[int, int]:
    centers = len(jobs)
    variants = sum(job.candidate_count - 1 for job in jobs)
    return centers, variants


def print_status(jobs: Sequence[HpoJob]) -> None:
    statuses = [(job, read_state_status(job)) for job in jobs]
    counts: dict[str, int] = {}
    for _, status in statuses:
        counts[status.name] = counts.get(status.name, 0) + 1
    centers, variants = _arm_counts(jobs)
    print(
        f"campaign={CAMPAIGN_NAME} planned_studies={len(jobs)} "
        f"fresh_arms={centers + variants} default_centers={centers} "
        f"variants={variants} optimizer_search_arms=0 "
        "budget=e20 early_stopping=patience3"
    )
    print(" ".join(f"{name}={counts[name]}" for name in sorted(counts)))
    for job, status in statuses:
        detail = f" ({status.detail})" if status.detail else ""
        print(
            f"{status.name:>15}  {job.model}/{job.loss} "
            f"arms={job.candidate_count} center=1 "
            f"variants={job.candidate_count - 1}{detail}"
        )


def _summary(
    jobs: Sequence[HpoJob],
    *,
    pending: int,
    label: str,
    label_count: int,
    failures: int | None = None,
) -> str:
    centers, variants = _arm_counts(jobs)
    fields = [
        "[SUMMARY]",
        f"campaign={CAMPAIGN_NAME}",
        f"studies={len(jobs)}",
        f"fresh_arms={centers + variants}",
        f"default_centers={centers}",
        f"variants={variants}",
        "optimizer_search_arms=0",
        f"pending_studies={pending}",
        f"skipped_completed={len(jobs) - pending}",
        f"{label}={label_count}",
    ]
    if failures is not None:
        fields.append(f"failed={failures}")
    return " ".join(fields)


_scheduler.read_state_status = read_state_status
_scheduler.print_status = print_status
_scheduler._summary = _summary

build_jobs = _scheduler.build_jobs
materialize_configs = _scheduler.materialize_configs
execute_jobs = _scheduler.execute_jobs
parse_models = _scheduler.parse_models


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default=DEFAULT_GPUS)
    parser.add_argument(
        "--models",
        default=",".join(SUPPORTED_MODELS),
        help="comma-separated model subset; Basic is always queued first",
    )
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--seed", type=int, help=f"must match the locked v7 campaign seed {CAMPAIGN_SEED}"
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default="online",
        help="W&B transport; local JSON metrics remain canonical in every mode",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--status", action="store_true")
    return parser


def _repository_path(path: Path) -> Path:
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        gpus = parse_gpus(args.gpus)
        if tuple(gpus) != EXPECTED_GPUS:
            raise ConfigurationError(
                "--gpus must be exactly 4,5,6,7 for the locked v7 campaign"
            )
        models = parse_models(args.models)
        plan_path = _repository_path(args.plan)
        output_root = _repository_path(args.output_root)
        python = _repository_path(args.python)
        tuner = REPOSITORY_ROOT / "scripts" / "tune.py"
        plan = load_plan(plan_path)
        seed = int(plan["campaign"]["seed"]) if args.seed is None else args.seed
        if seed != CAMPAIGN_SEED:
            raise ConfigurationError(f"--seed must match v7 campaign seed {CAMPAIGN_SEED}")
        jobs = build_jobs(plan, output_root, models=models)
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
                wandb_mode=args.wandb_mode,
            )

        if args.dry_run:
            return invoke()
        with exclusive_file_lock(output_root / "orchestrator.lock"):
            materialize_configs(jobs)
            return invoke()
    except ConfigurationError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
