import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_all_loss_hpo_v7 as v7
from scripts.run_matrix import ConfigurationError, SUPPORTED_LOSSES, SUPPORTED_MODELS
from scripts.tune import generate_candidates


def _jobs(output_root, *, models=SUPPORTED_MODELS):
    plan = v7.load_plan(v7.DEFAULT_PLAN)
    jobs = v7.build_jobs(
        plan,
        output_root,
        models=models,
        source_fingerprint="a" * 64,
        tuner_sha256="b" * 64,
    )
    return plan, jobs


def _completed_state(job, *, winner_index):
    return {
        "schema_version": 1,
        "identity": job.expected_state_identity,
        "candidates": [
            {"candidate_id": candidate_id, "parameters": {}}
            for candidate_id in job.candidate_ids
        ],
        "rungs": {
            "20": {
                "budget": 20,
                "candidate_ids": list(job.candidate_ids),
                "trials": {
                    f"{candidate_id}-e20": {
                        "status": "completed",
                        "candidate_id": candidate_id,
                        "budget": 20,
                    }
                    for candidate_id in job.candidate_ids
                },
            }
        },
        "best": {
            "candidate_id": job.candidate_ids[winner_index],
            "metric": 0.5,
            "budget": 20,
        },
    }


class AllLossHpoV7RunnerTests(unittest.TestCase):
    def test_formula_backed_plan_has_45_arms_per_model_and_no_optimizer_search(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan, jobs = _jobs(Path(temporary_directory) / "all-loss-grid-v7")
            v6_plan = yaml.safe_load(
                (ROOT / "tuning" / "all_loss_hpo_plan_v6.yaml").read_text()
            )

            self.assertEqual(plan["campaign"]["candidate_scope"], "center_plus_variants")
            self.assertEqual(len(jobs), 2 * len(SUPPORTED_LOSSES))
            self.assertEqual(sum(job.candidate_count for job in jobs), 90)
            for model in SUPPORTED_MODELS:
                self.assertEqual(
                    sum(job.candidate_count for job in jobs if job.model == model),
                    45,
                )

            self.assertEqual(plan["losses"]["bce"]["variants"], [])
            for loss in SUPPORTED_LOSSES:
                if loss == "bce":
                    continue
                self.assertEqual(plan["losses"][loss], v6_plan["losses"][loss])

            for job in jobs:
                config = yaml.safe_load(job.config_text)
                expected_count = v7.EXPECTED_CANDIDATE_COUNTS[job.loss]
                self.assertEqual(job.candidate_count, expected_count)
                self.assertEqual(config["study"]["strategy"], "grid")
                self.assertEqual(config["study"]["state_dir"], v7.GENERATED_STATE_DIR)
                self.assertEqual(config["fixed_parameters"]["model.lr"], 3.0e-5)
                self.assertEqual(
                    config["fixed_parameters"]["model.weight_decay"], 1.0e-4
                )
                self.assertEqual(
                    config["fixed_parameters"]["data.dataloader_init_args.batch_size"],
                    20,
                )
                self.assertEqual(
                    tuple(
                        candidate.candidate_id
                        for candidate in generate_candidates(config, job.model, job.loss)
                    ),
                    job.candidate_ids,
                )
                if job.loss == "bce":
                    self.assertEqual(config["parameters"], {})
                    self.assertEqual(config["grid_candidates"], [{}])
                else:
                    candidate_keys = set(config["grid_candidates"][0])
                    center = {
                        name: plan["losses"][job.loss]["default"][name]
                        for name in candidate_keys
                    }
                    self.assertEqual(config["grid_candidates"][0], center)
                    self.assertEqual(
                        config["grid_candidates"][1:],
                        plan["losses"][job.loss]["variants"],
                    )

    def test_basic_only_status_and_dry_run_are_isolated_to_gpu_4_to_7(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "output"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = v7.main(
                    [
                        "--models",
                        "basic",
                        "--gpus",
                        "4,5,6,7",
                        "--output-root",
                        str(output_root),
                        "--dry-run",
                    ]
                )
            rendered = output.getvalue()
            self.assertEqual(code, 0)
            self.assertEqual(rendered.count("[DRY-RUN gpu="), 11)
            self.assertIn("fresh_arms=45", rendered)
            self.assertIn("default_centers=11", rendered)
            self.assertIn("variants=34", rendered)
            self.assertIn("optimizer_search_arms=0", rendered)
            self.assertNotIn("comic-s", rendered)
            for gpu in range(4, 8):
                self.assertIn(f"[DRY-RUN gpu={gpu}]", rendered)
            for gpu in range(4):
                self.assertNotIn(f"[DRY-RUN gpu={gpu}]", rendered)
            self.assertFalse(output_root.exists())

    def test_plan_lock_rejects_optimizer_or_loss_grid_drift(self):
        plan = yaml.safe_load(v7.DEFAULT_PLAN.read_text())
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "plan.yaml"
            for mutation in ("optimizer", "loss"):
                changed = copy.deepcopy(plan)
                if mutation == "optimizer":
                    changed["fixed_parameters"]["model.lr"] = 1.0e-4
                else:
                    changed["losses"]["focal"]["variants"][0][
                        "model.loss_kwargs.gamma"
                    ] = 0.5
                path.write_text(yaml.safe_dump(changed, sort_keys=False))
                with self.subTest(mutation=mutation):
                    with self.assertRaises(ConfigurationError):
                        v7.load_plan(path)

    def test_completed_state_labels_center_and_variant(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, jobs = _jobs(
                Path(temporary_directory) / "output", models=("basic",)
            )
            focal = next(job for job in jobs if job.loss == "focal")
            focal.state_path.parent.mkdir(parents=True)

            focal.state_path.write_text(
                json.dumps(_completed_state(focal, winner_index=0)), encoding="utf-8"
            )
            center = v7.read_state_status(focal)
            self.assertEqual(center.name, "completed")
            self.assertEqual(center.selected_arm, "center")

            focal.state_path.write_text(
                json.dumps(_completed_state(focal, winner_index=1)), encoding="utf-8"
            )
            variant = v7.read_state_status(focal)
            self.assertEqual(variant.name, "completed")
            self.assertEqual(variant.selected_arm, "variant")

    def test_execution_forces_online_wandb(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, jobs = _jobs(
                Path(temporary_directory) / "output", models=("basic",)
            )
            job = jobs[0]
            v7.materialize_configs([job])
            seen = []

            def runner(command, **kwargs):
                seen.append((command, kwargs))
                return SimpleNamespace(returncode=0)

            with mock.patch.dict(
                os.environ,
                {"WANDB_MODE": "offline", "CXR_USE_WANDB": "0"},
                clear=False,
            ):
                code = v7.execute_jobs(
                    [job],
                    gpus=("4", "5", "6", "7"),
                    python=Path(sys.executable),
                    tuner=ROOT / "scripts" / "tune.py",
                    repository_root=ROOT,
                    wandb_mode="online",
                    process_runner=runner,
                )
            self.assertEqual(code, 0)
            self.assertEqual(len(seen), 1)
            environment = seen[0][1]["env"]
            self.assertEqual(environment["WANDB_MODE"], "online")
            self.assertEqual(environment["CXR_USE_WANDB"], "1")
            self.assertEqual(environment["WANDB_FORCE"], "true")


if __name__ == "__main__":
    unittest.main()
