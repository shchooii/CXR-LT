import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_all_loss_hpo_v5
from scripts.run_matrix import ConfigurationError, SUPPORTED_LOSSES, SUPPORTED_MODELS
from scripts.tune import generate_candidates


def _option(command, name):
    index = command.index(name)
    return command[index + 1]


def _jobs(output_root):
    plan = run_all_loss_hpo_v5.load_plan(run_all_loss_hpo_v5.DEFAULT_PLAN)
    return plan, run_all_loss_hpo_v5.build_jobs(
        plan,
        output_root,
        source_fingerprint="a" * 64,
        tuner_sha256="b" * 64,
    )


def _state_payload(job, *, completed=False, running=False):
    trials = {}
    if completed:
        trials = {
            f"{candidate_id}-e20": {
                "status": "completed",
                "candidate_id": candidate_id,
                "budget": 20,
            }
            for candidate_id in job.candidate_ids
        }
    elif running:
        candidate_id = job.candidate_ids[0]
        trials[f"{candidate_id}-e20"] = {
            "status": "running",
            "candidate_id": candidate_id,
            "budget": 20,
        }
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
                "trials": trials,
            }
        },
        "best": (
            {
                "candidate_id": job.candidate_ids[1],
                "metric": 0.5,
                "budget": 20,
            }
            if completed
            else None
        ),
    }


class AllLossHpoV5RunnerTests(unittest.TestCase):
    def test_plan_builds_98_fresh_arms_with_default_center_first(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan, jobs = _jobs(Path(temporary_directory) / "all-loss-grid-v5")

            expected_pairs = {
                (model, loss)
                for model in SUPPORTED_MODELS
                for loss in SUPPORTED_LOSSES
            }
            self.assertEqual(plan["campaign"]["name"], "cxrlt-all-loss-grid-v5")
            self.assertEqual(
                plan["campaign"]["deadline_kst"],
                "2026-09-20T23:59:59+09:00",
            )
            self.assertNotIn("baseline", plan)
            self.assertEqual(len(jobs), 22)
            self.assertEqual({(job.model, job.loss) for job in jobs}, expected_pairs)
            self.assertEqual(sum(job.candidate_count for job in jobs), 98)
            self.assertEqual(sum(job.candidate_count - 1 for job in jobs), 76)
            self.assertEqual(len({job.config_path for job in jobs}), 22)
            self.assertEqual(len({job.state_path for job in jobs}), 22)
            self.assertEqual(len({job.log_path for job in jobs}), 22)

            for job in jobs:
                config = yaml.safe_load(job.config_text)
                expected_count = (
                    run_all_loss_hpo_v5.EXPECTED_VARIANT_COUNTS[job.loss] + 1
                )
                self.assertEqual(job.candidate_count, expected_count)
                self.assertEqual(config["study"]["strategy"], "grid")
                self.assertEqual(
                    config["study"]["state_dir"],
                    "save/orchestration/tuning/all-loss-grid-v5",
                )
                self.assertNotIn("candidates", config["study"])
                self.assertEqual(
                    config["successive_halving"],
                    run_all_loss_hpo_v5.EXPECTED_HALVING,
                )
                self.assertEqual(
                    config["early_stopping"],
                    run_all_loss_hpo_v5.EXPECTED_EARLY_STOPPING,
                )
                self.assertEqual(
                    config["fixed_parameters"][
                        "data.dataloader_init_args.batch_size"
                    ],
                    20,
                )
                self.assertEqual(
                    config["fixed_parameters"]["trainer.accumulate_grad_batches"],
                    1,
                )
                self.assertEqual(
                    config["fixed_parameters"]["model.total_steps"], 238020
                )
                if job.model == "comic-s":
                    for name, value in (
                        run_all_loss_hpo_v5.EXPECTED_COMIC_PARAMETERS.items()
                    ):
                        self.assertEqual(config["fixed_parameters"][name], value)
                else:
                    self.assertNotIn("model.lambda_m", config["fixed_parameters"])

                candidates = generate_candidates(config, job.model, job.loss)
                self.assertEqual(len(candidates), expected_count)
                self.assertEqual(candidates[0].candidate_id, job.default_candidate_id)
                self.assertEqual(
                    tuple(candidate.candidate_id for candidate in candidates),
                    job.candidate_ids,
                )
                candidate_keys = set(config["grid_candidates"][0])
                expected_center = {
                    name: plan["losses"][job.loss]["default"][name]
                    for name in candidate_keys
                }
                self.assertEqual(config["grid_candidates"][0], expected_center)
                self.assertEqual(
                    config["grid_candidates"][1:],
                    plan["losses"][job.loss]["variants"],
                )

            basic_bce = next(
                job for job in jobs if job.model == "basic" and job.loss == "bce"
            )
            bce_config = yaml.safe_load(basic_bce.config_text)
            self.assertEqual(
                bce_config["grid_candidates"][0],
                {"model.lr": 3.0e-5, "model.weight_decay": 1.0e-4},
            )
            self.assertNotIn("model.lr", bce_config["fixed_parameters"])
            self.assertNotIn("model.weight_decay", bce_config["fixed_parameters"])

    def test_default_cli_uses_only_gpus_4_to_7_and_unique_pair_configs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, jobs = _jobs(Path(temporary_directory) / "output")
            parser_args = run_all_loss_hpo_v5.build_parser().parse_args([])
            self.assertEqual(parser_args.gpus, "4,5,6,7")
            commands = [
                job.command(
                    python=Path(sys.executable),
                    tuner=ROOT / "scripts" / "tune.py",
                    gpu=str(4 + index % 4),
                )
                for index, job in enumerate(jobs)
            ]

            self.assertEqual(
                len({_option(command, "--config") for command in commands}), 22
            )
            self.assertEqual(
                {_option(command, "--gpus") for command in commands},
                {str(index) for index in range(4, 8)},
            )
            self.assertTrue(all("--candidates" not in command for command in commands))
            self.assertTrue(all("--retry-running" in command for command in commands))

    def test_dry_run_is_read_only_and_has_no_historical_reuse(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "not-created"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                return_code = run_all_loss_hpo_v5.main(
                    ["--dry-run", "--output-root", str(output_root)]
                )

            rendered = output.getvalue()
            self.assertEqual(return_code, 0)
            self.assertEqual(rendered.count("[DRY-RUN gpu="), 22)
            for gpu in range(4, 8):
                self.assertIn(f"[DRY-RUN gpu={gpu}]", rendered)
            for gpu in range(4):
                self.assertNotIn(f"[DRY-RUN gpu={gpu}]", rendered)
            self.assertIn("campaign=cxrlt-all-loss-grid-v5", rendered)
            self.assertIn("fresh_arms=98", rendered)
            self.assertIn("default_centers=22", rendered)
            self.assertIn("variants=76", rendered)
            self.assertNotIn("baseline", rendered.lower())
            self.assertNotIn("reused", rendered.lower())
            self.assertFalse(output_root.exists())

    def test_status_is_read_only_and_reports_only_fresh_v5_work(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "not-created"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                return_code = run_all_loss_hpo_v5.main(
                    ["--status", "--output-root", str(output_root)]
                )

            rendered = output.getvalue()
            self.assertEqual(return_code, 0)
            self.assertIn("planned_studies=22 fresh_arms=98", rendered)
            self.assertIn("default_centers=22 variants=76", rendered)
            self.assertIn("budget=e20 early_stopping=patience5", rendered)
            self.assertIn("not_started=22", rendered)
            self.assertNotIn("baseline", rendered.lower())
            self.assertFalse(output_root.exists())

    def test_restart_skips_complete_state_and_forces_online_wandb_env(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, jobs = _jobs(Path(temporary_directory) / "study")
            completed_job, running_job = jobs[:2]
            run_all_loss_hpo_v5.materialize_configs([completed_job, running_job])
            for job, payload in (
                (completed_job, _state_payload(completed_job, completed=True)),
                (running_job, _state_payload(running_job, running=True)),
            ):
                job.state_path.parent.mkdir(parents=True, exist_ok=True)
                job.state_path.write_text(json.dumps(payload), encoding="utf-8")

            completed_status = run_all_loss_hpo_v5.read_state_status(completed_job)
            self.assertEqual(completed_status.name, "completed")
            self.assertEqual(completed_status.selected_arm, "variant")
            self.assertAlmostEqual(completed_status.best_score, 0.5)

            calls = []
            calls_lock = threading.Lock()

            def fake_runner(command, **kwargs):
                with calls_lock:
                    calls.append((command, kwargs))
                return SimpleNamespace(returncode=0)

            output = io.StringIO()
            with mock.patch.dict(os.environ, {"INHERITED_SENTINEL": "yes"}, clear=True):
                with contextlib.redirect_stdout(output):
                    return_code = run_all_loss_hpo_v5.execute_jobs(
                        [completed_job, running_job],
                        gpus=["6"],
                        python=Path(sys.executable),
                        tuner=ROOT / "scripts" / "tune.py",
                        repository_root=ROOT,
                        process_runner=fake_runner,
                    )

            self.assertEqual(return_code, 0)
            self.assertEqual(len(calls), 1)
            command, kwargs = calls[0]
            self.assertEqual(_option(command, "--state"), str(running_job.state_path))
            self.assertEqual(_option(command, "--config"), str(running_job.config_path))
            self.assertEqual(_option(command, "--gpus"), "6")
            self.assertNotIn("--candidates", command)
            self.assertIn("--retry-running", command)
            self.assertEqual(kwargs["cwd"], ROOT)
            self.assertEqual(kwargs["env"]["INHERITED_SENTINEL"], "yes")
            self.assertEqual(kwargs["env"]["CXR_USE_WANDB"], "1")
            self.assertEqual(kwargs["env"]["WANDB_MODE"], "online")
            self.assertEqual(kwargs["env"]["WANDB_FORCE"], "true")
            self.assertNotIn("WANDB_RUN_ID", kwargs["env"])
            self.assertNotIn("WANDB_RESUME", kwargs["env"])
            self.assertIn(
                f"[SKIP completed] {completed_job.model}/{completed_job.loss}",
                output.getvalue(),
            )
            self.assertFalse(completed_job.log_path.exists())
            self.assertTrue(running_job.log_path.is_file())

    def test_old_or_drifted_protocol_cannot_enter_v5_namespace(self):
        plan = yaml.safe_load(run_all_loss_hpo_v5.DEFAULT_PLAN.read_text())
        mutations = []

        with_baseline = copy.deepcopy(plan)
        with_baseline["baseline"] = {"root": "save/old"}
        mutations.append((with_baseline, "fields"))

        promoted = copy.deepcopy(plan)
        promoted["successive_halving"]["budgets"] = [2, 6]
        mutations.append((promoted, "one safety-cap rung"))

        short_patience = copy.deepcopy(plan)
        short_patience["early_stopping"]["patience"] = 2
        mutations.append((short_patience, "early_stopping"))

        small_batch = copy.deepcopy(plan)
        small_batch["fixed_parameters"][
            "data.dataloader_init_args.batch_size"
        ] = 4
        mutations.append((small_batch, "batch20/GA1"))

        with tempfile.TemporaryDirectory() as temporary_directory:
            for index, (payload, message) in enumerate(mutations):
                with self.subTest(index=index):
                    path = Path(temporary_directory) / f"invalid-{index}.yaml"
                    path.write_text(
                        yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
                    )
                    with self.assertRaisesRegex(ConfigurationError, message):
                        run_all_loss_hpo_v5.load_plan(path)

            _, jobs = _jobs(Path(temporary_directory) / "study")
            job = jobs[0]
            payload = _state_payload(job, running=True)
            payload["identity"]["study_name"] = payload["identity"][
                "study_name"
            ].replace("v5", "v4")
            job.state_path.parent.mkdir(parents=True, exist_ok=True)
            job.state_path.write_text(json.dumps(payload), encoding="utf-8")
            status = run_all_loss_hpo_v5.read_state_status(job)
            self.assertEqual(status.name, "invalid")
            self.assertIn("identity", status.detail)
            with self.assertRaisesRegex(ConfigurationError, "invalid v5 state"):
                run_all_loss_hpo_v5.execute_jobs(
                    [job],
                    gpus=["0"],
                    python=Path(sys.executable),
                    tuner=ROOT / "scripts" / "tune.py",
                    dry_run=True,
                )


if __name__ == "__main__":
    unittest.main()
