import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_all_loss_hpo_v6
from scripts.run_matrix import ConfigurationError, SUPPORTED_LOSSES, SUPPORTED_MODELS
from scripts.tune import generate_candidates


def _option(command, name):
    index = command.index(name)
    return command[index + 1]


def _jobs(output_root):
    plan = run_all_loss_hpo_v6.load_plan(run_all_loss_hpo_v6.DEFAULT_PLAN)
    return plan, run_all_loss_hpo_v6.build_jobs(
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
                "candidate_id": job.candidate_ids[-1],
                "metric": 0.5,
                "budget": 20,
            }
            if completed
            else None
        ),
    }


class AllLossHpoV6RunnerTests(unittest.TestCase):
    def test_plan_builds_exactly_76_variants_and_zero_default_centers(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan, jobs = _jobs(Path(temporary_directory) / "all-loss-grid-v6")
            v5_plan = yaml.safe_load(
                (ROOT / "tuning" / "all_loss_hpo_plan_v5.yaml").read_text()
            )

            expected_pairs = {
                (model, loss)
                for model in SUPPORTED_MODELS
                for loss in SUPPORTED_LOSSES
            }
            self.assertEqual(plan["campaign"]["name"], "cxrlt-all-loss-grid-v6")
            self.assertEqual(
                plan["campaign"]["deadline_kst"],
                "2026-09-03T23:59:59+09:00",
            )
            self.assertEqual(plan["campaign"]["candidate_scope"], "variants_only")
            self.assertEqual(plan["campaign"]["metric"], {"name": "val_map_macro", "mode": "max"})
            self.assertNotIn("baseline", plan)
            self.assertEqual(len(jobs), 22)
            self.assertEqual({(job.model, job.loss) for job in jobs}, expected_pairs)
            self.assertEqual(sum(job.candidate_count for job in jobs), 76)
            self.assertEqual(len({job.config_path for job in jobs}), 22)
            self.assertTrue(
                all("all-loss-grid-v6" in str(job.config_path) for job in jobs)
            )

            for loss in SUPPORTED_LOSSES:
                self.assertEqual(plan["losses"][loss], v5_plan["losses"][loss])

            for job in jobs:
                config = yaml.safe_load(job.config_text)
                variants = plan["losses"][job.loss]["variants"]
                default = plan["losses"][job.loss]["default"]
                expected_count = run_all_loss_hpo_v6.EXPECTED_VARIANT_COUNTS[job.loss]
                self.assertEqual(job.candidate_count, expected_count)
                self.assertEqual(config["study"]["strategy"], "grid")
                self.assertEqual(
                    config["study"]["state_dir"],
                    "save/orchestration/tuning/all-loss-grid-v6",
                )
                self.assertEqual(
                    config["successive_halving"],
                    {"budgets": [20], "reduction_factor": 3},
                )
                self.assertEqual(
                    config["early_stopping"],
                    {
                        "enabled": True,
                        "patience": 3,
                        "min_delta": 0.0001,
                        "check_finite": True,
                        "reset_on_promotion": False,
                    },
                )
                self.assertEqual(config["grid_candidates"], variants)
                candidate_keys = set(variants[0])
                center = {name: default[name] for name in candidate_keys}
                self.assertNotIn(center, config["grid_candidates"])
                self.assertEqual(
                    config["fixed_parameters"]["data.dataloader_init_args.batch_size"],
                    20,
                )
                self.assertEqual(
                    config["fixed_parameters"]["trainer.accumulate_grad_batches"],
                    1,
                )
                self.assertEqual(
                    config["fixed_parameters"]["model.total_steps"], 238020
                )
                candidates = generate_candidates(config, job.model, job.loss)
                self.assertEqual(
                    tuple(candidate.candidate_id for candidate in candidates),
                    job.candidate_ids,
                )

            basic_bce = next(
                job for job in jobs if job.model == "basic" and job.loss == "bce"
            )
            bce_config = yaml.safe_load(basic_bce.config_text)
            self.assertNotIn(
                {"model.lr": 3.0e-5, "model.weight_decay": 1.0e-4},
                bce_config["grid_candidates"],
            )
            self.assertNotIn("model.lr", bce_config["fixed_parameters"])
            self.assertNotIn("model.weight_decay", bce_config["fixed_parameters"])

    def test_default_cli_uses_only_gpus_4_to_7(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, jobs = _jobs(Path(temporary_directory) / "output")
            parser_args = run_all_loss_hpo_v6.build_parser().parse_args([])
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
                {_option(command, "--gpus") for command in commands},
                {"4", "5", "6", "7"},
            )
            self.assertTrue(all("--retry-running" in command for command in commands))

            for invalid_gpus in ("0,1,2,3", "4,5,6", "7,6,5,4", "4,5,6,7,8"):
                with self.subTest(invalid_gpus=invalid_gpus):
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        with self.assertRaises(SystemExit):
                            run_all_loss_hpo_v6.main(
                                [
                                    "--dry-run",
                                    "--gpus",
                                    invalid_gpus,
                                    "--output-root",
                                    str(Path(temporary_directory) / "rejected"),
                                ]
                            )
                    self.assertIn(
                        "--gpus must be exactly 4,5,6,7", stderr.getvalue()
                    )

    def test_basic_selection_is_complete_and_queued_before_comic(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan = run_all_loss_hpo_v6.load_plan(run_all_loss_hpo_v6.DEFAULT_PLAN)
            output_root = Path(temporary_directory) / "all-loss-grid-v6"

            all_jobs = run_all_loss_hpo_v6.build_jobs(
                plan,
                output_root,
                source_fingerprint="a" * 64,
                tuner_sha256="b" * 64,
            )
            basic_jobs = run_all_loss_hpo_v6.build_jobs(
                plan,
                output_root,
                models=("basic",),
                source_fingerprint="a" * 64,
                tuner_sha256="b" * 64,
            )

            self.assertEqual(len(basic_jobs), 11)
            self.assertEqual(sum(job.candidate_count for job in basic_jobs), 38)
            self.assertTrue(all(job.model == "basic" for job in basic_jobs))
            self.assertEqual(
                [job.loss for job in basic_jobs], list(SUPPORTED_LOSSES)
            )
            first_comic = next(
                index for index, job in enumerate(all_jobs) if job.model == "comic-s"
            )
            self.assertEqual(first_comic, 11)
            self.assertTrue(all(job.model == "basic" for job in all_jobs[:first_comic]))
            self.assertEqual(run_all_loss_hpo_v6.parse_models("comic-s,basic"), SUPPORTED_MODELS)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                return_code = run_all_loss_hpo_v6.main(
                    [
                        "--dry-run",
                        "--models",
                        "basic",
                        "--output-root",
                        str(output_root),
                    ]
                )
            self.assertEqual(return_code, 0)
            self.assertEqual(output.getvalue().count("[DRY-RUN gpu="), 11)
            self.assertIn("variants=38", output.getvalue())
            self.assertNotIn("comic-s", output.getvalue())

            status_output = io.StringIO()
            with contextlib.redirect_stdout(status_output):
                run_all_loss_hpo_v6.print_status(basic_jobs)
            self.assertIn(
                "planned_studies=11 fresh_arms=38 default_centers=0 variants=38",
                status_output.getvalue(),
            )

    def test_dry_run_is_read_only_and_reports_variant_only_scope(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "not-created"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                return_code = run_all_loss_hpo_v6.main(
                    ["--dry-run", "--output-root", str(output_root)]
                )
            rendered = output.getvalue()
            self.assertEqual(return_code, 0)
            self.assertEqual(rendered.count("[DRY-RUN gpu="), 22)
            for gpu in range(4, 8):
                self.assertIn(f"[DRY-RUN gpu={gpu}]", rendered)
            for gpu in range(4):
                self.assertNotIn(f"[DRY-RUN gpu={gpu}]", rendered)
            self.assertIn("campaign=cxrlt-all-loss-grid-v6", rendered)
            self.assertIn("fresh_arms=76", rendered)
            self.assertIn("default_centers=0", rendered)
            self.assertIn("variants=76", rendered)
            self.assertNotIn("all-loss-grid-v5", rendered)
            self.assertNotIn("all-loss-grid-v4", rendered)
            self.assertFalse(output_root.exists())

    def test_status_reports_single_e20_rung_and_patience_three(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "not-created"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                return_code = run_all_loss_hpo_v6.main(
                    ["--status", "--output-root", str(output_root)]
                )
            rendered = output.getvalue()
            self.assertEqual(return_code, 0)
            self.assertIn("planned_studies=22 fresh_arms=76", rendered)
            self.assertIn("default_centers=0 variants=76", rendered)
            self.assertIn("budget=e20 early_stopping=patience3", rendered)
            self.assertIn("not_started=22", rendered)
            self.assertFalse(output_root.exists())

    def test_real_execution_forces_online_wandb_and_completed_arm_is_variant(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, jobs = _jobs(Path(temporary_directory) / "study")
            running_job = jobs[0]
            run_all_loss_hpo_v6.materialize_configs([running_job])

            calls = []

            def fake_runner(command, **kwargs):
                calls.append((command, kwargs))
                return SimpleNamespace(returncode=0)

            with mock.patch.dict(os.environ, {"INHERITED_SENTINEL": "yes"}, clear=True):
                return_code = run_all_loss_hpo_v6.execute_jobs(
                    [running_job],
                    gpus=["4", "5", "6", "7"],
                    python=Path(sys.executable),
                    tuner=ROOT / "scripts" / "tune.py",
                    repository_root=ROOT,
                    process_runner=fake_runner,
                )
            self.assertEqual(return_code, 0)
            self.assertEqual(len(calls), 1)
            command, kwargs = calls[0]
            self.assertEqual(_option(command, "--gpus"), "4")
            self.assertEqual(kwargs["env"]["INHERITED_SENTINEL"], "yes")
            self.assertEqual(kwargs["env"]["CXR_USE_WANDB"], "1")
            self.assertEqual(kwargs["env"]["WANDB_MODE"], "online")
            self.assertEqual(kwargs["env"]["WANDB_FORCE"], "true")
            self.assertNotIn("WANDB_RUN_ID", kwargs["env"])
            self.assertNotIn("WANDB_RESUME", kwargs["env"])

            running_job.state_path.parent.mkdir(parents=True, exist_ok=True)
            running_job.state_path.write_text(
                json.dumps(_state_payload(running_job, completed=True)), encoding="utf-8"
            )
            status = run_all_loss_hpo_v6.read_state_status(running_job)
            self.assertEqual(status.name, "completed")
            self.assertEqual(status.selected_arm, "variant")

    def test_disabled_wandb_mode_keeps_execution_local(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, jobs = _jobs(Path(temporary_directory) / "study")
            running_job = jobs[0]
            run_all_loss_hpo_v6.materialize_configs([running_job])
            calls = []

            def fake_runner(command, **kwargs):
                calls.append((command, kwargs))
                return SimpleNamespace(returncode=0)

            return_code = run_all_loss_hpo_v6.execute_jobs(
                [running_job],
                gpus=["4", "5", "6", "7"],
                python=Path(sys.executable),
                tuner=ROOT / "scripts" / "tune.py",
                repository_root=ROOT,
                wandb_mode="disabled",
                process_runner=fake_runner,
            )

            self.assertEqual(return_code, 0)
            self.assertEqual(len(calls), 1)
            child_env = calls[0][1]["env"]
            self.assertEqual(child_env["CXR_USE_WANDB"], "0")
            self.assertEqual(child_env["WANDB_MODE"], "disabled")
            self.assertEqual(child_env["WANDB_FORCE"], "false")

    def test_protocol_drift_and_v5_state_are_rejected(self):
        plan = yaml.safe_load(run_all_loss_hpo_v6.DEFAULT_PLAN.read_text())
        mutations = []

        centers = copy.deepcopy(plan)
        centers["campaign"]["candidate_scope"] = "defaults_and_variants"
        mutations.append((centers, "locked v6 campaign"))

        promoted = copy.deepcopy(plan)
        promoted["successive_halving"]["budgets"] = [2, 6]
        mutations.append((promoted, "one safety-cap rung"))

        long_patience = copy.deepcopy(plan)
        long_patience["early_stopping"]["patience"] = 5
        mutations.append((long_patience, "early_stopping"))

        changed_variant = copy.deepcopy(plan)
        changed_variant["losses"]["focal"]["variants"][0][
            "model.loss_kwargs.gamma"
        ] = 0.5
        mutations.append((changed_variant, "variant search table"))

        with tempfile.TemporaryDirectory() as temporary_directory:
            for index, (payload, message) in enumerate(mutations):
                with self.subTest(index=index):
                    path = Path(temporary_directory) / f"invalid-{index}.yaml"
                    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
                    with self.assertRaisesRegex(ConfigurationError, message):
                        run_all_loss_hpo_v6.load_plan(path)

            _, jobs = _jobs(Path(temporary_directory) / "study")
            job = jobs[0]
            payload = _state_payload(job, running=True)
            payload["identity"]["study_name"] = payload["identity"][
                "study_name"
            ].replace("v6", "v5")
            job.state_path.parent.mkdir(parents=True, exist_ok=True)
            job.state_path.write_text(json.dumps(payload), encoding="utf-8")
            status = run_all_loss_hpo_v6.read_state_status(job)
            self.assertEqual(status.name, "invalid")
            self.assertIn("identity", status.detail)
            with self.assertRaisesRegex(ConfigurationError, "invalid v6 state"):
                run_all_loss_hpo_v6.execute_jobs(
                    [job],
                    gpus=["4", "5", "6", "7"],
                    python=Path(sys.executable),
                    tuner=ROOT / "scripts" / "tune.py",
                    dry_run=True,
                )


if __name__ == "__main__":
    unittest.main()
