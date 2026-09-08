import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_all_loss_hpo
from scripts.run_matrix import ConfigurationError, SUPPORTED_LOSSES, SUPPORTED_MODELS
from scripts.tune import generate_candidates


def _option(command, name):
    index = command.index(name)
    return command[index + 1]


def _write_baseline_fixture(root, plan):
    seed = plan["campaign"]["seed"]
    protocol = plan["baseline"]["protocol"]
    for pair_index, (model, loss) in enumerate(
        (model, loss)
        for model in SUPPORTED_MODELS
        for loss in SUPPORTED_LOSSES
    ):
        trial_id = f"fixture-{model.replace('-', '_')}-{loss}"
        run_root = (
            root
            / model
            / loss
            / f"protocol_{protocol}"
            / f"trial_{trial_id}"
            / f"seed_{seed}"
        )
        run_root.mkdir(parents=True, exist_ok=True)
        manifest = {
            "status": "completed",
            "exit_code": 0,
            "auto_test": False,
            "seed": seed,
            "trial_id": trial_id,
            "identity": {
                "model": model,
                "loss": loss,
                "protocol": protocol,
                "config_sha256": plan["baseline"]["config_sha256"],
                "source_sha256": plan["baseline"]["manifest_source_sha256"],
            },
        }
        (run_root / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        historical_score = 0.8 + pair_index / 1000
        summary = {
            "status": "completed",
            "monitor": "val_map_macro",
            "mode": "max",
            "best_score": historical_score,
            "best_checkpoint": str(run_root / "checkpoints" / "best.ckpt"),
        }
        (run_root / "summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
        with (run_root / "metrics.jsonl").open("w", encoding="utf-8") as handle:
            for epoch in range(8):
                handle.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "metrics": {
                                "val_map_macro": 0.2 + pair_index / 1000 + epoch / 100
                            },
                        }
                    )
                    + "\n"
                )


def _fixture_plan(temporary_directory):
    plan = run_all_loss_hpo.load_plan(run_all_loss_hpo.DEFAULT_PLAN)
    plan = copy.deepcopy(plan)
    baseline_root = Path(temporary_directory) / "baselines"
    plan["baseline"]["root"] = str(baseline_root)
    _write_baseline_fixture(baseline_root, plan)
    plan_path = Path(temporary_directory) / "plan.yaml"
    plan_path.write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    validated_plan = run_all_loss_hpo.load_plan(plan_path)
    baselines = run_all_loss_hpo.load_baseline_runs(validated_plan)
    return validated_plan, plan_path, baselines


def _state_payload(job, *, best=None, trial_status=None):
    trials = {}
    if trial_status is not None:
        trials["trial-0"] = {"status": trial_status}
    return {
        "schema_version": 1,
        "identity": {
            "model": job.model,
            "loss": job.loss,
            "training_seed": job.seed,
            "candidate_count": job.candidate_count,
            "config_digest": job.config_digest,
            "training_source_fingerprint": job.source_fingerprint,
            "early_stopping": run_all_loss_hpo.EXPECTED_EARLY_STOPPING,
            "tuner_sha256": job.tuner_sha256,
            "strategy": "grid",
        },
        "candidates": [],
        "rungs": {"2": {"candidate_ids": [], "trials": trials}},
        "best": best,
    }


class AllLossHpoRunnerTests(unittest.TestCase):
    def test_manifest_builds_full_compact_grid_with_baseline_compute(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan, _, baselines = _fixture_plan(temporary_directory)
            output_root = Path(temporary_directory) / "fresh-study"
            jobs = run_all_loss_hpo.build_jobs(plan, baselines, output_root)

            expected_pairs = {
                (model, loss)
                for model in SUPPORTED_MODELS
                for loss in SUPPORTED_LOSSES
            }
            self.assertEqual(len(jobs), 22)
            self.assertEqual({(job.model, job.loss) for job in jobs}, expected_pairs)
            self.assertEqual(sum(job.candidate_count for job in jobs), 76)
            self.assertEqual(len({job.config_path for job in jobs}), 22)
            self.assertEqual(len({job.state_path for job in jobs}), 22)
            self.assertEqual(len({job.log_path for job in jobs}), 22)

            for job in jobs:
                config = yaml.safe_load(job.config_text)
                self.assertEqual(
                    job.candidate_count,
                    run_all_loss_hpo.EXPECTED_VARIANT_COUNTS[job.loss],
                )
                self.assertEqual(config["study"]["strategy"], "grid")
                self.assertNotIn("candidates", config["study"])
                self.assertEqual(
                    config["successive_halving"],
                    run_all_loss_hpo.EXPECTED_HALVING,
                )
                self.assertEqual(
                    config["early_stopping"],
                    run_all_loss_hpo.EXPECTED_EARLY_STOPPING,
                )
                self.assertEqual(
                    config["fixed_parameters"][
                        "data.dataloader_init_args.batch_size"
                    ],
                    4,
                )
                self.assertEqual(
                    config["fixed_parameters"]["trainer.accumulate_grad_batches"],
                    2,
                )
                self.assertEqual(
                    config["fixed_parameters"]["model.total_steps"], 595020
                )
                if job.model == "comic-s":
                    for name, value in run_all_loss_hpo.EXPECTED_COMIC_PARAMETERS.items():
                        self.assertEqual(config["fixed_parameters"][name], value)
                else:
                    self.assertNotIn("model.lambda_m", config["fixed_parameters"])
                self.assertEqual(
                    len(generate_candidates(config, job.model, job.loss)),
                    job.candidate_count,
                )

            bce = next(job for job in jobs if job.model == "basic" and job.loss == "bce")
            bce_config = yaml.safe_load(bce.config_text)
            self.assertEqual(
                bce_config["grid_candidates"], plan["losses"]["bce"]["variants"]
            )
            self.assertNotIn("model.lr", bce_config["fixed_parameters"])
            self.assertNotIn("model.weight_decay", bce_config["fixed_parameters"])
            self.assertFalse(output_root.exists())

    def test_commands_use_unique_pair_configs_and_no_candidate_override(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan, _, baselines = _fixture_plan(temporary_directory)
            jobs = run_all_loss_hpo.build_jobs(
                plan, baselines, Path(temporary_directory) / "output"
            )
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
                {"4", "5", "6", "7"},
            )
            self.assertTrue(all("--candidates" not in command for command in commands))
            self.assertTrue(all("--retry-running" in command for command in commands))

    def test_dry_run_is_read_only_and_reuses_external_baselines(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, plan_path, _ = _fixture_plan(temporary_directory)
            output_root = Path(temporary_directory) / "not-created"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                return_code = run_all_loss_hpo.main(
                    [
                        "--dry-run",
                        "--plan",
                        str(plan_path),
                        "--output-root",
                        str(output_root),
                    ]
                )

            rendered = output.getvalue()
            self.assertEqual(return_code, 0)
            self.assertEqual(rendered.count("[DRY-RUN gpu="), 22)
            self.assertNotIn("--candidates", rendered)
            for gpu in ("4", "5", "6", "7"):
                self.assertIn(f"[DRY-RUN gpu={gpu}]", rendered)
            self.assertIn("reused_baselines=22", rendered)
            self.assertIn("new_candidates=76", rendered)
            self.assertFalse(output_root.exists())

    def test_counterfactual_es_excludes_unobserved_comic_style_rebound(self):
        result = run_all_loss_hpo.counterfactual_comparable_score(
            {
                0: 0.20,
                1: 0.19,  # low-rung patience event occurs only at its boundary
                2: 0.21,  # promotion resets best/wait state
                3: 0.20995,  # first promoted-rung non-improvement
                4: 0.20990,  # second non-improvement triggers patience=2
                5: 0.90,  # rebound is never observed
            }
        )
        self.assertAlmostEqual(result.score, 0.21)
        self.assertEqual(result.stopped_epoch, 4)
        self.assertEqual(result.observed_epochs, (0, 1, 2, 3, 4))
        self.assertEqual(result.stop_reason, "patience")

        non_finite = run_all_loss_hpo.counterfactual_comparable_score(
            {0: 0.20, 1: 0.21, 2: float("nan"), 3: 0.9, 4: 0.9, 5: 0.9}
        )
        self.assertAlmostEqual(non_finite.score, 0.21)
        self.assertEqual(non_finite.stopped_epoch, 2)
        self.assertEqual(non_finite.stop_reason, "non_finite")

    def test_status_reports_comparable_score_without_writing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan, plan_path, baselines = _fixture_plan(temporary_directory)
            basic_bce = baselines[("basic", "bce")]
            self.assertAlmostEqual(basic_bce.comparable_score, 0.25)
            self.assertIsNone(basic_bce.comparable_stopped_epoch)
            self.assertAlmostEqual(basic_bce.historical_best_score, 0.8)
            self.assertTrue(basic_bce.metrics_path.is_file())
            output_root = Path(temporary_directory) / "not-created"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                return_code = run_all_loss_hpo.main(
                    [
                        "--status",
                        "--plan",
                        str(plan_path),
                        "--output-root",
                        str(output_root),
                    ]
                )

            rendered = output.getvalue()
            self.assertEqual(return_code, 0)
            self.assertIn("baseline_runs_reused=22 planned_new_candidates=76", rendered)
            self.assertIn("not_started=22", rendered)
            self.assertIn(
                "comparable=0.25000000 es_stopped_epoch=budget_end "
                "historical_best=0.80000000",
                rendered,
            )
            self.assertFalse(output_root.exists())

    def test_restart_skips_completed_pair_and_reuses_running_tune_state(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan, _, baselines = _fixture_plan(temporary_directory)
            output_root = Path(temporary_directory) / "study"
            completed_job, running_job = run_all_loss_hpo.build_jobs(
                plan, baselines, output_root
            )[:2]
            run_all_loss_hpo.materialize_configs([completed_job, running_job])
            for job, payload in (
                (completed_job, _state_payload(completed_job, best={"metric": 0.5})),
                (running_job, _state_payload(running_job, trial_status="running")),
            ):
                job.state_path.parent.mkdir(parents=True, exist_ok=True)
                job.state_path.write_text(json.dumps(payload), encoding="utf-8")

            completed_status = run_all_loss_hpo.read_state_status(completed_job)
            self.assertEqual(completed_status.selected_arm, "variant")
            self.assertAlmostEqual(completed_status.variant_score, 0.5)
            self.assertIn("baseline_comparable=0.25000000", completed_status.detail)

            calls = []
            calls_lock = threading.Lock()

            def fake_runner(command, **kwargs):
                with calls_lock:
                    calls.append((command, kwargs))
                return SimpleNamespace(returncode=0)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                return_code = run_all_loss_hpo.execute_jobs(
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
            self.assertIn(
                f"[SKIP completed] {completed_job.model}/{completed_job.loss}",
                output.getvalue(),
            )
            self.assertFalse(completed_job.log_path.exists())
            self.assertTrue(running_job.log_path.is_file())

    def test_protocol_drift_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            plan = yaml.safe_load(run_all_loss_hpo.DEFAULT_PLAN.read_text())
            plan["early_stopping"]["patience"] = 1
            plan_path = Path(temporary_directory) / "invalid.yaml"
            plan_path.write_text(yaml.safe_dump(plan), encoding="utf-8")
            with self.assertRaisesRegex(ConfigurationError, "early_stopping"):
                run_all_loss_hpo.load_plan(plan_path)


if __name__ == "__main__":
    unittest.main()
