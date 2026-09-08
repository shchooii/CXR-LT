"""Focused tests for one-shot evaluation of tuning winners (no GPU is used)."""

from __future__ import annotations

import dataclasses
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from scripts import run_tuned_tests


class TunedEvaluationTests(unittest.TestCase):
    def _fixture(self, temporary: Path):
        temporary.mkdir(parents=True, exist_ok=True)
        repository = temporary / "repo"
        data_dir = temporary / "mimic-cxr"
        data_dir.mkdir()
        evaluation_root = temporary / "evaluations"
        state_path = temporary / "study.json"
        candidate_id = "trial-a1b2c3d4e5f6"
        parameters = {
            "data.dataloader_init_args.batch_size": 20,
            "model.htb_gamma": 2.0,
            "model.lambda_b": 1.0,
            "model.lambda_m": 0.5,
            "model.loss_kwargs.gamma_neg": 4,
            "model.lr": 0.00006,
            "model.total_steps": 238020,
            "model.weight_decay": 0.0001,
            "trainer.accumulate_grad_batches": 1,
        }
        formatted_parameters = [
            f"--{name}={run_tuned_tests._format_cli_value(value)}"
            for name, value in parameters.items()
        ]

        checkpoints: dict[int, Path] = {}
        summaries: dict[int, Path] = {}
        protocols: dict[int, str] = {}
        scores = {5: 0.40, 10: 0.45, 20: 0.45}
        for budget in (5, 10, 20):
            protocol = f"tune-unit-comic-s-ral-{candidate_id}-e{budget}-cfgdeadbeef"
            protocols[budget] = protocol
            run_dir = (
                repository
                / "save/cxrlt-v2/comic-s/ral"
                / f"protocol_{protocol}"
                / f"trial_run{budget}"
                / "seed_42"
            )
            checkpoint = run_dir / "checkpoints" / f"epoch={budget}-best.ckpt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(f"validation checkpoint e{budget}".encode())
            (checkpoint.parent / "last.ckpt").write_bytes(
                f"resume checkpoint e{budget}".encode()
            )
            checkpoints[budget] = checkpoint
            manifest = {
                "status": "completed",
                "seed": 42,
                "auto_test": False,
                "data_dir": str(data_dir),
                "identity": {
                    "model": "comic-s",
                    "loss": "ral",
                    "protocol": protocol,
                    "extra_args": [
                        f"--trainer.max_epochs={budget}",
                        *formatted_parameters,
                    ],
                },
            }
            (run_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            # At e20 the callback retains the e10 score and can point back to
            # e10.  The evaluator must therefore not assume final-rung ckpt.
            best_checkpoint = checkpoint if budget != 20 else checkpoints[10]
            summary_path = run_dir / "summary.json"
            summary_path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "monitor": "val_map_macro",
                        "mode": "max",
                        "best_score": scores[budget],
                        "best_checkpoint": str(best_checkpoint),
                    }
                ),
                encoding="utf-8",
            )
            summaries[budget] = summary_path

        rungs = {}
        for budget in (5, 10, 20):
            trial_id = f"{candidate_id}-e{budget}"
            rungs[str(budget)] = {
                "budget": budget,
                "candidate_ids": [candidate_id],
                "trials": {
                    trial_id: {
                        "trial_id": trial_id,
                        "candidate_id": candidate_id,
                        "budget": budget,
                        "parameters": parameters,
                        "status": "completed",
                        "metric": scores[budget],
                        "metric_source": str(summaries[budget]),
                        "protocol_tag": protocols[budget],
                        "lineage": (
                            None
                            if budget == 5
                            else {
                                "kind": "promotion",
                                "source_trial_id": (
                                    f"{candidate_id}-e{5 if budget == 10 else 10}"
                                ),
                                "source_budget": 5 if budget == 10 else 10,
                                "checkpoint": str(
                                    checkpoints[5 if budget == 10 else 10]
                                    .parent
                                    / "last.ckpt"
                                ),
                            }
                        ),
                    }
                },
            }
        state = {
            "schema_version": 1,
            "identity": {
                "study_name": "unit-l9",
                "config_digest": "deadbeef" * 8,
                "model": "comic-s",
                "loss": "ral",
                "training_seed": 42,
                "candidate_count": 1,
                "training_source_fingerprint": "cafe" * 16,
                "strategy": "grid",
            },
            "candidates": [
                {"candidate_id": candidate_id, "parameters": parameters}
            ],
            "rungs": rungs,
            "best": {
                "candidate_id": candidate_id,
                "metric": 0.45,
                "budget": 20,
            },
        }
        state_path.write_text(json.dumps(state), encoding="utf-8")
        return {
            "repository": repository,
            "data_dir": data_dir,
            "evaluation_root": evaluation_root,
            "state_path": state_path,
            "state": state,
            "candidate_id": candidate_id,
            "parameters": parameters,
            "checkpoints": checkpoints,
            "summaries": summaries,
        }

    def test_discovers_first_rung_reaching_final_validation_best(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._fixture(Path(directory))
            job = run_tuned_tests.discover_tuned_job(
                fixture["state_path"],
                repository_root=fixture["repository"],
                evaluation_root=fixture["evaluation_root"],
            )

            self.assertEqual(job.validation_score, 0.45)
            self.assertEqual(job.final_budget, 20)
            self.assertEqual(job.selected_rung_budget, 10)
            self.assertEqual(job.checkpoint, fixture["checkpoints"][10].resolve())
            self.assertNotEqual(job.checkpoint, fixture["checkpoints"][20].resolve())
            self.assertEqual(
                job.extra_args,
                (
                    "--data.dataloader_init_args.batch_size=20",
                    "--model.htb_gamma=2",
                    "--model.lambda_b=1",
                    "--model.lambda_m=0.5",
                    "--model.loss_kwargs.gamma_neg=4",
                ),
            )
            command = job.command(Path("/tmp/eval_checkpoint.sh"), "7")
            command_text = " ".join(command)
            self.assertNotIn("model.lr", command_text)
            self.assertNotIn("weight_decay", command_text)
            self.assertIn("--data.dataloader_init_args.batch_size=20", command_text)
            self.assertEqual(job.metrics_path.parent.name, "batch_20")
            self.assertNotIn("accumulate_grad_batches", command_text)
            self.assertNotIn("total_steps", command_text)

    def test_final_clean_fit_uses_epoch20_last_checkpoint_not_validation_best(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._fixture(Path(directory))
            state = fixture["state"]
            state["identity"]["study_name"] = (
                "ml4h26-tail-v2-final-comic-s-ral-frozen"
            )
            state["rungs"] = {"20": state["rungs"]["20"]}
            trial_id = f"{fixture['candidate_id']}-e20"
            state["rungs"]["20"]["trials"][trial_id]["lineage"] = None
            fixture["state_path"].write_text(json.dumps(state), encoding="utf-8")
            final_run = fixture["summaries"][20].parent
            (final_run / "metrics.jsonl").write_text(
                json.dumps({"epoch": 19, "metrics": {"val_map_macro": 0.45}})
                + "\n",
                encoding="utf-8",
            )
            job = run_tuned_tests.discover_tuned_job(
                fixture["state_path"],
                repository_root=fixture["repository"],
                evaluation_root=fixture["evaluation_root"],
            )
            self.assertEqual(job.selected_rung_budget, 20)
            self.assertEqual(
                job.checkpoint,
                (fixture["checkpoints"][20].parent / "last.ckpt").resolve(),
            )
            self.assertNotEqual(job.checkpoint, fixture["checkpoints"][10].resolve())

    def test_evaluation_arguments_reject_unknown_candidate_parameters(self):
        training_only = {
            "data.dataloader_init_args.batch_size": 20,
            "model.lr": 6.0e-5,
            "model.total_steps": 238020,
            "model.warmup_ratio": 0.03,
            "model.warmup_steps": 0,
            "model.weight_decay": 1.0e-4,
            "trainer.accumulate_grad_batches": 1,
        }
        self.assertEqual(
            run_tuned_tests.evaluation_args(training_only, model="basic"),
            ("--data.dataloader_init_args.batch_size=20",)
        )
        self.assertEqual(
            run_tuned_tests.evaluation_args(
                {**training_only, "model.loss_kwargs.gamma_neg": 4.0},
                model="basic",
            ),
            ("--data.dataloader_init_args.batch_size=20", "--model.loss_kwargs.gamma_neg=4"),
        )
        for unknown in (
            "data.dataloader_init_args.num_workers",
            "model.timm_init_args.drop_rate",
            "trainer.gradient_clip_val",
        ):
            with self.subTest(unknown=unknown):
                with self.assertRaises(run_tuned_tests.ConfigurationError):
                    run_tuned_tests.evaluation_args(
                        {**training_only, unknown: 1}, model="basic"
                    )

    def test_requires_completed_final_budget_validation_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._fixture(Path(directory))
            incomplete = dict(fixture["state"])
            incomplete["best"] = None
            fixture["state_path"].write_text(json.dumps(incomplete), encoding="utf-8")
            with self.assertRaises(run_tuned_tests.StudyIncomplete):
                run_tuned_tests.discover_tuned_job(
                    fixture["state_path"], repository_root=fixture["repository"]
                )

            invalid = dict(fixture["state"])
            invalid["best"] = dict(fixture["state"]["best"], budget=10)
            fixture["state_path"].write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                run_tuned_tests.discover_tuned_job(
                    fixture["state_path"], repository_root=fixture["repository"]
                )

    def test_rejects_test_metric_source_and_ambiguous_run(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._fixture(Path(directory))
            state = fixture["state"]
            trial_id = f"{fixture['candidate_id']}-e20"
            test_source = Path(directory) / "test_metrics.json"
            test_source.write_text("{}", encoding="utf-8")
            state["rungs"]["20"]["trials"][trial_id]["metric_source"] = str(
                test_source
            )
            fixture["state_path"].write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                run_tuned_tests.discover_tuned_job(
                    fixture["state_path"], repository_root=fixture["repository"]
                )

            fixture = self._fixture(Path(directory) / "second")
            original_manifest = next(
                fixture["repository"].glob(
                    "save/cxrlt-v2/comic-s/ral/protocol_*e10*/trial_*/seed_42/manifest.json"
                )
            )
            duplicate = original_manifest.parents[2] / "trial_duplicate/seed_42"
            duplicate.mkdir(parents=True)
            (duplicate / "manifest.json").write_text(
                original_manifest.read_text(encoding="utf-8"), encoding="utf-8"
            )
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                run_tuned_tests.discover_tuned_job(
                    fixture["state_path"], repository_root=fixture["repository"]
                )

    def test_queue_runs_frozen_winner_once_and_writes_all_metric_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            fixture = self._fixture(temporary)
            job = run_tuned_tests.discover_tuned_job(
                fixture["state_path"],
                repository_root=fixture["repository"],
                evaluation_root=fixture["evaluation_root"],
            )
            state_dir = temporary / "orchestration"
            state = run_tuned_tests.TunedEvaluationState(state_dir / "state.json")
            state.freeze_jobs([job])
            calls = []

            def fake_runner(command, **kwargs):
                calls.append((command, kwargs))
                job.metrics_path.parent.mkdir(parents=True, exist_ok=True)
                job.metrics_path.write_text(
                    json.dumps(
                        {
                            "status": "completed",
                            "mode": "test",
                            "checkpoint": str(job.checkpoint),
                            "evaluation_batch_size": 20,
                            "finished_at": "2026-08-19T00:00:00+00:00",
                            "metrics": {
                                name: 0.1 + index / 100
                                for index, name in enumerate(
                                    run_tuned_tests.METRIC_COLUMNS
                                )
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0)

            pending = run_tuned_tests.pending_jobs([job], state)
            self.assertEqual(pending, [job])
            run_tuned_tests._run_jobs(
                pending,
                gpus=("7",),
                launcher=temporary / "eval_checkpoint.sh",
                repository_root=fixture["repository"],
                evaluation_root=fixture["evaluation_root"],
                state=state,
                state_dir=state_dir,
                use_wandb=False,
                wandb_mode="online",
                process_runner=fake_runner,
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(run_tuned_tests.pending_jobs([job], state), [])
            self.assertEqual(len(calls), 1)

            snapshot = state.snapshot()
            self.assertFalse(
                snapshot["selection_policy"]["test_metrics_used_for_selection"]
            )
            record = snapshot["runs"][job.job_id]
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["selected_rung_budget"], 10)
            csv_text = (state_dir / "results.csv").read_text(encoding="utf-8")
            markdown = (state_dir / "results.md").read_text(encoding="utf-8")
            for column in run_tuned_tests.METRIC_COLUMNS:
                self.assertIn(column, csv_text)
            self.assertIn("trial-a1b2c3d4e5f6", markdown)

    def test_completed_test_metrics_require_exact_checkpoint_and_finite_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            fixture = self._fixture(temporary)
            job = run_tuned_tests.discover_tuned_job(
                fixture["state_path"],
                repository_root=fixture["repository"],
                evaluation_root=fixture["evaluation_root"],
            )
            job.metrics_path.parent.mkdir(parents=True)
            complete_metrics = {
                name: 0.1 + index / 100
                for index, name in enumerate(run_tuned_tests.METRIC_COLUMNS)
            }

            def write_metrics(**updates):
                payload = {
                    "status": "completed",
                    "mode": "test",
                    "evaluation_batch_size": 20,
                    "checkpoint": str(job.checkpoint),
                    "metrics": dict(complete_metrics),
                    **updates,
                }
                job.metrics_path.write_text(json.dumps(payload), encoding="utf-8")

            for incorrect_batch in (None, 4):
                write_metrics(evaluation_batch_size=incorrect_batch)
                with self.assertRaises(run_tuned_tests.ConfigurationError):
                    run_tuned_tests._validated_test_metrics(job)
            write_metrics(checkpoint=None)
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                run_tuned_tests._validated_test_metrics(job)

            write_metrics(checkpoint=str(temporary / "different.ckpt"))
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                run_tuned_tests._validated_test_metrics(job)

            missing = dict(complete_metrics)
            missing.pop(run_tuned_tests.METRIC_COLUMNS[-1])
            write_metrics(metrics=missing)
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                run_tuned_tests._validated_test_metrics(job)

            non_finite = dict(complete_metrics)
            non_finite[run_tuned_tests.METRIC_COLUMNS[0]] = float("nan")
            write_metrics(metrics=non_finite)
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                run_tuned_tests._validated_test_metrics(job)

            write_metrics()
            self.assertIsNotNone(run_tuned_tests._validated_test_metrics(job))

            job.checkpoint.write_bytes(b"mutated checkpoint")
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                run_tuned_tests._validated_test_metrics(job)

    def test_development_evaluation_has_separate_identity_path_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            fixture = self._fixture(temporary)
            job = run_tuned_tests.discover_tuned_job(
                fixture["state_path"],
                repository_root=fixture["repository"],
                evaluation_root=fixture["evaluation_root"],
                evaluation_split="development",
            )
            self.assertEqual(job.evaluation_split, "development")
            self.assertIn("development", job.metrics_path.parts)
            self.assertTrue(job.job_id.startswith("tuned-development-"))
            self.assertEqual(
                job.command(temporary / "eval_checkpoint.sh", "3")[5],
                "development",
            )
            self.assertEqual(
                job.environment(use_wandb=False, wandb_mode="online")[
                    "CXR_EVALUATION_SPLIT"
                ],
                "development",
            )

            state = run_tuned_tests.TunedEvaluationState(
                temporary / "development-state.json",
                evaluation_split="development",
            )
            state.freeze_jobs([job])
            job.metrics_path.parent.mkdir(parents=True)
            job.metrics_path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "mode": "test",
                        "evaluation_split": "development",
                        "evaluation_batch_size": 20,
                        "checkpoint": str(job.checkpoint),
                        "metrics": {
                            name: 0.1 for name in run_tuned_tests.METRIC_COLUMNS
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNotNone(run_tuned_tests._validated_test_metrics(job))
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                run_tuned_tests.TunedEvaluationState(
                    state.path,
                    evaluation_split="test",
                )

    def test_gpu_pool_is_restricted_to_physical_ids_two_through_seven(self):
        self.assertEqual(
            run_tuned_tests.parse_gpus("4,5,6,7"), ("4", "5", "6", "7")
        )
        self.assertEqual(run_tuned_tests.parse_gpus("2,3"), ("2", "3"))
        self.assertEqual(run_tuned_tests.parse_gpus("3"), ("3",))
        self.assertEqual(run_tuned_tests.parse_gpus("7,4"), ("7", "4"))
        for invalid in ("0", "1,2", "4,8", "0,1"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(run_tuned_tests.ConfigurationError):
                    run_tuned_tests.parse_gpus(invalid)

    def test_exact_eighteen_state_tail_factorial_gate(self):
        seeds = run_tuned_tests.parse_required_tail_seeds("42,3407,9137")
        self.assertEqual(seeds, (42, 3407, 9137))
        jobs = [
            SimpleNamespace(model=model, loss=loss, seed=seed)
            for model, loss in run_tuned_tests.TAIL_FINAL_PAIRS
            for seed in seeds
        ]
        run_tuned_tests.validate_tail_factorial(jobs, seeds)
        with self.assertRaisesRegex(
            run_tuned_tests.ConfigurationError, "exactly one frozen state"
        ):
            run_tuned_tests.validate_tail_factorial(jobs[:-1], seeds)
        for invalid in ("", "42,42", "42,-1", "42,bad"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(run_tuned_tests.ConfigurationError):
                    run_tuned_tests.parse_required_tail_seeds(invalid)

    def test_result_aggregation_reports_three_seed_mean_and_sample_sd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = {}
            for seed, value in ((42, 0.1), (3407, 0.2), (9137, 0.3)):
                metrics_path = root / f"seed-{seed}" / "test_metrics.json"
                metrics_path.parent.mkdir(parents=True)
                metrics_path.write_text(
                    json.dumps(
                        {
                            "status": "completed",
                            "mode": "test",
                            "metrics": {
                                name: value for name in run_tuned_tests.METRIC_COLUMNS
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                runs[f"basic-ral-{seed}"] = {
                    "model": "basic",
                    "loss": "ral",
                    "seed": seed,
                    "status": "completed",
                    "validation_map": value,
                    "validation_metric": "val_tail_head_constrained",
                    "selection_details": {
                        "objective_value": value,
                        "constraint_value": 0.6 + value / 10,
                        "head_floor": 0.59,
                        "head_violation": 0.0,
                        "feasible": True,
                    },
                    "metrics_path": str(metrics_path),
                }
            run_tuned_tests.write_result_tables({"runs": runs}, root)

            with (root / "results_aggregate.csv").open(
                encoding="utf-8", newline=""
            ) as handle:
                aggregate = list(csv.DictReader(handle))
            self.assertEqual(len(aggregate), 1)
            row = aggregate[0]
            self.assertEqual(row["n_fits"], "3")
            self.assertEqual(row["n_completed"], "3")
            self.assertEqual(row["seeds"], "42,3407,9137")
            self.assertAlmostEqual(float(row["test_map_macro_mean"]), 0.2)
            self.assertAlmostEqual(float(row["test_map_macro_sd"]), 0.1)
            markdown = (root / "results_aggregate.md").read_text(encoding="utf-8")
            self.assertIn("Mean ± sample SD", markdown)
            self.assertIn("0.20000 ± 0.10000", markdown)

    def test_incomplete_input_blocks_every_test_until_global_freeze(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            fixture = self._fixture(temporary)
            job = run_tuned_tests.discover_tuned_job(
                fixture["state_path"],
                repository_root=fixture["repository"],
                evaluation_root=fixture["evaluation_root"],
            )
            state = run_tuned_tests.TunedEvaluationState(
                temporary / "orchestration/state.json"
            )
            incomplete = {temporary / "second-study.json": "best is not final"}

            self.assertEqual(
                run_tuned_tests.pending_jobs_after_global_freeze(
                    [job], incomplete, state
                ),
                [],
            )
            self.assertEqual(state.snapshot()["frozen_sources"], {})
            self.assertEqual(
                run_tuned_tests.pending_jobs_after_global_freeze([job], {}, state),
                [job],
            )
            self.assertIn(
                str(fixture["state_path"].resolve()),
                state.snapshot()["frozen_sources"],
            )

    def test_source_state_cannot_freeze_a_second_winner_or_content_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            fixture = self._fixture(temporary)
            job = run_tuned_tests.discover_tuned_job(
                fixture["state_path"],
                repository_root=fixture["repository"],
                evaluation_root=fixture["evaluation_root"],
            )
            state = run_tuned_tests.TunedEvaluationState(
                temporary / "orchestration/state.json"
            )
            state.freeze_jobs([job])
            state = run_tuned_tests.TunedEvaluationState(state.path)

            second_winner = dataclasses.replace(job, candidate_id="trial-second")
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                state.freeze_jobs([second_winner])

            fixture["state_path"].write_text(
                fixture["state_path"].read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )
            changed_hash = run_tuned_tests._sha256_file(fixture["state_path"])
            changed_source = dataclasses.replace(
                job, source_state_sha256=changed_hash
            )
            with self.assertRaises(run_tuned_tests.ConfigurationError):
                state.freeze_jobs([changed_source])

    def test_existing_state_requires_exact_validation_only_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            invalid_policies = (
                None,
                {
                    **run_tuned_tests.EXPECTED_SELECTION_POLICY,
                    "test_metrics_used_for_selection": True,
                },
                {
                    **run_tuned_tests.EXPECTED_SELECTION_POLICY,
                    "extra": "not permitted",
                },
            )
            for index, policy in enumerate(invalid_policies):
                with self.subTest(policy=policy):
                    path = temporary / f"state-{index}.json"
                    path.write_text(
                        json.dumps(
                            {
                                "schema_version": 1,
                                "selection_policy": policy,
                                "frozen_sources": {},
                                "runs": {},
                            }
                        ),
                        encoding="utf-8",
                    )
                    with self.assertRaises(run_tuned_tests.ConfigurationError):
                        run_tuned_tests.TunedEvaluationState(path)

    def test_constrained_tail_winner_preserves_raw_feasibility_and_source_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            fixture = self._fixture(temporary)
            state = fixture["state"]
            policy = {
                "type": "constrained_tail_v1",
                "objective_metric": "val_tail_map",
                "constraint_metric": "val_head_map",
                "scalar_metric": "val_tail_head_constrained",
                "mode": "max",
                "head_baseline": 0.61,
                "head_margin": 0.01,
                "head_floor": 0.60,
                "fallback": "min_head_violation",
                "valid_classes_metric": "val_tail_valid_ap_classes",
                "expected_valid_classes": 8,
                "sensitivity_margins": [0.0, 0.005, 0.01],
                "baseline_source": {},
                "callback_sha256": "a" * 64,
            }
            scores = {5: 0.19, 10: 0.20, 20: 0.20}
            selected_details = None
            for budget, summary_path in fixture["summaries"].items():
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
                payload.update(
                    monitor="val_tail_head_constrained",
                    best_score=scores[budget],
                )
                if budget != 20:
                    payload["metrics"] = {
                        "val_tail_map": scores[budget],
                        "val_head_map": 0.605,
                        "val_tail_valid_ap_classes": 8.0,
                        "val_tail_head_constrained": scores[budget],
                        "val_tail_head_constrained_feasible": 1.0,
                        "val_tail_head_constrained_head_violation": 0.0,
                    }
                summary_path.write_text(json.dumps(payload), encoding="utf-8")
                trial_id = f"{fixture['candidate_id']}-e{budget}"
                record = state["rungs"][str(budget)]["trials"][trial_id]
                record["metric"] = scores[budget]
                if budget == 10:
                    selected_details = {
                        "objective_metric": "val_tail_map",
                        "objective_value": 0.20,
                        "constraint_metric": "val_head_map",
                        "constraint_value": 0.605,
                        "head_baseline": 0.61,
                        "head_margin": 0.01,
                        "head_floor": 0.60,
                        "feasible": True,
                        "head_violation": 0.0,
                        "scalar_metric": "val_tail_head_constrained",
                        "scalar_value": 0.20,
                        "valid_classes_metric": "val_tail_valid_ap_classes",
                        "valid_classes": 8,
                        "source": str(summary_path),
                        "source_sha256": hashlib.sha256(
                            summary_path.read_bytes()
                        ).hexdigest(),
                    }
            self.assertIsNotNone(selected_details)
            state["identity"]["metric"] = {
                "name": "val_tail_head_constrained",
                "mode": "max",
            }
            state["identity"]["selection_policy"] = policy
            state["best"] = {
                "candidate_id": fixture["candidate_id"],
                "metric": 0.20,
                "budget": 20,
                "selection_details": selected_details,
            }
            fixture["state_path"].write_text(json.dumps(state), encoding="utf-8")

            job = run_tuned_tests.discover_tuned_job(
                fixture["state_path"],
                repository_root=fixture["repository"],
                evaluation_root=fixture["evaluation_root"],
                selection_metric="val_tail_head_constrained",
            )
            self.assertEqual(job.validation_metric, "val_tail_head_constrained")
            self.assertEqual(job.selected_rung_budget, 10)
            self.assertTrue(job.selection_details["feasible"])
            evaluation_state = run_tuned_tests.TunedEvaluationState(
                temporary / "tail-eval/state.json",
                selection_metric="val_tail_head_constrained",
            )
            self.assertEqual(
                evaluation_state.snapshot()["selection_policy"]["metric"],
                "val_tail_head_constrained",
            )


if __name__ == "__main__":
    unittest.main()
