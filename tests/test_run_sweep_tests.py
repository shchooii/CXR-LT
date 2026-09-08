"""Unit tests for post-hoc sweep evaluation orchestration (no GPU is used)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts import run_sweep_tests


class SweepEvaluationTests(unittest.TestCase):
    def _fixture(self, temporary: Path):
        repository = temporary / "repo"
        data_dir = temporary / "mimic-cxr"
        data_dir.mkdir()
        protocol = "matrix-sweep-src0123456789"
        training_run_id = "sweep-basic-bce-s42-abc123def456"
        run_dir = (
            repository
            / "save/cxrlt-v2/basic/bce"
            / f"protocol_{protocol}"
            / "trial_deadbeef1234"
            / "seed_42"
        )
        checkpoint = run_dir / "checkpoints/epoch=03-val_map_macro=0.4.ckpt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"validation-best checkpoint")
        (run_dir / "checkpoints/last.ckpt").write_bytes(b"not the selected checkpoint")
        (run_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "seed": 42,
                    "data_dir": str(data_dir),
                    "identity": {
                        "model": "basic",
                        "loss": "bce",
                        "protocol": protocol,
                    },
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "best_score": 0.4,
                    "best_checkpoint": str(checkpoint),
                }
            ),
            encoding="utf-8",
        )
        state_path = temporary / "sweep.json"
        state_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "runs": {
                        training_run_id: {
                            "status": "completed",
                            "job": {
                                "model": "basic",
                                "loss": "bce",
                                "seed": 42,
                                "protocol_tag": protocol,
                                "extra_args": [],
                            },
                        },
                        "still-running": {
                            "status": "running",
                            "job": {
                                "model": "comic-s",
                                "loss": "mfm",
                                "seed": 42,
                                "protocol_tag": protocol,
                                "extra_args": [],
                            },
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        evaluation_root = temporary / "evaluations"
        return repository, state_path, evaluation_root, checkpoint, training_run_id

    def test_discovery_uses_only_completed_validation_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            repository, state_path, evaluation_root, checkpoint, run_id = self._fixture(
                temporary
            )
            jobs, training_state = run_sweep_tests.discover_completed_jobs(
                state_path,
                repository_root=repository,
                evaluation_root=evaluation_root,
            )

            self.assertEqual(len(training_state["runs"]), 2)
            self.assertEqual(len(jobs), 1)
            job = jobs[0]
            self.assertEqual(job.training_run_id, run_id)
            self.assertEqual(job.checkpoint, checkpoint.resolve())
            self.assertNotEqual(job.checkpoint.name, "last.ckpt")
            self.assertEqual(job.validation_map, 0.4)
            self.assertEqual(
                job.metrics_path,
                evaluation_root
                / "basic/bce/test"
                / f"checkpoint_{job.checkpoint_sha256}"
                / "test_metrics.json",
            )

    def test_wandb_environment_links_checkpoint_and_training_run(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            repository, state_path, evaluation_root, _, run_id = self._fixture(temporary)
            job = run_sweep_tests.discover_completed_jobs(
                state_path,
                repository_root=repository,
                evaluation_root=evaluation_root,
            )[0][0]
            environment = job.environment(use_wandb=True, wandb_mode="online")

            self.assertEqual(environment["CXR_USE_WANDB"], "1")
            self.assertEqual(environment["WANDB_MODE"], "online")
            self.assertEqual(environment["CXR_WANDB_TRAINING_RUN"], run_id)
            self.assertEqual(
                environment["CXR_WANDB_CHECKPOINT_SHA256"], job.checkpoint_sha256
            )
            self.assertIn("model-basic", environment["WANDB_TAGS"].split(","))
            self.assertIn(
                f"training-run-{run_id}", environment["WANDB_TAGS"].split(",")
            )
            self.assertIn(
                f"checkpoint-{job.checkpoint_sha256[:12]}",
                environment["WANDB_TAGS"].split(","),
            )
            self.assertTrue(
                all(len(tag) <= 64 for tag in environment["WANDB_TAGS"].split(","))
            )
            self.assertEqual(
                environment["WANDB_RUN_GROUP"],
                "cxrlt-v2__matrix-sweep-test__src-0123456789",
            )

    def test_completed_metrics_generate_csv_and_markdown_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            repository, state_path, evaluation_root, _, _ = self._fixture(temporary)
            job = run_sweep_tests.discover_completed_jobs(
                state_path,
                repository_root=repository,
                evaluation_root=evaluation_root,
            )[0][0]
            job.metrics_path.parent.mkdir(parents=True)
            job.metrics_path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "metrics": {
                            "test_map_macro": 0.31,
                            "test_mauroc_macro": 0.82,
                            "test_f1_macro_0p5": 0.27,
                            "test_f1_macro_valopt": 0.35,
                            "test_head_map": 0.61,
                            "test_medium_map": 0.22,
                            "test_tail_map": 0.10,
                        },
                    }
                ),
                encoding="utf-8",
            )
            output = temporary / "orchestration"
            state = run_sweep_tests.EvaluationState(output / "state.json")
            state.update(
                job,
                "completed",
                wandb_url="https://wandb.ai/entity/project/runs/example",
            )
            run_sweep_tests.write_result_tables(state.snapshot(), output)

            csv_text = (output / "results.csv").read_text(encoding="utf-8")
            markdown = (output / "results.md").read_text(encoding="utf-8")
            self.assertIn("test_map_macro", csv_text)
            self.assertIn("0.31", csv_text)
            self.assertIn("| basic | bce | 42 | completed |", markdown)
            self.assertIn("[run](https://wandb.ai/entity/project/runs/example)", markdown)

    def test_gpu_and_override_validation(self):
        self.assertEqual(run_sweep_tests.parse_gpus("0,1,2"), ("0", "1", "2"))
        for invalid in ("", "0,0", "0,,1", "gpu0"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(run_sweep_tests.ConfigurationError):
                    run_sweep_tests.parse_gpus(invalid)
        self.assertEqual(
            run_sweep_tests._safe_eval_args(["--model.loss_kwargs.gamma=2"]),
            ("--model.loss_kwargs.gamma=2",),
        )
        with self.assertRaises(run_sweep_tests.ConfigurationError):
            run_sweep_tests._safe_eval_args(["--trainer.limit_test_batches=1"])


if __name__ == "__main__":
    unittest.main()
