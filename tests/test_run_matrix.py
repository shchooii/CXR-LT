"""Unit tests for the GPU matrix orchestrator (no training is launched)."""

from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_matrix


class MatrixConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = run_matrix.load_matrix()

    def test_official_matrix_has_two_models_and_eleven_losses(self) -> None:
        self.assertEqual(self.config["models"], ["basic", "comic-s"])
        self.assertEqual(tuple(self.config["losses"]), run_matrix.SUPPORTED_LOSSES)
        self.assertNotIn("comic", self.config["models"])

    def test_smoke_expands_full_cross_product_without_test(self) -> None:
        jobs = run_matrix.build_jobs(self.config, "smoke")
        self.assertEqual(len(jobs), 2 * 11)
        self.assertTrue(all(job.seed == 2026 for job in jobs))
        self.assertTrue(all(not job.auto_test for job in jobs))
        self.assertTrue(
            all("--trainer.fast_dev_run=true" in job.extra_args for job in jobs)
        )

    def test_final_test_requires_explicit_acknowledgement(self) -> None:
        safe_jobs = run_matrix.build_jobs(
            self.config, "final", pairs=[("comic-s", "mfm")]
        )
        test_jobs = run_matrix.build_jobs(
            self.config,
            "final",
            pairs=[("comic-s", "mfm")],
            allow_test=True,
        )
        self.assertEqual(len(safe_jobs), 3)
        self.assertTrue(all(not job.auto_test for job in safe_jobs))
        self.assertTrue(all(job.auto_test for job in test_jobs))
        self.assertTrue(
            all(job.protocol_tag.startswith("matrix-final-fit-src") for job in safe_jobs)
        )
        self.assertTrue(
            all(
                job.protocol_tag.startswith("matrix-final-autotest-src")
                for job in test_jobs
            )
        )
        self.assertTrue(
            {job.run_id for job in safe_jobs}.isdisjoint(
                {job.run_id for job in test_jobs}
            )
        )
        with self.assertRaises(run_matrix.ConfigurationError):
            run_matrix.build_jobs(self.config, "sweep", allow_test=True)

    def test_final_always_requires_explicit_pairs(self) -> None:
        with self.assertRaises(run_matrix.ConfigurationError):
            run_matrix.build_jobs(self.config, "final")

    def test_duplicate_or_grouped_gpu_workers_are_rejected(self) -> None:
        for value in ("0,0", "0,,1", ["0", "0"], ["0,1"]):
            with self.subTest(value=value):
                with self.assertRaises(run_matrix.ConfigurationError):
                    run_matrix.parse_gpus(value)
        self.assertEqual(run_matrix.parse_gpus("0,1"), ["0", "1"])

    def test_optional_stage_duplicates_are_rejected(self) -> None:
        invalid = copy.deepcopy(self.config)
        invalid["stages"]["smoke"]["models"] = ["basic", "basic"]
        with self.assertRaises(run_matrix.ConfigurationError):
            run_matrix.validate_matrix(invalid)

    def test_training_identity_covers_recursive_code_and_backbone_provenance(self) -> None:
        required = {
            "model",
            "dataset",
            "callbacks",
            "scripts/check_environment.py",
            "scripts/prepare_backbone.py",
            "scripts/run_manifest.py",
            "artifacts/backbone.json",
        }
        self.assertTrue(required.issubset(set(self.config["identity_paths"])))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "model"
            source.mkdir()
            code = source / "example.py"
            code.write_text("VALUE = 1\n", encoding="utf-8")
            first = run_matrix.training_source_fingerprint(("model",), root)
            cache = source / "__pycache__"
            cache.mkdir()
            (cache / "example.pyc").write_bytes(b"runtime noise")
            self.assertEqual(
                first,
                run_matrix.training_source_fingerprint(("model",), root),
            )
            code.write_text("VALUE = 2\n", encoding="utf-8")
            self.assertNotEqual(
                first,
                run_matrix.training_source_fingerprint(("model",), root),
            )

    def test_launcher_contract_and_run_identity_ignore_gpu(self) -> None:
        job = run_matrix.build_jobs(
            self.config,
            "sweep",
            models=["basic"],
            losses=["bce"],
        )[0]
        command_zero = job.command(Path("run_experiment.sh"), "0")
        command_one = job.command(Path("run_experiment.sh"), "1")
        self.assertEqual(command_zero[1:6], ["basic", "bce", "0", "42", "0"])
        self.assertEqual(command_one[1:6], ["basic", "bce", "1", "42", "0"])
        self.assertEqual(job.run_id, job.run_id)

    def test_wandb_metadata_distinguishes_matrix_stage_and_run_not_gpu(self) -> None:
        job = run_matrix.build_jobs(
            self.config,
            "sweep",
            models=["basic"],
            losses=["bce"],
        )[0]
        command_zero, environment_zero = run_matrix._job_launch_spec(
            job, Path("run_experiment.sh"), "0"
        )
        command_seven, environment_seven = run_matrix._job_launch_spec(
            job, Path("run_experiment.sh"), "7"
        )

        self.assertNotEqual(command_zero[3], command_seven[3])
        self.assertEqual(environment_zero, environment_seven)
        self.assertEqual(environment_zero["CXR_WANDB_STAGE"], "sweep")
        self.assertEqual(environment_zero["CXR_WANDB_JOB_TYPE"], "matrix-sweep")
        self.assertEqual(environment_zero["CXR_WANDB_BUDGET"], "full")
        self.assertEqual(
            environment_zero["CXR_WANDB_RUN_LABEL"],
            job.run_id.rsplit("-", 1)[-1],
        )
        self.assertEqual(
            environment_zero["CXR_WANDB_GROUP"],
            f"cxrlt-v2__matrix-sweep__src-{job.source_fingerprint[:10]}",
        )


class MatrixExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = run_matrix.load_matrix()

    def test_dry_run_neither_launches_nor_writes_manifest(self) -> None:
        jobs = run_matrix.build_jobs(
            self.config,
            "smoke",
            models=["basic"],
            losses=["bce", "dr"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = run_matrix.RunManifest(root / "manifest.json")

            def forbidden_runner(*args, **kwargs):  # pragma: no cover - failure path
                raise AssertionError("dry-run invoked subprocess")

            with contextlib.redirect_stdout(io.StringIO()):
                return_code = run_matrix.execute_jobs(
                    jobs,
                    gpus=["0", "1"],
                    launcher=Path("run_experiment.sh"),
                    repository_root=root,
                    manifest=manifest,
                    log_dir=root / "logs",
                    dry_run=True,
                    process_runner=forbidden_runner,
                )
            self.assertEqual(return_code, 0)
            self.assertFalse(manifest.path.exists())

    def test_completed_jobs_are_idempotently_skipped(self) -> None:
        jobs = run_matrix.build_jobs(
            self.config,
            "sweep",
            models=["basic"],
            losses=["bce", "hill", "focal", "cb"],
        )
        calls: list[list[str]] = []
        lock = threading.Lock()

        def fake_runner(command, **kwargs):
            with lock:
                calls.append(list(command))
            return types.SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            launcher = root / "run_experiment.sh"
            launcher.touch()
            manifest = run_matrix.RunManifest(root / "manifest.json")
            with contextlib.redirect_stdout(io.StringIO()):
                first = run_matrix.execute_jobs(
                    jobs,
                    gpus=["0", "1"],
                    launcher=launcher,
                    repository_root=root,
                    manifest=manifest,
                    log_dir=root / "logs",
                    process_runner=fake_runner,
                )
                second = run_matrix.execute_jobs(
                    jobs,
                    gpus=["1", "2"],
                    launcher=launcher,
                    repository_root=root,
                    manifest=manifest,
                    log_dir=root / "logs",
                    process_runner=fake_runner,
                )
            self.assertEqual((first, second), (0, 0))
            self.assertEqual(len(calls), len(jobs))
            self.assertEqual({command[3] for command in calls}, {"0", "1"})
            statuses = {
                record["status"]
                for record in manifest.snapshot()["runs"].values()
            }
            self.assertEqual(statuses, {"completed"})

    def test_failed_retry_resumes_last_checkpoint_and_dry_run_displays_it(self) -> None:
        job = run_matrix.build_jobs(
            self.config,
            "sweep",
            models=["basic"],
            losses=["bce"],
        )[0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = (
                root
                / "save"
                / "cxrlt-v2"
                / job.model
                / job.loss
                / f"protocol_{job.protocol_tag}"
                / "trial_unit"
                / f"seed_{job.seed}"
                / "checkpoints"
                / "last.ckpt"
            )
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            # A best checkpoint may coexist; last.ckpt remains authoritative.
            (checkpoint.parent / "epoch=2.ckpt").touch()
            manifest = run_matrix.RunManifest(root / "manifest.json")
            manifest.update(job, "failed")

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = run_matrix.execute_jobs(
                    [job],
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    manifest=manifest,
                    log_dir=root / "logs",
                    dry_run=True,
                    retry_failed=True,
                )
            self.assertEqual(result, 0)
            self.assertIn("CXR_ALLOW_EXISTING_RUN=1", output.getvalue())
            self.assertIn(f"--ckpt_path={checkpoint.resolve()}", output.getvalue())
            self.assertEqual(manifest.status(job.run_id), "failed")

            captured: dict[str, object] = {}

            def fake_runner(command, **kwargs):
                captured["command"] = list(command)
                captured["env"] = dict(kwargs["env"])
                return types.SimpleNamespace(returncode=0)

            with contextlib.redirect_stdout(io.StringIO()):
                result = run_matrix.execute_jobs(
                    [job],
                    gpus=["1"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    manifest=manifest,
                    log_dir=root / "logs",
                    retry_failed=True,
                    process_runner=fake_runner,
                )
            self.assertEqual(result, 0)
            self.assertIn(
                f"--ckpt_path={checkpoint.resolve()}", captured["command"]
            )
            self.assertEqual(captured["env"]["CXR_ALLOW_EXISTING_RUN"], "1")

    def test_running_retry_without_checkpoint_is_a_clean_start(self) -> None:
        job = run_matrix.build_jobs(
            self.config,
            "sweep",
            models=["basic"],
            losses=["hill"],
        )[0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = run_matrix.RunManifest(root / "manifest.json")
            manifest.update(job, "running")
            calls: list[tuple[list[str], dict[str, str]]] = []

            def fake_runner(command, **kwargs):
                calls.append((list(command), dict(kwargs["env"])))
                return types.SimpleNamespace(returncode=0)

            with contextlib.redirect_stdout(io.StringIO()):
                result = run_matrix.execute_jobs(
                    [job],
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    manifest=manifest,
                    log_dir=root / "logs",
                    retry_running=True,
                    process_runner=fake_runner,
                )
            self.assertEqual(result, 0)
            self.assertEqual(len(calls), 1)
            command, environment = calls[0]
            self.assertFalse(any(arg.startswith("--ckpt_path") for arg in command))
            self.assertNotIn("CXR_ALLOW_EXISTING_RUN", environment)

    def test_retry_rejects_ambiguous_run_directories(self) -> None:
        job = run_matrix.build_jobs(
            self.config,
            "sweep",
            models=["comic-s"],
            losses=["dr"],
        )[0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            protocol_root = (
                root
                / "save"
                / "cxrlt-v2"
                / job.model
                / job.loss
                / f"protocol_{job.protocol_tag}"
            )
            for trial_name in ("trial_a", "trial_b"):
                checkpoint = (
                    protocol_root
                    / trial_name
                    / f"seed_{job.seed}"
                    / "checkpoints"
                    / "last.ckpt"
                )
                checkpoint.parent.mkdir(parents=True)
                checkpoint.touch()
            manifest = run_matrix.RunManifest(root / "manifest.json")
            manifest.update(job, "failed")
            with self.assertRaisesRegex(
                run_matrix.ConfigurationError, "ambiguous across run directories"
            ):
                run_matrix.execute_jobs(
                    [job],
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    manifest=manifest,
                    log_dir=root / "logs",
                    dry_run=True,
                    retry_failed=True,
                )

    def test_duplicate_jobs_and_worker_errors_return_nonzero(self) -> None:
        job = run_matrix.build_jobs(
            self.config,
            "sweep",
            models=["basic"],
            losses=["bce"],
        )[0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = run_matrix.RunManifest(root / "manifest.json")
            with self.assertRaises(run_matrix.ConfigurationError):
                run_matrix.execute_jobs(
                    [job, job],
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    manifest=manifest,
                    log_dir=root / "logs",
                    dry_run=True,
                )

            class BrokenManifest(run_matrix.RunManifest):
                def update(self, *args, **kwargs):
                    raise OSError("simulated manifest failure")

            broken = BrokenManifest(root / "broken.json")
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_matrix.execute_jobs(
                    [job],
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    manifest=broken,
                    log_dir=root / "logs",
                    process_runner=lambda *args, **kwargs: types.SimpleNamespace(
                        returncode=0
                    ),
                )
            self.assertEqual(result, 1)

    def test_process_lock_rejects_a_second_orchestrator(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            lock_path = Path(temporary) / "study.lock"
            with run_matrix.exclusive_file_lock(lock_path):
                with self.assertRaises(run_matrix.ConfigurationError):
                    with run_matrix.exclusive_file_lock(lock_path):
                        self.fail("nested process lock unexpectedly succeeded")


if __name__ == "__main__":
    unittest.main()
