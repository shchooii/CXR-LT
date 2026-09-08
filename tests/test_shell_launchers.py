from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
EVAL_LAUNCHER = ROOT / "eval_checkpoint.sh"
TRAIN_LAUNCHER = ROOT / "train.sh"
RUN_LAUNCHER = ROOT / "run_experiment.sh"


class EvaluationLauncherTests(unittest.TestCase):
    def _fake_python(self, temporary: Path) -> Path:
        path = temporary / "fake-python"
        path.write_text(
            """#!/usr/bin/python3
import json
import os
from pathlib import Path
import sys

record = {
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "environment": {
        name: os.environ.get(name)
        for name in (
            "CUDA_VISIBLE_DEVICES",
            "CXR_AUTO_TEST",
            "CXR_DATA_DIR",
            "CXR_DISABLE_PRETRAINED",
            "CXR_EVALUATION_SPLIT",
            "CXR_TUNED_CHECKPOINT_OUT",
            "WANDB_JOB_TYPE",
            "WANDB_NAME",
            "WANDB_RUN_GROUP",
            "WANDB_RUN_ID",
            "WANDB_TAGS",
        )
    },
}
with Path(os.environ["CXR_TEST_INVOCATIONS"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(record, sort_keys=True) + "\\n")
""",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def _fixture(self, temporary: Path) -> tuple[Path, Path, Path, dict[str, str]]:
        caller = temporary / "external-cwd"
        caller.mkdir()
        checkpoint = caller / "weights.ckpt"
        checkpoint.write_bytes(b"checkpoint under test")
        data = caller / "mimic-cxr"
        data.mkdir()
        invocations = temporary / "invocations.jsonl"
        environment = os.environ.copy()
        for name in (
            "CXR_USE_WANDB",
            "CXR_EVALUATION_SPLIT",
            "CXR_WANDB_CHECKPOINT_SHA256",
            "CXR_WANDB_GROUP",
            "CXR_WANDB_JOB_TYPE",
            "CXR_WANDB_PROJECT",
            "CXR_WANDB_RUN_LABEL",
            "CXR_WANDB_STAGE",
            "CXR_WANDB_TRAINING_RUN",
            "WANDB_JOB_TYPE",
            "WANDB_NAME",
            "WANDB_PROJECT",
            "WANDB_RUN_GROUP",
            "WANDB_RUN_ID",
            "WANDB_TAGS",
        ):
            environment.pop(name, None)
        environment.update(
            CXR_DATA_DIR="mimic-cxr",
            CXR_EVAL_OUTPUT_ROOT=str(temporary / "evaluations"),
            CXR_PYTHON=str(self._fake_python(temporary)),
            CXR_TEST_INVOCATIONS=str(invocations),
            CXR_TUNED_CHECKPOINT_OUT=str(temporary / "calibrated.ckpt"),
        )
        return caller, checkpoint, invocations, environment

    def test_external_cwd_uses_gpu_preflight_and_isolated_evaluation_config(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            caller, checkpoint, invocations, environment = self._fixture(temporary)

            result = subprocess.run(
                [
                    str(EVAL_LAUNCHER),
                    "baseline",
                    "bce",
                    checkpoint.name,
                    "3",
                    "validate",
                    "--model.loss_kwargs.reduction=mean",
                ],
                cwd=caller,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            records = [
                json.loads(line)
                for line in invocations.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records), 2)
            preflight, evaluation = records
            self.assertEqual(preflight["cwd"], str(ROOT))
            self.assertEqual(
                preflight["argv"],
                [str(ROOT / "scripts/check_environment.py"), "--require-cuda"],
            )
            self.assertEqual(preflight["environment"]["CUDA_VISIBLE_DEVICES"], "3")

            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            output_dir = (
                temporary
                / "evaluations"
                / "basic"
                / "bce"
                / "validate"
                / f"checkpoint_{digest}"
                / "batch_20"
            ).resolve()
            arguments = evaluation["argv"]
            self.assertEqual(evaluation["cwd"], str(ROOT))
            self.assertEqual(arguments[:3], [str(ROOT / "scripts/evaluation_entrypoint.py"), "basic", "validate"])
            for owned_argument in (
                f"--config={ROOT / 'config.yaml'}",
                "--model.loss_type=bce",
                f"--data.datamodule_cfg.data_dir={(caller / 'mimic-cxr').resolve()}",
                f"--ckpt_path={checkpoint.resolve()}",
                f"--trainer.default_root_dir={output_dir}",
                "--trainer.logger=false",
                "--trainer.callbacks=[]",
                "--trainer.enable_checkpointing=false",
                "--trainer.accelerator=gpu",
                "--trainer.devices=1",
                "--trainer.strategy=auto",
                "--trainer.num_nodes=1",
                "--trainer.precision=bf16-mixed",
            ):
                self.assertIn(owned_argument, arguments)
            self.assertEqual(
                arguments[-1], "--model.loss_kwargs.reduction=mean"
            )
            self.assertTrue(output_dir.is_dir())
            self.assertIn(f"[OUTPUT] {output_dir}", result.stdout)
            self.assertEqual(
                evaluation["environment"],
                {
                    "CUDA_VISIBLE_DEVICES": "3",
                    "CXR_AUTO_TEST": "0",
                    "CXR_DATA_DIR": str((caller / "mimic-cxr").resolve()),
                    "CXR_DISABLE_PRETRAINED": "1",
                    "CXR_EVALUATION_SPLIT": "validate",
                    "CXR_TUNED_CHECKPOINT_OUT": str(temporary / "calibrated.ckpt"),
                    "WANDB_JOB_TYPE": None,
                    "WANDB_NAME": None,
                    "WANDB_RUN_GROUP": None,
                    "WANDB_RUN_ID": None,
                    "WANDB_TAGS": None,
                },
            )

    def test_development_split_uses_test_loop_and_official_development_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            caller, checkpoint, invocations, environment = self._fixture(temporary)

            result = subprocess.run(
                [
                    str(EVAL_LAUNCHER),
                    "basic",
                    "bce",
                    checkpoint.name,
                    "2",
                    "development",
                ],
                cwd=caller,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            records = [
                json.loads(line)
                for line in invocations.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records), 2)
            evaluation = records[1]
            self.assertEqual(
                evaluation["argv"][:3],
                [str(ROOT / "scripts/evaluation_entrypoint.py"), "basic", "test"],
            )
            self.assertIn(
                "--data.datamodule_cfg.test_df_path="
                + str((ROOT / "data/cxr-lt-2023/development.csv").resolve()),
                evaluation["argv"],
            )
            self.assertEqual(
                evaluation["environment"]["CXR_EVALUATION_SPLIT"],
                "development",
            )
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            expected_output = (
                temporary
                / "evaluations/basic/bce/development"
                / f"checkpoint_{digest}"
            ).resolve()
            self.assertIn(f"[OUTPUT] {expected_output}", result.stdout)

    def test_wandb_evaluation_uses_a_separate_deterministic_run(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            caller, checkpoint, invocations, environment = self._fixture(temporary)
            environment.update(
                CXR_USE_WANDB="1",
                CXR_WANDB_PROJECT="CXR-LT-Eval",
                CXR_WANDB_STAGE="posthoc",
                CXR_WANDB_GROUP="cxrlt-v2__frozen-finalists",
                CXR_WANDB_RUN_LABEL="matrix-final-abc123",
                CXR_WANDB_JOB_TYPE="final-test",
            )

            result = subprocess.run(
                [
                    str(EVAL_LAUNCHER),
                    "comic_s",
                    "mfm",
                    checkpoint.name,
                    "1",
                    "test",
                ],
                cwd=caller,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            records = [
                json.loads(line)
                for line in invocations.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records), 2)
            evaluation = records[1]
            self.assertIn(
                "--trainer.logger.class_path=lightning.pytorch.loggers.wandb.WandbLogger",
                evaluation["argv"],
            )
            self.assertIn(
                "--trainer.logger.init_args.project=CXR-LT-Eval",
                evaluation["argv"],
            )
            self.assertNotIn("--trainer.logger=false", evaluation["argv"])

            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            metadata = evaluation["environment"]
            self.assertEqual(
                metadata["WANDB_RUN_ID"],
                f"evaluation-test-comic-s-mfm-{digest}-b20",
            )
            self.assertEqual(
                metadata["WANDB_NAME"],
                f"posthoc__comic-s__mfm__test__checkpoint-{digest[:12]}",
            )
            self.assertEqual(
                metadata["WANDB_RUN_GROUP"], "cxrlt-v2__frozen-finalists"
            )
            self.assertEqual(metadata["WANDB_JOB_TYPE"], "final-test")
            tags = metadata["WANDB_TAGS"].split(",")
            for tag in (
                "stage-posthoc",
                "mode-test",
                "model-comic-s",
                "loss-mfm",
                f"checkpoint-{digest[:12]}",
                "run-matrix-final-abc123",
            ):
                self.assertIn(tag, tags)
            self.assertIn(
                f"[WANDB] project=CXR-LT-Eval name={metadata['WANDB_NAME']}",
                result.stdout,
            )

    def test_wandb_evaluation_preserves_runner_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            caller, checkpoint, invocations, environment = self._fixture(temporary)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            environment.update(
                CXR_USE_WANDB="1",
                CXR_WANDB_CHECKPOINT_SHA256=digest,
                CXR_WANDB_STAGE="sweep-test",
                CXR_WANDB_GROUP="ignored-cxr-group",
                CXR_WANDB_RUN_LABEL=f"training123-ckpt-{digest[:12]}",
                CXR_WANDB_JOB_TYPE="ignored-cxr-job-type",
                CXR_WANDB_TRAINING_RUN="training123",
                WANDB_NAME="runner-provided-evaluation-name",
                WANDB_RUN_GROUP="cxrlt-v2__runner-group",
                WANDB_JOB_TYPE="runner-sweep-test",
                WANDB_TAGS=f"runner-owned,mode-test,checkpoint-{digest[:12]}",
            )

            result = subprocess.run(
                [
                    str(EVAL_LAUNCHER),
                    "basic",
                    "bce",
                    checkpoint.name,
                    "2",
                    "test",
                ],
                cwd=caller,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            records = [
                json.loads(line)
                for line in invocations.read_text(encoding="utf-8").splitlines()
            ]
            metadata = records[1]["environment"]
            self.assertEqual(metadata["WANDB_NAME"], "runner-provided-evaluation-name")
            self.assertEqual(metadata["WANDB_RUN_GROUP"], "cxrlt-v2__runner-group")
            self.assertEqual(metadata["WANDB_JOB_TYPE"], "runner-sweep-test")
            self.assertEqual(
                metadata["WANDB_TAGS"],
                f"runner-owned,mode-test,checkpoint-{digest[:12]}",
            )
            self.assertEqual(
                metadata["WANDB_RUN_ID"], f"evaluation-test-basic-bce-{digest}-b20"
            )

    def test_wandb_evaluation_rejects_overlong_tags_before_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            caller, checkpoint, invocations, environment = self._fixture(temporary)
            environment.update(CXR_USE_WANDB="1", WANDB_TAGS="x" * 65)

            result = subprocess.run(
                [
                    str(EVAL_LAUNCHER),
                    "basic",
                    "bce",
                    checkpoint.name,
                    "0",
                    "test",
                ],
                cwd=caller,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 2)
            self.assertIn("between 1 and 64 characters", result.stderr)
            self.assertFalse(invocations.exists())

    def test_evaluation_owned_lightning_arguments_are_rejected_before_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            caller, checkpoint, invocations, environment = self._fixture(temporary)
            for argument in (
                "--trainer.default_root_dir=/tmp/unsafe",
                "--trainer.callbacks=[]",
                "--trainer.enable_checkpointing=true",
                "--trainer.accelerator=cpu",
                "--trainer.logger.class_path=unsafe.Logger",
                "--trainer.precision=32-true",
                "--trainer.fast_dev_run=true",
                "--trainer.limit_test_batches=1",
                "--data.datamodule_cfg.test_df_path=partial.csv",
                "--model.tune_thresholds=false",
                "--print_config",
            ):
                with self.subTest(argument=argument):
                    result = subprocess.run(
                        [
                            str(EVAL_LAUNCHER),
                            "basic",
                            "bce",
                            checkpoint.name,
                            "0",
                            "test",
                            argument,
                        ],
                        cwd=caller,
                        env=environment,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("Unsupported evaluation argument", result.stderr)
            self.assertFalse(invocations.exists())

    def test_train_wrapper_resolves_run_launcher_from_an_external_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [str(TRAIN_LAUNCHER)],
                cwd=directory,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("Usage:", result.stderr)
            self.assertNotIn("No such file or directory", result.stderr)

    def test_completed_evaluation_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            caller, checkpoint, invocations, environment = self._fixture(temporary)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            output_dir = (
                temporary
                / "evaluations"
                / "basic"
                / "bce"
                / "test"
                / f"checkpoint_{digest}"
                / "batch_20"
            )
            output_dir.mkdir(parents=True)
            metrics = output_dir / "test_metrics.json"
            metrics.write_text('{"status":"completed"}\n', encoding="utf-8")

            result = subprocess.run(
                [
                    str(EVAL_LAUNCHER),
                    "basic",
                    "bce",
                    checkpoint.name,
                    "0",
                    "test",
                ],
                cwd=caller,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 2)
            self.assertIn("Evaluation is already completed", result.stderr)
            self.assertEqual(
                metrics.read_text(encoding="utf-8"),
                '{"status":"completed"}\n',
            )
            records = invocations.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(records), 1)  # CUDA preflight only.

    def test_basic_model_rejects_comic_s_objective_override(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            caller, checkpoint, invocations, environment = self._fixture(temporary)
            result = subprocess.run(
                [
                    str(EVAL_LAUNCHER),
                    "basic",
                    "bce",
                    checkpoint.name,
                    "0",
                    "validate",
                    "--model.lambda_m=1",
                ],
                cwd=caller,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("COMIC-S objective override is invalid", result.stderr)
            self.assertFalse(invocations.exists())


class TrainingLauncherTests(unittest.TestCase):
    def _fake_python(self, temporary: Path) -> Path:
        path = temporary / "fake-training-python"
        path.write_text(
            """#!/usr/bin/python3
import json
import os
from pathlib import Path
import sys

arguments = sys.argv[1:]
record = {
    "argv": arguments,
    "environment": {
        name: os.environ.get(name)
        for name in (
            "WANDB_NAME",
            "WANDB_RUN_GROUP",
            "WANDB_JOB_TYPE",
            "WANDB_RUN_ID",
            "WANDB_RESUME",
            "WANDB_DIR",
            "WANDB_TAGS",
        )
    },
}
with Path(os.environ["CXR_TEST_INVOCATIONS"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(record, sort_keys=True) + "\\n")

if arguments and arguments[0].endswith("prepare_backbone.py"):
    print(Path(os.environ["CXR_TEST_ROOT"]) / "backbone.safetensors")
elif (
    len(arguments) >= 2
    and arguments[0].endswith("run_manifest.py")
    and arguments[1] == "identity"
):
    print("abc123def456")
""",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def test_matrix_wandb_metadata_reaches_lightning_logger(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            repository = temporary / "repo"
            repository.mkdir()
            launcher = repository / "run_experiment.sh"
            shutil.copy2(RUN_LAUNCHER, launcher)
            data = temporary / "mimic-cxr"
            data.mkdir()
            invocations = temporary / "invocations.jsonl"
            protocol_tag = "tune-" + "long-protocol-component-" * 5
            environment = os.environ.copy()
            environment.update(
                CXR_DATA_DIR=str(data),
                CXR_PYTHON=str(self._fake_python(temporary)),
                CXR_SKIP_PREFLIGHT="1",
                CXR_USE_WANDB="1",
                CXR_PROTOCOL_TAG=protocol_tag,
                CXR_WANDB_STAGE="sweep",
                CXR_WANDB_GROUP="cxrlt-v2__matrix-sweep__src-0123456789",
                CXR_WANDB_RUN_LABEL="123456789abc",
                CXR_WANDB_BUDGET="full",
                CXR_WANDB_JOB_TYPE="matrix-sweep",
                CXR_TEST_INVOCATIONS=str(invocations),
                CXR_TEST_ROOT=str(temporary),
                WANDB_RUN_ID="shared-parent-run",
                WANDB_RESUME="never",
                WANDB_DIR=str(temporary / "shared-parent-wandb"),
            )

            result = subprocess.run(
                [str(launcher), "basic", "bce", "4", "42", "0"],
                cwd=temporary,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            records = [
                json.loads(line)
                for line in invocations.read_text(encoding="utf-8").splitlines()
            ]
            training = next(
                record for record in records if record["argv"][:1] == ["main.py"]
            )
            self.assertIn(
                "--trainer.logger.class_path=lightning.pytorch.loggers.wandb.WandbLogger",
                training["argv"],
            )
            self.assertIn(
                "--trainer.logger.init_args.project=CXR-LT", training["argv"]
            )
            metadata = training["environment"]
            self.assertEqual(
                metadata["WANDB_NAME"],
                "sweep__basic__bce__s42__run-123456789abc__budget-full",
            )
            self.assertEqual(
                metadata["WANDB_RUN_GROUP"],
                "cxrlt-v2__matrix-sweep__src-0123456789",
            )
            self.assertEqual(metadata["WANDB_JOB_TYPE"], "matrix-sweep")
            self.assertEqual(
                metadata["WANDB_RUN_ID"],
                "training-basic-bce-s42-abc123def456",
            )
            self.assertEqual(metadata["WANDB_RESUME"], "allow")
            wandb_dir = (
                repository
                / "save"
                / "cxrlt-v2"
                / "basic"
                / "bce"
                / f"protocol_{protocol_tag}"
                / "trial_abc123def456"
                / "seed_42"
                / "wandb"
            )
            self.assertEqual(metadata["WANDB_DIR"], str(wandb_dir))
            self.assertTrue(wandb_dir.is_dir())
            for tag in (
                "stage-sweep",
                "model-basic",
                "loss-bce",
                "seed-42",
                "budget-full",
            ):
                self.assertIn(tag, metadata["WANDB_TAGS"].split(","))
            tags = metadata["WANDB_TAGS"].split(",")
            self.assertTrue(all(1 <= len(tag) <= 64 for tag in tags))
            digest = hashlib.sha256(protocol_tag.encode("utf-8")).hexdigest()[:12]
            self.assertIn(
                f"protocol-{protocol_tag[:35]}-sha-{digest}",
                tags,
            )


if __name__ == "__main__":
    unittest.main()
