"""Unit tests for deterministic successive halving (no GPU work)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import tune


class CandidateGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = tune.load_search_space()

    def test_required_budgets_and_allocation(self) -> None:
        self.assertEqual(
            self.config["successive_halving"]["budgets"], [3, 8, 20]
        )
        self.assertEqual(tune.halving_counts(9, 3, 3), [9, 3, 1])

    def test_arbitrary_budgets_must_be_strictly_increasing_positive_ints(self) -> None:
        valid = copy.deepcopy(self.config)
        valid["successive_halving"]["budgets"] = [5, 10, 20]
        tune.validate_search_space(valid)

        for budgets in ([], [0, 5], [5, 5, 20], [10, 5, 20], [5, True, 20]):
            invalid = copy.deepcopy(valid)
            invalid["successive_halving"]["budgets"] = budgets
            with self.subTest(budgets=budgets):
                with self.assertRaisesRegex(
                    tune.ConfigurationError, "strictly increasing positive"
                ):
                    tune.validate_search_space(invalid)

    def test_early_stopping_schema_is_exact_and_fully_typed(self) -> None:
        valid_policy = {
            "enabled": True,
            "patience": 4,
            "min_delta": 1.0e-4,
            "check_finite": True,
            "reset_on_promotion": True,
        }
        valid = copy.deepcopy(self.config)
        valid["early_stopping"] = valid_policy
        tune.validate_search_space(valid)

        invalid_policies = {
            "not-a-mapping": True,
            "missing-field": {
                name: value
                for name, value in valid_policy.items()
                if name != "reset_on_promotion"
            },
            "extra-field": {**valid_policy, "strict": True},
            "non-boolean-enabled": {**valid_policy, "enabled": 1},
            "non-positive-patience": {**valid_policy, "patience": 0},
            "boolean-patience": {**valid_policy, "patience": True},
            "negative-min-delta": {**valid_policy, "min_delta": -1.0e-4},
            "non-finite-min-delta": {**valid_policy, "min_delta": float("nan")},
            "non-boolean-check-finite": {**valid_policy, "check_finite": 1},
            "non-boolean-reset": {**valid_policy, "reset_on_promotion": 1},
        }
        for name, policy in invalid_policies.items():
            invalid = copy.deepcopy(self.config)
            invalid["early_stopping"] = policy
            with self.subTest(name=name):
                with self.assertRaisesRegex(
                    tune.ConfigurationError, "early_stopping"
                ):
                    tune.validate_search_space(invalid)

    def test_early_stopping_cannot_prune_before_a_nonfinal_rung(self) -> None:
        config = copy.deepcopy(self.config)
        config["successive_halving"]["budgets"] = [2, 6]
        config["early_stopping"] = {
            "enabled": True,
            "patience": 1,
            "min_delta": 1.0e-4,
            "check_finite": True,
            "reset_on_promotion": True,
        }
        tune.validate_search_space(config)

        unsafe = copy.deepcopy(config)
        unsafe["successive_halving"]["budgets"] = [3, 6]
        with self.assertRaisesRegex(
            tune.ConfigurationError, "non-final rung"
        ):
            tune.validate_search_space(unsafe)

    def test_early_stopping_policy_changes_config_digest_and_protocol(self) -> None:
        legacy = copy.deepcopy(self.config)
        enabled = copy.deepcopy(self.config)
        enabled["early_stopping"] = {
            "enabled": True,
            "patience": 4,
            "min_delta": 0.0,
            "check_finite": True,
            "reset_on_promotion": True,
        }
        changed = copy.deepcopy(enabled)
        changed["early_stopping"]["reset_on_promotion"] = False

        digests = {
            tune._config_digest(config) for config in (legacy, enabled, changed)
        }
        self.assertEqual(len(digests), 3)

        candidate = tune.Candidate("trial-policy", {"model.lr": 3.0e-5})
        protocols = {
            tune.TuningTrial(
                candidate,
                3,
                "basic",
                "bce",
                42,
                "unit-early-stop",
                config_digest=tune._config_digest(config),
            ).protocol_tag
            for config in (legacy, enabled, changed)
        }
        self.assertEqual(len(protocols), 3)

    def test_optimizer_space_uses_ratio_and_fixed_balance_weight(self) -> None:
        parameters = self.config["parameters"]
        self.assertNotIn("model.warmup_steps", parameters)
        self.assertEqual(
            parameters["model.warmup_ratio"]["values"],
            [0.0, 0.03, 0.05, 0.1],
        )
        self.assertEqual(
            parameters["model.lambda_m"]["values"],
            [0.25, 0.5, 1.0, 2.0, 4.0],
        )
        self.assertEqual(parameters["model.lambda_b"]["values"], [1.0])

    def test_launcher_owned_and_nonfinite_parameters_are_rejected(self) -> None:
        for name in (
            "trainer.max_epochs",
            "trainer.callbacks",
            "trainer.enable_progress_bar",
            "model.loss_type",
            "model.loss_init_args.gamma",
            "data.datamodule_cfg.data_dir",
            "data.datamodule_cfg.split_group",
            "data.datamodule_cfg.seed",
            "data.datamodule_cfg.val_split",
        ):
            invalid = copy.deepcopy(self.config)
            invalid["parameters"][name] = {"type": "choice", "values": [1]}
            with self.subTest(name=name):
                with self.assertRaises(tune.ConfigurationError):
                    tune.validate_search_space(invalid)

        invalid = copy.deepcopy(self.config)
        invalid["parameters"]["model.lr"] = {
            "type": "choice",
            "values": [float("nan")],
        }
        with self.assertRaises(tune.ConfigurationError):
            tune.validate_search_space(invalid)

    def _grid_config(self) -> dict:
        config = copy.deepcopy(self.config)
        config["study"] = {
            "name": "unit-grid",
            "strategy": "grid",
            "max_grid_size": 16,
            "state_dir": "save/grid",
        }
        config["successive_halving"]["budgets"] = [5, 10, 20]
        config["fixed_parameters"] = {
            "model.total_steps": 595020,
            "trainer.accumulate_grad_batches": 2,
        }
        config["parameters"] = {
            "model.lr": {"type": "choice", "values": [1.0e-5, 3.0e-5]},
            "model.weight_decay": {"type": "int", "low": 0, "high": 1},
            "model.lambda_m": {
                "type": "choice",
                "values": [0.5, 1.0],
                "when": {"model": "comic-s"},
            },
        }
        return config

    def test_grid_enumerates_finite_cartesian_and_merges_fixed_parameters(self) -> None:
        config = self._grid_config()
        candidates = tune.generate_candidates(config, "basic", "bce")

        self.assertEqual(len(candidates), 4)
        self.assertEqual(
            [
                (
                    candidate.parameters["model.lr"],
                    candidate.parameters["model.weight_decay"],
                )
                for candidate in candidates
            ],
            [(1.0e-5, 0), (1.0e-5, 1), (3.0e-5, 0), (3.0e-5, 1)],
        )
        self.assertTrue(
            all(
                candidate.parameters["model.total_steps"] == 595020
                and candidate.parameters["trainer.accumulate_grad_batches"] == 2
                and "model.lambda_m" not in candidate.parameters
                for candidate in candidates
            )
        )
        comic_candidates = tune.generate_candidates(config, "comic-s", "bce")
        self.assertEqual(len(comic_candidates), 8)
        self.assertTrue(
            all("model.lambda_m" in candidate.parameters for candidate in comic_candidates)
        )

    def test_grid_rejects_unbounded_axes_and_oversized_products(self) -> None:
        nonfinite = self._grid_config()
        nonfinite["parameters"]["model.lr"] = {
            "type": "loguniform",
            "low": 1.0e-5,
            "high": 1.0e-4,
        }
        with self.assertRaisesRegex(tune.ConfigurationError, "choice or int"):
            tune.validate_search_space(nonfinite)

        oversized = self._grid_config()
        oversized["study"]["max_grid_size"] = 3
        with self.assertRaisesRegex(tune.ConfigurationError, "grid size 4"):
            tune.generate_candidates(oversized, "basic", "bce")

    def test_explicit_grid_candidates_support_static_designs(self) -> None:
        config = self._grid_config()
        config["parameters"] = {
            "model.lr": {
                "type": "loguniform",
                "low": 1.0e-5,
                "high": 1.0e-4,
            },
            "model.weight_decay": {
                "type": "uniform",
                "low": 0.0,
                "high": 0.01,
            },
        }
        config["grid_candidates"] = [
            {"model.lr": 1.0e-5, "model.weight_decay": 0.0},
            {"model.lr": 3.0e-5, "model.weight_decay": 0.001},
            {"model.lr": 1.0e-4, "model.weight_decay": 0.01},
        ]

        candidates = tune.generate_candidates(config, "basic", "focal")
        self.assertEqual(len(candidates), 3)
        self.assertEqual(
            [candidate.parameters["model.lr"] for candidate in candidates],
            [1.0e-5, 3.0e-5, 1.0e-4],
        )
        self.assertTrue(
            all(candidate.parameters["model.total_steps"] == 595020 for candidate in candidates)
        )

    def test_fixed_only_grid_emits_one_control_candidate(self) -> None:
        config = self._grid_config()
        config["study"]["max_grid_size"] = 1
        config["parameters"] = {}
        config["fixed_parameters"] = {
            "data.dataloader_init_args.batch_size": 20,
            "model.lr": 3.0e-5,
            "model.weight_decay": 1.0e-4,
        }
        config["grid_candidates"] = [{}]

        candidates = tune.generate_candidates(config, "basic", "bce")

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].parameters, config["fixed_parameters"])

        missing_fixed = copy.deepcopy(config)
        missing_fixed["fixed_parameters"] = {}
        with self.assertRaisesRegex(tune.ConfigurationError, "fixed-only grid"):
            tune.validate_search_space(missing_fixed)

        missing_explicit_row = copy.deepcopy(config)
        missing_explicit_row.pop("grid_candidates")
        with self.assertRaisesRegex(tune.ConfigurationError, "fixed-only grid"):
            tune.validate_search_space(missing_explicit_row)

    def test_explicit_grid_candidates_validate_rows_and_applicability(self) -> None:
        different_keys = self._grid_config()
        different_keys["grid_candidates"] = [
            {"model.lr": 1.0e-5},
            {"model.lr": 3.0e-5, "model.weight_decay": 0},
        ]
        with self.assertRaisesRegex(tune.ConfigurationError, "same key set"):
            tune.validate_search_space(different_keys)

        duplicate_cli = self._grid_config()
        duplicate_cli["grid_candidates"] = [
            {"model.lr": 1, "model.weight_decay": 0},
            {"model.lr": "1", "model.weight_decay": 0},
        ]
        with self.assertRaisesRegex(tune.ConfigurationError, "duplicate CLI"):
            tune.validate_search_space(duplicate_cli)

        inapplicable = self._grid_config()
        inapplicable["grid_candidates"] = [{"model.lambda_m": 0.5}]
        with self.assertRaisesRegex(tune.ConfigurationError, "inapplicable"):
            tune.generate_candidates(inapplicable, "basic", "bce")

    def test_fixed_parameters_must_be_safe_finite_and_disjoint(self) -> None:
        duplicate = self._grid_config()
        duplicate["fixed_parameters"]["model.lr"] = 3.0e-5
        with self.assertRaisesRegex(tune.ConfigurationError, "duplicates"):
            tune.validate_search_space(duplicate)

        unsafe = self._grid_config()
        unsafe["fixed_parameters"] = {"trainer.max_epochs": 20}
        with self.assertRaisesRegex(tune.ConfigurationError, "fixed parameter"):
            tune.validate_search_space(unsafe)

        nonfinite = self._grid_config()
        nonfinite["fixed_parameters"] = {"model.total_steps": float("inf")}
        with self.assertRaisesRegex(tune.ConfigurationError, "finite JSON scalar"):
            tune.validate_search_space(nonfinite)

    def test_seeded_generation_is_deterministic(self) -> None:
        first = tune.generate_candidates(
            self.config, "basic", "focal", count=5, sampler_seed=123
        )
        second = tune.generate_candidates(
            self.config, "basic", "focal", count=5, sampler_seed=123
        )
        different = tune.generate_candidates(
            self.config, "basic", "focal", count=5, sampler_seed=124
        )
        self.assertEqual(first, second)
        self.assertNotEqual(first, different)

    def test_model_and_loss_conditions_are_applied_before_sampling(self) -> None:
        basic_bce = tune.generate_candidates(
            self.config, "basic", "bce", count=1
        )[0].parameters
        comic_dr = tune.generate_candidates(
            self.config, "comic-s", "dr", count=1
        )[0].parameters
        self.assertNotIn("model.lambda_m", basic_bce)
        self.assertNotIn("model.loss_kwargs.gamma1", basic_bce)
        self.assertIn("model.lambda_m", comic_dr)
        self.assertIn("model.htb_gamma", comic_dr)
        self.assertIn("model.loss_kwargs.gamma1", comic_dr)
        self.assertIn("model.loss_kwargs.gamma2", comic_dr)
        self.assertEqual(
            {
                name
                for name in comic_dr
                if name.startswith("model.loss_kwargs")
            },
            {"model.loss_kwargs.gamma1", "model.loss_kwargs.gamma2"},
        )

    def test_training_source_digest_is_part_of_trial_protocol(self) -> None:
        candidate = tune.generate_candidates(
            self.config, "basic", "bce", count=1
        )[0]
        trial = tune.TuningTrial(
            candidate,
            3,
            "basic",
            "bce",
            42,
            "study",
            "abcdef0123456789",
            "9876543210abcdef",
        )
        self.assertTrue(
            trial.protocol_tag.endswith("-cfg9876543210-srcabcdef0123")
        )

    def test_enabled_early_stopping_builds_rung_aware_callback(self) -> None:
        policy = {
            "enabled": True,
            "patience": 4,
            "min_delta": 1.0e-4,
            "check_finite": False,
            "reset_on_promotion": True,
        }
        callbacks = tune.hpo_callbacks(
            "val_map_macro",
            "max",
            None,
            early_stopping=policy,
        )
        class_paths = [callback["class_path"] for callback in callbacks]
        self.assertEqual(
            class_paths.count(
                "callbacks.rung_aware_early_stopping.RungAwareEarlyStopping"
            ),
            1,
        )

        early_stopping = next(
            callback
            for callback in callbacks
            if callback["class_path"]
            == "callbacks.rung_aware_early_stopping.RungAwareEarlyStopping"
        )
        self.assertEqual(
            early_stopping["init_args"],
            {
                "monitor": "val_map_macro",
                "mode": "max",
                "patience": 4,
                "min_delta": 1.0e-4,
                "check_finite": False,
                "reset_on_promotion": True,
            },
        )
        json_callback = next(
            callback
            for callback in callbacks
            if callback["class_path"]
            == "callbacks.metrics_json_callback.JsonMetricsCallback"
        )
        self.assertFalse(json_callback["init_args"]["endpoint_only"])

    def test_disabled_early_stopping_keeps_endpoint_only_callbacks(self) -> None:
        callbacks = tune.hpo_callbacks(
            "val_map_macro",
            "max",
            None,
            early_stopping={
                "enabled": False,
                "patience": 4,
                "min_delta": 0.0,
                "check_finite": True,
                "reset_on_promotion": False,
            },
        )
        self.assertFalse(
            any(
                callback["class_path"]
                == "callbacks.rung_aware_early_stopping.RungAwareEarlyStopping"
                for callback in callbacks
            )
        )
        json_callback = next(
            callback
            for callback in callbacks
            if callback["class_path"]
            == "callbacks.metrics_json_callback.JsonMetricsCallback"
        )
        self.assertTrue(json_callback["init_args"]["endpoint_only"])

    def test_promotion_uses_metric_then_stable_id_tiebreak(self) -> None:
        ids = ["trial-c", "trial-a", "trial-b"]
        scores = {"trial-c": 0.7, "trial-a": 0.8, "trial-b": 0.8}
        promoted = tune.promote_candidates(
            ids, scores, reduction_factor=3, mode="max"
        )
        self.assertEqual(promoted, ["trial-a"])


class TuningExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = tune.load_search_space()
        self.candidates = tune.generate_candidates(
            self.config, "basic", "focal", count=3, sampler_seed=77
        )

    def _state(self, root: Path) -> tune.TuningState:
        identity = {
            "study_name": self.config["study"]["name"],
            "config_digest": "unit-test",
            "model": "basic",
            "loss": "focal",
            "training_seed": 42,
            "sampler_seed": 77,
            "candidate_count": len(self.candidates),
        }
        return tune.TuningState(
            root / "study.json",
            identity=identity,
            candidates=self.candidates,
            budgets=[3, 8, 20],
        )

    def _trial(
        self, candidate_index: int = 0, *, budget: int = 3
    ) -> tune.TuningTrial:
        return tune.TuningTrial(
            self.candidates[candidate_index],
            budget,
            "basic",
            "focal",
            42,
            self.config["study"]["name"],
            config_digest="unit-test",
        )

    def _checkpoint(
        self,
        root: Path,
        trial: tune.TuningTrial,
        *,
        filename: str = "last.ckpt",
    ) -> Path:
        checkpoint = (
            root
            / "save"
            / "cxrlt-v2"
            / trial.model
            / trial.loss
            / f"protocol_{trial.protocol_tag}"
            / "trial_launcher"
            / f"seed_{trial.seed}"
            / "checkpoints"
            / filename
        )
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.touch()
        return checkpoint

    def test_dry_run_plans_first_rung_without_subprocess_or_state_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = self._state(root)

            def forbidden_runner(*args, **kwargs):  # pragma: no cover - failure path
                raise AssertionError("dry-run invoked subprocess")

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = tune.run_study(
                    self.config,
                    model="basic",
                    loss="focal",
                    seed=42,
                    candidates=self.candidates,
                    gpus=["0", "1"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    state=state,
                    dry_run=True,
                    process_runner=forbidden_runner,
                )
            self.assertEqual(result, 0)
            self.assertFalse(state.path.exists())
            self.assertEqual(output.getvalue().count("[DRY-RUN"), 3)
            self.assertIn("e3:3, e8:1, e20:1", output.getvalue())

    def test_wandb_metadata_groups_tuning_pair_and_labels_rung(self) -> None:
        trial = self._trial()
        command_zero, environment_zero = tune._trial_launch_spec(
            trial, Path("run_experiment.sh"), "0"
        )
        command_seven, environment_seven = tune._trial_launch_spec(
            trial, Path("run_experiment.sh"), "7"
        )

        self.assertNotEqual(command_zero[3], command_seven[3])
        self.assertEqual(environment_zero, environment_seven)
        self.assertEqual(environment_zero["CXR_WANDB_STAGE"], "tune")
        self.assertEqual(environment_zero["CXR_WANDB_JOB_TYPE"], "tune-e3")
        self.assertEqual(environment_zero["CXR_WANDB_BUDGET"], "e3")
        self.assertEqual(
            environment_zero["CXR_WANDB_RUN_LABEL"],
            trial.candidate.candidate_id,
        )
        self.assertIn("__basic__focal__s42__", environment_zero["CXR_WANDB_GROUP"])

        callbacks_argument = next(
            argument
            for argument in command_zero
            if argument.startswith("--trainer.callbacks=")
        )
        callbacks = json.loads(callbacks_argument.split("=", 1)[1])
        self.assertEqual(
            [callback["class_path"] for callback in callbacks],
            [
                "lightning.pytorch.callbacks.ModelCheckpoint",
                "callbacks.metrics_json_callback.JsonMetricsCallback",
            ],
        )
        self.assertFalse(
            any("EarlyStopping" in callback["class_path"] for callback in callbacks)
        )
        self.assertTrue(callbacks[-1]["init_args"]["endpoint_only"])
        self.assertIn("--trainer.enable_progress_bar=false", command_zero)

    def test_metric_discovery_reads_launcher_run_summary(self) -> None:
        candidate = self.candidates[0]
        trial = tune.TuningTrial(
            candidate,
            3,
            "basic",
            "focal",
            42,
            self.config["study"]["name"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = (
                root
                / "save"
                / "cxrlt-v2"
                / "basic"
                / "focal"
                / f"protocol_{trial.protocol_tag}"
                / "trial_launcher-id"
                / "seed_42"
                / "summary.json"
            )
            summary.parent.mkdir(parents=True)
            summary.write_text(
                json.dumps(
                    {
                        "monitor": "val_map_macro",
                        "best_score": 0.41234567,
                    }
                ),
                encoding="utf-8",
            )
            score, source = tune.discover_metric(
                trial,
                metric_name="val_map_macro",
                metric_mode="max",
                repository_root=root,
                metric_dir=root / "metrics",
                log_path=root / "missing.log",
            )
            self.assertEqual(score, 0.41234567)
            self.assertEqual(source, str(summary))

    def test_sidecar_directory_is_scoped_to_full_state_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self._state(root)
            second = tune.TuningState(
                root / "study-other-seed.json",
                identity={
                    **first.snapshot()["identity"],
                    "training_seed": 3407,
                },
                candidates=self.candidates,
                budgets=[3, 8, 20],
            )
            self.assertNotEqual(tune.study_metric_dir(first), tune.study_metric_dir(second))
            self.assertEqual(
                tune.study_metric_dir(first), root / "metrics" / "study"
            )

    def test_resumed_dry_run_prints_only_pending_trials(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = self._state(root)
            completed = tune.TuningTrial(
                self.candidates[0],
                3,
                "basic",
                "focal",
                42,
                self.config["study"]["name"],
            )
            state.update_trial(completed, "completed", metric=0.5)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = tune.run_study(
                    self.config,
                    model="basic",
                    loss="focal",
                    seed=42,
                    candidates=self.candidates,
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    state=state,
                    dry_run=True,
                )
            self.assertEqual(result, 0)
            self.assertEqual(output.getvalue().count("[DRY-RUN"), 2)
            self.assertNotIn(completed.trial_id, output.getvalue())

    def test_failed_retry_resumes_checkpoint_and_dry_run_displays_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = self._state(root)
            trial = self._trial()
            state.update_trial(trial, "failed")
            checkpoint = (
                root
                / "save"
                / "cxrlt-v2"
                / trial.model
                / trial.loss
                / f"protocol_{trial.protocol_tag}"
                / "trial_launcher"
                / f"seed_{trial.seed}"
                / "checkpoints"
                / "last.ckpt"
            )
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = tune.run_study(
                    self.config,
                    model="basic",
                    loss="focal",
                    seed=42,
                    candidates=self.candidates,
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    state=state,
                    dry_run=True,
                    retry_failed=True,
                )
            self.assertEqual(result, 0)
            self.assertIn("CXR_ALLOW_EXISTING_RUN=1", output.getvalue())
            self.assertIn(f"--ckpt_path={checkpoint.resolve()}", output.getvalue())
            self.assertEqual(state.trial_status(3, trial.trial_id), "failed")

            captured: dict[str, object] = {}

            def scored_runner(command, **kwargs):
                captured["command"] = list(command)
                captured["env"] = dict(kwargs["env"])
                kwargs["stdout"].write("val_map_macro=0.51\n")
                kwargs["stdout"].flush()
                return types.SimpleNamespace(returncode=0)

            errors = tune.launch_trials(
                [trial],
                gpus=["1"],
                launcher=root / "run_experiment.sh",
                repository_root=root,
                state=state,
                log_dir=root / "logs",
                metric_dir=root / "metrics",
                metric_name="val_map_macro",
                metric_mode="max",
                retry_failed=True,
                process_runner=scored_runner,
            )
            self.assertEqual(errors, [])
            self.assertIn(
                f"--ckpt_path={checkpoint.resolve()}", captured["command"]
            )
            self.assertEqual(captured["env"]["CXR_ALLOW_EXISTING_RUN"], "1")
            self.assertEqual(state.trial_status(3, trial.trial_id), "completed")

    def test_promoted_trial_resumes_parent_last_checkpoint_and_records_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = self._state(root)
            parent = self._trial()
            promoted = self._trial(budget=8)
            state.update_trial(parent, "completed", metric=0.5)
            checkpoint = self._checkpoint(root, parent)
            captured: dict[str, object] = {}

            def scored_runner(command, **kwargs):
                captured["command"] = list(command)
                kwargs["stdout"].write("val_map_macro=0.52\n")
                kwargs["stdout"].flush()
                return types.SimpleNamespace(returncode=0)

            errors = tune.launch_trials(
                [promoted],
                gpus=["0"],
                launcher=root / "run_experiment.sh",
                repository_root=root,
                state=state,
                log_dir=root / "logs",
                metric_dir=root / "metrics",
                metric_name="val_map_macro",
                metric_mode="max",
                parent_budget=3,
                process_runner=scored_runner,
            )

            self.assertEqual(errors, [])
            self.assertIn(f"--ckpt_path={checkpoint.resolve()}", captured["command"])
            record = state.snapshot()["rungs"]["8"]["trials"][promoted.trial_id]
            self.assertEqual(
                record["lineage"],
                {
                    "kind": "promotion",
                    "source_trial_id": parent.trial_id,
                    "source_budget": 3,
                    "checkpoint": str(checkpoint.resolve()),
                },
            )

    def test_current_rung_retry_checkpoint_precedes_parent_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = self._state(root)
            parent = self._trial()
            promoted = self._trial(budget=8)
            state.update_trial(parent, "completed", metric=0.5)
            state.update_trial(promoted, "failed")
            self._checkpoint(root, parent)
            current_checkpoint = self._checkpoint(root, promoted)
            captured: dict[str, object] = {}

            def scored_runner(command, **kwargs):
                captured["command"] = list(command)
                kwargs["stdout"].write("val_map_macro=0.53\n")
                kwargs["stdout"].flush()
                return types.SimpleNamespace(returncode=0)

            errors = tune.launch_trials(
                [promoted],
                gpus=["0"],
                launcher=root / "run_experiment.sh",
                repository_root=root,
                state=state,
                log_dir=root / "logs",
                metric_dir=root / "metrics",
                metric_name="val_map_macro",
                metric_mode="max",
                parent_budget=3,
                retry_failed=True,
                process_runner=scored_runner,
            )

            self.assertEqual(errors, [])
            self.assertIn(
                f"--ckpt_path={current_checkpoint.resolve()}", captured["command"]
            )
            record = state.snapshot()["rungs"]["8"]["trials"][promoted.trial_id]
            self.assertEqual(record["lineage"]["kind"], "retry")
            self.assertEqual(record["lineage"]["source_trial_id"], promoted.trial_id)

    def test_promotion_requires_parent_last_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = self._trial()
            promoted = self._trial(budget=8)
            self._checkpoint(root, parent, filename="epoch=02.ckpt")

            with self.assertRaisesRegex(tune.ConfigurationError, "requires.*last.ckpt"):
                tune._resolve_resume_plan(
                    promoted,
                    previous_status=None,
                    parent_budget=3,
                    repository_root=root,
                )

    def test_running_retry_without_checkpoint_is_a_clean_start(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = self._state(root)
            trial = self._trial()
            state.update_trial(trial, "running")
            calls: list[tuple[list[str], dict[str, str]]] = []

            def scored_runner(command, **kwargs):
                calls.append((list(command), dict(kwargs["env"])))
                kwargs["stdout"].write("val_map_macro=0.49\n")
                kwargs["stdout"].flush()
                return types.SimpleNamespace(returncode=0)

            errors = tune.launch_trials(
                [trial],
                gpus=["0"],
                launcher=root / "run_experiment.sh",
                repository_root=root,
                state=state,
                log_dir=root / "logs",
                metric_dir=root / "metrics",
                metric_name="val_map_macro",
                metric_mode="max",
                retry_running=True,
                process_runner=scored_runner,
            )
            self.assertEqual(errors, [])
            self.assertEqual(len(calls), 1)
            command, environment = calls[0]
            self.assertFalse(any(arg.startswith("--ckpt_path") for arg in command))
            self.assertNotIn("CXR_ALLOW_EXISTING_RUN", environment)

    def test_retry_rejects_ambiguous_trial_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = self._state(root)
            trial = self._trial()
            state.update_trial(trial, "failed")
            protocol_root = (
                root
                / "save"
                / "cxrlt-v2"
                / trial.model
                / trial.loss
                / f"protocol_{trial.protocol_tag}"
            )
            for trial_name in ("trial_a", "trial_b"):
                checkpoint = (
                    protocol_root
                    / trial_name
                    / f"seed_{trial.seed}"
                    / "checkpoints"
                    / "last.ckpt"
                )
                checkpoint.parent.mkdir(parents=True)
                checkpoint.touch()
            with self.assertRaisesRegex(
                tune.ConfigurationError, "ambiguous across run directories"
            ):
                tune.run_study(
                    self.config,
                    model="basic",
                    loss="focal",
                    seed=42,
                    candidates=self.candidates,
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    state=state,
                    dry_run=True,
                    retry_failed=True,
                )

    def test_dry_run_uses_new_sidecars_without_mutating_waiting_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = self._state(root)
            trials = [
                tune.TuningTrial(
                    candidate,
                    3,
                    "basic",
                    "focal",
                    42,
                    self.config["study"]["name"],
                    config_digest="unit-test",
                )
                for candidate in self.candidates
            ]
            metric_dir = tune.study_metric_dir(state)
            metric_dir.mkdir(parents=True)
            for index, trial in enumerate(trials):
                state.update_trial(trial, "awaiting_metric")
                (metric_dir / f"{trial.trial_id}.json").write_text(
                    json.dumps({"val_map_macro": 0.3 + index * 0.1}),
                    encoding="utf-8",
                )
            promoted_checkpoint = self._checkpoint(root, trials[-1])

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = tune.run_study(
                    self.config,
                    model="basic",
                    loss="focal",
                    seed=42,
                    candidates=self.candidates,
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    state=state,
                    dry_run=True,
                )
            self.assertEqual(result, 0)
            self.assertIn("--trainer.max_epochs=8", output.getvalue())
            self.assertIn(
                f"--ckpt_path={promoted_checkpoint.resolve()}", output.getvalue()
            )
            self.assertEqual(output.getvalue().count("[DRY-RUN"), 1)
            # Planning is read-only; the next real invocation persists scores.
            self.assertEqual(
                {
                    state.trial_status(3, trial.trial_id)
                    for trial in trials
                },
                {"awaiting_metric"},
            )

    def test_worker_orchestration_error_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = self._state(root)
            original_update = state.update_trial

            def broken_update(*args, **kwargs):
                raise OSError("simulated state write failure")

            state.update_trial = broken_update  # type: ignore[method-assign]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                result = tune.run_study(
                    self.config,
                    model="basic",
                    loss="focal",
                    seed=42,
                    candidates=self.candidates,
                    gpus=["0"],
                    launcher=root / "run_experiment.sh",
                    repository_root=root,
                    state=state,
                    process_runner=lambda *args, **kwargs: types.SimpleNamespace(
                        returncode=0
                    ),
                )
            state.update_trial = original_update  # type: ignore[method-assign]
            self.assertEqual(result, 1)

    def test_successive_halving_and_completed_trials_are_idempotent(self) -> None:
        calls: list[list[str]] = []

        def scored_runner(command, **kwargs):
            calls.append(list(command))
            # Logs are a supported local metric source. Candidate-specific
            # variation makes promotion deterministic without any real trainer.
            candidate_override = " ".join(
                argument
                for argument in command
                if any(
                    argument.startswith(f"--{name}=")
                    for name in self.candidates[0].parameters
                )
            )
            checksum = sum(candidate_override.encode("utf-8")) % 100
            budget = int(command[6].split("=", 1)[1])
            score = 0.2 + checksum / 1000.0 + budget / 10000.0
            checkpoint = (
                root
                / "save"
                / "cxrlt-v2"
                / command[1]
                / command[2]
                / f"protocol_{kwargs['env']['CXR_PROTOCOL_TAG']}"
                / "trial_fake"
                / f"seed_{command[4]}"
                / "checkpoints"
                / "last.ckpt"
            )
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.touch()
            kwargs["stdout"].write(f"val_map_macro={score}\n")
            kwargs["stdout"].flush()
            return types.SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            launcher = root / "run_experiment.sh"
            launcher.touch()
            state = self._state(root)
            with contextlib.redirect_stdout(io.StringIO()):
                first = tune.run_study(
                    self.config,
                    model="basic",
                    loss="focal",
                    seed=42,
                    candidates=self.candidates,
                    gpus=["0", "1"],
                    launcher=launcher,
                    repository_root=root,
                    state=state,
                    process_runner=scored_runner,
                )
                second = tune.run_study(
                    self.config,
                    model="basic",
                    loss="focal",
                    seed=42,
                    candidates=self.candidates,
                    gpus=["1"],
                    launcher=launcher,
                    repository_root=root,
                    state=state,
                    process_runner=scored_runner,
                )
            self.assertEqual((first, second), (0, 0))
            # 3 candidates at e3, then one survivor at e8 and e20.
            self.assertEqual(len(calls), 5)
            self.assertEqual({command[5] for command in calls}, {"0"})
            self.assertEqual(
                sorted(int(command[6].split("=", 1)[1]) for command in calls),
                [3, 3, 3, 8, 20],
            )
            snapshot = state.snapshot()
            self.assertIsNotNone(snapshot["best"])
            self.assertEqual(snapshot["best"]["budget"], 20)
            with state.path.open(encoding="utf-8") as handle:
                persisted = json.load(handle)
            self.assertEqual(persisted["best"], snapshot["best"])


if __name__ == "__main__":
    unittest.main()
