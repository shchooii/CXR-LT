import dataclasses
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_matrix import ConfigurationError
from scripts.run_ml4h26_campaign import (
    CAMPAIGN_ROOT,
    COMIC_KEYS,
    COMMON_COMPUTE,
    Campaign,
    ParentSpec,
    StudyIncomplete,
    ValidationWinner,
    _config_digest,
    _grid_config,
    build_wave2_configs,
    build_wave3_configs,
    generate_candidates,
    load_validation_winner,
    render_yaml,
    tuning_state_lock_held,
)
from scripts.tune import validate_search_space


def winner(key, model, loss, parameters, *, root=Path("/tmp/ml4h26-test")):
    return ValidationWinner(
        state_path=root / f"{key}.json",
        state_sha256=f"sha-{key}",
        config_path=root / f"{key}.yaml",
        config_digest=f"digest-{key}",
        study_name=f"study-{key}",
        model=model,
        loss=loss,
        seed=42,
        candidate_id=f"trial-{key}",
        metric=0.4,
        budget=20,
        parameters=dict(parameters),
    )


class CampaignConfigTests(unittest.TestCase):
    def wave1_winners(self):
        basic = {
            **COMMON_COMPUTE,
            "model.lr": 6.0e-5,
            "model.weight_decay": 1.0e-5,
            "model.warmup_ratio": 0.03,
        }
        comic = {
            **COMMON_COMPUTE,
            "model.lr": 3.0e-5,
            "model.weight_decay": 1.0e-4,
            "model.warmup_ratio": 0.03,
            "model.lambda_m": 0.5,
            "model.lambda_b": 1.0,
            "model.htb_gamma": 3.0,
        }
        shared_loss = {
            **COMMON_COMPUTE,
            "model.lr": 3.0e-5,
            "model.weight_decay": 1.0e-4,
            "model.warmup_ratio": 0.03,
            "model.lambda_m": 1.0,
            "model.lambda_b": 1.0,
            "model.htb_gamma": 2.0,
            "model.loss_kwargs.gamma_pos": 0.0,
            "model.loss_kwargs.clip": 0.05,
            "model.loss_kwargs.epsilon_pos": 1.0,
            "model.loss_kwargs.epsilon_pos_pow": -2.5,
        }
        ral = {
            **shared_loss,
            "model.loss_kwargs.lamb": 2.0,
            "model.loss_kwargs.gamma_neg": 6.0,
        }
        apl = {
            **shared_loss,
            "model.loss_kwargs.gamma_neg": 2.0,
            "model.loss_kwargs.gamma_pos": 1.0,
        }
        return {
            "basic_bce_optimizer": winner("w1-basic", "basic", "bce", basic),
            "comic_bce_model": winner("w1-comic", "comic-s", "bce", comic),
            "comic_ral_loss": winner("w1-ral", "comic-s", "ral", ral),
            "comic_apl_loss": winner("w1-apl", "comic-s", "apl", apl),
        }

    def test_wave2_grids_merge_only_validation_parent_winners(self):
        configs = build_wave2_configs(self.wave1_winners())
        self.assertEqual(set(configs), {"basic_bce", "comic_bce", "comic_ral", "comic_apl"})
        for config in configs.values():
            validate_search_space(config)
            self.assertEqual(config["metric"], {"name": "val_map_macro", "mode": "max"})
            self.assertEqual(config["successive_halving"]["budgets"], [3, 6, 12, 20])
            self.assertEqual(config["successive_halving"]["reduction_factor"], 3)
            self.assertEqual(config["provenance"]["test_access"], "forbidden")
            self.assertEqual(
                {name: config["fixed_parameters"][name] for name in COMMON_COMPUTE},
                COMMON_COMPUTE,
            )

        basic = configs["basic_bce"]
        self.assertEqual(basic["fixed_parameters"]["model.lr"], 6.0e-5)
        self.assertEqual(basic["fixed_parameters"]["model.weight_decay"], 1.0e-5)
        self.assertEqual(
            basic["parameters"]["model.warmup_ratio"]["values"], [0.0, 0.03, 0.1]
        )

        comic = configs["comic_bce"]
        self.assertEqual(comic["fixed_parameters"]["model.lambda_m"], 0.5)
        self.assertEqual(comic["fixed_parameters"]["model.htb_gamma"], 3.0)
        self.assertEqual(comic["parameters"]["model.lr"]["values"], [3e-5, 6e-5, 1e-4])
        self.assertEqual(
            comic["parameters"]["model.weight_decay"]["values"], [1e-5, 1e-4, 1e-3]
        )

        ral = configs["comic_ral"]
        self.assertEqual(ral["fixed_parameters"]["model.loss_kwargs.lamb"], 2.0)
        self.assertEqual(ral["fixed_parameters"]["model.loss_kwargs.gamma_neg"], 6.0)
        self.assertEqual(ral["fixed_parameters"]["model.lambda_m"], 0.5)
        self.assertEqual(
            ral["parameters"]["model.loss_kwargs.epsilon_pos_pow"]["values"],
            [-3.0, -2.5, -2.0],
        )

        apl = configs["comic_apl"]
        self.assertEqual(apl["fixed_parameters"]["model.loss_kwargs.gamma_neg"], 2.0)
        self.assertEqual(apl["fixed_parameters"]["model.loss_kwargs.gamma_pos"], 1.0)
        self.assertEqual(apl["fixed_parameters"]["model.lambda_m"], 0.5)

    def wave2_winners(self):
        basic = {
            **COMMON_COMPUTE,
            "model.lr": 1.0e-4,
            "model.weight_decay": 1.0e-3,
            "model.warmup_ratio": 0.1,
        }
        comic = {
            **COMMON_COMPUTE,
            "model.lr": 6.0e-5,
            "model.weight_decay": 1.0e-5,
            "model.warmup_ratio": 0.03,
            "model.lambda_m": 2.0,
            "model.lambda_b": 1.0,
            "model.htb_gamma": 1.0,
        }
        ral_loss = {
            "model.loss_kwargs.lamb": 1.5,
            "model.loss_kwargs.gamma_neg": 4.0,
            "model.loss_kwargs.gamma_pos": 0.0,
            "model.loss_kwargs.clip": 0.05,
            "model.loss_kwargs.epsilon_pos": 2.0,
            "model.loss_kwargs.epsilon_pos_pow": -3.0,
        }
        apl_loss = {
            "model.loss_kwargs.gamma_neg": 6.0,
            "model.loss_kwargs.gamma_pos": 1.0,
            "model.loss_kwargs.clip": 0.05,
            "model.loss_kwargs.epsilon_pos": 0.5,
            "model.loss_kwargs.epsilon_pos_pow": -2.0,
        }
        loss_base = {
            **COMMON_COMPUTE,
            "model.lr": 3.0e-5,
            "model.weight_decay": 1.0e-4,
            "model.warmup_ratio": 0.03,
            "model.lambda_m": 2.0,
            "model.lambda_b": 1.0,
            "model.htb_gamma": 1.0,
        }
        return {
            "basic_bce": winner("w2-basic", "basic", "bce", basic),
            "comic_bce": winner("w2-comic", "comic-s", "bce", comic),
            "comic_ral": winner("w2-ral", "comic-s", "ral", {**loss_base, **ral_loss}),
            "comic_apl": winner("w2-apl", "comic-s", "apl", {**loss_base, **apl_loss}),
        }

    @staticmethod
    def merged_candidate(config):
        result = dict(config["fixed_parameters"])
        for name, spec in config["parameters"].items():
            if len(spec["values"]) != 1:
                raise AssertionError("expected a one-candidate final grid")
            result[name] = spec["values"][0]
        return result

    def test_wave3_builds_two_by_three_factorial_without_comic_leakage(self):
        configs = build_wave3_configs(self.wave2_winners())
        self.assertEqual(
            set(configs), {"basic_ral", "basic_apl", "comic_ral", "comic_apl"}
        )
        for config in configs.values():
            validate_search_space(config)
            self.assertEqual(config["successive_halving"]["budgets"], [20])
            self.assertEqual(config["study"]["max_grid_size"], 1)
            self.assertEqual(len(config["parameters"]), 1)

        for loss in ("ral", "apl"):
            basic = self.merged_candidate(configs[f"basic_{loss}"])
            comic = self.merged_candidate(configs[f"comic_{loss}"])
            self.assertFalse(set(COMIC_KEYS) & set(basic))
            self.assertTrue(set(COMIC_KEYS) <= set(comic))
            basic_loss = {key: value for key, value in basic.items() if "loss_kwargs" in key}
            comic_loss = {key: value for key, value in comic.items() if "loss_kwargs" in key}
            self.assertEqual(basic_loss, comic_loss)
            self.assertEqual(basic["model.lr"], 1.0e-4)
            self.assertEqual(basic["model.warmup_ratio"], 0.1)
            self.assertEqual(comic["model.lr"], 6.0e-5)

    def test_wave3_gpu_assignments_cover_exact_physical_set(self):
        campaign = Campaign.__new__(Campaign)
        paths = {key: Path(f"/tmp/{key}.yaml") for key in (
            "basic_ral", "basic_apl", "comic_ral", "comic_apl"
        )}
        jobs = campaign._wave3_jobs(paths)
        self.assertEqual({job.gpu for job in jobs}, {"4", "5", "6", "7"})
        self.assertEqual(
            {(job.model, job.loss) for job in jobs},
            {("basic", "ral"), ("basic", "apl"), ("comic-s", "ral"), ("comic-s", "apl")},
        )


class ValidationFirewallTests(unittest.TestCase):
    def test_winner_must_match_final_validation_ranking_and_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _grid_config(
                study_name="unit-validation-only",
                wave="unit",
                model="basic",
                loss="bce",
                budgets=[20],
                fixed_parameters=COMMON_COMPUTE,
                parameters={
                    "model.lr": {
                        "type": "choice",
                        "values": [3.0e-5, 6.0e-5],
                        "when": {"model": "basic", "loss": "bce"},
                    }
                },
                parents=[],
            )
            config_path = root / "grid.yaml"
            config_path.write_text(render_yaml(config), encoding="utf-8")
            candidates = generate_candidates(config, "basic", "bce")
            rows = [
                {"candidate_id": item.candidate_id, "parameters": dict(item.parameters)}
                for item in candidates
            ]
            scores = {candidates[0].candidate_id: 0.2, candidates[1].candidate_id: 0.3}
            trials = {
                f"{item.candidate_id}-e20": {
                    "candidate_id": item.candidate_id,
                    "budget": 20,
                    "parameters": dict(item.parameters),
                    "status": "completed",
                    "metric": scores[item.candidate_id],
                }
                for item in candidates
            }
            state = {
                "schema_version": 1,
                "identity": {
                    "study_name": config["study"]["name"],
                    "config_digest": _config_digest(config),
                    "model": "basic",
                    "loss": "bce",
                    "training_seed": 42,
                    "candidate_count": 2,
                    "training_source_fingerprint": "unit-source",
                    "strategy": "grid",
                },
                "candidates": rows,
                "rungs": {"20": {"budget": 20, "candidate_ids": [item.candidate_id for item in candidates], "trials": trials}},
                "best": {"candidate_id": candidates[1].candidate_id, "metric": 0.3, "budget": 20},
            }
            state_path = root / "state.json"
            state_path.write_text(json.dumps(state), encoding="utf-8")
            spec = ParentSpec("unit", "4", "basic", "bce", state_path, config_path)
            selected = load_validation_winner(spec)
            self.assertEqual(selected.candidate_id, candidates[1].candidate_id)
            self.assertEqual(selected.metric, 0.3)

            state["identity"]["training_seed"] = 3407
            state_path.write_text(json.dumps(state), encoding="utf-8")
            replicate_spec = ParentSpec(
                "unit", "4", "basic", "bce", state_path, config_path, 3407
            )
            replicate = load_validation_winner(replicate_spec)
            self.assertEqual(replicate.seed, 3407)

            state["identity"]["training_seed"] = 42
            state["best"] = {"candidate_id": candidates[0].candidate_id, "metric": 0.2, "budget": 20}
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaisesRegex(ConfigurationError, "not validation winner"):
                load_validation_winner(spec)


class FinalInvocationTests(unittest.TestCase):
    def test_freezes_all_six_before_exact_one_shot_test_invocation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation_root = root / "evaluation"
            history = []

            class FakeState:
                def __init__(self):
                    self.test = {"status": "pending"}

                def freeze(self, winners):
                    history.append(("freeze", [(item.model, item.loss) for item in winners]))

                def snapshot(self):
                    return {"test": dict(self.test)}

                def set_test(self, **fields):
                    self.test.update(fields)

                def event(self, kind, message, **fields):
                    history.append((kind, message))

            final = [
                winner("basic-bce", "basic", "bce", COMMON_COMPUTE, root=root),
                winner("comic-bce", "comic-s", "bce", {**COMMON_COMPUTE, "model.lambda_m": 1.0}, root=root),
                winner("basic-ral", "basic", "ral", COMMON_COMPUTE, root=root),
                winner("basic-apl", "basic", "apl", COMMON_COMPUTE, root=root),
                winner("comic-ral", "comic-s", "ral", COMMON_COMPUTE, root=root),
                winner("comic-apl", "comic-s", "apl", COMMON_COMPUTE, root=root),
            ]

            campaign = Campaign.__new__(Campaign)
            campaign.args = SimpleNamespace(
                python=Path("/fake/python"),
                evaluation_root=evaluation_root,
                job_log_root=root / "logs",
                retry_failed=False,
                dry_run=False,
            )
            campaign.state = FakeState()
            campaign.environment = {"CXR_DATA_DIR": "/data", "CXR_USE_WANDB": "1"}
            campaign.source_fingerprint = "unit-source"
            campaign.wait_for_gpus = lambda gpus, wave: history.append(("gpus", tuple(gpus)))

            captured = {}

            class FakeProcess:
                pid = 999999

                def wait(self):
                    evaluation_root.mkdir(parents=True)
                    for name in ("state.json", "results.csv", "results.md"):
                        (evaluation_root / name).write_text("ok", encoding="utf-8")
                    return 0

            def fake_popen(command, **kwargs):
                history.append(("launch", list(command)))
                captured["command"] = list(command)
                captured["environment"] = kwargs["env"]
                return FakeProcess()

            with mock.patch(
                "scripts.run_ml4h26_campaign.training_source_fingerprint",
                return_value="unit-source",
            ), mock.patch(
                "scripts.run_ml4h26_campaign.subprocess.Popen", side_effect=fake_popen
            ):
                campaign.run_tests(final)

            self.assertEqual(history[0][0], "freeze")
            self.assertEqual(history[0][1], [(item.model, item.loss) for item in final])
            launch_index = next(i for i, row in enumerate(history) if row[0] == "launch")
            self.assertGreater(launch_index, 0)
            command = captured["command"]
            self.assertNotIn("--watch", command)
            self.assertEqual(command.count("--wandb"), 1)
            self.assertEqual(command[command.index("--gpus") + 1], "4,6,7,5")
            self.assertEqual(command[command.index("--state-dir") + 1], str(evaluation_root))
            for item in final:
                self.assertEqual(command.count(str(item.state_path)), 1)
            self.assertEqual(campaign.state.test["status"], "completed")

    def test_refuses_incomplete_final_pair_set(self):
        campaign = Campaign.__new__(Campaign)
        campaign.source_fingerprint = "unit-source"
        with mock.patch(
            "scripts.run_ml4h26_campaign.training_source_fingerprint",
            return_value="unit-source",
        ):
            with self.assertRaisesRegex(ConfigurationError, "exactly one state"):
                campaign.run_tests(
                    [winner("only", "basic", "bce", COMMON_COMPUTE)]
                )

    def test_three_seed_factorial_is_globally_gated_and_freezes_only_hpo(self):
        seed42 = [
            winner(f"{model}-{loss}", model, loss, COMMON_COMPUTE)
            for model, loss in (
                ("basic", "bce"), ("basic", "apl"), ("basic", "ral"),
                ("comic-s", "bce"), ("comic-s", "apl"), ("comic-s", "ral"),
            )
        ]
        all_winners = list(seed42)
        for seed in (3407, 9137):
            all_winners.extend(
                dataclasses.replace(
                    item,
                    seed=seed,
                    state_path=Path(f"/tmp/{item.model}-{item.loss}-s{seed}.json"),
                    state_sha256=f"sha-{item.model}-{item.loss}-{seed}",
                )
                for item in seed42
            )

        class FakeState:
            def __init__(self):
                self.frozen = None

            def freeze(self, selected):
                self.frozen = tuple(selected)

            @staticmethod
            def snapshot():
                return {"test": {"status": "pending"}}

        campaign = Campaign.__new__(Campaign)
        campaign.args = SimpleNamespace(
            python=Path("/fake/python"), evaluation_root=Path("/tmp/fresh-eval"),
            job_log_root=Path("/tmp/logs"), retry_failed=False, dry_run=True,
        )
        campaign.state = FakeState()
        campaign.source_fingerprint = "unit-source"
        campaign.selection_metric = "val_tail_head_constrained"
        with mock.patch(
            "scripts.run_ml4h26_campaign.training_source_fingerprint",
            return_value="unit-source",
        ), mock.patch("builtins.print") as output:
            campaign.run_tests(
                all_winners,
                selection_winners=seed42,
                expected_seeds=(42, 3407, 9137),
                evaluation_launcher=Path("/fake/eval_frozen_predictions.py"),
            )
        self.assertEqual(campaign.state.frozen, tuple(seed42))
        rendered = " ".join(str(call) for call in output.call_args_list)
        self.assertIn("--gpus 4,6,7,5", rendered)
        self.assertIn("--launcher /fake/eval_frozen_predictions.py", rendered)
        self.assertIn("--require-tail-factorial-seeds 42,3407,9137", rendered)
        for item in all_winners:
            self.assertIn(str(item.state_path), rendered)

        with self.assertRaisesRegex(ConfigurationError, "every .* requested seed"):
            campaign.run_tests(
                all_winners[:-1],
                selection_winners=seed42,
                expected_seeds=(42, 3407, 9137),
            )


class RecoveryAndStageOrderTests(unittest.TestCase):
    def test_tuning_lock_probe_never_mutates_and_detects_live_owner(self):
        import fcntl

        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "study.json"
            lock_path = state_path.with_suffix(".json.lock")
            original = "pid=123 started_at=unit\n"
            lock_path.write_text(original, encoding="utf-8")
            with lock_path.open("r+", encoding="utf-8") as owner:
                fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertTrue(tuning_state_lock_held(state_path))
                self.assertEqual(lock_path.read_text(encoding="utf-8"), original)
                fcntl.flock(owner.fileno(), fcntl.LOCK_UN)
            self.assertFalse(tuning_state_lock_held(state_path))
            self.assertEqual(lock_path.read_text(encoding="utf-8"), original)

    def test_stale_wave1_running_state_is_recovered_only_after_idle_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / "parent.json"
            state_path.write_text(
                json.dumps(
                    {"rungs": {"3": {"trials": {"trial-e3": {"status": "running"}}}}}
                ),
                encoding="utf-8",
            )
            spec = ParentSpec(
                "parent", "4", "basic", "bce", state_path, root / "parent.yaml"
            )
            selected = winner("parent", "basic", "bce", COMMON_COMPUTE, root=root)
            fake_state = mock.Mock()
            fake_state.snapshot.return_value = {}
            campaign = Campaign.__new__(Campaign)
            campaign.args = SimpleNamespace(
                dry_run=False,
                retry_failed=False,
                python=Path("/fake/python"),
                gpu_memory_threshold_mib=1024,
                job_log_root=root / "logs",
            )
            campaign.state = fake_state
            campaign.source_fingerprint = "unit-source"
            campaign.environment = {"CXR_DATA_DIR": "/data"}
            campaign._sleep = mock.Mock()
            captured = {}

            class FakeProcess:
                pid = 999998

                def poll(self):
                    return 0

            def fake_popen(command, **kwargs):
                captured["command"] = list(command)
                return FakeProcess()

            with mock.patch(
                "scripts.run_ml4h26_campaign.load_validation_winner",
                side_effect=[StudyIncomplete("stale"), selected],
            ), mock.patch(
                "scripts.run_ml4h26_campaign.tuning_state_lock_held",
                return_value=False,
            ), mock.patch(
                "scripts.run_ml4h26_campaign.gpu_usage", return_value=([], 0)
            ) as usage, mock.patch(
                "scripts.run_ml4h26_campaign.training_source_fingerprint",
                return_value="unit-source",
            ), mock.patch(
                "scripts.run_ml4h26_campaign.subprocess.Popen", side_effect=fake_popen
            ):
                result = campaign.wait_for_winners([spec], "wave1")

            self.assertIs(result["parent"], selected)
            usage.assert_called_once_with("4")
            self.assertIn("--retry-running", captured["command"])
            self.assertNotIn("--retry-failed", captured["command"])

    def test_failed_wave1_state_requires_explicit_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_path = root / "parent.json"
            state_path.write_text(
                json.dumps(
                    {"rungs": {"3": {"trials": {"trial-e3": {"status": "failed"}}}}}
                ),
                encoding="utf-8",
            )
            spec = ParentSpec(
                "parent", "4", "basic", "bce", state_path, root / "parent.yaml"
            )
            campaign = Campaign.__new__(Campaign)
            campaign.args = SimpleNamespace(dry_run=False, retry_failed=False)
            campaign.state = mock.Mock()
            campaign.source_fingerprint = "unit-source"
            with mock.patch(
                "scripts.run_ml4h26_campaign.load_validation_winner",
                side_effect=StudyIncomplete("failed"),
            ), mock.patch(
                "scripts.run_ml4h26_campaign.tuning_state_lock_held",
                return_value=False,
            ), mock.patch("scripts.run_ml4h26_campaign.subprocess.Popen") as popen:
                with self.assertRaisesRegex(ConfigurationError, "--retry-failed"):
                    campaign.wait_for_winners([spec], "wave1")
            popen.assert_not_called()

    def test_run_has_exactly_two_training_waves_before_test(self):
        campaign = Campaign.__new__(Campaign)
        parents = object()
        wave2_winners = {
            "basic_bce": object(), "comic_bce": object(),
            "comic_ral": object(), "comic_apl": object(),
        }
        wave3_winners = {
            "basic_ral": object(), "basic_apl": object(),
            "comic_ral": object(), "comic_apl": object(),
        }
        campaign.wait_for_winners = mock.Mock(return_value=parents)
        campaign._write_configs = mock.Mock(
            side_effect=[{"wave2": Path("w2")}, {"wave3": Path("w3")}]
        )
        campaign._wave2_jobs = mock.Mock(return_value=("wave2-jobs",))
        campaign._wave3_jobs = mock.Mock(return_value=("wave3-jobs",))
        campaign.run_jobs = mock.Mock(side_effect=[wave2_winners, wave3_winners])
        campaign.run_tests = mock.Mock()
        with mock.patch(
            "scripts.run_ml4h26_campaign.parent_specs", return_value=("parents",)
        ), mock.patch(
            "scripts.run_ml4h26_campaign.build_wave2_configs", return_value={"wave2": {}}
        ) as build2, mock.patch(
            "scripts.run_ml4h26_campaign.build_wave3_configs", return_value={"wave3": {}}
        ) as build3:
            self.assertEqual(campaign.run(), 0)

        build2.assert_called_once_with(parents)
        build3.assert_called_once_with(wave2_winners)
        self.assertEqual(campaign.run_jobs.call_count, 2)
        campaign.run_jobs.assert_has_calls(
            [mock.call(("wave2-jobs",)), mock.call(("wave3-jobs",))]
        )
        frozen = campaign.run_tests.call_args.args[0]
        self.assertEqual(len(frozen), 6)


if __name__ == "__main__":
    unittest.main()
