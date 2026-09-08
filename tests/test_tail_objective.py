import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import tune
from scripts.tail_objective_callback import (
    ConstrainedTailObjectiveCallback,
    constrained_tail_score,
)
from callbacks.metrics_json_callback import JsonMetricsCallback


class ConstrainedTailScoreTests(unittest.TestCase):
    def test_feasible_candidates_rank_by_tail(self):
        lower = constrained_tail_score(
            0.20, 0.59345608, head_baseline=0.60345608, head_margin=0.01
        )
        higher = constrained_tail_score(
            0.21, 0.60, head_baseline=0.60345608, head_margin=0.01
        )
        self.assertTrue(lower[1])
        self.assertTrue(higher[1])
        self.assertGreater(higher[0], lower[0])

    def test_any_feasible_candidate_beats_boundary_infeasible_candidate(self):
        feasible = constrained_tail_score(
            0.0, 0.59345608, head_baseline=0.60345608, head_margin=0.01
        )
        infeasible = constrained_tail_score(
            1.0,
            0.59345608 - 1.0e-12,
            head_baseline=0.60345608,
            head_margin=0.01,
        )
        self.assertTrue(feasible[1])
        self.assertFalse(infeasible[1])
        self.assertGreater(feasible[0], infeasible[0])

    def test_infeasible_candidates_rank_closest_head_then_tail(self):
        closer = constrained_tail_score(
            0.10, 0.59, head_baseline=0.60345608, head_margin=0.01
        )
        farther = constrained_tail_score(
            0.99, 0.58, head_baseline=0.60345608, head_margin=0.01
        )
        self.assertGreater(closer[0], farther[0])

    def test_callback_publishes_auditable_raw_constraint_fields(self):
        callback = ConstrainedTailObjectiveCallback(
            head_baseline=0.60345608, head_margin=0.01
        )
        trainer = SimpleNamespace(
            current_epoch=0,
            sanity_checking=False,
            callback_metrics={
                "val_tail_map": torch.tensor(0.2),
                "val_head_map": torch.tensor(0.60),
                "val_tail_valid_ap_classes": torch.tensor(8.0),
            },
        )
        callback.on_validation_end(trainer, None)
        self.assertAlmostEqual(
            trainer.callback_metrics["val_tail_head_constrained"].item(), 0.2, places=6
        )
        self.assertEqual(
            trainer.callback_metrics["val_tail_head_constrained_feasible"].item(), 1.0
        )
        self.assertEqual(
            trainer.callback_metrics["val_tail_head_constrained_head_violation"].item(),
            0.0,
        )

    def test_callback_uses_the_first_rung_reference_covering_current_epoch(self):
        callback = ConstrainedTailObjectiveCallback(
            head_baselines_by_budget={"3": 0.61, "6": 0.62, "12": 0.63, "20": 0.64},
            head_margin=0.01,
        )
        for current_epoch, expected_budget, expected_baseline in (
            (0, 3, 0.61), (3, 6, 0.62), (6, 12, 0.63), (12, 20, 0.64)
        ):
            trainer = SimpleNamespace(
                current_epoch=current_epoch,
                sanity_checking=False,
                callback_metrics={
                    "val_tail_map": torch.tensor(0.2),
                    "val_head_map": torch.tensor(0.65),
                    "val_tail_valid_ap_classes": torch.tensor(8.0),
                },
            )
            callback.on_validation_end(trainer, None)
            self.assertEqual(
                trainer.callback_metrics[
                    "val_tail_head_constrained_reference_budget"
                ].item(), expected_budget
            )
            self.assertAlmostEqual(
                trainer.callback_metrics[
                    "val_tail_head_constrained_head_baseline"
                ].item(), expected_baseline, places=6
            )

    def test_running_resume_summary_cannot_override_checkpointed_score(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            checkpoint = run_dir / "checkpoints" / "last.ckpt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "status": "running",
                        "monitor": "val_tail_head_constrained",
                        "mode": "max",
                        "best_score": 0.9,
                        "best_epoch": 5,
                    }
                ),
                encoding="utf-8",
            )
            callback = JsonMetricsCallback(
                monitor="val_tail_head_constrained", mode="max"
            )
            callback.best_score = 0.2
            callback.best_epoch = 2
            trainer = SimpleNamespace(ckpt_path=str(checkpoint))
            callback._merge_resume_summary(trainer)
            self.assertEqual(callback.best_score, 0.2)
            self.assertEqual(callback.best_epoch, 2)


class TailGridTests(unittest.TestCase):
    @staticmethod
    def basic_policy():
        return tune.load_search_space(
            ROOT / "tuning/grids/ml4h26_tail_basic_bce_optimizer.yaml"
        )["selection_policy"]

    def test_scalar_only_sidecar_is_not_a_constrained_metric_source(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            candidate = tune.Candidate("trial-unit", {"model.lr": 3e-5})
            policy = self.basic_policy()
            trial = tune.TuningTrial(
                candidate,
                3,
                "basic",
                "bce",
                42,
                "unit-tail",
                metric_name="val_tail_head_constrained",
                selection_policy=policy,
            )
            metric_dir = temporary / "metrics"
            metric_dir.mkdir()
            (metric_dir / f"{trial.trial_id}.json").write_text(
                json.dumps({"val_tail_head_constrained": 0.2}), encoding="utf-8"
            )
            score, source = tune.discover_metric(
                trial,
                metric_name="val_tail_head_constrained",
                metric_mode="max",
                repository_root=temporary,
                metric_dir=metric_dir,
                log_path=temporary / "trial.log",
            )
            self.assertIsNone(score)
            self.assertIsNone(source)

    def test_raw_details_reject_invalid_ap_and_valid_class_count(self):
        policy = self.basic_policy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            base = {
                "val_tail_head_constrained": 0.2,
                "val_tail_map": 0.2,
                "val_head_map": 0.60,
                "val_tail_valid_ap_classes": 8.0,
                "val_tail_head_constrained_feasible": 1.0,
                "val_tail_head_constrained_head_violation": 0.0,
            }
            path.write_text(json.dumps({"metrics": {**base, "val_tail_map": 2.0}}))
            with self.assertRaises(tune.ConfigurationError):
                tune.constrained_selection_details(
                    str(path), selection_policy=policy
                )
            path.write_text(
                json.dumps(
                    {"metrics": {**base, "val_tail_valid_ap_classes": 7.0}}
                )
            )
            with self.assertRaises(tune.ConfigurationError):
                tune.constrained_selection_details(
                    str(path), selection_policy=policy
                )

    def test_baseline_model_must_match_requested_study_model(self):
        config = tune.load_search_space(
            ROOT / "tuning/grids/ml4h26_tail_basic_bce_optimizer.yaml"
        )
        with self.assertRaisesRegex(tune.ConfigurationError, "baseline model"):
            tune.generate_candidates(config, "comic-s", "bce")

    def test_all_wave1_grids_are_distinct_constrained_tail_studies(self):
        paths = sorted((ROOT / "tuning/grids").glob("ml4h26_tail_*.yaml"))
        self.assertEqual(len(paths), 4)
        names = set()
        for path in paths:
            config = tune.load_search_space(path)
            names.add(config["study"]["name"])
            self.assertEqual(
                config["metric"],
                {"name": "val_tail_head_constrained", "mode": "max"},
            )
            policy = config["selection_policy"]
            self.assertEqual(policy["objective_metric"], "val_tail_map")
            self.assertEqual(policy["constraint_metric"], "val_head_map")
            self.assertEqual(policy["head_margin"], 0.01)
            self.assertEqual(policy["fallback"], "min_head_violation")
            self.assertEqual(policy["expected_valid_classes"], 8)
            self.assertEqual(policy["sensitivity_margins"], [0.0, 0.005, 0.01])
            self.assertEqual(
                policy["callback_sha256"],
                hashlib.sha256(
                    (ROOT / "scripts/tail_objective_callback_v1.py").read_bytes()
                ).hexdigest(),
            )
            self.assertEqual(
                config["fixed_parameters"]["data.dataloader_init_args.batch_size"],
                20,
            )
            model = "basic" if "basic" in path.name else "comic-s"
            loss = "bce" if "bce" in path.name else ("ral" if "ral" in path.name else "apl")
            trial = tune.trials_for_ids(
                [tune.generate_candidates(config, model, loss)[0].candidate_id],
                {
                    candidate.candidate_id: candidate
                    for candidate in tune.generate_candidates(config, model, loss)
                },
                budget=3,
                model=model,
                loss=loss,
                seed=42,
                study_name=config["study"]["name"],
                metric_name=config["metric"]["name"],
                metric_mode=config["metric"]["mode"],
                selection_policy=policy,
            )[0]
            callbacks_arg = next(
                item for item in trial.command(ROOT / "run_experiment.sh", "4")
                if item.startswith("--trainer.callbacks=")
            )
            callbacks = json.loads(callbacks_arg.split("=", 1)[1])
            self.assertEqual(
                callbacks[0]["class_path"],
                "scripts.tail_objective_callback_v1.ConstrainedTailObjectiveCallback",
            )
            self.assertTrue(
                all(
                    callback["init_args"].get("monitor")
                    == "val_tail_head_constrained"
                    for callback in callbacks[1:]
                )
            )
        self.assertEqual(len(names), 4)


if __name__ == "__main__":
    unittest.main()
