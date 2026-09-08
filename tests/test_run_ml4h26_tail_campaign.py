"""Protocol tests for the locked post-exploratory tail campaign."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pandas as pd

from scripts.run_ml4h26_campaign import COMMON_COMPUTE, ValidationWinner
from scripts import tune
from scripts.run_ml4h26_tail_campaign import (
    BUDGETS,
    FINAL_SEEDS,
    LABEL_COLUMNS,
    TAIL_METRIC,
    TailCampaign,
    build_epsilon_configs,
    build_final_configs,
    build_primary_configs,
    build_stage_a1_configs,
    build_stage_a2_configs,
    build_stage_a3_config,
    label_only_bootstrap_preflight,
    rung_matched_policy,
)


ROOT = Path(__file__).resolve().parents[1]


def winner(root, key, model, loss, parameters, policy, metric=TAIL_METRIC):
    return ValidationWinner(
        state_path=root / f"{key}.json", state_sha256="a" * 64,
        config_path=root / f"{key}.yaml", config_digest="cfg",
        study_name=key, model=model, loss=loss, seed=42,
        candidate_id=f"trial-{key}", metric=0.2, budget=20,
        parameters=dict(parameters), validation_metric=metric,
        selection_policy=dict(policy), selection_details={"feasible": True},
    )


def base_policy(model):
    import yaml
    source = (
        "ml4h26_tail_basic_bce_optimizer.yaml"
        if model == "basic" else "ml4h26_tail_comic_bce_model.yaml"
    )
    return yaml.safe_load((ROOT / "tuning/grids" / source).read_text())["selection_policy"]


def params(model, loss="bce"):
    values = {
        **COMMON_COMPUTE, "model.lr": 6e-5, "model.weight_decay": 1e-4,
        "model.warmup_ratio": 0.03,
    }
    if model == "comic-s":
        values.update({"model.lambda_m": 0.5, "model.lambda_b": 1.0, "model.htb_gamma": 1.0})
    if loss == "ral":
        values.update({
            "model.loss_kwargs.lamb": 1.5, "model.loss_kwargs.gamma_neg": 4.0,
            "model.loss_kwargs.gamma_pos": 0.0, "model.loss_kwargs.clip": 0.05,
            "model.loss_kwargs.epsilon_pos": 1.0,
            "model.loss_kwargs.epsilon_pos_pow": -2.5,
        })
    if loss == "apl":
        values.update({
            "model.loss_kwargs.gamma_neg": 4.0,
            "model.loss_kwargs.gamma_pos": 0.5, "model.loss_kwargs.clip": 0.05,
            "model.loss_kwargs.epsilon_pos": 1.0,
            "model.loss_kwargs.epsilon_pos_pow": -2.5,
        })
    return values


class TailCampaignV2Tests(unittest.TestCase):
    def test_label_only_preflight_reports_finite_rate_without_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = pd.DataFrame({"subject_id": range(100)})
            for name in LABEL_COLUMNS:
                frame[name] = 1
            csv_path = root / "test.csv"
            output = root / "preflight.json"
            frame.to_csv(csv_path, index=False)
            payload = label_only_bootstrap_preflight(csv_path, output)
            self.assertEqual(payload["access_scope"], "test_labels_only_no_predictions")
            self.assertTrue(output.is_file())
            self.assertEqual(
                min(v["finite_fraction"] for v in payload["finite_by_metric_class_set"].values()),
                1.0,
            )

    def test_stage_a_uses_macro_map_only_and_orders_comic_blocks(self):
        stage_a1 = build_stage_a1_configs()
        self.assertEqual(set(stage_a1), {"basic_bce", "comic_bce"})
        for config in stage_a1.values():
            self.assertEqual(config["metric"], {"name": "val_map_macro", "mode": "max"})
            self.assertNotIn("selection_policy", config)
        root = Path("/tmp/tail-v2")
        initial = {
            "basic_bce": winner(root, "basic", "basic", "bce", params("basic"), {}, "val_map_macro"),
            "comic_bce": winner(root, "comic", "comic-s", "bce", params("comic-s"), {}, "val_map_macro"),
        }
        stage_a2 = build_stage_a2_configs(initial)
        self.assertEqual(set(stage_a2), {"basic_bce", "comic_bce"})
        self.assertEqual(stage_a2["basic_bce"]["study"]["max_grid_size"], 3)
        self.assertEqual(stage_a2["comic_bce"]["study"]["max_grid_size"], 9)
        for config in stage_a2.values():
            self.assertEqual(config["metric"], {"name": "val_map_macro", "mode": "max"})
            self.assertNotIn("selection_policy", config)
        comic = winner(root, "comic2", "comic-s", "bce", params("comic-s"), {}, "val_map_macro")
        stage_a3 = build_stage_a3_config(comic)
        self.assertEqual(stage_a3["comic_bce"]["study"]["max_grid_size"], 3)
        self.assertEqual(stage_a3["comic_bce"]["metric"]["name"], "val_map_macro")

    def test_stage_a_worker_pools_cover_gpus_four_through_seven(self):
        campaign = TailCampaign.__new__(TailCampaign)
        stage_a1 = campaign._stage_a1_jobs({
            "basic_bce": Path("/tmp/basic-a1.yaml"),
            "comic_bce": Path("/tmp/comic-a1.yaml"),
        })
        stage_a2 = campaign._stage_a2_jobs({
            "basic_bce": Path("/tmp/basic-a2.yaml"),
            "comic_bce": Path("/tmp/comic-a2.yaml"),
        })
        stage_a3 = campaign._stage_a3_jobs({
            "comic_bce": Path("/tmp/comic-a3.yaml"),
        })
        for jobs in (stage_a1, stage_a2, stage_a3):
            assigned = [gpu for job in jobs for gpu in job.gpu.split(",")]
            self.assertEqual(set(assigned), {"4", "5", "6", "7"})
            self.assertEqual(len(assigned), len(set(assigned)))

    def _reference_policy(self, root, model):
        state = root / "save" / f"{model}.json"
        state.parent.mkdir(parents=True, exist_ok=True)
        rungs = {}
        for budget in BUDGETS:
            run = root / "save" / model / f"e{budget}"
            run.mkdir(parents=True)
            metrics = run / "metrics.jsonl"
            metrics.write_text(json.dumps({
                "epoch": budget - 1,
                "metrics": {"val_head_map": 0.60 + budget / 10000,
                            "val_head_valid_ap_classes": 8.0,
                            "val_tail_valid_ap_classes": 8.0},
            }) + "\n")
            manifest = run / "manifest.json"
            manifest.write_text(json.dumps({
                "status": "completed", "auto_test": False, "seed": 42,
                "identity": {"model": model, "loss": "bce"},
            }))
            summary = run / "summary.json"
            summary.write_text("{}")
            trial_id = f"trial-anchor-e{budget}"
            rungs[str(budget)] = {"trials": {trial_id: {
                "status": "completed", "metric_source": str(summary),
            }}}
        state.write_text(json.dumps({"rungs": rungs}))
        anchor = winner(root, "unused", model, "bce", params(model), {}, "val_map_macro")
        anchor = ValidationWinner(**{
            **anchor.__dict__, "state_path": state,
            "state_sha256": hashlib.sha256(state.read_bytes()).hexdigest(),
            "candidate_id": "trial-anchor",
        })
        reference = root / "save" / model / "bce_rung_reference.json"
        policy = rung_matched_policy(anchor, reference)
        return anchor, policy

    def test_rung_matched_primary_and_epsilon_are_equal_nine_point_grids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            anchors, policies = {}, {}
            for model in ("basic", "comic-s"):
                anchors[model], policies[model] = self._reference_policy(root, model)
            primary_cfg = build_primary_configs(anchors, policies)
            self.assertEqual(set(primary_cfg), {"basic_ral", "basic_apl", "comic_ral", "comic_apl"})
            for config in primary_cfg.values():
                self.assertEqual(config["study"]["max_grid_size"], 9)
                self.assertEqual(config["successive_halving"]["budgets"], BUDGETS)
            (root / "scripts").mkdir(exist_ok=True)
            (root / "scripts/tail_objective_callback.py").write_bytes(
                (ROOT / "scripts/tail_objective_callback.py").read_bytes()
            )
            with mock.patch("scripts.tune.REPOSITORY_ROOT", root):
                for config in primary_cfg.values():
                    tune.validate_search_space(config)
            primary = {}
            for key in primary_cfg:
                model = "comic-s" if key.startswith("comic") else "basic"
                loss = key.split("_", 1)[1]
                primary[key] = winner(root, key, model, loss, params(model, loss), policies[model])
            epsilon = build_epsilon_configs(anchors, primary)
            self.assertTrue(all(config["study"]["max_grid_size"] == 9 for config in epsilon.values()))

    def test_final_is_clean_exact_2x3x3_with_frozen_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policies = {}
            hpo = []
            for model in ("basic", "comic-s"):
                anchor, policy = self._reference_policy(root, model)
                policies[model] = policy
                hpo.append(anchor)
                for loss in ("ral", "apl"):
                    hpo.append(winner(root, f"{model}-{loss}", model, loss, params(model, loss), policy))
            configs = build_final_configs(hpo, policies)
            self.assertEqual(len(configs), 6)
            for config in configs.values():
                self.assertEqual(config["successive_halving"]["budgets"], [20])
                self.assertEqual(config["study"]["max_grid_size"], 1)
                self.assertEqual(
                    list(config["selection_policy"]["head_baselines_by_budget"]),
                    ["3", "6", "12", "20"],
                )
            campaign = TailCampaign.__new__(TailCampaign)
            waves = campaign._final_job_waves({key: root / f"{key}.yaml" for key in configs})
            jobs = [job for wave in waves for job in wave]
            self.assertEqual(len(jobs), 18)
            self.assertEqual({(j.model, j.loss, j.seed) for j in jobs}, {
                (model, loss, seed) for model in ("basic", "comic-s")
                for loss in ("bce", "ral", "apl") for seed in FINAL_SEEDS
            })
            self.assertTrue(all(len({job.gpu for job in wave}) == len(wave) for wave in waves))


if __name__ == "__main__":
    unittest.main()
