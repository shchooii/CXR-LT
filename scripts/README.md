# Training and evaluation script guide

The published scripts cover training, tuning, evaluation, and shared statistics.
Entrypoint paths are retained because launchers and tests refer to them directly.
Historical training runners remain available for reproducing their configurations;
v7 also imports the v6 scheduler at runtime. The two tail-objective callbacks are
both used by the tuner. These files cannot be removed just because their names
look old.

| Task | Entrypoints / support modules |
| --- | --- |
| Environment and pretrained backbone | `check_environment.py`, `prepare_backbone.py` |
| Training matrix and tuning | `run_matrix.py`, `tune.py`, `run_manifest.py`, `wait_gpu_then_tune.sh` |
| All-loss HPO campaigns | `run_all_loss_hpo.py`, `run_all_loss_hpo_v5.py`, `run_all_loss_hpo_v6.py`, `run_all_loss_hpo_v7.py` |
| ML4H campaigns | `run_ml4h26_campaign.py`, `run_ml4h26_tail_campaign.py`, `tail_objective_callback.py`, `tail_objective_callback_v1.py` |
| Evaluation and completion | `evaluation_entrypoint.py`, `evaluation_schedule.py`, `run_tuned_tests.py`, `run_sweep_tests.py`, `run_nightly_seed42_tests.py`, `run_basic_v7_*.py`, `eval_frozen_predictions.py`, `eval_frozen_predictions.sh` |
| Thresholds, statistics, and groups | `threshold_analysis.py`, `paired_cluster_bootstrap.py`, `cxr_group_profiles.py` |
| Source-only repository export | `export_source_snapshot.py` |

Manuscript analysis, figure generation, report building, and handoff utilities
are excluded from Git by explicit paths in `.gitignore`. They remain in the
author's working directories with their original paths and contents, along
with their local-only tests and outputs. They are not included in a fresh clone.

The root-level `export_backbone_from_ckpt.py` and `save_backbone.py` are legacy
manual checkpoint helpers with local/configured checkpoint paths. They are
retained locally for recovery and excluded from Git; normal setup uses
`scripts/prepare_backbone.py`.

For a clean repository export (no commit or push is performed):

```bash
python3 scripts/export_source_snapshot.py ../CXR-LT --dry-run
python3 scripts/export_source_snapshot.py ../CXR-LT
```
