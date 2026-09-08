# Script guide

Entrypoint paths are retained because launchers, tests, and paper analysis
scripts refer to them directly. Historical versions remain available while
the manuscript is in progress; a higher version number does not make an old
experiment reproducible with the newer runner.

| Task | Entrypoints / support modules |
| --- | --- |
| Environment and pretrained backbone | `check_environment.py`, `prepare_backbone.py` |
| Training matrix and tuning | `run_matrix.py`, `tune.py`, `run_manifest.py`, `wait_gpu_then_tune.sh` |
| All-loss HPO campaigns | `run_all_loss_hpo.py`, `run_all_loss_hpo_v5.py`, `run_all_loss_hpo_v6.py`, `run_all_loss_hpo_v7.py` |
| ML4H campaigns | `run_ml4h26_campaign.py`, `run_ml4h26_tail_campaign.py`, `tail_objective_callback.py`, `tail_objective_callback_v1.py` |
| Evaluation and completion | `evaluation_entrypoint.py`, `evaluation_schedule.py`, `run_tuned_tests.py`, `run_sweep_tests.py`, `run_nightly_seed42_tests.py`, `run_basic_v7_*.py`, `eval_frozen_predictions.py`, `eval_frozen_predictions.sh` |
| Prediction and feature exports | `export_analysis_predictions.py`, `run_analysis_prediction_exports.py`, `run_layer_feature_exports.py`, `run_linked_visual_exports.py` |
| Thresholds, statistics, and groups | `threshold_analysis.py`, `analyze_threshold_*.py`, `paired_cluster_bootstrap.py`, `paired_label_recall_ap.py`, `validation_fpr_constraint.py`, `tail_consistency_fpr.py`, `cxr_group_profiles.py` |
| Paper analysis and diagnostics | `all_loss_*.py`, `*_probe.py`, `*_feature_analysis.py`, `linked_visual_analysis.py`, `analyze_objective_effects.py`, `controlled_apl_ablation.py`, `audit_*.py`, `validate_*.py`, `summarize_*.py` |
| Paper figures and handoffs | `build_*.py`, `render_*.py`, `plot_*.py`, `package_*.py`, `finalize_*.py`, and the remaining preparation/revision utilities |
| Source-only repository export | `export_source_snapshot.py` |

The paper utilities include date-specific output paths and local data paths.
Inspect those paths before rerunning them on another machine. Their inputs and
generated figures/tables/handoff bundles under `reports/` and `save/` remain
local; retaining a script is not a claim that its inputs are shipped here.

The root-level `export_backbone_from_ckpt.py` and `save_backbone.py` are legacy
manual checkpoint helpers with local/configured checkpoint paths. They are
retained for recovery; normal setup uses `scripts/prepare_backbone.py`.

For a clean repository export (no commit or push is performed):

```bash
python3 scripts/export_source_snapshot.py ../CXR-LT --dry-run
python3 scripts/export_source_snapshot.py ../CXR-LT
```
