# CXR-LT

Research code for multi-label long-tailed chest X-ray classification, based on
[CheXFusion](https://github.com/dongkyunk/CheXFusion). This repository contains
ongoing experiments; the manuscript and results are still in preparation.
The original project description is preserved in [docs/UPSTREAM.md](docs/UPSTREAM.md),
and its copyright notice is retained in [LICENSE](LICENSE).

## Repository layout

| Location | Purpose |
| --- | --- |
| `main.py`, `train.sh`, `run_experiment.sh`, `eval_checkpoint.sh` | Training and evaluation entrypoints |
| `model/`, `dataset/`, `callbacks/` | Model, loss, data, and callback implementations |
| `config.yaml`, `experiments/`, `tuning/` | Reproducible configurations and experiment plans, including historical versions |
| `scripts/` | Training, tuning, evaluation, and shared statistics tools; see [scripts/README.md](scripts/README.md) |
| `tests/` | Regression tests |
| `artifacts/backbone.json` | Pinned backbone metadata; weight files stay local |
| `requirements.in`, `requirements.txt`, `environment.yml`, `Dockerfile` | Environment specifications |

Datasets, checkpoints, logs, `reports/` (including the unfinished manuscript),
and `local_archive/` are kept on disk and excluded from Git. Manuscript-specific
plotting, report, and handoff scripts are also local-only; their exact paths
are listed in `.gitignore`. See
[docs/REPOSITORY.md](docs/REPOSITORY.md) for the retention policy and commands to
start a fresh repository without importing the fork's commit history.

## Models and losses

Only two maintained variants are exposed by `main.py`:

- `basic`: the single-backbone CXR model (`baseline` remains a legacy CLI alias).
- `comic-s`: one shared backbone with head, tail, and balanced heads.

The three-backbone COMIC variant has been retired. Its old checkpoints and logs
are left untouched for audit/recovery, but new training and evaluation commands
reject `comic`.

The selected `loss_type` is the main modification objective. COMIC-S also uses
an MFM-based head-tail balancer (HTB), held fixed across its loss comparisons.
Therefore `basic + loss` and `comic-s + loss + MFM-HTB` are method-level
comparisons, not a pure loss-only architecture ablation. RLC and the ambiguous
external `weighted` switch are not used.

| Key | Objective | Uses class counts |
|---|---|---:|
| `bce` | Binary cross entropy | No |
| `hill` | Hill loss | No |
| `focal` | Symmetric focal loss | No |
| `asl` | Asymmetric loss | No |
| `apl` | Asymmetric polynomial loss | No |
| `ral` | Robust asymmetric polynomial/Hill loss | No |
| `mfm` | COMIC multi-grained focal modifier | Yes |
| `cb` | Static effective-number CB-BCE (`beta=0.9999`) | Yes |
| `db` | Per-instance rebalancing + focal + logit regularization | Yes |
| `pgl` | Probability rebalancing + APAF + DB rebalancing | Yes |
| `dr` | Batch-distribution robust ranking objective | No |

There is no separate weighted-BCE toggle. CB applies one static
effective-number weight per class; DB changes weights per sample using label
co-occurrence and also adds focal/logit regularization; MFM changes both the
class multiplier and negative focal exponent; PGL further uses current-batch
confidence. Stacking another generic class weight on these would confound what
is being compared.

All eleven losses are available to both maintained variants. `pgl` is a
repaired, device-agnostic port of the equations and COCO-LT
configuration in [Kunmonkey/PGLoss](https://github.com/Kunmonkey/PGLoss); the
public reference file has syntax errors and undefined variables, so it is not
a byte-for-byte copy. `dr` follows [Kunmonkey/DR-Loss](https://github.com/Kunmonkey/DR-Loss),
with the COCO-LT protocol defaults `gamma1=5`, `gamma2=10`. MFM/HTB are
adapted from [wannature/COMIC](https://github.com/wannature/COMIC), with RLC
intentionally removed.

The configured class counts are from the seed-42 patient-disjoint 90/10 fold
(`41189` training patients and `238006` training image rows), not the full
train+validation CSV. Labels are stratified after taking their union per
patient, and every image/study for a patient stays in one partition. Training
fails fast if the resolved split no longer matches those counts.

Pseudo-label augmentation is intentionally unsupported by official-v2.
`data.datamodule_cfg.use_pseudo_label` must remain `false`; the data module
rejects it before loading any CSV because external pseudo-label rows invalidate
the fixed patient-disjoint split and audited class counts used for comparison.

## Training

Create or update the single project environment, then run the preflight check:

```bash
cd /path/to/CXR-LT
conda env create --prefix .conda --file environment.yml
.conda/bin/python scripts/prepare_backbone.py
.conda/bin/python scripts/check_environment.py --require-cuda
```

The backbone command verifies the pinned snapshot and SHA-256 from
`artifacts/backbone.json` without network access. On a new machine, run it once
with `--download`, or set `CXR_BACKBONE_CHECKPOINT` to a provisioned copy.

`requirements.in` contains direct dependencies; `requirements.txt` pins the
validated dependency closure. The Dockerfile installs the same lock. The host
still needs an NVIDIA container runtime/driver compatible with CUDA 12.8.
The Docker build context excludes datasets, checkpoints, logs, and local
environments; mount `data/`, the image root, and an output directory at
runtime instead of baking them into the image.
Launchers prefer `.conda/bin/python`, fall back to the container's `python`,
and accept an explicit interpreter through `CXR_PYTHON`.

Point `CXR_DATA_DIR` at the MIMIC-CXR-JPG root. The launcher contract is
`MODEL LOSS GPU SEED AUTO_TEST`; every exploratory invocation defaults to no
test-set access.

```bash
export CXR_DATA_DIR='/absolute/path/to/mimic-cxr-jpg-root'

# Pilot: GPU 0, seed 42, do not touch test
./run_experiment.sh basic bce 0 42 0

# Tune a loss-specific parameter (works for every loss)
./run_experiment.sh basic focal 0 42 0 \
  --model.loss_kwargs.gamma=1.5

# DR gamma override example
./run_experiment.sh comic-s dr 0 42 0 \
  --model.loss_kwargs.gamma1=5 --model.loss_kwargs.gamma2=7
```

Automatic testing is disabled by default even when calling `main.py` directly.
Enable W&B only as an optional mirror with `CXR_USE_WANDB=1`; local JSON metrics,
checkpoints, and manifests remain canonical. Each resolved experiment protocol
gets a stable configuration hash, so LR/loss/lambda overrides cannot collide:

- Matrix runs use names such as
  `sweep__basic__bce__s42__run-<id>__budget-full` and are grouped by
  matrix stage plus training-source fingerprint.
- Tuning runs use names such as
  `tune__basic__focal__s42__run-<candidate>__budget-e3` and are grouped by
  study, model, loss, seed, search-space hash, and source fingerprint.
- W&B tags retain the model, loss, seed, stage, budget, HTB mode, full
  protocol, orchestration run label, and resolved configuration hash.

```text
save/cxrlt-v2/{model}/{loss}/protocol_{tag}/trial_{config-hash}/seed_{seed}/
├── manifest.json
├── metrics.jsonl
├── summary.json
└── checkpoints/
```

`manifest.json` records the exact command, package/config/data hashes, git
commit and dirty diff hash. `summary.json` stores the best validation score.
Resume is deliberately explicit:

```bash
CXR_ALLOW_EXISTING_RUN=1 ./run_experiment.sh basic focal 0 42 0 \
  --model.loss_kwargs.gamma=1.5 \
  --ckpt_path='/exact/run/checkpoints/last.ckpt'
```

For a tmux run:

```bash
tmux new -s cxrlt
cd /path/to/CXR-LT
./run_experiment.sh basic bce 0 42 0
# detach: Ctrl-b, then d
# return later: tmux attach -t cxrlt
```

## Validation, test, and threshold tuning

Decision thresholds are tuned per class **only on validation** over the grid
`0.05, 0.10, ..., 0.95`. They are stored in the best checkpoint and reused
unchanged by test. Official fixed-threshold (`0.5`) metrics and tuned
`*_valopt` metrics are logged separately.

```bash
CKPT='save/.../epoch=....ckpt'

# Standalone validation (local JSON only by default)
./eval_checkpoint.sh basic bce "$CKPT" 0 validate

# Standalone test; uses thresholds already stored in this checkpoint
./eval_checkpoint.sh basic bce "$CKPT" 0 test

# Optional W&B mirror in a separate, checkpoint-addressed evaluation run
CXR_USE_WANDB=1 WANDB_MODE=online \
  ./eval_checkpoint.sh basic bce "$CKPT" 0 test
```

Standalone results are written atomically to
`save/evaluations/{model}/{loss}/{mode}/checkpoint_{sha256}/{mode}_metrics.json`.
Set `CXR_EVAL_OUTPUT_ROOT` to place these records on another mounted output
volume. The directory key uses the full checkpoint SHA-256, so files with the
same name cannot overwrite one another.

For a legacy checkpoint that predates stored thresholds, validate once and
save a new calibrated copy, then test that copy:

```bash
CXR_TUNED_CHECKPOINT_OUT='save/calibrated/model-valopt.ckpt' \
  ./eval_checkpoint.sh basic bce "$CKPT" 0 validate
./eval_checkpoint.sh basic bce 'save/calibrated/model-valopt.ckpt' 0 test
```

Evaluation disables ImageNet weight downloads before loading the checkpoint.
The model selector (`basic` or `comic-s`) and loss must match the
training run. Checkpoint metadata rejects a mismatched model variant, loss,
resolved loss configuration, or class order instead of silently evaluating it.
If loss values were overridden for training, pass the same
`--model.loss_kwargs.*` overrides to `eval_checkpoint.sh` after its mode.
For COMIC-S, the launcher also accepts the checkpoint-matching `lambda_m`,
`lambda_b`, and `htb_gamma` overrides. Other model, data, and trainer overrides
are rejected so partial or altered evaluations cannot overwrite an official
result. A completed result and a concurrent evaluation of the same checkpoint
are also rejected.

For an explicitly authorized post-hoc test of the seed-42 sweep, the evaluation
runner selects each completed run's `summary.json.best_checkpoint`, uses one job
per GPU, mirrors metrics to separate W&B `matrix-sweep-test` runs, and writes
durable aggregate tables. `--watch` also picks up training jobs that finish
later; it never evaluates a provisional checkpoint from an active fit.

```bash
# Inspect the resolved best checkpoints without launching anything
.conda/bin/python scripts/run_sweep_tests.py \
  --gpus 0,1,2,3 --wandb --dry-run

# Evaluate completed runs and keep watching the active sweep
.conda/bin/python scripts/run_sweep_tests.py \
  --gpus 0,1,2,3 --wandb --wandb-mode online --watch
```

The durable state, per-run logs, complete CSV, and concise Markdown table are
stored under `save/orchestration/evaluation/sweep-test/`. Re-running is
idempotent for completed checkpoint SHA-256 results; use `--retry-failed` for a
single retry of failures recorded by an earlier invocation.

Validation `*_valopt` F1 is measured on the same fold used to choose the
thresholds and is therefore optimistic; use it diagnostically. The frozen
test `*_valopt` result and threshold-free test mAP/AUROC are the reportable
comparisons.

The locked post-exploratory tail campaign selects with
`val_tail_head_constrained`: maximize validation Tail-mAP subject to the
rung-matched same-model BCE Head-mAP floor (`H_BCE(epoch)-0.01`). Overall
`val_map_macro` remains the official benchmark comparison metric, not the HPO
objective for this tail-preservation question. Logged metrics also include macro mAUROC, micro AP/AUROC,
class/overall precision-recall-F1, official F1@0.5, validation-optimal F1,
specificity, balanced accuracy, P/R@1/3/5, sample F1, exact match, Hamming
loss, Brier score, ECE, per-class metrics, and Head/Medium/Tail mAP, mAUROC,
F1, calibration, shot-average mAP, and the head-tail mAP gap. Undefined AP or
AUROC classes are excluded from their macro means and their valid counts are
logged.

## Recommended experiment order

The completed **2 models x 11 losses = 22 pairs** screen is exploratory. The
locked post-exploratory ML4H campaign is the validation-selected **2 models x 3 losses**
factorial (Basic/COMIC-S x BCE/RAL/APL):

1. Lock the environment and pass unit/preflight checks.
2. Run the one-batch smoke matrix for all 22 pairs.
3. Treat the existing seed-42 matrix, whose test results were already viewed,
   as exploratory screening only.
4. Run the blockwise finite grids with test disabled. Promotion and checkpoint
   selection in Stage A BCE blocks use only validation macro-mAP. RAL/APL
   stages maximize validation Tail-mAP subject to the rung-matched same-model
   BCE Head-mAP guardrail (`H_BCE(epoch) - 0.01`).
5. Freeze model/loss/hyperparameters, train seeds `42`, `3407`, and `9137`,
   freeze all 18 epoch-20 `last.ckpt` endpoints, and only then evaluate
   `test.csv` once per checkpoint. Stage E performs no best-epoch selection.

The matrix runner maintains a durable state file, queues one trial per GPU,
and skips completed jobs. Inspect the commands first, then remove `--dry-run`:

```bash
# 22 structural checks
.conda/bin/python scripts/run_matrix.py --stage smoke --gpus 0,1 --dry-run
.conda/bin/python scripts/run_matrix.py --stage smoke --gpus 0,1

# 22 comparable seed-42 screening runs; AUTO_TEST remains off
.conda/bin/python scripts/run_matrix.py --stage sweep --gpus 0,1 --dry-run
.conda/bin/python scripts/run_matrix.py --stage sweep --gpus 0,1

# Example: physical cards 5-8 on an eight-GPU host (CUDA indices 4-7), with W&B
CXR_USE_WANDB=1 WANDB_MODE=online \
  .conda/bin/python scripts/run_matrix.py --stage sweep --gpus 4,5,6,7
```

Hyperparameter search is deterministic and conditional on the selected loss.
Each active one- or two-parameter block is an exact finite Cartesian grid. It
uses validation `val_tail_head_constrained` and successive-halving budgets of
3, 6, 12, and 20 total epochs. Promoted candidates continue from the previous
rung's `last.ckpt`, and all rungs share the fixed 20-epoch scheduler horizon.
Early stopping is disabled so candidate budgets remain comparable:

```bash
.conda/bin/python scripts/tune.py --model basic --loss focal \
  --gpus 0,1 --dry-run
.conda/bin/python scripts/tune.py --model basic --loss focal \
  --gpus 0,1
```

The detached tail campaign runs fresh macro-mAP-selected Basic/COMIC-S BCE
Stage A studies, then the ordered backbone blocks, rung-matched 9-point RAL/APL
primary grids, matched 9-point epsilon grids, six-configuration freeze, and 18
clean final fits. Test remains closed until all 18 checkpoints are frozen:

```bash
.conda/bin/python scripts/run_ml4h26_tail_campaign.py --status
```

The common search covers LR, weight decay, and warmup; loss-specific
parameters are passed as `--model.loss_kwargs.*`. For COMIC-S, `lambda_b` is
fixed at 1 and `lambda_m` tunes the main-loss-to-HTB ratio, avoiding a
redundant overall rescaling that overlaps with LR.

Final runs require explicit pairs. Test access additionally requires the
separate `--allow-test` acknowledgement:

```bash
.conda/bin/python scripts/run_matrix.py --stage final \
  --pair basic:focal --pair comic-s:db --gpus 0,1 --dry-run

# Only after the finalists and hyperparameters are frozen:
.conda/bin/python scripts/run_matrix.py --stage final \
  --pair basic:focal --pair comic-s:db --gpus 0,1 --allow-test
```

For this campaign, select on constrained validation Tail-mAP as described
above; do not use test, overall mAP tie-breaking, or a later seed to revise the
frozen HPs. PGL and DR use local minibatch statistics: gradient
accumulation does not enlarge the batch seen by those objectives. Keep the
local batch size fixed across their comparisons and record any changed batch
protocol separately.

Historical v1 runs are evidence that the pipeline can train, but are not
officially comparable with this v2 protocol. Their hard-coded 250,000-step
cosine horizon was shorter than the observed training run, allowing an
unintended second cosine cycle. The scheduler now derives its horizon from the
actual trainer budget; official results should therefore be rerun under v2.
