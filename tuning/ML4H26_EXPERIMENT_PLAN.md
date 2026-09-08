# ML4H 2026 Findings experiment lock (v2)

Protocol locked on 2026-08-19 (Asia/Seoul). The deadline for completing all
training and testing is 2026-09-03 23:59:59 KST.

## Scope and claim

Question: can RAL or APL improve Tail-mAP while preserving Head-mAP, and does
the same loss satisfy both criteria on Basic and COMIC-S?

The earlier 2 x 11 seed-42 screen is exploratory because its test results were
already inspected. This protocol is therefore a **locked post-exploratory
evaluation**, not a fully confirmatory experiment. No claim will imply that
the earlier test exposure was erased.

RAL and APL are carried forward because they were the two strongest variants
on the locked validation Tail-mAP screen (RAL 0.16463, APL 0.15932; BCE
0.15848, MFM 0.14416). MFM is excluded on that validation criterion, while the
paper will explicitly disclose that its exploratory test result had also been
seen before this lock.

## Test firewall

1. Every HPO and final fit uses `AUTO_TEST=0`.
2. HPO promotion, checkpoint selection, and every configuration decision use
   validation data only. Test metrics never enter a tuner or campaign state.
3. No intermediate HPO winner is evaluated on test.
4. Hyperparameters for the exact `2 backbones x 3 losses` factorial are frozen
   after seed-42 HPO. The same HPs are then used for clean 20-epoch fits at
   seeds `42`, `3407`, and `9137`; there is no retuning by seed.
5. Test evaluation remains disabled until all 18 final checkpoints have been
   frozen. Each checkpoint is evaluated on `test.csv` exactly once, and no
   resulting test metric can alter selection or configuration.

## Stage A — shared backbone/BCE tuning

- All Stage-A BCE blocks use validation overall class-macro mAP
  (`val_map_macro`) as the sole selection criterion. No Tail/Head constrained
  scalar is used to tune BCE itself, and each later block starts from the
  frozen validation winner of the preceding block.
- Basic: `learning rate x weight decay (9) -> warmup (3) -> freeze`.
- COMIC-S: `lambda_m x HTB gamma (9) -> learning rate x weight decay (9)
  -> warmup (3) -> freeze`. `lambda_b=1` remains fixed.
- Earlier constrained-tail BCE and COMIC-S+RAL/APL v1 studies are pilots only
  and cannot enter the final v2 winner set. Stage A is restarted in a distinct
  state namespace with the macro-mAP criterion above.

For each frozen seed-42 BCE configuration, freeze the endpoint Head-mAP from the
same continued trajectory at 3, 6, 12, and 20 epochs:

`H_BCE(3), H_BCE(6), H_BCE(12), H_BCE(20)`.

Every reference is bound to the BCE tuning state, `metrics.jsonl`, manifest,
epoch, model, seed, and SHA-256 hashes.

## Stage B — equal primary loss search

For each frozen backbone:

- RAL: `lamb in {1,1.5,2} x gamma_neg in {2,4,6}` = 9 candidates.
- APL: `gamma_neg in {2,4,6} x gamma_pos in {0,.5,1}` = 9 candidates.

At rung `e in {3,6,12,20}`, maximize `Tail-mAP(e)` subject to
`Head-mAP(e) >= H_BCE(e) - 0.01`. Thus a 3-epoch loss candidate is never
compared with a 20-epoch BCE reference. If no candidate is feasible, carry the
smallest-violation candidate only as a diagnostic; BCE remains the accepted
fallback for the preservation claim.

## Stage C — equal epsilon search

For every backbone x loss Stage-B winner, use the same 9-point Cartesian grid:

`epsilon_pos in {.5,1,2} x epsilon_pos_pow in {-3,-2.5,-2}`.

The defensible budget description is **shared backbone tuning with equal
incremental loss-search budgets**. RAL and APL each receive a matched 9-point
primary grid and matched 9-point epsilon grid; the protocol does not claim
identical total HPO budget for BCE and loss variants. With continuation, each
9-point grid costs
`9*3 + 3*(6-3) + 1*(12-6) + 1*(20-12) = 50 GPU-epochs`, versus 77 GPU-epochs
for fresh restarts.

## Stage D–F — freeze, seeds, and test

- Stage D freezes the exact six HP configurations: `{Basic, COMIC-S} x
  {BCE, RAL, APL}`.
- Stage E runs clean 20-epoch fits for all six at seeds 42, 3407, and 9137.
  The evaluation checkpoint is the epoch-20 endpoint (`last.ckpt`) for every
  backbone, loss, and seed. There is no validation-best-epoch selection in
  Stage E.
- Stage F globally freezes all 18 checkpoints before opening test once per
  checkpoint.

Only physical GPUs 4–7 are used. Training is 1024 px, BF16, physical batch 20,
accumulation 1, and a fixed 238,020-step 20-epoch scheduler horizon. HPO rungs
continue from `last.ckpt`; promotion scores are the validation metrics at the
exact rung endpoints rather than the best earlier epoch, and early stopping is
disabled.

## Endpoints and reporting

Selection is the scalar `val_tail_head_constrained`, implementing Tail-mAP
under the rung-matched Head-mAP floor. The primary test comparisons are paired
against same-backbone BCE for each loss:

- `DeltaTail = Tail_loss - Tail_BCE`
- `DeltaHead = Head_loss - Head_BCE`

A loss succeeds within a backbone only when both
`lower95(DeltaTail) > 0` and `lower95(DeltaHead) > -0.01`. It "persists across
backbones" only if that dual criterion succeeds independently on both Basic
and COMIC-S. The model-by-loss difference-in-differences and its 95% CI are a
secondary effect-modification analysis, never a success condition.

Official/precedent-aligned reporting includes overall class-macro mAP,
Head/Medium/Tail mAP, shot-average mAP `(Head+Medium+Tail)/3`, mAUROC,
macro/micro F1 at 0.5, validation-locked-threshold F1, precision/recall,
ECE, Brier, and per-class metrics. Selection does not use thresholded or
calibration metrics.

Uncertainty uses 1,000 paired subject-cluster bootstrap replicates (seed
260903) plus three-seed mean and sample SD. In each replicate, the identical
resampled patient clusters are applied to all 18 runs. Loss-minus-BCE metric
differences are computed within each seed and then averaged across the three
seeds; the primary 95% CI is the 2.5th--97.5th percentile interval of those
1,000 three-seed mean paired differences. This is not a prediction ensemble.
Interaction CIs use the same resamples and aggregation order. The class set is fixed: if any
predeclared class has zero positive patients in a bootstrap replicate, the
corresponding aggregate mAP replicate is undefined rather than silently
dropping that class. The affected/invalid replicate count and fraction are
reported, and inference requires at least 90% finite paired replicates.

Before training was relaunched, a label-only preflight used `test.csv`
`subject_id` and labels, but no predictions, to execute the exact 1,000 planned
draws. It found 13,075 patients, a minimum of 75 positive patients per class,
and a finite fraction of 1.000 for overall, Head, Medium, and Tail mAP. The
rule above is therefore locked unchanged before any v2 test inference.

The Head margin is an absolute 0.01 mAP preservation guardrail, not a formal
clinical non-inferiority margin. Sensitivity margins 0, 0.005, and 0.01 remain
predeclared; they are not relaxed after test inspection.
