#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

REPOSITORY_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$REPOSITORY_ROOT"

if (( $# < 3 )); then
    echo "Usage: $0 MODEL LOSS GPU [SEED=42] [AUTO_TEST=0] [EXTRA_LIGHTNING_ARGS...]" >&2
    echo "MODEL: basic | comic-s" >&2
    echo "LOSS:  bce | hill | focal | asl | apl | ral | mfm | cb | db | pgl | dr" >&2
    exit 2
fi

MODEL=${1}
LOSS=${2}
GPU=${3}
SEED=${4:-42}
AUTO_TEST=${5:-0}
if (( $# >= 5 )); then
    shift 5
else
    shift "$#"
fi
EXTRA_ARGS=("$@")
if [[ -n "${CXR_PYTHON:-}" ]]; then
    PYTHON=$CXR_PYTHON
elif [[ -x .conda/bin/python ]]; then
    PYTHON=.conda/bin/python
elif command -v python >/dev/null 2>&1; then
    PYTHON=$(command -v python)
else
    echo "No project Python found; create .conda or set CXR_PYTHON." >&2
    exit 1
fi

case "$MODEL" in
    baseline) MODEL=basic ;;
    comic_s) MODEL=comic-s ;;
esac
case "$MODEL" in
    basic|comic-s) ;;
    *) echo "Unknown model: $MODEL" >&2; exit 2 ;;
esac
case "$LOSS" in
    bce|hill|focal|asl|apl|ral|mfm|cb|db|pgl|dr) ;;
    *) echo "Unknown loss: $LOSS" >&2; exit 2 ;;
esac
if [[ "$AUTO_TEST" != "0" && "$AUTO_TEST" != "1" ]]; then
    echo "AUTO_TEST must be 0 or 1: $AUTO_TEST" >&2
    exit 2
fi
if [[ ! "$GPU" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "GPU must be a numeric CUDA device or comma-separated list: $GPU" >&2
    exit 2
fi
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
    echo "SEED must be a non-negative integer: $SEED" >&2
    exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
    echo "Project Python is not executable: $PYTHON" >&2
    exit 1
fi
if [[ -z "${CXR_DATA_DIR:-}" ]]; then
    echo "CXR_DATA_DIR must point to the MIMIC-CXR-JPG root." >&2
    exit 1
fi
if [[ ! -d "$CXR_DATA_DIR" ]]; then
    echo "CXR_DATA_DIR is not a directory: $CXR_DATA_DIR" >&2
    exit 1
fi

# Never let timm resolve a mutable remote `main` revision during a run.
BACKBONE_CHECKPOINT=$("$PYTHON" scripts/prepare_backbone.py)
export CXR_BACKBONE_CHECKPOINT="$BACKBONE_CHECKPOINT"

PROTOCOL_TAG=${CXR_PROTOCOL_TAG:-official-v2}
if [[ ! "$PROTOCOL_TAG" =~ ^[a-zA-Z0-9._-]+$ ]]; then
    echo "CXR_PROTOCOL_TAG may contain only letters, numbers, '.', '_', and '-': $PROTOCOL_TAG" >&2
    exit 2
fi

for ARG in "${EXTRA_ARGS[@]}"; do
    case "$ARG" in
        --config|--config=*|\
        --model.loss_type|--model.loss_type=*|\
        --model.classes|--model.classes=*|\
        --model.loss_init_args.class_instance_nums|--model.loss_init_args.class_instance_nums=*|\
        --model.loss_init_args.total_instance_num|--model.loss_init_args.total_instance_num=*|\
        --seed_everything|--seed_everything=*|\
        --trainer.default_root_dir|--trainer.default_root_dir=*|\
        --trainer.logger|--trainer.logger=*|\
        --trainer.logger.class_path|--trainer.logger.class_path=*|\
        --trainer.logger.init_args.project|--trainer.logger.init_args.project=*|\
        --data.datamodule_cfg.data_dir|--data.datamodule_cfg.data_dir=*|\
        --data.datamodule_cfg.classes|--data.datamodule_cfg.classes=*|\
        --data.datamodule_cfg.split_group|--data.datamodule_cfg.split_group=*|\
        --data.datamodule_cfg.seed|--data.datamodule_cfg.seed=*|\
        --data.datamodule_cfg.val_split|--data.datamodule_cfg.val_split=*)
            echo "Do not override launcher-owned argument: $ARG" >&2
            exit 2
            ;;
    esac
done

TRIAL_ID=$("$PYTHON" scripts/run_manifest.py identity \
    --model "$MODEL" --loss "$LOSS" --protocol "$PROTOCOL_TAG" \
    --config config.yaml --requirements requirements.txt -- "${EXTRA_ARGS[@]}")
HTB=off
if [[ "$MODEL" == "comic-s" ]]; then
    HTB=mfm
fi

# Queue runners provide compact W&B labels while the protocol/config hashes
# remain available as tags and in the canonical local manifest. Direct runs
# fall back to a deterministic manual grouping.
WANDB_STAGE_LABEL=${CXR_WANDB_STAGE:-manual}
WANDB_GROUP_LABEL=${CXR_WANDB_GROUP:-cxrlt-v2__manual__${MODEL}__${LOSS}}
WANDB_RUN_LABEL=${CXR_WANDB_RUN_LABEL:-$TRIAL_ID}
WANDB_BUDGET_LABEL=${CXR_WANDB_BUDGET:-config}
WANDB_JOB_TYPE_LABEL=${CXR_WANDB_JOB_TYPE:-manual}
for METADATA in \
    "$WANDB_STAGE_LABEL" "$WANDB_GROUP_LABEL" "$WANDB_RUN_LABEL" \
    "$WANDB_BUDGET_LABEL" "$WANDB_JOB_TYPE_LABEL"; do
    if [[ -z "$METADATA" || ! "$METADATA" =~ ^[a-zA-Z0-9._-]+$ ]]; then
        echo "W&B metadata may contain only letters, numbers, '.', '_', and '-': $METADATA" >&2
        exit 2
    fi
done
RUN_NAME="${WANDB_STAGE_LABEL}__${MODEL}__${LOSS}__s${SEED}__run-${WANDB_RUN_LABEL}__budget-${WANDB_BUDGET_LABEL}"
RUN_DIR="save/cxrlt-v2/${MODEL}/${LOSS}/protocol_${PROTOCOL_TAG}/trial_${TRIAL_ID}/seed_${SEED}"

# Keep direct launcher invocations as safe as the queue runners. `flock` is
# released automatically on normal exit, error, or process termination.
mkdir -p "$RUN_DIR"
if ! command -v flock >/dev/null 2>&1; then
    echo "The project launcher requires 'flock' (util-linux)." >&2
    exit 1
fi
exec 9>"$RUN_DIR/.run.lock"
if ! flock -n 9; then
    echo "Another process is already using this exact run directory: $RUN_DIR" >&2
    exit 2
fi

# A queue worker must never inherit a process-global W&B identity from its
# parent: parallel jobs would otherwise write to the same remote run.  The
# local trial identity includes the protocol, config, sources, and CLI args;
# adding model/loss/seed gives every training run a stable, restart-safe ID.
# Keep these settings scoped to W&B-enabled runs so logger-free jobs do not
# create W&B state or unexpectedly rewrite the caller's environment.
if [[ "${CXR_USE_WANDB:-0}" == "1" ]]; then
    export WANDB_RUN_ID="training-${MODEL}-${LOSS}-s${SEED}-${TRIAL_ID}"
    export WANDB_RESUME=allow
    export WANDB_DIR="$REPOSITORY_ROOT/$RUN_DIR/wandb"
    mkdir -p "$WANDB_DIR"
fi

export CUDA_VISIBLE_DEVICES="$GPU"
export CXR_AUTO_TEST="$AUTO_TEST"
export CXR_DISABLE_PRETRAINED=0
export WANDB_NAME="$RUN_NAME"
export WANDB_RUN_GROUP="$WANDB_GROUP_LABEL"
export WANDB_JOB_TYPE="$WANDB_JOB_TYPE_LABEL"
WANDB_PROTOCOL_TAG="protocol-${PROTOCOL_TAG}"
if (( ${#WANDB_PROTOCOL_TAG} > 64 )); then
    # W&B rejects any individual tag longer than 64 characters. Keep a readable
    # prefix plus a collision-resistant digest; the full protocol remains in
    # the local manifest, run directory, and tuning state.
    PROTOCOL_SHA256=$(printf '%s' "$PROTOCOL_TAG" | sha256sum)
    PROTOCOL_SHA256=${PROTOCOL_SHA256%% *}
    WANDB_PROTOCOL_TAG="protocol-${PROTOCOL_TAG:0:35}-sha-${PROTOCOL_SHA256:0:12}"
fi
export WANDB_TAGS="cxr-lt,v2,stage-${WANDB_STAGE_LABEL},model-${MODEL},loss-${LOSS},seed-${SEED},run-${WANDB_RUN_LABEL},budget-${WANDB_BUDGET_LABEL},htb-${HTB},${WANDB_PROTOCOL_TAG},config-${TRIAL_ID}"

echo "[RUN] $RUN_NAME"
echo "[SAVE] $RUN_DIR/checkpoints"
echo "[GPU] $CUDA_VISIBLE_DEVICES  [AUTO_TEST] $CXR_AUTO_TEST"
if [[ "$LOSS" == "pgl" || "$LOSS" == "dr" ]]; then
    echo "[WARNING] $LOSS uses local-batch statistics; accumulation does not enlarge its loss batch." >&2
fi

HAS_RESUME_ARG=0
for ARG in "${EXTRA_ARGS[@]}"; do
    case "$ARG" in
        --ckpt_path|--ckpt_path=*) HAS_RESUME_ARG=1 ;;
    esac
done
if [[ -d "$RUN_DIR/checkpoints" ]]; then
    EXISTING_CHECKPOINTS=("$RUN_DIR"/checkpoints/*.ckpt)
    if (( ${#EXISTING_CHECKPOINTS[@]} > 0 )); then
        if [[ "${CXR_ALLOW_EXISTING_RUN:-0}" != "1" || "$HAS_RESUME_ARG" != "1" ]]; then
            echo "Checkpoint(s) already exist in $RUN_DIR/checkpoints." >&2
            echo "Resume requires CXR_ALLOW_EXISTING_RUN=1 and an explicit --ckpt_path." >&2
            exit 2
        fi
    fi
fi

if [[ -f "$RUN_DIR/manifest.json" && "$HAS_RESUME_ARG" != "1" ]]; then
    EXISTING_STATUS=$("$PYTHON" -c \
        'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("status", "unknown"))' \
        "$RUN_DIR/manifest.json")
    if [[ "$EXISTING_STATUS" == "completed" ]]; then
        echo "Run is already marked completed: $RUN_DIR" >&2
        exit 2
    fi
fi

if [[ "${CXR_SKIP_PREFLIGHT:-0}" != "1" ]]; then
    "$PYTHON" scripts/check_environment.py --require-cuda
fi

COMMAND=(
    "$PYTHON" main.py "$MODEL" fit
    --config config.yaml
    --seed_everything="$SEED"
    --model.loss_type="$LOSS"
    --data.datamodule_cfg.data_dir="$CXR_DATA_DIR"
    --trainer.default_root_dir="$RUN_DIR"
    "${EXTRA_ARGS[@]}"
)
if [[ "${CXR_USE_WANDB:-0}" == "1" ]]; then
    COMMAND+=(
        --trainer.logger.class_path=lightning.pytorch.loggers.wandb.WandbLogger
        --trainer.logger.init_args.project=CXR-LT
    )
else
    COMMAND+=(--trainer.logger=false)
fi
"$PYTHON" scripts/run_manifest.py start \
    --model "$MODEL" --loss "$LOSS" --protocol "$PROTOCOL_TAG" \
    --config config.yaml --requirements requirements.txt \
    --run-dir "$RUN_DIR" --trial-id "$TRIAL_ID" --seed "$SEED" \
    --auto-test "$AUTO_TEST" --gpu "$GPU" --data-dir "$CXR_DATA_DIR" \
    -- "${EXTRA_ARGS[@]}"

set +e
"${COMMAND[@]}"
EXIT_CODE=$?
set -e
"$PYTHON" scripts/run_manifest.py finish \
    --run-dir "$RUN_DIR" --exit-code "$EXIT_CODE"
exit "$EXIT_CODE"
