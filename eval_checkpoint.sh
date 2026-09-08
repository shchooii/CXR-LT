#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
CALLER_CWD=$(pwd -P)

if (( $# < 4 )); then
    echo "Usage: $0 MODEL LOSS CHECKPOINT GPU [validate|test|development] [EXTRA_LIGHTNING_ARGS...]" >&2
    echo "MODEL: basic | comic-s" >&2
    exit 2
fi

MODEL=${1}
LOSS=${2}
CHECKPOINT=${3}
GPU=${4}
MODE=${5:-test}
if (( $# >= 5 )); then
    shift 5
else
    shift "$#"
fi
EXTRA_ARGS=("$@")
EVALUATION_BATCH_SIZE=20

if [[ -n "${CXR_PYTHON:-}" ]]; then
    PYTHON=$CXR_PYTHON
    if [[ "$PYTHON" != /* ]]; then
        PYTHON="$CALLER_CWD/$PYTHON"
    fi
elif [[ -x "$REPOSITORY_ROOT/.conda/bin/python" ]]; then
    PYTHON="$REPOSITORY_ROOT/.conda/bin/python"
elif command -v python >/dev/null 2>&1; then
    PYTHON=$(command -v python)
else
    echo "No project Python found; create .conda or set CXR_PYTHON." >&2
    exit 1
fi

MODEL_EXTRA_ARGS=()
for ARG in "${EXTRA_ARGS[@]}"; do
    case "$ARG" in
        --data.dataloader_init_args.batch_size=*)
            EVALUATION_BATCH_SIZE=${ARG#*=}
            if [[ ! "$EVALUATION_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
                echo "Evaluation batch size must be a positive integer." >&2
                exit 2
            fi
            ;;
        --model.loss_kwargs.*=*|--model.lambda_m=*|--model.lambda_b=*|--model.htb_gamma=*)
            MODEL_EXTRA_ARGS+=("$ARG")
            ;;
        *)
            echo "Unsupported evaluation argument: $ARG" >&2
            echo "Only batch size, loss, and COMIC-S objective overrides are allowed." >&2
            exit 2
            ;;
    esac
done
EXTRA_ARGS=("${MODEL_EXTRA_ARGS[@]}")

if [[ ! "$GPU" =~ ^[0-9]+$ ]]; then
    echo "Standalone metric evaluation must use one GPU to avoid sampler ambiguity: $GPU" >&2
    exit 2
fi

case "$MODEL" in
    baseline) MODEL=basic ;;
    comic_s) MODEL=comic-s ;;
esac
case "$MODEL" in
    basic|comic-s) ;;
    *) echo "Unknown model: $MODEL" >&2; exit 2 ;;
esac
if [[ "$MODEL" != "comic-s" ]]; then
    for ARG in "${EXTRA_ARGS[@]}"; do
        case "$ARG" in
            --model.lambda_m=*|--model.lambda_b=*|--model.htb_gamma=*)
                echo "COMIC-S objective override is invalid for model $MODEL: $ARG" >&2
                exit 2
                ;;
        esac
    done
fi
case "$LOSS" in
    bce|hill|focal|asl|apl|ral|mfm|cb|db|pgl|dr) ;;
    *) echo "Unknown loss: $LOSS" >&2; exit 2 ;;
esac
LIGHTNING_MODE=$MODE
DATASET_ARGS=()
case "$MODE" in
    validate|test) ;;
    development)
        LIGHTNING_MODE=test
        DEVELOPMENT_CSV="$REPOSITORY_ROOT/data/cxr-lt-2023/development.csv"
        if [[ ! -f "$DEVELOPMENT_CSV" ]]; then
            echo "Development dataframe does not exist: $DEVELOPMENT_CSV" >&2
            exit 1
        fi
        DATASET_ARGS+=(--data.datamodule_cfg.test_df_path="$DEVELOPMENT_CSV")
        ;;
    *) echo "Mode must be validate, test, or development: $MODE" >&2; exit 2 ;;
esac
if [[ ! -f "$CHECKPOINT" ]]; then
    echo "Checkpoint does not exist: $CHECKPOINT" >&2
    exit 1
fi
CHECKPOINT=$(realpath -- "$CHECKPOINT")
if [[ ! -x "$PYTHON" ]]; then
    echo "Project Python is not executable: $PYTHON" >&2
    exit 1
fi
PYTHON=$(realpath -- "$PYTHON")
if [[ -z "${CXR_DATA_DIR:-}" ]]; then
    echo "CXR_DATA_DIR must point to the MIMIC-CXR-JPG root." >&2
    exit 1
fi
if [[ "$CXR_DATA_DIR" != /* ]]; then
    CXR_DATA_DIR="$CALLER_CWD/$CXR_DATA_DIR"
fi
if [[ ! -d "$CXR_DATA_DIR" ]]; then
    echo "CXR_DATA_DIR must point to the MIMIC-CXR-JPG root: $CXR_DATA_DIR" >&2
    exit 1
fi
CXR_DATA_DIR=$(realpath -- "$CXR_DATA_DIR")
if [[ -n "${CXR_TUNED_CHECKPOINT_OUT:-}" && "$CXR_TUNED_CHECKPOINT_OUT" != /* ]]; then
    CXR_TUNED_CHECKPOINT_OUT="$CALLER_CWD/$CXR_TUNED_CHECKPOINT_OUT"
    export CXR_TUNED_CHECKPOINT_OUT
fi

EVALUATION_ROOT=${CXR_EVAL_OUTPUT_ROOT:-"$REPOSITORY_ROOT/save/evaluations"}
if [[ "$EVALUATION_ROOT" != /* ]]; then
    EVALUATION_ROOT="$CALLER_CWD/$EVALUATION_ROOT"
fi
CHECKPOINT_SHA256=$(sha256sum -- "$CHECKPOINT")
CHECKPOINT_SHA256=${CHECKPOINT_SHA256%% *}
EVALUATION_DIR="$EVALUATION_ROOT/$MODEL/$LOSS/$MODE/checkpoint_$CHECKPOINT_SHA256/batch_$EVALUATION_BATCH_SIZE"

LOGGER_ARGS=(--trainer.logger=false)
if [[ "${CXR_USE_WANDB:-0}" == "1" ]]; then
    if [[ -n "${CXR_WANDB_CHECKPOINT_SHA256:-}" && \
          "$CXR_WANDB_CHECKPOINT_SHA256" != "$CHECKPOINT_SHA256" ]]; then
        echo "CXR_WANDB_CHECKPOINT_SHA256 does not match the checkpoint: $CXR_WANDB_CHECKPOINT_SHA256" >&2
        exit 2
    fi
    WANDB_PROJECT_LABEL=${CXR_WANDB_PROJECT:-${WANDB_PROJECT:-CXR-LT}}
    WANDB_STAGE_LABEL=${CXR_WANDB_STAGE:-evaluation}
    WANDB_GROUP_LABEL=${CXR_WANDB_GROUP:-cxrlt-v2__evaluation__${MODEL}__${LOSS}}
    WANDB_RUN_LABEL=${CXR_WANDB_RUN_LABEL:-${CHECKPOINT_SHA256:0:12}}
    WANDB_JOB_TYPE_LABEL=${CXR_WANDB_JOB_TYPE:-evaluation-${MODE}}
    WANDB_TRAINING_RUN_LABEL=${CXR_WANDB_TRAINING_RUN:-}
    for METADATA in \
        "$WANDB_PROJECT_LABEL" "$WANDB_STAGE_LABEL" "$WANDB_GROUP_LABEL" \
        "$WANDB_RUN_LABEL" "$WANDB_JOB_TYPE_LABEL"; do
        if [[ -z "$METADATA" || ! "$METADATA" =~ ^[a-zA-Z0-9._-]+$ ]]; then
            echo "W&B metadata may contain only letters, numbers, '.', '_', and '-': $METADATA" >&2
            exit 2
        fi
    done
    if [[ -n "$WANDB_TRAINING_RUN_LABEL" && \
          ! "$WANDB_TRAINING_RUN_LABEL" =~ ^[a-zA-Z0-9._-]+$ ]]; then
        echo "W&B metadata may contain only letters, numbers, '.', '_', and '-': $WANDB_TRAINING_RUN_LABEL" >&2
        exit 2
    fi

    DEFAULT_WANDB_NAME="${WANDB_STAGE_LABEL}__${MODEL}__${LOSS}__${MODE}__checkpoint-${CHECKPOINT_SHA256:0:12}"
    DEFAULT_WANDB_GROUP=$WANDB_GROUP_LABEL
    DEFAULT_WANDB_JOB_TYPE=$WANDB_JOB_TYPE_LABEL
    DEFAULT_WANDB_TAGS="cxr-lt,v2,stage-${WANDB_STAGE_LABEL},mode-${MODE},model-${MODEL},loss-${LOSS},checkpoint-${CHECKPOINT_SHA256:0:12},run-${WANDB_RUN_LABEL}"
    if [[ -n "$WANDB_TRAINING_RUN_LABEL" ]]; then
        DEFAULT_WANDB_TAGS+=",training-run-${WANDB_TRAINING_RUN_LABEL}"
    fi

    # Evaluation gets its own deterministic W&B identity.  This avoids
    # appending test metrics to a completed training run while allowing a
    # failed evaluation to resume the same remote run on an explicit retry.
    export WANDB_RUN_ID="evaluation-${MODE}-${MODEL}-${LOSS}-${CHECKPOINT_SHA256}-b${EVALUATION_BATCH_SIZE}"
    export WANDB_NAME="${WANDB_NAME:-$DEFAULT_WANDB_NAME}"
    export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$DEFAULT_WANDB_GROUP}"
    export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-$DEFAULT_WANDB_JOB_TYPE}"
    export WANDB_TAGS="${WANDB_TAGS:-$DEFAULT_WANDB_TAGS}"
    IFS=',' read -r -a WANDB_TAG_VALUES <<< "$WANDB_TAGS"
    for TAG in "${WANDB_TAG_VALUES[@]}"; do
        if (( ${#TAG} < 1 || ${#TAG} > 64 )); then
            echo "W&B tags must contain between 1 and 64 characters: $TAG" >&2
            exit 2
        fi
    done
    LOGGER_ARGS=(
        --trainer.logger.class_path=lightning.pytorch.loggers.wandb.WandbLogger
        --trainer.logger.init_args.project="$WANDB_PROJECT_LABEL"
    )
fi

cd -- "$REPOSITORY_ROOT"

export CUDA_VISIBLE_DEVICES="$GPU"
export CXR_AUTO_TEST=0
export CXR_DISABLE_PRETRAINED=1
export CXR_DATA_DIR
export CXR_EVALUATION_SPLIT="$MODE"
export CXR_EVALUATION_BATCH_SIZE="$EVALUATION_BATCH_SIZE"

# Evaluation is GPU-only and relies on BF16. Fail before creating output state
# when the pinned runtime, CUDA build, device, or native BF16 support is absent.
"$PYTHON" "$REPOSITORY_ROOT/scripts/check_environment.py" --require-cuda
mkdir -p -- "$EVALUATION_DIR"
EVALUATION_DIR=$(realpath -- "$EVALUATION_DIR")
if ! command -v flock >/dev/null 2>&1; then
    echo "The evaluation launcher requires 'flock' (util-linux)." >&2
    exit 1
fi
exec 9>"$EVALUATION_DIR/.eval.lock"
if ! flock -n 9; then
    echo "Another process is evaluating this exact checkpoint/config: $EVALUATION_DIR" >&2
    exit 2
fi
METRICS_PATH="$EVALUATION_DIR/${LIGHTNING_MODE}_metrics.json"
if [[ -f "$METRICS_PATH" ]]; then
    echo "Evaluation is already completed: $METRICS_PATH" >&2
    exit 2
fi

echo "[EVAL] model=$MODEL loss=$LOSS split=$MODE lightning_mode=$LIGHTNING_MODE checkpoint=$CHECKPOINT"
echo "[OUTPUT] $EVALUATION_DIR"
if [[ "${CXR_USE_WANDB:-0}" == "1" ]]; then
    echo "[WANDB] project=$WANDB_PROJECT_LABEL name=$WANDB_NAME"
fi

exec "$PYTHON" "$REPOSITORY_ROOT/scripts/evaluation_entrypoint.py" "$MODEL" "$LIGHTNING_MODE" \
    --config="$REPOSITORY_ROOT/config.yaml" \
    --model.loss_type="$LOSS" \
    --data.datamodule_cfg.data_dir="$CXR_DATA_DIR" \
    --ckpt_path="$CHECKPOINT" \
    --trainer.default_root_dir="$EVALUATION_DIR" \
    "${LOGGER_ARGS[@]}" \
    --trainer.callbacks=[] \
    --trainer.enable_checkpointing=false \
    --trainer.accelerator=gpu \
    --trainer.devices=1 \
    --trainer.strategy=auto \
    --trainer.num_nodes=1 \
    --trainer.precision=bf16-mixed \
    --data.dataloader_init_args.batch_size="$EVALUATION_BATCH_SIZE" \
    "${DATASET_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
