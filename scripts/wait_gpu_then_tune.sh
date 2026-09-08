#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
    echo "Usage: $0 GPU CONFIG MODEL LOSS STATE" >&2
    exit 2
fi

GPU=$1
CONFIG=$2
MODEL=$3
LOSS=$4
STATE=$5
if [[ ! "$GPU" =~ ^[4-7]$ ]]; then
    echo "GPU must be one of 4, 5, 6, or 7: $GPU" >&2
    exit 2
fi

REPOSITORY_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$REPOSITORY_ROOT"

if [[ -z "${CXR_DATA_DIR:-}" || ! -d "$CXR_DATA_DIR" ]]; then
    echo "CXR_DATA_DIR must be an existing MIMIC-CXR-JPG root" >&2
    exit 2
fi
if [[ ! -f "$CONFIG" ]]; then
    echo "Tuning config does not exist: $CONFIG" >&2
    exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is required" >&2
    exit 1
fi

POLL_SECONDS=${CXR_TUNE_GPU_POLL_SECONDS:-30}
READY_MEMORY_MIB=${CXR_TUNE_GPU_READY_MEMORY_MIB:-1024}
if [[ ! "$POLL_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "CXR_TUNE_GPU_POLL_SECONDS must be a positive integer" >&2
    exit 2
fi
if [[ ! "$READY_MEMORY_MIB" =~ ^[1-9][0-9]*$ ]]; then
    echo "CXR_TUNE_GPU_READY_MEMORY_MIB must be a positive integer" >&2
    exit 2
fi

echo "[WAIT] GPU $GPU must have no compute PID and use < ${READY_MEMORY_MIB} MiB"
while true; do
    COMPUTE_PIDS=$(nvidia-smi -i "$GPU" \
        --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)
    MEMORY_USED=$(nvidia-smi -i "$GPU" \
        --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true)
    COMPACT_PIDS=${COMPUTE_PIDS//[[:space:]]/}
    COMPACT_MEMORY=${MEMORY_USED//[[:space:]]/}
    if [[ -z "$COMPACT_PIDS" && "$COMPACT_MEMORY" =~ ^[0-9]+$ ]] \
        && (( COMPACT_MEMORY < READY_MEMORY_MIB )); then
        break
    fi
    sleep "$POLL_SECONDS"
done

echo "[READY] GPU $GPU; starting $MODEL+$LOSS tuning"
exec .conda/bin/python scripts/tune.py \
    --config "$CONFIG" \
    --model "$MODEL" \
    --loss "$LOSS" \
    --gpus "$GPU" \
    --state "$STATE"
