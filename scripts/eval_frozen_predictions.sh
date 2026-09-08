#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
CALLER_CWD=$(pwd -P)

if [[ -n "${CXR_PYTHON:-}" ]]; then
    PYTHON=$CXR_PYTHON
    if [[ "$PYTHON" != /* ]]; then
        PYTHON="$CALLER_CWD/$PYTHON"
    fi
elif [[ -x "$REPOSITORY_ROOT/.conda/bin/python" ]]; then
    PYTHON="$REPOSITORY_ROOT/.conda/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON=$(command -v python3)
else
    echo "No project Python found; create .conda or set CXR_PYTHON." >&2
    exit 1
fi

exec "$PYTHON" "$REPOSITORY_ROOT/scripts/eval_frozen_predictions.py" "$@"
