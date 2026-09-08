"""Durable opt-out for superseded overnight evaluation queues only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISABLED_MARKER = ROOT / 'save/orchestration/evaluations/legacy_overnight_disabled.json'
LEGACY_STATE_DIRS = frozenset(
    ROOT / 'save/orchestration/evaluations' / name for name in (
        'all-loss-grid-v7-completed8-remaining4',
        'all-loss-grid-v7-completed8-remaining4-development',
        'all-loss-grid-v7-development',
    )
)


def legacy_evaluation_disabled(state_dir=None):
    if not DISABLED_MARKER.is_file():
        return False
    return state_dir is None or Path(state_dir).resolve() in LEGACY_STATE_DIRS
