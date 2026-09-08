"""Standalone evaluation-only group override; training source stays unchanged.

Invoked only by eval_checkpoint.sh. Completed legacy artifacts are not rewritten.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cxr_group_profiles import CHEXFUSION_8_10_8, OVERVIEW_9_11_6, PROFILE

LEGACY = 'legacy_8_10_8'


def resolve_profile(mode, split, requested=None):
    if mode not in {'test', 'validate'}:
        raise ValueError('Evaluation entrypoint cannot launch training')
    if mode == 'validate':
        if split != 'validate':
            raise ValueError('Validation mode requires the validation split')
        return LEGACY, CHEXFUSION_8_10_8
    if split not in {'development', 'test'}:
        raise ValueError('Test mode requires development or test split')
    name = requested or PROFILE
    groups = {PROFILE: OVERVIEW_9_11_6, LEGACY: CHEXFUSION_8_10_8}
    if name not in groups:
        raise ValueError(f'Unknown evaluation group profile: {name}')
    return name, groups[name]


@contextmanager
def evaluation_context(entry, base, mode, split, requested=None):
    """Change only this short-lived standalone test process, restoring on exit."""
    name, groups = resolve_profile(mode, split, requested)
    if mode == 'validate':
        yield
        return
    original_groups = base.SHOT_GROUPS
    original_writer = entry.write_evaluation_metrics
    metadata = {
        'evaluation_group_profile': name,
        'evaluation_shot_groups': {k: list(v) for k, v in groups.items()},
        'evaluation_group_sizes': {k: len(v) for k, v in groups.items()},
        'evaluation_group_scope': 'standalone_development_or_test_only',
        'threshold_selection_changed': False,
        'policies_computed': ['fixed_0p5', 'checkpoint_per_label'],
    }

    def write_with_profile(trainer, command, **kwargs):
        path = original_writer(trainer, command, **kwargs)
        if path is not None:
            from callbacks.metrics_json_callback import _atomic_json
            payload = json.loads(Path(path).read_text())
            if payload['evaluation_split'] != split:
                raise ValueError('Evaluation output split differs from group contract')
            payload.update(metadata)
            _atomic_json(path, payload)
            logger = getattr(trainer, 'logger', None)
            if logger:
                logger.log_hyperparams(metadata)
        return path

    base.SHOT_GROUPS = {k: list(v) for k, v in groups.items()}
    entry.write_evaluation_metrics = write_with_profile
    print(f'[EVAL-GROUPS] {name}: ' + json.dumps(metadata['evaluation_group_sizes']), flush=True)
    try:
        yield
    finally:
        base.SHOT_GROUPS = original_groups
        entry.write_evaluation_metrics = original_writer


def main():
    if len(sys.argv) < 3:
        raise ValueError('Expected MODEL test|validate followed by Lightning options')
    mode = sys.argv[2]
    split = os.environ.get('CXR_EVALUATION_SPLIT', mode)
    requested = os.environ.get('CXR_EVALUATION_GROUP_PROFILE')
    resolve_profile(mode, split, requested)  # Reject fit before importing model code.
    import main as entry
    import model.cxr_base as base
    with evaluation_context(entry, base, mode, split, requested):
        entry.cli_main()


if __name__ == '__main__':
    main()
