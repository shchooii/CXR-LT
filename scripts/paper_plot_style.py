"""Shared visual vocabulary for the ML4H paper, including appendix figures.

Do not assign automatic categorical colors to losses or findings. Use position,
labels, markers and facets; reserve the palette for the declared semantic role.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK = '#202020'
GRAY = '#666666'
BLUE = '#0072B2'
NAVY = BLUE  # Backward-compatible alias; one blue throughout the paper.
ORANGE = '#D55E00'
STYLE_VERSION = '20260906_blue_vermilion_v2'
GRID = '#E5E5E5'
WHITE = '#FFFFFF'
LOSS_ORDER = ('bce', 'focal', 'hill', 'asl', 'apl', 'ral', 'cb', 'db', 'mfm', 'pgl', 'dr')
LOSS_LABELS = {loss: {'focal': 'Focal', 'hill': 'Hill'}.get(loss, loss.upper()) for loss in LOSS_ORDER}


def order_presentation_rows(frame, loss_key='loss'):
    """Stable loss-key sorting only; never permute a class/score/threshold array."""
    unknown = set(frame[loss_key].str.lower()) - set(LOSS_ORDER)
    if unknown:
        raise ValueError(f'Unknown loss keys: {sorted(unknown)}')
    rank = {loss: i for i, loss in enumerate(LOSS_ORDER)}
    # Preserve each existing context and the source row order within each loss.
    contexts = [c for c in ['split', 'policy', 'stage', 'target_recall', 'comparison'] if c in frame]
    if not contexts:
        return frame.iloc[frame[loss_key].str.lower().map(rank).to_numpy().argsort(kind='stable')].copy()
    import pandas as pd
    return pd.concat([q.iloc[q[loss_key].str.lower().map(rank).to_numpy().argsort(kind='stable')]
                      for _, q in frame.groupby(contexts, sort=False, dropna=False)], ignore_index=True)
GROUP_STYLES = {
    'all': (INK, '-', 'o'),
    'head': (INK, '--', 's'),
    'medium': (GRAY, ':', '^'),
    'tail': (NAVY, '-.', 'D'),
}
# color, marker, filled; macro objectives use open markers throughout the paper.
POLICY_STYLES = {
    'fixed_0p5': (GRAY, 'X', True),
    'global_micro': (ORANGE, 'o', True),
    'global_macro': (ORANGE, 'o', False),
    'group_micro': (NAVY, '^', True),
    'group_macro': (NAVY, '^', False),
    'per_class': (INK, 'D', True),
}
# Reserved for qualitative and embedding figures; correctness is not a GT label.
LABEL_STYLES = {'positive': (BLUE, 'o', True), 'negative': (ORANGE, 'o', False)}
OUTCOME_STYLES = {'TP': (NAVY, 'o'), 'TN': (GRAY, 'o'),
                  'FN': (INK, 'X'), 'FP': (ORANGE, '+')}
SCORE_CMAP = LinearSegmentedColormap.from_list('paper_score', ['#F7F8FA', BLUE, '#003C5F'])
DELTA_CMAP = LinearSegmentedColormap.from_list('paper_delta', [ORANGE, '#FAFAFA', BLUE])


def apply_style(font_size=10):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': font_size,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#555555', 'text.color': INK, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK, 'axes.axisbelow': True,
        'grid.color': GRID, 'grid.linewidth': .6,
        'axes.prop_cycle': matplotlib.cycler(color=[INK, BLUE, ORANGE, GRAY]),
        'image.cmap': 'gray', 'figure.facecolor': WHITE, 'axes.facecolor': WHITE,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
        'legend.frameon': False,
    })
