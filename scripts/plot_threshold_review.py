"""Local review plots from audited aggregate rows; no model/case selection."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/ml4h-threshold-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.paper_plot_style import GROUP_STYLES, POLICY_STYLES, LOSS_ORDER, GRID, apply_style

POLICIES = ('fixed_0p5', 'global_micro', 'global_macro', 'group_micro', 'group_macro', 'per_class')
LABELS = ('Fixed 0.5', 'Global / micro', 'Global / macro', 'Group / micro', 'Group / macro', 'Per-class (checkpoint)')
LOSSES = LOSS_ORDER
# Restrained blue/neutral palette; marker and fill encode policies in grayscale too.
COLORS, MARKERS, FILLED = zip(*(POLICY_STYLES[p] for p in POLICIES))


def save(fig, directory, stem):
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(directory / f'{stem}.{extension}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def render(directory, rows, curves):
    apply_style()
    # Same metric axes for dev/test; missing results are explicitly pending.
    if rows:
        for group in ('all', 'head', 'medium', 'tail'):
            fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey='row', layout='constrained')
            for r, metric in enumerate(('macro_f1', 'micro_f1')):
                for c, split in enumerate(('development', 'test')):
                    ax = axes[r, c]
                    selected = [x for x in rows if x['group'] == group and x['metric'] == metric and x['split'] == split]
                    ax.set_title(f'{split.title()} | {metric.replace("_", " ")}')
                    for index, (policy, label, color, marker, filled) in enumerate(zip(POLICIES, LABELS, COLORS, MARKERS, FILLED)):
                        lookup = {x['loss']: x['value'] for x in selected if x['policy'] == policy}
                        y = [lookup.get(loss, np.nan) for loss in LOSSES]
                        x = np.arange(len(LOSSES)) + (index - 2.5) * .11
                        ax.plot(x, y, linestyle='none', marker=marker, ms=4.5,
                                color=color, markerfacecolor=color if filled else 'white',
                                markeredgewidth=1.0, label=label)
                    ax.set_xticks(range(len(LOSSES)), [loss.upper() for loss in LOSSES], rotation=45)
                    ax.set_ylim(0, 1)
                    ax.set_ylabel('F1'); ax.grid(axis='y', color=GRID, linewidth=.6)
                    ax.set_axisbelow(True)
                    missing = [loss.upper() for loss in LOSSES if not any(x['loss'] == loss for x in selected)]
                    if missing:
                        ax.text(.02, .97, 'Pending: ' + ', '.join(missing), transform=ax.transAxes, va='top', fontsize=8, wrap=True)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, fontsize=8, ncol=6, loc='outside lower center', frameon=False)
            fig.suptitle(f'{group.title()} | Seed 42 review — validation-fitted thresholds; no uncertainty intervals')
            save(fig, directory, f'review_{group}')
    for loss in LOSSES:
        selected = [x for x in curves if x['loss'] == loss]
        if not selected:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout='constrained')
        for ax, metric in zip(axes, ('macro_f1', 'micro_f1')):
            for group in ('all', 'head', 'medium', 'tail'):
                data = sorted([x for x in selected if x['group'] == group and x['metric'] == metric], key=lambda x: x['threshold'])
                color, linestyle, marker = GROUP_STYLES[group]
                ax.plot([x['threshold'] for x in data], [x['value'] for x in data],
                        color=color, linestyle=linestyle, marker=marker, markersize=3,
                        linewidth=1.3, label=group.title())
            ax.set(xlabel='Shared threshold', ylabel='Validation F1', title=metric.replace('_', ' '), ylim=(0, 1))
            ax.grid(color=GRID, linewidth=.6); ax.legend(fontsize=8, frameon=False)
            ax.set_axisbelow(True)
        fig.suptitle(f'{loss.upper()} | Internal validation only | Review')
        save(fig, directory / loss, 'validation_objectives')
