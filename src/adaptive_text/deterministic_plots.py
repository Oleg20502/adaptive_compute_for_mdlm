"""Plots rebuilt solely from deterministic analysis.json aggregates."""

import os
from pathlib import Path
import tempfile

import numpy as np


def plot_report(report, output):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    output = Path(output)
    for cohort, data in report['cohorts'].items():
        root = output/cohort;root.mkdir(parents=True, exist_ok=True)
        title = f"{cohort}, N={data['questions']}: retrospective oracle"
        if report['backend'] == 'mock':
            title += ' [MOCK]'
        def save(fig, name):
            fig.tight_layout();fig.savefig(root/(name+'.png'), dpi=170);plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for family, points in data['frontiers'].items():
            x = [p['mean_nfe'] for p in points]
            ax.plot(x, [100*p['accuracy'] for p in points], '.-', label=family)
            ax.fill_between(x, [100*p['accuracy_ci'][0] for p in points],
                            [100*p['accuracy_ci'][1] for p in points], alpha=.15)
        ax.scatter([p['mean_nfe'] for p in data['fixed']], [100*p['accuracy'] for p in data['fixed']],
                   marker='x', c='black', label='fixed K')
        ax.set(xlabel='Mean actual NFE', ylabel='Accuracy (%)', title=title);ax.legend()
        save(fig, 'frontier')
        points = data['frontiers']['oracle']
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = [p['mean_nfe'] for p in points]
        ax.plot(x, [100*p['accuracy_gain'] for p in points])
        ax.fill_between(x, [100*p['gain_ci'][0] for p in points], [100*p['gain_ci'][1] for p in points], alpha=.2)
        ax.axhline(0, color='gray', linewidth=.7)
        ax.set(xlabel='Mean actual oracle NFE', ylabel='Gain vs matched independent (pp)', title=title)
        save(fig, 'accuracy_gain')
        inverse = data['compute_for_accuracy'];x = [100*p['accuracy'] for p in inverse]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for family in ['independent', 'oracle']:
            ax.plot(x, [p[family+'_compute'] for p in inverse], label=family)
            intervals = [p[family+'_compute_ci_conditional'] for p in inverse]
            low = [v[0] if v else np.nan for v in intervals];high = [v[1] if v else np.nan for v in intervals]
            keep = [p['bootstrap_'+family+'_attainment'] >= .95 for p in inverse]
            ax.fill_between(x, low, high, where=keep, alpha=.15)
        ax.set(xlabel='Accuracy (%)', ylabel='Minimum mean NFE', title=title+'; descriptive envelope')
        ax.legend();save(fig, 'compute_for_accuracy')
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, key, label, scale in zip(axes, ['compute_savings', 'nfe_ratio'],
                ['NFE savings (%)', 'NFE ratio (independent / oracle)'], [100, 1]):
            ax.plot(x, [scale*p[key] for p in inverse]);ax.grid(alpha=.2)
            ax.set(xlabel='Accuracy (%)', ylabel=label)
            ci_key = 'savings_ci_conditional' if key == 'compute_savings' else 'nfe_ratio_ci_conditional'
            low = [scale*p[ci_key][0] if p[ci_key] else np.nan for p in inverse]
            high = [scale*p[ci_key][1] if p[ci_key] else np.nan for p in inverse]
            ax.fill_between(x, low, high, where=[p['bootstrap_joint_attainment'] >= .95 for p in inverse], alpha=.15)
        fig.suptitle(title+'; not measured latency');save(fig, 'compute_savings')
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, family in zip(axes, ['independent', 'oracle']):
            family_points = data['frontiers'][family]
            for j, k in enumerate(report['K']):
                ax.plot([p['mean_nfe'] for p in family_points], [p['allocation'][j] for p in family_points], label=f'K={k}')
            ax.set(xlabel='Mean actual NFE', ylabel='Allocation fraction', title=family);ax.legend()
        fig.suptitle(title);save(fig, 'allocations')
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        transitions = data['transitions'];positions = np.arange(len(transitions))
        axes[0].bar(positions-.18, [p['wrong_to_correct'] for p in transitions], width=.36, label='wrong to correct')
        axes[0].bar(positions+.18, [p['correct_to_wrong'] for p in transitions], width=.36, label='correct to wrong')
        axes[0].set_xticks(positions, [f"{p['K_low']}→{p['K_high']}" for p in transitions], rotation=35)
        axes[0].set_ylabel('Questions');axes[0].legend()
        axes[1].bar(list(data['statuses']), list(data['statuses'].values()))
        axes[1].tick_params(axis='x', labelrotation=60);axes[1].set_ylabel('Outputs')
        fig.suptitle(title+'; no rollout noise');save(fig, 'diagnostics')
