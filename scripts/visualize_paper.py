import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from matplotlib import pyplot as plt
import matplotlib
import json

matplotlib.use('Agg')
matplotlib.rcParams.update({'font.size': 12, 'axes.titlesize': 14})


def fig1_mask_coverage(save_dir='results/figures'):
    """Band coverage across stages for each band_order mode."""
    sr, n_fft = 200, 256
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_bins)
    bands = {'δ': (0.5, 4), 'θ': (4, 8), 'α': (8, 13), 'β': (13, 30), 'γ': (30, sr / 2)}
    band_names = ['δ', 'θ', 'α', 'β', 'γ']
    band_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    def mask_bins(f_low, f_high):
        return np.where((freqs >= f_low) & (freqs <= f_high))[0]

    def bin_mask(band_name):
        return mask_bins(bands[band_name][0], bands[band_name][1])

    modes = {
        'high_to_low': [['γ'], ['γ', 'β'], ['γ', 'β', 'α'], ['γ', 'β', 'α', 'θ'], ['γ', 'β', 'α', 'θ', 'δ']],
        'low_to_high': [['δ'], ['δ', 'θ'], ['δ', 'θ', 'α'], ['δ', 'θ', 'α', 'β'], ['δ', 'θ', 'α', 'β', 'γ']],
        'expanded_first': [['γ', 'β'], ['γ', 'β', 'α'], ['γ', 'β', 'α', 'θ'], ['γ', 'β', 'α', 'θ', 'δ']],
    }
    stage_labels = {
        'high_to_low': ['Stage 0\n(γ)', 'Stage 1\n(+β)', 'Stage 2\n(+α)', 'Stage 3\n(+θ)', 'Stage 4\n(all)'],
        'low_to_high': ['Stage 0\n(δ)', 'Stage 1\n(+θ)', 'Stage 2\n(+α)', 'Stage 3\n(+β)', 'Stage 4\n(all)'],
        'expanded_first': ['Stage 0\n(γ+β)', 'Stage 1\n(+α)', 'Stage 2\n(+θ)', 'Stage 3\n(all)'],
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for idx, (mode, stages) in enumerate(modes.items()):
        ax = axes[idx]
        n_stages = len(stages)
        x = np.arange(n_stages)
        width = 0.5
        bottom = np.zeros(n_stages)
        for bi, band_name in enumerate(band_names):
            bin_ids = bin_mask(band_name)
            pct_per_stage = []
            for stage in stages:
                covered_bins = set()
                for b in stage:
                    covered_bins.update(bin_mask(b).tolist())
                overlap = len(set(bin_ids.tolist()) & covered_bins)
                pct = overlap / len(bin_ids) * 100 if len(bin_ids) > 0 else 0
                pct_per_stage.append(pct)
            ax.bar(x, pct_per_stage, width, bottom=bottom, label=band_name, color=band_colors[bi])
            bottom += np.array(pct_per_stage)
        for si in range(n_stages):
            cov = sum(len(bin_mask(b)) for b in stages[si]) / n_bins * 100
            ax.text(si, 102, f'{cov:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(stage_labels[mode], fontsize=8)
        ax.set_title(mode.replace('_', ' ').title(), fontsize=12)
        ax.set_ylabel('Band Coverage (%)')
        ax.set_ylim(0, 115)
        if idx == 2:
            ax.legend(fontsize=8, loc='upper right')
    fig.suptitle('Frequency Band Coverage Across Curriculum Stages', fontsize=14, y=1.08)
    fig.tight_layout()
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(f'{save_dir}/fig1_mask_coverage.pdf', bbox_inches='tight')
    fig.savefig(f'{save_dir}/fig1_mask_coverage.png', dpi=200, bbox_inches='tight')
    print(f'Saved: {save_dir}/fig1_mask_coverage', flush=True)


def fig2_deap_results(save_dir='results/figures'):
    """DEAP 5-fold CV results bar chart."""
    configs = ['Baseline\n(1 stage, 20ep)', 'high_to_low\n(5 stages, 100ep)', 'low_to_high\n(5 stages, 100ep)']
    means = [53.17, 52.49, 50.61]
    stds = [6.27, 4.15, 3.02]
    fold_data = [
        [48.3, 49.3, 63.2, 55.4, 49.6],
        [57.5, 50.0, 55.4, 52.5, 47.1],
        [50.4, 53.6, 45.7, 52.5, 50.8],
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(configs))
    width = 0.5
    bars = ax.bar(x, means, width, yerr=stds, capsize=5, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.85, edgecolor='black', linewidth=0.8)

    for i, (bar, folds) in enumerate(zip(bars, fold_data)):
        y = means[i]
        for j, f in enumerate(folds):
            label = f'F{j+1}' if j < 3 else (f'F{j+1}' if j < 4 else f'F{j+1}')
            ax.annotate(f'{f:.1f}', (bar.get_x() + bar.get_width()/2, bar.get_height() + stds[i] + 1.5),
                        ha='center', va='bottom', fontsize=7, color='gray', rotation=45)

    ax.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='Chance (50%)')
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=10)
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('DEAP 5-fold Subject-wise CV | Arousal Binary Classification', fontsize=13)
    ax.legend(fontsize=9)
    ax.set_ylim(35, 75)
    fig.tight_layout()
    fig.savefig(f'{save_dir}/fig2_deap_results.pdf', bbox_inches='tight')
    fig.savefig(f'{save_dir}/fig2_deap_results.png', dpi=200, bbox_inches='tight')
    print(f'Saved: {save_dir}/fig2_deap_results', flush=True)


def fig3_seed_results(save_dir='results/figures'):
    """SEED session 3-fold results with per-fold dots."""
    configs = ['Baseline\n(20ep)', 'Equal-epoch\n(100ep)', 'n_stages=3\n(60ep)', 'high_to_low\n(100ep)', 'Buggy h2l\n(100ep)']
    means = [60.15, 63.35, 58.96, 60.59, 63.41]
    stds  = [6.07, 0.32, 2.00, 3.22, 2.96]
    folds = [
        [56.9, 56.0, 67.1],
        [63.6, 63.1, None],
        [60.9, 59.1, 56.9],
        [56.9, 62.7, 62.2],
        [60.9, 62.7, 66.7],
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(configs))
    width = 0.5
    bars = ax.bar(x, means, width, yerr=stds, capsize=5,
                  color=['#1f77b4', '#2ca02c', '#d62728', '#ff7f0e', '#e377c2'],
                  alpha=0.85, edgecolor='black', linewidth=0.8)

    for i, (bar, f_list) in enumerate(zip(bars, folds)):
        for j, f in enumerate(f_list):
            if f is not None:
                offset = (j - 1) * 0.08
                ax.scatter(bar.get_x() + bar.get_width()/2 + offset, f,
                          color='black', s=25, zorder=5)
                ax.annotate(f'{f:.1f}%', (bar.get_x() + bar.get_width()/2 + offset, f + 1.5),
                           ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=9)
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('SEED Session 3-fold CV | 3-class Emotion Recognition', fontsize=13)
    ax.set_ylim(45, 80)
    fig.tight_layout()
    fig.savefig(f'{save_dir}/fig3_seed_results.pdf', bbox_inches='tight')
    fig.savefig(f'{save_dir}/fig3_seed_results.png', dpi=200, bbox_inches='tight')
    print(f'Saved: {save_dir}/fig3_seed_results', flush=True)


def fig4_ablation(save_dir='results/figures'):
    """SEED fold 1 model ablation."""
    configs = ['Baseline\n(256/4)', 'Equal-epoch\n(100ep)', 'Small\n(d=128)', 'Shallow\n(L=2)', 'Deep\n(L=6)']
    accs = [56.9, 63.6, 61.3, 59.6, 52.0]
    params = [3.9, 3.9, 1.5, 3.0, 4.8]
    colors = ['#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e', '#d62728']

    fig, ax1 = plt.subplots(figsize=(8, 5))
    bars = ax1.bar(configs, accs, color=colors, alpha=0.85, edgecolor='black', linewidth=0.8, width=0.5)
    ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax1.set_ylim(40, 75)
    ax1.axhline(y=33.3, color='red', linestyle='--', alpha=0.4, label='Chance (33.3%)')

    for bar, acc, p in zip(bars, accs, params):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{acc:.1f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax1.text(bar.get_x() + bar.get_width()/2, 42, f'{p:.1f}M\nparams', ha='center', fontsize=8, color='gray')

    ax2 = ax1.twinx()
    ax2.plot(configs, params, 'o-', color='black', alpha=0.6, linewidth=2, markersize=6)
    ax2.set_ylabel('Params (M)', fontsize=12, color='black')
    ax2.tick_params(axis='y', colors='black')
    ax2.set_ylim(0, 7)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + ['Params'], fontsize=9, loc='lower right')

    ax1.set_title('SEED Fold 1: Model Architecture Ablation (n_stages=5, h2l)', fontsize=12)
    fig.tight_layout()
    fig.savefig(f'{save_dir}/fig4_ablation.pdf', bbox_inches='tight')
    fig.savefig(f'{save_dir}/fig4_ablation.png', dpi=200, bbox_inches='tight')
    print(f'Saved: {save_dir}/fig4_ablation', flush=True)


if __name__ == '__main__':
    fig1_mask_coverage()
    fig2_deap_results()
    fig3_seed_results()
    fig4_ablation()
    print('\nAll paper figures saved to results/figures/', flush=True)
