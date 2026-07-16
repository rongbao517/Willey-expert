# -*- coding: utf-8 -*-
"""
Redraw robustness figure using F1_c0 (class-0 F1) instead of F1_macro.
Saves to saved_models_robustness/robustness_f1c0.png
Does NOT overwrite existing files.
"""

import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

CSV  = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness/robustness_all_models_recency.csv'
SAVE = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness')

df = pd.read_csv(CSV)

# aggregate: mean ± std across seeds
agg = (df.groupby(['model','scenario','level'])['f1_0']
         .agg(['mean','std'])
         .reset_index())

models  = ['AGG-DGRU', 'DualRNN', 'GAT', 'STGCN']
colors  = {
    'AGG-DGRU': '#e74c3c',
    'DualRNN':  '#3498db',
    'GAT':      '#f39c12',
    'STGCN':    '#2ecc71',
}
markers = {'AGG-DGRU':'o', 'DualRNN':'s', 'GAT':'^', 'STGCN':'D'}

scenarios = {
    'missing_data':   ('Missing Data',    'Missing Rate'),
    'gaussian_noise': ('Gaussian Noise',  'Noise σ'),
    'point_outliers': ('Point Outliers',  'Outlier Rate'),
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Robustness Evaluation — F1 (Class-0)\n'
             'AGG-DGRU (Recency-biased Attn) vs Baselines',
             fontsize=13, fontweight='bold')

for ax, (scenario, (title, xlabel)) in zip(axes, scenarios.items()):
    for model in models:
        sub = agg[(agg['model']==model) & (agg['scenario']==scenario)].sort_values('level')
        lw   = 2.6 if model == 'AGG-DGRU' else 1.8
        zord = 5   if model == 'AGG-DGRU' else 2
        ax.plot(sub['level'], sub['mean'],
                color=colors[model], lw=lw, marker=markers[model],
                ms=5, label=model, zorder=zord)
        ax.fill_between(sub['level'],
                        sub['mean'] - sub['std'],
                        sub['mean'] + sub['std'],
                        color=colors[model], alpha=0.12, zorder=zord-1)

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel('F1 (Class-0)', fontsize=11)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
out = SAVE / 'robustness_f1c0.png'
fig.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out}')

# ── print summary table ───────────────────────────────────────────────────────
print('\nF1_c0 Summary (mean across seeds):')
pivot = agg.pivot_table(index=['scenario','level'], columns='model', values='mean')
print(pivot.round(4).to_string())
