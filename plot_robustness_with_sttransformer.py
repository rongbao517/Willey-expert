# -*- coding: utf-8 -*-
"""
Robustness plot: AGG-DGRU / STGCN / GAT / STTransformer (DualRNN excluded).
Reads:
  - saved_models_robustness/robustness_all_models_recency.csv  (AGG-DGRU/STGCN/GAT/DualRNN)
  - saved_models_robustness/robustness_st_timesplit.csv        (STTransformer)
Saves:
  - saved_models_robustness/robustness_with_sttransformer.png
Does NOT overwrite any existing file.
"""

import sys
import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROB_DIR   = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness')
CSV_MAIN  = ROB_DIR / 'robustness_all_models_recency.csv'
CSV_ST    = ROB_DIR / 'robustness_st_timesplit.csv'
OUT_PNG   = ROB_DIR / 'robustness_dragnet_vs_baselines.png'

# ── guard ─────────────────────────────────────────────────────────────────────
if not CSV_ST.exists():
    sys.exit(f'ERROR: {CSV_ST} not found.')

# ── load & merge ──────────────────────────────────────────────────────────────
main = pd.read_csv(CSV_MAIN)
main = main[main['model'] != 'DualRNN'].copy()
main['model'] = main['model'].replace('AGG-DGRU', 'DRAG-Net')

st = pd.read_csv(CSV_ST)

df = pd.concat([main, st], ignore_index=True)

# aggregate mean ± std across seeds
agg = (df.groupby(['model', 'scenario', 'level'])['f1_macro']
         .agg(['mean', 'std'])
         .reset_index())

# ── style ─────────────────────────────────────────────────────────────────────
ORDER   = ['DRAG-Net', 'STGCN', 'GAT', 'STTransformer']
COLORS  = {
    'DRAG-Net':      '#e74c3c',
    'STGCN':         '#2ecc71',
    'GAT':           '#f39c12',
    'STTransformer': '#9b59b6',
}
MARKERS = {'DRAG-Net': 'o', 'STGCN': 's', 'GAT': '^', 'STTransformer': 'D'}
LW      = {'DRAG-Net': 2.6, 'STGCN': 1.8, 'GAT': 1.8, 'STTransformer': 1.8}
ZORDER  = {'DRAG-Net': 5,   'STGCN': 2,   'GAT': 2,   'STTransformer': 2}

SCENARIOS = {
    'missing_data':   'Missing Data',
    'gaussian_noise': 'Gaussian Noise',
    'point_outliers': 'Point Outliers',
}

# ── plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(
    'Robustness Evaluation — DRAG-Net vs Baselines',
    fontsize=13, fontweight='bold'
)

for ax, (scenario, title) in zip(axes, SCENARIOS.items()):
    for model in ORDER:
        sub = agg[(agg['model'] == model) & (agg['scenario'] == scenario)].sort_values('level')
        if sub.empty:
            continue
        ax.plot(
            sub['level'], sub['mean'],
            color=COLORS[model], lw=LW[model],
            marker=MARKERS[model], ms=5, label=model,
            zorder=ZORDER[model],
        )
        ax.fill_between(
            sub['level'],
            sub['mean'] - sub['std'],
            sub['mean'] + sub['std'],
            color=COLORS[model], alpha=0.12, zorder=ZORDER[model] - 1,
        )

    ax.set_title(title, fontsize=12)
    ax.set_xlabel('Perturbation level', fontsize=11)
    ax.set_ylabel('F1-macro', fontsize=11)
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
fig.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {OUT_PNG}')

# ── summary table ─────────────────────────────────────────────────────────────
print('\nF1_macro summary (mean across seeds):')
pivot = agg.pivot_table(index=['scenario', 'level'], columns='model', values='mean')
cols = [c for c in ORDER if c in pivot.columns]
print(pivot[cols].round(4).to_string())
