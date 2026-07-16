"""
Style-adjusted bar chart (version E):
  - Light blue bars, no error bars
  - No figure title
  - No value annotations on bars
  - Consistent font size across tick labels and subplot titles
  - New file: robustness_dragnet_bar_E_style.png
"""
import sys
import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROB_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness')
OUT_PNG = ROB_DIR / 'robustness_dragnet_bar_G_fs24.svg'

if OUT_PNG.exists():
    sys.exit(f'ERROR: {OUT_PNG} already exists.')

df = pd.read_csv(ROB_DIR / 'robustness_all_models_recency.csv')
df['model'] = df['model'].replace('AGG-DGRU', 'DRAG-Net')
drag = df[df['model'] == 'DRAG-Net'].copy()
agg = (drag.groupby(['scenario', 'level'])['f1_macro']
           .agg(['mean', 'std']).reset_index())

KEEP = {
    'missing_data':   [0.0, 0.1, 0.2, 0.3, 0.4],
    'gaussian_noise': [0.0, 0.5, 1.0, 1.5, 2.0],
    'point_outliers': [0.0, 0.05, 0.10, 0.20, 0.30],
}
SCENARIOS = {
    'missing_data':   'Missing Data',
    'gaussian_noise': 'Gaussian Noise',
    'point_outliers': 'Point Outliers',
}

BAR_COLOR = '#7EB6D9'   # light steel blue
FONTSIZE  = 24

fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))

for ax, (scenario, title) in zip(axes, SCENARIOS.items()):
    sub = (agg[(agg['scenario'] == scenario) &
               (agg['level'].isin(KEEP[scenario]))]
           .sort_values('level').reset_index(drop=True))
    x = np.arange(len(sub))

    ax.bar(x, sub['mean'], width=0.55, color=BAR_COLOR, alpha=0.9, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in sub['level']], fontsize=FONTSIZE)
    ax.tick_params(axis='y', labelsize=FONTSIZE)
    ax.set_xlabel('Perturbation Level', fontsize=FONTSIZE)
    ax.set_ylabel('F1-macro', fontsize=FONTSIZE)
    ax.set_title(title, fontsize=FONTSIZE, fontweight='bold')
    ax.set_ylim(0.0, 1.10)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    ax.grid(axis='y', alpha=0.35, ls='--', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
fig.savefig(OUT_PNG, format='svg', bbox_inches='tight')
plt.close()
print(f'Saved: {OUT_PNG}')
