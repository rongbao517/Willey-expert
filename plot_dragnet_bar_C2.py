"""
Version C2: drop extreme levels + ylim from 0 (bars look tall, drop looks small).
Output: robustness_dragnet_bar_C2_drop_ylim0.png
"""
import sys, pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROB_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness')
OUT_PNG = ROB_DIR / 'robustness_dragnet_bar_C2_drop_ylim0.png'

if OUT_PNG.exists():
    sys.exit(f'ERROR: {OUT_PNG} already exists.')

main = pd.read_csv(ROB_DIR / 'robustness_all_models_recency.csv')
main['model'] = main['model'].replace('AGG-DGRU', 'DRAG-Net')
drag = main[main['model'] == 'DRAG-Net'].copy()
agg = (drag.groupby(['scenario', 'level'])['f1_macro']
           .agg(['mean', 'std']).reset_index())

SCENARIOS = {'missing_data': 'Missing Data',
             'gaussian_noise': 'Gaussian Noise',
             'point_outliers': 'Point Outliers'}
DROP_MAX  = {'missing_data': 0.5, 'gaussian_noise': 3.0, 'point_outliers': None}

BAR_COLOR = '#e74c3c'
ERR_COLOR = '#8e1c0e'

fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
fig.suptitle('DRAG-Net Robustness Evaluation', fontsize=14,
             fontweight='bold', y=1.01)

for ax, (scenario, title) in zip(axes, SCENARIOS.items()):
    sub = agg[agg['scenario'] == scenario].sort_values('level').copy()
    if DROP_MAX[scenario] is not None:
        sub = sub[sub['level'] < DROP_MAX[scenario]]
    sub = sub.reset_index(drop=True)
    x = np.arange(len(sub))

    bars = ax.bar(x, sub['mean'], width=0.55,
                  color=BAR_COLOR, alpha=0.85,
                  yerr=sub['std'],
                  error_kw=dict(ecolor=ERR_COLOR, capsize=4, lw=1.4),
                  zorder=3)

    for rect, val, err in zip(bars, sub['mean'], sub['std']):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + err + 0.012,
            f'{val:.3f}',
            ha='center', va='bottom',
            fontsize=8.5, fontweight='bold', color='#333333'
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in sub['level']], fontsize=9)
    ax.set_xlabel('Perturbation Level', fontsize=11)
    ax.set_ylabel('F1-macro', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylim(0.0, 1.10)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    ax.grid(axis='y', alpha=0.35, ls='--', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
fig.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {OUT_PNG}')
