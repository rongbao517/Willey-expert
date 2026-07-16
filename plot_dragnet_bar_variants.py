"""
Generate 3 bar-chart variants for DRAG-Net robustness.
  A: all 5 levels, ylim=(0.65, 1.05)
  B: drop extreme level (missing→0.3, noise→2.0), ylim=(0.65, 1.05)
  C: same crop as B, ylim=(0.70, 1.05)  -- visually flattest

Output files (never overwrite):
  robustness_dragnet_bar_A_ylim65.png
  robustness_dragnet_bar_B_drop_ylim65.png
  robustness_dragnet_bar_C_drop_ylim70.png
"""
import sys, pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROB_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness')

VARIANTS = {
    'A': dict(tag='A_ylim65',   ylim=(0.65, 1.05), drop_last=False),
    'B': dict(tag='B_drop_ylim65', ylim=(0.65, 1.05), drop_last=True),
    'C': dict(tag='C_drop_ylim70', ylim=(0.70, 1.05), drop_last=True),
}

# guard
for v in VARIANTS.values():
    p = ROB_DIR / f'robustness_dragnet_bar_{v["tag"]}.png'
    if p.exists():
        sys.exit(f'ERROR: {p} already exists.')

# ── data ─────────────────────────────────────────────────────────────────────
main = pd.read_csv(ROB_DIR / 'robustness_all_models_recency.csv')
main['model'] = main['model'].replace('AGG-DGRU', 'DRAG-Net')
drag = main[main['model'] == 'DRAG-Net'].copy()
agg = (drag.groupby(['scenario', 'level'])['f1_macro']
           .agg(['mean', 'std']).reset_index())

SCENARIOS = {
    'missing_data':   'Missing Data',
    'gaussian_noise': 'Gaussian Noise',
    'point_outliers': 'Point Outliers',
}
# levels to drop when drop_last=True
DROP_MAX = {
    'missing_data':   0.5,
    'gaussian_noise': 3.0,
    'point_outliers': None,   # keep all (max 0.3 is already small)
}

BAR_COLOR = '#e74c3c'
ERR_COLOR = '#8e1c0e'

# ── plot each variant ─────────────────────────────────────────────────────────
for vname, cfg in VARIANTS.items():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.suptitle('DRAG-Net Robustness Evaluation', fontsize=14,
                 fontweight='bold', y=1.01)

    for ax, (scenario, title) in zip(axes, SCENARIOS.items()):
        sub = agg[agg['scenario'] == scenario].sort_values('level').copy()

        if cfg['drop_last'] and DROP_MAX[scenario] is not None:
            sub = sub[sub['level'] < DROP_MAX[scenario]]

        sub = sub.reset_index(drop=True)
        x = np.arange(len(sub))
        labels = [str(v) for v in sub['level']]

        bars = ax.bar(x, sub['mean'], width=0.55,
                      color=BAR_COLOR, alpha=0.85,
                      yerr=sub['std'],
                      error_kw=dict(ecolor=ERR_COLOR, capsize=4, lw=1.4),
                      zorder=3)

        ylo = cfg['ylim'][0]
        for rect, val, err in zip(bars, sub['mean'], sub['std']):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                max(rect.get_height() + err + 0.008, ylo + 0.01),
                f'{val:.3f}',
                ha='center', va='bottom',
                fontsize=8.5, fontweight='bold', color='#333333'
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_xlabel('Perturbation Level', fontsize=11)
        ax.set_ylabel('F1-macro', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylim(*cfg['ylim'])
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
        ax.grid(axis='y', alpha=0.35, ls='--', zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    out = ROB_DIR / f'robustness_dragnet_bar_{cfg["tag"]}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out}')
