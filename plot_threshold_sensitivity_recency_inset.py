# -*- coding: utf-8 -*-
"""Threshold sensitivity for the Recency-biased AGG-DGRU model — single large
plot (full range) with a zoomed detail region pulled out as an inset, instead
of two equal-size side-by-side panels (which were still too small to read the
detail near the optimal threshold clearly).

Does not overwrite threshold_sensitivity_recency.png — saves under
threshold_sensitivity_recency_inset.png / .svg.
"""

from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

OUT_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/sensitivity_figs')
res_df    = pd.read_csv(OUT_DIR / 'threshold_sensitivity_recency.csv')
res_va_df = pd.read_csv(OUT_DIR / 'threshold_sensitivity_recency_val.csv')

OPT_TH = 0.110  # validation-tuned threshold from saved_models_agg_improved_v2/agg_dgru_recency_best.pt
va_best = res_va_df.loc[res_va_df['f1_macro'].idxmax()]
print(f"Validation argmax(Macro-F1): threshold={va_best['threshold']:.3f} "
      f"(checkpoint stores {OPT_TH:.3f})")

metric_styles = {
    'acc':      ('Accuracy (test)',   '#4C72B0'),
    'prec_0':   ('Precision (test)',  '#DD8452'),
    'rec_0':    ('Recall (test)',     '#55A868'),
    'f1_0':     ('F1 (test)',         '#C44E52'),
    'f1_macro': ('Macro-F1 (test)',   '#8172B2'),
}

opt_va_row = res_va_df.iloc[(res_va_df['threshold'] - OPT_TH).abs().argmin()]
ZOOM_XLIM = (0.02, 0.20)
ZOOM_YLIM = (0.90, 1.005)

fig, ax = plt.subplots(figsize=(12, 9))

def draw_curves(a):
    for col, (label, color) in metric_styles.items():
        lw = 3.4 if col == 'f1_macro' else 2.2
        a.plot(res_df['threshold'], res_df[col], color=color, lw=lw, label=label)
    a.plot(res_va_df['threshold'], res_va_df['f1_macro'], color='black', lw=2.6,
           ls='--', label='Macro-F1 (validation)')
    a.axvline(OPT_TH, color='red', ls='--', lw=2.2, alpha=0.85, zorder=5)
    a.scatter(OPT_TH, opt_va_row['f1_macro'], color='gold', edgecolor='black',
              marker='*', s=500, zorder=7)

draw_curves(ax)
ax.set_xlabel('Classification threshold', fontsize=20)
ax.set_ylabel('Score', fontsize=20)
ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02)
ax.grid(True, alpha=0.3, ls='--')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.tick_params(axis='both', which='major', labelsize=18)
ax.legend(fontsize=13, loc='lower left')

# ── zoomed inset, pulled out of the main plot ─────────────────────────────────
axins = inset_axes(ax, width="42%", height="42%", loc='upper right',
                    bbox_to_anchor=(0.0, 0.0, 0.98, 0.98), bbox_transform=ax.transAxes)
draw_curves(axins)
axins.set_xlim(*ZOOM_XLIM); axins.set_ylim(*ZOOM_YLIM)
axins.set_title(f'Detail: threshold ∈ [{ZOOM_XLIM[0]}, {ZOOM_XLIM[1]}]', fontsize=13)
axins.grid(True, alpha=0.3, ls='--')
axins.tick_params(axis='both', which='major', labelsize=12)
axins.annotate(f'{OPT_TH:.3f}', xy=(OPT_TH, opt_va_row['f1_macro']),
               xytext=(OPT_TH + 0.025, opt_va_row['f1_macro'] - 0.025),
               fontsize=13, fontweight='bold', color='#8a6d00')

mark_inset(ax, axins, loc1=2, loc2=3, fc="none", ec="0.4", lw=1.2)

plt.tight_layout()
png_path = OUT_DIR / 'threshold_sensitivity_recency_inset.png'
svg_path = OUT_DIR / 'threshold_sensitivity_recency_inset.svg'
fig.savefig(png_path, dpi=150, bbox_inches='tight')
fig.savefig(svg_path, bbox_inches='tight')
plt.close()
print(f'Saved: {png_path}')
print(f'Saved: {svg_path}')
