# -*- coding: utf-8 -*-
"""Plot threshold sensitivity for the Recency-biased AGG-DGRU model
from the pre-computed sweeps in sensitivity_figs/threshold_sensitivity_recency*.csv.

Shows the TEST-set metric curves (solid) plus the VALIDATION-set Macro-F1
curve (dashed black) — the threshold (0.110) was selected by maximizing
Macro-F1 on the validation set (see run_recency_train_robust.py:tune_threshold),
so the star sits on the dashed validation curve's own peak, not on a peak of
the solid test curves (the two splits generalize slightly differently, which
is expected and is why the star is not exactly at the test curves' peak)."""

from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/sensitivity_figs')
res_df    = pd.read_csv(OUT_DIR / 'threshold_sensitivity_recency.csv')
res_va_df = pd.read_csv(OUT_DIR / 'threshold_sensitivity_recency_val.csv')

OPT_TH = 0.110  # validation-tuned threshold from saved_models_agg_improved_v2/agg_dgru_recency_best.pt
# sanity check: this should equal argmax of the validation Macro-F1 curve
va_best = res_va_df.loc[res_va_df['f1_macro'].idxmax()]
print(f"Validation argmax(Macro-F1): threshold={va_best['threshold']:.3f} "
      f"(checkpoint stores {OPT_TH:.3f})")

metric_styles = {
    'acc':      ('Accuracy (test)',              '#4C72B0'),
    'prec_0':   ('Precision (test)',             '#DD8452'),
    'rec_0':    ('Recall (test)',                '#55A868'),
    'f1_0':     ('F1 (test)',                    '#C44E52'),
    'f1_macro': ('Macro-F1 (test)',               '#8172B2'),
}

opt_row    = res_df.iloc[(res_df['threshold'] - OPT_TH).abs().argmin()]
opt_va_row = res_va_df.iloc[(res_va_df['threshold'] - OPT_TH).abs().argmin()]
ZOOM_XLIM = (0, 0.3)

fig, axes = plt.subplots(1, 2, figsize=(18, 8.5))

for ax, xlim, is_zoom in zip(axes, [ZOOM_XLIM, (0, 1.0)], [True, False]):
    for col, (label, color) in metric_styles.items():
        lw = 3.6 if col == 'f1_macro' else 2.4
        ax.plot(res_df['threshold'], res_df[col], color=color, lw=lw, label=label)
    ax.plot(res_va_df['threshold'], res_va_df['f1_macro'], color='black', lw=2.8,
             ls='--', label='Macro-F1 (validation)')

    ax.axvline(OPT_TH, color='red', ls='--', lw=2.5, alpha=0.85, zorder=5)
    # star on the VALIDATION curve — this is the curve the threshold was chosen from
    ax.scatter(OPT_TH, opt_va_row['f1_macro'], color='gold', edgecolor='black',
               marker='*', s=550, zorder=7, label=f'Validation-tuned threshold = {OPT_TH:.3f}')

    ax.set_xlabel('Classification threshold', fontsize=20)
    ax.set_ylabel('Score', fontsize=20)
    ax.set_xlim(*xlim); ax.set_ylim(0, 1.02)
    ax.set_title('Zoomed: threshold ∈ [0, 0.3]' if is_zoom else 'Full range: threshold ∈ [0, 1]',
                 fontsize=16)
    ax.grid(True, alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=18)

axes[0].annotate(
    f"Validation-tuned threshold = {OPT_TH:.3f}\n(peak of dashed validation curve)",
    xy=(OPT_TH, opt_va_row['f1_macro']), xytext=(0.14, 0.55),
    fontsize=14, ha='left', va='center',
    bbox=dict(boxstyle='round,pad=0.5', fc='lightyellow', ec='gray', alpha=0.95),
    arrowprops=dict(arrowstyle='->', color='gray', lw=1.6),
)
axes[0].legend(fontsize=12, loc='lower left')

plt.tight_layout()
png_path = OUT_DIR / 'threshold_sensitivity_recency.png'
svg_path = OUT_DIR / 'threshold_sensitivity_recency.svg'
fig.savefig(png_path, dpi=150, bbox_inches='tight')
fig.savefig(svg_path, bbox_inches='tight')
plt.close()
print(f'Saved: {png_path}')
print(f'Saved: {svg_path}')

print(f"Optimal threshold {OPT_TH:.3f}: f1_macro={opt_row['f1_macro']:.4f}  "
      f"acc={opt_row['acc']:.4f}  prec_0={opt_row['prec_0']:.4f}  rec_0={opt_row['rec_0']:.4f}  "
      f"f1_0={opt_row['f1_0']:.4f}")
