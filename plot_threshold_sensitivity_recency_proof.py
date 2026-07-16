# -*- coding: utf-8 -*-
"""Threshold sensitivity — a single figure whose sole purpose is to prove
threshold=0.110 is the argmax of Macro-F1 on the VALIDATION set (the only
data the threshold selection actually used). Shows ONLY that one curve — no
test-set curves — so there is nothing else on the plot to cause ambiguity
about what is being claimed. A horizontal reference line at the maximum
value lets the peak be verified by eye against every other point on the
curve, over the full threshold range [0, 1], plus a zoomed inset for the
region right around the peak.

Does not overwrite any other threshold_sensitivity_recency* file.
"""

from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

OUT_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/sensitivity_figs')
res_va_df = pd.read_csv(OUT_DIR / 'threshold_sensitivity_recency_val.csv')

OPT_TH = 0.110
best_idx = res_va_df['f1_macro'].idxmax()
best_row = res_va_df.loc[best_idx]
assert abs(best_row['threshold'] - OPT_TH) < 1e-6, (
    f"argmax on validation set is {best_row['threshold']}, not {OPT_TH} — "
    "figure would misrepresent the data, aborting"
)
MAX_VAL = best_row['f1_macro']
print(f"Validation Macro-F1 argmax: threshold={best_row['threshold']:.3f}  value={MAX_VAL:.4f}")

ZOOM_XLIM = (0.02, 0.25)
pad = (res_va_df['f1_macro'].max() - res_va_df[
    (res_va_df['threshold'] >= ZOOM_XLIM[0]) & (res_va_df['threshold'] <= ZOOM_XLIM[1])
]['f1_macro'].min()) * 0.3
ZOOM_YLIM = (res_va_df[(res_va_df['threshold'] >= ZOOM_XLIM[0]) &
                        (res_va_df['threshold'] <= ZOOM_XLIM[1])]['f1_macro'].min() - pad,
             MAX_VAL + pad * 0.6)

fig, ax = plt.subplots(figsize=(12, 8))

def draw(a):
    a.plot(res_va_df['threshold'], res_va_df['f1_macro'], color='black', lw=3.0,
           label='Macro-F1 (validation set)')
    a.axhline(MAX_VAL, color='#888888', ls=':', lw=1.6, zorder=3,
              label=f'Maximum = {MAX_VAL:.4f}')
    a.axvline(OPT_TH, color='red', ls='--', lw=2.0, alpha=0.85, zorder=4)
    a.scatter(OPT_TH, MAX_VAL, color='gold', edgecolor='black', marker='*',
              s=480, zorder=6)

draw(ax)
ax.set_xlabel('Classification threshold', fontsize=20)
ax.set_ylabel('Macro-F1 (validation set)', fontsize=18)
ax.set_xlim(0, 1.0); ax.set_ylim(0.4, 1.02)
ax.set_title('Argmax over the FULL threshold range [0, 1] — no point anywhere on\n'
             'the curve exceeds the horizontal reference line', fontsize=13)
ax.grid(True, alpha=0.3, ls='--')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.tick_params(axis='both', which='major', labelsize=16)
ax.legend(fontsize=13, loc='lower left')
ax.annotate(f'threshold = {OPT_TH:.3f}', xy=(OPT_TH, MAX_VAL),
            xytext=(OPT_TH + 0.08, MAX_VAL - 0.12), fontsize=15, fontweight='bold',
            color='#8a6d00',
            arrowprops=dict(arrowstyle='->', color='#8a6d00', lw=1.4))

axins = inset_axes(ax, width="46%", height="46%", loc='center right',
                    bbox_to_anchor=(0.0, -0.05, 0.98, 0.98), bbox_transform=ax.transAxes)
draw(axins)
axins.set_xlim(*ZOOM_XLIM); axins.set_ylim(*ZOOM_YLIM)
axins.set_title(f'Detail: [{ZOOM_XLIM[0]}, {ZOOM_XLIM[1]}]', fontsize=12)
axins.grid(True, alpha=0.3, ls='--')
axins.tick_params(axis='both', which='major', labelsize=11)
mark_inset(ax, axins, loc1=3, loc2=4, fc="none", ec="0.4", lw=1.2)

plt.tight_layout()
png_path = OUT_DIR / 'threshold_sensitivity_recency_proof.png'
svg_path = OUT_DIR / 'threshold_sensitivity_recency_proof.svg'
fig.savefig(png_path, dpi=150, bbox_inches='tight')
fig.savefig(svg_path, bbox_inches='tight')
plt.close()
print(f'Saved: {png_path}')
print(f'Saved: {svg_path}')
