"""
Regenerate global SHAP bar chart showing only static features (like reference image).
Also generate a combined view: TC_all + DM_all + each static feature.
Reads from already-saved grouped_shap.csv — no GPU needed.
"""

import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

SHAP_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness/shap')
plt.rcParams.update({'savefig.dpi': 200, 'font.size': 12,
                     'axes.titlesize': 13, 'axes.labelsize': 12})

df = pd.read_csv(SHAP_DIR / 'grouped_shap.csv')

TEMPORAL = {'TC (all timesteps)', 'DM (all timesteps)'}
static_df = df[~df['group'].isin(TEMPORAL)].sort_values('mean_abs_shap', ascending=True).reset_index(drop=True)
full_df   = df.sort_values('mean_abs_shap', ascending=True).reset_index(drop=True)

# ── 1. Static features only (matches reference image style) ──────────────────
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(static_df['group'], static_df['mean_abs_shap'], color='#2F7BBF', alpha=0.90)
ax.set_xlabel('mean(|SHAP|) for P(class=1)', fontsize=12)
ax.set_title('Global SHAP importance (static features)', fontsize=13)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.xaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
fig.tight_layout()
out = SHAP_DIR / 'global_shap_static_only.png'
fig.savefig(out, bbox_inches='tight')
plt.close()
print(f'Saved: {out}')

# ── 2. Full grouped view: TC_all + DM_all highlighted + static ───────────────
colors = ['#E07B54' if g == 'TC (all timesteps)'
          else '#55A868' if g == 'DM (all timesteps)'
          else '#2F7BBF'
          for g in full_df['group']]

fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(full_df['group'], full_df['mean_abs_shap'], color=colors, alpha=0.90)
ax.set_xlabel('mean(|SHAP|) for P(class=1)', fontsize=12)
ax.set_title('Global SHAP importance — DRAG-Net', fontsize=13)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#E07B54', label='TC (temporal)'),
                   Patch(facecolor='#55A868', label='DM (temporal)'),
                   Patch(facecolor='#2F7BBF', label='Static features')]
ax.legend(handles=legend_elements, fontsize=10, loc='lower right')
fig.tight_layout()
out2 = SHAP_DIR / 'global_shap_grouped_full.png'
fig.savefig(out2, bbox_inches='tight')
plt.close()
print(f'Saved: {out2}')
