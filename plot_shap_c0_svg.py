import numpy as np
import shap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness/shap_c0')

all_shap = np.load(OUT_DIR / 'shap_c0_raw.npy')
all_feat = np.load(OUT_DIR / 'shap_c0_feat.npy')
N_total  = len(all_shap)

FEAT_STAT = ['Latitude', 'Longtitude', 'Area Type', 'Dist_km', 'Avg_House_Price',
             'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
             'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
FEAT_STAT = FEAT_STAT[:all_shap.shape[1]]

plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13})

# ── Beeswarm ──────────────────────────────────────────────────────────────────
exp_all = shap.Explanation(values=all_shap, data=all_feat, feature_names=FEAT_STAT)
shap.plots.beeswarm(exp_all, max_display=len(FEAT_STAT), show=False)
fig = plt.gcf(); fig.set_size_inches(9, 7)
plt.title(f'SHAP Beeswarm — DRAG-Net (class=0, site-selection, n={N_total})',
          fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT_DIR / f'beeswarm_c0_{N_total}.svg', bbox_inches='tight', format='svg')
plt.close()
print(f'Saved: beeswarm_c0_{N_total}.svg')

# ── Global bar ────────────────────────────────────────────────────────────────
mean_abs = np.abs(all_shap).mean(axis=0)
order = np.argsort(mean_abs)
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh([FEAT_STAT[i] for i in order], mean_abs[order], color='#2F7BBF', alpha=0.9)
ax.set_xlabel('mean(|SHAP|) for P(class=0)', fontsize=12)
ax.set_title(f'Global SHAP importance (class=0, n={N_total}) — DRAG-Net', fontsize=13)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
fig.savefig(OUT_DIR / f'global_shap_c0_{N_total}.svg', bbox_inches='tight', format='svg')
plt.close()
print(f'Saved: global_shap_c0_{N_total}.svg')
