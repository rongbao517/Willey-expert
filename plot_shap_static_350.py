"""
Regenerate static-feature SHAP plots from the 350-sample accumulated .npy files.
Read-only w.r.t. .npy files — all outputs use a _350 suffix to avoid overwriting
any previously saved figures.
"""

import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from pathlib import Path

SHAP_DIR = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness/shap')

FEAT_STAT = [
    'Latitude', 'Longtitude', 'Area Type', 'Dist_km', 'Avg_House_Price',
    'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
    'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2',
]

# ── load ──────────────────────────────────────────────────────────────────────
all_shap   = np.load(SHAP_DIR / 'shap_static_raw.npy')    # (350, 13)
all_feat   = np.load(SHAP_DIR / 'shap_static_feat.npy')   # (350, 13)
all_labels = np.load(SHAP_DIR / 'shap_static_labels.npy') # (350,)

N = len(all_labels)
print(f'Loaded: {N} samples  (c0={(all_labels==0).sum()}  c1={(all_labels==1).sum()})')
assert all_shap.shape[1] == len(FEAT_STAT), \
    f'Feature dim mismatch: shap={all_shap.shape[1]} vs names={len(FEAT_STAT)}'

plt.rcParams.update({'savefig.dpi': 200, 'font.size': 12,
                     'axes.titlesize': 13, 'figure.dpi': 100})

def make_exp(sv, fv):
    return shap.Explanation(values=sv, data=fv, feature_names=FEAT_STAT)

# ── beeswarm: all samples ─────────────────────────────────────────────────────
shap.plots.beeswarm(make_exp(all_shap, all_feat),
                    max_display=len(FEAT_STAT), show=False)
fig = plt.gcf(); fig.set_size_inches(9, 7)
plt.title(f'SHAP Beeswarm — DRAG-Net (static features, n={N})',
          fontsize=13, fontweight='bold')
plt.tight_layout()
out = SHAP_DIR / f'beeswarm_static_{N}.png'
fig.savefig(out, bbox_inches='tight'); plt.close()
print(f'Saved: {out}')

# ── beeswarm: per class (suffix _350 to avoid clobbering c0/c1 images) ────────
for cls, tag, title in [(0, 'c0', 'Non-congested (c=0)'),
                         (1, 'c1', 'Congested (c=1)')]:
    mask = all_labels == cls
    if mask.sum() == 0:
        continue
    shap.plots.beeswarm(make_exp(all_shap[mask], all_feat[mask]),
                        max_display=len(FEAT_STAT), show=False)
    fig = plt.gcf(); fig.set_size_inches(9, 7)
    plt.title(f'SHAP Beeswarm — DRAG-Net ({title}, n={mask.sum()})',
              fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = SHAP_DIR / f'beeswarm_static_{tag}_{N}.png'
    fig.savefig(out, bbox_inches='tight'); plt.close()
    print(f'Saved: {out}')

# ── global bar chart ──────────────────────────────────────────────────────────
mean_abs = np.abs(all_shap).mean(axis=0)
order = np.argsort(mean_abs)
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh([FEAT_STAT[i] for i in order], mean_abs[order],
        color='#2F7BBF', alpha=0.9)
ax.set_xlabel('mean(|SHAP|) for P(class=1)', fontsize=12)
ax.set_title(f'Global SHAP importance (static features, n={N}) — DRAG-Net',
             fontsize=13)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
out = SHAP_DIR / f'global_shap_static_{N}.png'
fig.savefig(out, bbox_inches='tight'); plt.close()
print(f'Saved: {out}')

print('\nDone. Existing figures were not modified.')
