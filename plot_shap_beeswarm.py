"""
Generate SHAP beeswarm plot for DRAG-Net from saved shap_values_raw.npy.
Rebuilds the explain_set feature vectors using the same seed/split as run_shap_dragnet.py.
No GPU / model needed.
"""

import ast, numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap

# ── CONFIG (must match run_shap_dragnet.py) ───────────────────────────────────
CSV_PATH      = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SHAP_DIR      = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness/shap')
MAX_FIXED_LEN = 64
T_EFF         = 32
LABEL_MAP     = {0: 0, 1: 1, 2: 1}
BIN_COL       = '_binary_label'
BG_PER_CLASS  = 5
EXP_PER_CLASS = 10
RANDOM_SEED   = 42
rng = np.random.default_rng(RANDOM_SEED)

# ── FEATURE NAMES ─────────────────────────────────────────────────────────────
def resolve_lon(df):
    for c in ['Longtitude', 'Longitude']:
        if c in df.columns: return c
    raise ValueError

def get_static_cols(df):
    lon = resolve_lon(df)
    cands = ['Latitude', lon, 'Area Type', 'Dist_km', 'Avg_House_Price',
             'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
             'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    return [c for c in cands if c in df.columns]

def to_fixed(v, L):
    try: a = ast.literal_eval(str(v)); a = [float(x) for x in a]
    except: a = []
    return np.asarray(a[:L] if len(a) >= L else a + [0.]*(L-len(a)), dtype=np.float32)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print('Loading CSV...')
df = pd.read_csv(CSV_PATH)
df.columns = [str(c).strip() for c in df.columns]
df[BIN_COL] = df['label'].map(LABEL_MAP)
df = df.dropna(subset=[BIN_COL, 'Traffic Congestion', 'Demand']).copy().reset_index(drop=True)
df[BIN_COL] = df[BIN_COL].astype(int)
sc = get_static_cols(df)

months = sorted(df['month'].unique().tolist())
tr_idx = df.index[df['month'].isin(set(months[:6]))].to_numpy()
te_idx = df.index[df['month'].isin(set(months[9:]))].to_numpy()

tc_raw = np.stack([to_fixed(v, MAX_FIXED_LEN) for v in df['Traffic Congestion']])
dm_raw = np.stack([to_fixed(v, MAX_FIXED_LEN) for v in df['Demand']])
tc_sc  = StandardScaler().fit(tc_raw[tr_idx].reshape(-1,1))
dm_sc  = StandardScaler().fit(dm_raw[tr_idx].reshape(-1,1))
tc_s   = tc_sc.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
dm_s   = dm_sc.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

st_raw = df[sc].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan).fillna(0.).values.astype(np.float32)
st_sc  = StandardScaler().fit(st_raw[tr_idx])
st_s   = st_sc.transform(st_raw).astype(np.float32)

# ── REBUILD EXPLAIN SET ───────────────────────────────────────────────────────
test_samples = []
for row_i in te_idx:
    flat  = np.concatenate([tc_s[row_i, :T_EFF], dm_s[row_i, :T_EFF], st_s[row_i]]).astype(np.float32)
    label = int(df[BIN_COL].iloc[row_i])
    test_samples.append((flat, label))

samples_c0 = [s for s in test_samples if s[1] == 0]
samples_c1 = [s for s in test_samples if s[1] == 1]
exp_c0 = rng.choice(len(samples_c0), min(EXP_PER_CLASS, len(samples_c0)), replace=False)
exp_c1 = rng.choice(len(samples_c1), min(EXP_PER_CLASS, len(samples_c1)), replace=False)
# consume the bg rng calls to stay in sync with run_shap_dragnet.py
_bg_c0 = rng.choice(len(samples_c0), min(BG_PER_CLASS, len(samples_c0)), replace=False)
_bg_c1 = rng.choice(len(samples_c1), min(BG_PER_CLASS, len(samples_c1)), replace=False)

explain_set = [samples_c0[i] for i in exp_c0] + [samples_c1[i] for i in exp_c1]
X_explain   = np.stack([s[0] for s in explain_set])  # [20, 77]
labels      = np.array([s[1] for s in explain_set])

# ── FEATURE NAMES ─────────────────────────────────────────────────────────────
FEAT_NAMES = ([f'TC_{t}' for t in range(T_EFF)] +
              [f'DM_{t}' for t in range(T_EFF)] + sc)

# ── LOAD SAVED SHAP VALUES ───────────────────────────────────────────────────
shap_vals = np.load(SHAP_DIR / 'shap_values_raw.npy')   # [20, 77]
print(f'SHAP array: {shap_vals.shape}  Feature array: {X_explain.shape}')

# Build shap.Explanation object
explanation = shap.Explanation(
    values       = shap_vals,
    data         = X_explain,
    feature_names= FEAT_NAMES,
)

# ── BEESWARM PLOT ─────────────────────────────────────────────────────────────
plt.rcParams.update({'font.size': 12, 'figure.dpi': 150, 'savefig.dpi': 200})

shap.plots.beeswarm(explanation, max_display=20, show=False)
fig = plt.gcf(); fig.set_size_inches(8, 9)
plt.title('SHAP Beeswarm — DRAG-Net (Top 20 Features)', fontsize=13, fontweight='bold')
plt.tight_layout()
out = SHAP_DIR / 'beeswarm_top20.png'
fig.savefig(out, bbox_inches='tight', dpi=200)
plt.close()
print(f'Saved: {out}')

# ── BEESWARM split by class ───────────────────────────────────────────────────
for cls, name in [(0, 'non_congested'), (1, 'congested')]:
    mask = labels == cls
    if mask.sum() == 0: continue
    exp_cls = shap.Explanation(
        values       = shap_vals[mask],
        data         = X_explain[mask],
        feature_names= FEAT_NAMES,
    )
    shap.plots.beeswarm(exp_cls, max_display=20, show=False)
    fig = plt.gcf(); fig.set_size_inches(8, 9)
    plt.title(f'SHAP Beeswarm — {name} (c={cls})', fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = SHAP_DIR / f'beeswarm_{name}.png'
    fig.savefig(out, bbox_inches='tight', dpi=200)
    plt.close()
    print(f'Saved: {out}')

print('Done.')
