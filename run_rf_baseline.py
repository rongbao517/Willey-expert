# -*- coding: utf-8 -*-
"""
Random Forest baseline for site selection — grid split evaluation.
Two variants:
  RF-Static   : only truly static per-grid features (lat/lon/area type/dist/house price)
  RF-Static+TS: static + TC/DM time-series summary stats (aggregated per grid across months)

One prediction per grid (grid-level, not row-level), same 60/20/20 stratified grid split as v2/v3.
"""

import ast, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    balanced_accuracy_score, accuracy_score, confusion_matrix,
)

warnings.filterwarnings('ignore')

CSV_PATH  = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SEED      = 42
LABEL_MAP = {0: 0, 1: 1, 2: 1}
GRID_COL  = 'Grid ID'
LABEL_COL = 'label'
BIN_COL   = '_binary_label'
SEQ_TC    = 'Traffic Congestion'
SEQ_DM    = 'Demand'

STATIC_COLS = ['Latitude', 'Longtitude', 'Dist_km', 'Avg_House_Price', 'Area Type']

# ── load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
df.columns = [str(c).strip() for c in df.columns]
df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP).astype(int)

# encode Area Type
le = LabelEncoder()
df['Area Type'] = le.fit_transform(df['Area Type'].astype(str))

# ── parse time-series summary stats ──────────────────────────────────────────
def parse_seq(v):
    try:
        p = ast.literal_eval(str(v))
        return np.array([float(x) for x in p], dtype=np.float32) if isinstance(p, (list,tuple)) else np.zeros(48)
    except:
        return np.zeros(48)

def seq_stats(series_col):
    """Returns mean/std/max/min of each row's sequence → shape (n_rows, 4)."""
    seqs = np.stack([parse_seq(v) for v in df[series_col]])
    return np.stack([seqs.mean(1), seqs.std(1), seqs.max(1), seqs.min(1)], axis=1)

print('Parsing TC/DM sequences...')
tc_stats = seq_stats(SEQ_TC)   # (23088, 4)
dm_stats = seq_stats(SEQ_DM)   # (23088, 4)

# ── build per-grid features ───────────────────────────────────────────────────
# Static features: take first row per grid (same value across all months)
# TS stats: mean across 12 months per grid
static_mat = df[STATIC_COLS].apply(pd.to_numeric, errors='coerce').fillna(0.).values

df_feat = df[[GRID_COL, BIN_COL]].copy()
for i, col in enumerate(STATIC_COLS):
    df_feat[col] = static_mat[:, i]
for i, name in enumerate(['tc_mean','tc_std','tc_max','tc_min']):
    df_feat[name] = tc_stats[:, i]
for i, name in enumerate(['dm_mean','dm_std','dm_max','dm_min']):
    df_feat[name] = dm_stats[:, i]

# aggregate to grid level (mean across months; static cols are identical so mean = value)
grid_df = df_feat.groupby(GRID_COL).agg(
    label=(BIN_COL, 'first'),
    **{c: (c, 'mean') for c in STATIC_COLS},
    **{c: (c, 'mean') for c in ['tc_mean','tc_std','tc_max','tc_min',
                                  'dm_mean','dm_std','dm_max','dm_min']}
).reset_index()

print(f'Grid-level dataset: {len(grid_df)} grids  |  class-0: {(grid_df["label"]==0).sum()}  class-1: {(grid_df["label"]==1).sum()}')

# ── same grid split as v2/v3 (seed=42, 60/20/20 stratified) ──────────────────
c0_grids = grid_df[grid_df['label']==0][GRID_COL].values
c1_grids = grid_df[grid_df['label']==1][GRID_COL].values

rng = np.random.default_rng(SEED)
c0_grids = c0_grids.copy(); c1_grids = c1_grids.copy()
rng.shuffle(c0_grids); rng.shuffle(c1_grids)

def split_arr(a, val_f=0.2, test_f=0.2):
    n = len(a)
    nv = max(1, round(n*val_f))
    nt = max(1, round(n*test_f))
    return a[nv+nt:], a[:nv], a[nv:nv+nt]   # train, val, test

tr0, va0, te0 = split_arr(c0_grids)
tr1, va1, te1 = split_arr(c1_grids)
tr_grids = set(tr0)|set(tr1)
te_grids = set(te0)|set(te1)

print(f'Split — train: {len(tr_grids)} ({len(tr0)} c0)  '
      f'test: {len(te_grids)} ({len(te0)} c0)')

tr_df = grid_df[grid_df[GRID_COL].isin(tr_grids)].reset_index(drop=True)
te_df = grid_df[grid_df[GRID_COL].isin(te_grids)].reset_index(drop=True)

y_tr = tr_df['label'].values
y_te = te_df['label'].values

static_feat_cols = STATIC_COLS
ts_feat_cols     = ['tc_mean','tc_std','tc_max','tc_min','dm_mean','dm_std','dm_max','dm_min']

X_tr_static = tr_df[static_feat_cols].values
X_te_static = te_df[static_feat_cols].values
X_tr_full   = tr_df[static_feat_cols + ts_feat_cols].values
X_te_full   = te_df[static_feat_cols + ts_feat_cols].values

# ── metrics helper ────────────────────────────────────────────────────────────
def report(name, y_true, y_pred):
    print(f'\n  [{name}]')
    print(f'  Confusion:\n  {confusion_matrix(y_true, y_pred, labels=[0,1])}')
    m = dict(
        f1_macro   = f1_score(y_true, y_pred, average='macro', zero_division=0),
        f1_0       = f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        f1_1       = f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        prec_0     = precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        rec_0      = recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        balanced_acc = balanced_accuracy_score(y_true, y_pred),
        acc        = accuracy_score(y_true, y_pred),
    )
    print(f'  F1_macro={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  '
          f'Prec_c0={m["prec_0"]:.4f}  Rec_c0={m["rec_0"]:.4f}  Bal={m["balanced_acc"]:.4f}')
    return m

# ── RF-Static ─────────────────────────────────────────────────────────────────
print('\n' + '='*60)
print('RF-Static (lat/lon/area type/dist/house price only)')
print('='*60)
rf_static = RandomForestClassifier(
    n_estimators=500, class_weight='balanced', random_state=SEED, n_jobs=-1)
rf_static.fit(X_tr_static, y_tr)
pred_static = rf_static.predict(X_te_static)
m_static = report('RF-Static', y_te, pred_static)

# ── RF-Static+TS ──────────────────────────────────────────────────────────────
print('\n' + '='*60)
print('RF-Static+TS (static + TC/DM summary stats)')
print('='*60)
rf_full = RandomForestClassifier(
    n_estimators=500, class_weight='balanced', random_state=SEED, n_jobs=-1)
rf_full.fit(X_tr_full, y_tr)
pred_full = rf_full.predict(X_te_full)
m_full = report('RF-Static+TS', y_te, pred_full)

# ── feature importance (RF-Static+TS) ────────────────────────────────────────
print('\nFeature importances (RF-Static+TS):')
feat_names = static_feat_cols + ts_feat_cols
importances = rf_full.feature_importances_
for name, imp in sorted(zip(feat_names, importances), key=lambda x: -x[1]):
    print(f'  {name:<20} {imp:.4f}')

# ── summary table ─────────────────────────────────────────────────────────────
print('\n' + '='*75)
print('SUMMARY — Grid Split RF Baselines vs Deep Models (v2 results)')
print('='*75)
print(f"{'Model':<22} {'F1_macro':>9} {'F1_c0':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('-'*75)

deep_results = [
    ('STGCN',              0.5452, 0.1287, 0.1529, 0.1111, 0.5398),
    ('DualRNN',            0.5403, 0.1215, 0.1341, 0.1111, 0.5372),
    ('GAT',                0.5301, 0.1670, 0.1063, 0.3889, 0.6106),
    ('AGG-DGRU',           0.4972, 0.0311, 0.0472, 0.0231, 0.4996),
]
for name, fm, f0, p0, r0, ba in deep_results:
    print(f"  {name:<20} {fm:>9.4f} {f0:>7.4f} {p0:>9.4f} {r0:>8.4f} {ba:>9.4f}")

print('-'*75)
for name, m in [('RF-Static', m_static), ('RF-Static+TS', m_full)]:
    print(f"  {name:<20} {m['f1_macro']:>9.4f} {m['f1_0']:>7.4f} "
          f"{m['prec_0']:>9.4f} {m['rec_0']:>8.4f} {m['balanced_acc']:>9.4f}")
print('='*75)
