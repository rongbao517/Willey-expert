# -*- coding: utf-8 -*-
"""
Robustness tests for DualRNN under missing data and outlier scenarios.

Three corruption types applied to TC and DM sequences:
  1. Missing data  — randomly zero out time steps (rates: 0–50%)
  2. Gaussian noise — add N(0,σ²) to normalized sequences (σ: 0–3.0)
  3. Point outliers — replace % of steps with ±5σ extreme values (rates: 0–30%)

Each (scenario × level) is run with N_SEEDS random seeds to get mean ± std.
Results saved to saved_models_robustness/ — existing checkpoints untouched.
"""

import os, ast, random
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)

# ── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH  = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
CKPT_PATH = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn/dual_rnn_server_val_f1_macro_1.0000.pt'
SAVE_DIR  = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness'

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42
N_SEEDS     = 10          # corruption seeds per (scenario, level)
BATCH_SIZE  = 256

# Corruption levels
MISSING_RATES    = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
NOISE_SIGMAS     = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
OUTLIER_RATES    = [0.0, 0.05, 0.10, 0.20, 0.30]
OUTLIER_MAGNITUDE = 5.0   # ± n × σ for point outliers

SPLIT_MODE = 'time'; TEST_SIZE = 0.2; VAL_SIZE = 0.2
LABEL_MAP  = {0: 0, 1: 1, 2: 1}

LAT_COL            = 'Latitude'
LON_COL_CANDIDATES = ['Longtitude', 'Longitude']
GRID_COL           = 'Grid ID'
MONTH_COL          = 'month'
LABEL_COL          = 'label'
SEQ_COL_TC         = 'Traffic Congestion'
SEQ_COL_DM         = 'Demand'
BINARY_LABEL_COL   = '_binary_label'

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')
print(f'Checkpoint: {CKPT_PATH}')

# ── SEED ────────────────────────────────────────────────────────────────────
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

set_seed(RANDOM_SEED)

# ── DATA HELPERS ─────────────────────────────────────────────────────────────
def resolve_lon(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError('Longitude not found')

def parse_list(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v))
        return p if isinstance(p, (list, tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in parse_list(v)]
    return np.asarray(arr[:L] if len(arr) >= L else arr + [0.]*(L-len(arr)), dtype=np.float32)

def load_df(path):
    df = pd.read_csv(path); df.columns = [str(c).strip() for c in df.columns]
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
    return df

def _split_once(idx, labels, ts, seed):
    idx = np.asarray(idx)
    ll  = np.asarray(labels).astype(int)[idx]
    cnt = np.bincount(ll, minlength=2)
    st  = ll if (len(np.unique(ll)) == 2 and np.all(cnt >= 2)) else None
    try:    return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True, stratify=st)
    except: return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True)

def time_split(df):
    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_te = max(1, int(np.ceil(len(months)*TEST_SIZE)))
    n_va = max(1, int(np.ceil(len(months)*VAL_SIZE)))
    if len(months) >= n_te+n_va+1:
        te_m = set(months[-n_te:]); va_m = set(months[-(n_te+n_va):-n_te])
        tr_m = set(months[:-(n_te+n_va)])
        tr = df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
        va = df.index[df[MONTH_COL].isin(va_m)].to_numpy()
        te = df.index[df[MONTH_COL].isin(te_m)].to_numpy()
        if min(len(tr),len(va),len(te)) > 0:
            print(f'Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')
            return tr, va, te
    labels = df[BINARY_LABEL_COL].values.astype(int)
    tv, te = _split_once(np.arange(len(df)), labels, TEST_SIZE, RANDOM_SEED)
    vr = min(max(VAL_SIZE/max(1e-12,1-TEST_SIZE),1e-6),1-1e-6)
    tr, va = _split_once(tv, labels, vr, RANDOM_SEED+1)
    return tr, va, te

# ── DATASET ──────────────────────────────────────────────────────────────────
class UAMSeqDataset(Dataset):
    def __init__(self, df, sc, L, scaler):
        self.tc = np.stack([to_fixed(x, L) for x in df[SEQ_COL_TC]])   # [N, L]
        self.dm = np.stack([to_fixed(x, L) for x in df[SEQ_COL_DM]])   # [N, L]
        raw = df[sc].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
        self.st = scaler.transform(raw).astype(np.float32)              # [N, D]
        self.y  = df[BINARY_LABEL_COL].astype(int).values
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return (torch.tensor(self.tc[i]).unsqueeze(-1),
                torch.tensor(self.dm[i]).unsqueeze(-1),
                torch.tensor(self.st[i]),
                torch.tensor(self.y[i]).long())

# ── MODEL ────────────────────────────────────────────────────────────────────
class DualRNNClassifier(nn.Module):
    def __init__(self, rnn_type, hidden_size, num_layers, bidirectional,
                 dropout, static_dim, mlp_hidden, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type == 'lstm' else nn.GRU
        kw  = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                   dropout=dropout if num_layers > 1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw); self.rnn_dm = RNN(1, hidden_size, **kw)
        rod = hidden_size*(2 if bidirectional else 1)
        self.mlp = nn.Sequential(
            nn.Linear(rod*2+static_dim, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes))
    def forward(self, tc, dm, st):
        return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],
                                   self.rnn_dm(dm)[0][:,-1,:], st], 1))

# ── CORRUPTION FUNCTIONS ──────────────────────────────────────────────────────
def corrupt_missing(tc, dm, rate, seed, target='both'):
    """Randomly zero out `rate` fraction of time steps."""
    if rate == 0.: return tc, dm
    rng = np.random.default_rng(seed)
    tc_out, dm_out = tc.clone(), dm.clone()
    N, L, _ = tc.shape
    n_mask = max(1, int(L * rate))
    for i in range(N):
        if target in ('tc', 'both'):
            idx = rng.choice(L, n_mask, replace=False)
            tc_out[i, idx, 0] = 0.
        if target in ('dm', 'both'):
            idx = rng.choice(L, n_mask, replace=False)
            dm_out[i, idx, 0] = 0.
    return tc_out, dm_out

def corrupt_noise(tc, dm, sigma, seed, target='both'):
    """Add Gaussian noise N(0, sigma²) to normalized sequences."""
    if sigma == 0.: return tc, dm
    torch.manual_seed(seed)
    tc_out, dm_out = tc.clone(), dm.clone()
    if target in ('tc', 'both'):
        tc_out = tc_out + sigma * torch.randn_like(tc_out)
    if target in ('dm', 'both'):
        dm_out = dm_out + sigma * torch.randn_like(dm_out)
    return tc_out, dm_out

def corrupt_outlier(tc, dm, rate, seed, target='both', magnitude=OUTLIER_MAGNITUDE):
    """Replace `rate` fraction of time steps with ±magnitude extreme values."""
    if rate == 0.: return tc, dm
    rng = np.random.default_rng(seed)
    tc_out, dm_out = tc.clone(), dm.clone()
    N, L, _ = tc.shape
    n_out = max(1, int(L * rate))
    for i in range(N):
        if target in ('tc', 'both'):
            idx  = rng.choice(L, n_out, replace=False)
            sign = rng.choice([-1., 1.], n_out)
            tc_out[i, idx, 0] = torch.tensor(sign * magnitude, dtype=torch.float32)
        if target in ('dm', 'both'):
            idx  = rng.choice(L, n_out, replace=False)
            sign = rng.choice([-1., 1.], n_out)
            dm_out[i, idx, 0] = torch.tensor(sign * magnitude, dtype=torch.float32)
    return tc_out, dm_out

# ── METRICS ──────────────────────────────────────────────────────────────────
def metrics(yt, yp):
    yt, yp = np.asarray(yt).astype(int), np.asarray(yp).astype(int)
    return {
        'acc':          float(accuracy_score(yt, yp)),
        'balanced_acc': float(balanced_accuracy_score(yt, yp)),
        'f1_macro':     float(f1_score(yt, yp, average='macro', zero_division=0)),
        'f1_0':         float(f1_score(yt, yp, pos_label=0, zero_division=0)),
        'f1_pos':       float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        'precision_0':  float(precision_score(yt, yp, pos_label=0, zero_division=0)),
        'recall_0':     float(recall_score(yt, yp, pos_label=0, zero_division=0)),
    }

# ── EVALUATE WITH CORRUPTION ─────────────────────────────────────────────────
@torch.no_grad()
def evaluate_corrupted(model, dataset, corrupt_fn, threshold=0.5):
    """Apply corruption to batches and evaluate."""
    model.eval()
    probs, gts = [], []
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    for tc, dm, st, y in loader:
        tc_c, dm_c = corrupt_fn(tc, dm)
        tc_c, dm_c, st = tc_c.to(DEVICE), dm_c.to(DEVICE), st.to(DEVICE)
        p = torch.softmax(model(tc_c, dm_c, st), 1)[:, 1].cpu().numpy()
        probs.append(p); gts.append(y.numpy())
    p_all = np.concatenate(probs); y_all = np.concatenate(gts)
    return y_all, (p_all >= threshold).astype(int)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print('\nLoading data...')
df = load_df(CSV_PATH)
tr_idx, va_idx, te_idx = time_split(df)
df_tr = df.iloc[tr_idx].copy().reset_index(drop=True)
df_te = df.iloc[te_idx].copy().reset_index(drop=True)
print(f'Test set: {len(df_te)} samples')

# ── LOAD MODEL ────────────────────────────────────────────────────────────────
print(f'\nLoading checkpoint: {CKPT_PATH}')
ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
p    = ckpt['params']
sc   = ckpt['static_cols']
L    = p['fixed_len']

scaler = StandardScaler().fit(
    df_tr[sc].apply(pd.to_numeric, errors='coerce')
    .replace([np.inf,-np.inf], np.nan).fillna(0.).values)

ds_test = UAMSeqDataset(df_te, sc, L, scaler)
static_dim = ds_test.st.shape[1]

model = DualRNNClassifier(
    rnn_type=p['rnn_type'], hidden_size=p['hidden_size'],
    num_layers=p['num_layers'], bidirectional=p['bidirectional'],
    dropout=p['dropout'], static_dim=static_dim, mlp_hidden=p['mlp_hidden'],
).to(DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f'Model loaded. Params: {sum(x.numel() for x in model.parameters()):,}')

# Determine threshold from checkpoint or use 0.5
threshold = float(ckpt.get('best_threshold', 0.5))
print(f'Using threshold: {threshold:.3f}')

# ── BASELINE (no corruption) ──────────────────────────────────────────────────
y_true, y_pred = evaluate_corrupted(model, ds_test, lambda tc,dm: (tc,dm), threshold)
baseline = metrics(y_true, y_pred)
print(f'\nBaseline (clean): f1_macro={baseline["f1_macro"]:.4f}  '
      f'f1_0={baseline["f1_0"]:.4f}  balanced_acc={baseline["balanced_acc"]:.4f}')

# ── RUN ALL SCENARIOS ─────────────────────────────────────────────────────────
all_rows = []

def run_scenario(scenario_name, target, level_name, level_values, corrupt_fn_factory):
    print(f'\n--- {scenario_name} | target={target} ---')
    for level in level_values:
        seed_results = []
        for seed in range(N_SEEDS):
            corrupt_fn = corrupt_fn_factory(level, seed + RANDOM_SEED, target)
            yt, yp = evaluate_corrupted(model, ds_test, corrupt_fn, threshold)
            m = metrics(yt, yp)
            seed_results.append(m)
        # Aggregate
        row = {'scenario': scenario_name, 'target': target, level_name: level}
        for key in seed_results[0]:
            vals = [r[key] for r in seed_results]
            row[f'{key}_mean'] = float(np.mean(vals))
            row[f'{key}_std']  = float(np.std(vals))
        all_rows.append(row)
        print(f"  {level_name}={level:.2f} | "
              f"f1_macro={row['f1_macro_mean']:.4f}±{row['f1_macro_std']:.4f} | "
              f"f1_0={row['f1_0_mean']:.4f}±{row['f1_0_std']:.4f} | "
              f"balanced_acc={row['balanced_acc_mean']:.4f}±{row['balanced_acc_std']:.4f}")

# 1. Missing data
for target in ['tc', 'dm', 'both']:
    run_scenario('missing_data', target, 'missing_rate', MISSING_RATES,
                 lambda rate, seed, tgt: (lambda tc, dm: corrupt_missing(tc, dm, rate, seed, tgt)))

# 2. Gaussian noise
for target in ['tc', 'dm', 'both']:
    run_scenario('gaussian_noise', target, 'sigma', NOISE_SIGMAS,
                 lambda sigma, seed, tgt: (lambda tc, dm: corrupt_noise(tc, dm, sigma, seed, tgt)))

# 3. Point outliers
for target in ['tc', 'dm', 'both']:
    run_scenario('point_outliers', target, 'outlier_rate', OUTLIER_RATES,
                 lambda rate, seed, tgt: (lambda tc, dm: corrupt_outlier(tc, dm, rate, seed, tgt)))

# ── SAVE RESULTS ─────────────────────────────────────────────────────────────
results_df = pd.DataFrame(all_rows)
csv_path = str(Path(SAVE_DIR) / 'robustness_results.csv')
results_df.to_csv(csv_path, index=False)
print(f'\nResults saved: {csv_path}')
print(results_df.head(10).to_string(index=False))

# ── PLOTS ────────────────────────────────────────────────────────────────────
COLORS  = {'tc': '#4C72B0', 'dm': '#E07B54', 'both': '#55A868'}
METRICS = [('f1_macro', 'Macro-F1'), ('f1_0', 'F1 (Class 0)'), ('balanced_acc', 'Balanced Acc')]

def plot_scenario(scenario, level_col, x_label, level_values, filename):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(f'DualRNN Robustness — {scenario.replace("_"," ").title()}',
                 fontsize=13, fontweight='bold')
    sub = results_df[results_df['scenario'] == scenario]
    for ax, (metric, title) in zip(axes, METRICS):
        # Baseline reference line
        ax.axhline(baseline[metric], color='gray', ls=':', lw=1.5, label='Baseline (clean)')
        for tgt, color in COLORS.items():
            row = sub[sub['target'] == tgt].sort_values(level_col)
            x   = row[level_col].values
            mu  = row[f'{metric}_mean'].values
            sd  = row[f'{metric}_std'].values
            ax.plot(x, mu, 'o-', color=color, lw=1.8, ms=5, label=f'target={tgt}')
            ax.fill_between(x, mu-sd, mu+sd, color=color, alpha=0.12)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel(x_label); ax.set_ylabel(title)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, ls='--')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.legend(fontsize=8, loc='lower left')
    plt.tight_layout()
    fig.savefig(str(Path(SAVE_DIR) / filename), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved: {filename}')

plot_scenario('missing_data',   'missing_rate', 'Missing Rate',   MISSING_RATES, 'robustness_missing_data.png')
plot_scenario('gaussian_noise', 'sigma',        'Noise σ',        NOISE_SIGMAS,  'robustness_gaussian_noise.png')
plot_scenario('point_outliers', 'outlier_rate', 'Outlier Rate',   OUTLIER_RATES, 'robustness_point_outliers.png')

# ── SUMMARY TABLE ─────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('SUMMARY — degradation at worst level vs baseline (target=both)')
print('='*70)
summary_rows = []
for scenario, level_col, worst_level in [
    ('missing_data',   'missing_rate', 0.5),
    ('gaussian_noise', 'sigma',        3.0),
    ('point_outliers', 'outlier_rate', 0.3),
]:
    sub = results_df[(results_df['scenario'] == scenario) &
                     (results_df['target'] == 'both')]
    row_worst = sub[sub[level_col] == worst_level].iloc[0]
    for metric, title in METRICS:
        delta = row_worst[f'{metric}_mean'] - baseline[metric]
        summary_rows.append({
            'Scenario': scenario.replace('_',' ').title(),
            'Metric': title,
            'Baseline': round(baseline[metric], 4),
            f'At worst level': round(row_worst[f'{metric}_mean'], 4),
            'Δ': round(delta, 4),
        })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))
summary_df.to_csv(str(Path(SAVE_DIR) / 'robustness_summary.csv'), index=False)

print('\nDone.')
