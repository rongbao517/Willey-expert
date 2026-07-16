# -*- coding: utf-8 -*-
"""
Robustness evaluation for STTransformer (timesplit checkpoint).
Saves results to saved_models_robustness/robustness_st_timesplit.csv,
then generates a combined robustness plot with:
  DRAG-NET (=AGG-DGRU), STGCN, GAT, STTransformer
  (DualRNN excluded)
Plot saved as saved_models_robustness/robustness_dragnet_vs_baselines.png
"""

import ast, os, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score,
)

# ═══════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════
CSV_PATH   = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
ROB_DIR    = Path('/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness')
ST_CKPT    = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_st_timesplit/best_st_transformer_timesplit.pt'
EXISTING_CSV = ROB_DIR / 'robustness_all_models_recency.csv'

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_FIXED_LEN = 64   # raw array length (same as recency script)
T_ST        = 48     # STTransformer fixed_len
K_NEIGHBORS = 8

MISSING_RATES = [0.0, 0.1, 0.2, 0.3, 0.5]
NOISE_SIGMAS  = [0.0, 0.5, 1.0, 2.0, 3.0]
OUTLIER_RATES = [0.0, 0.05, 0.10, 0.20, 0.30]
OUTLIER_MAG   = 5.0
N_SEEDS       = 5

LABEL_MAP = {0:0, 1:1, 2:1}
LAT_COL   = 'Latitude'; LON_CANDS = ['Longtitude','Longitude']
GRID_COL  = 'Grid ID';  MONTH_COL = 'month'; LABEL_COL = 'label'
SEQ_TC    = 'Traffic Congestion'; SEQ_DM = 'Demand'
BIN_COL   = '_binary_label'

os.makedirs(ROB_DIR, exist_ok=True)
print(f'Device: {DEVICE}')

# ── helpers ────────────────────────────────────────────────────────────
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True

set_seed()

def resolve_lon(df):
    for c in LON_CANDS:
        if c in df.columns: return c
    raise ValueError('Longitude column not found')

def get_static_cols(df):
    lon = resolve_lon(df)
    cands = [LAT_COL, lon, 'Area Type', 'Dist_km', 'Avg_House_Price',
             'month_sin','month_cos','Avg_Temp','Avg_Wind_km_h',
             'Avg_Humidity_%','Avg_Visibility_km','Avg_Cloud_%','Avg_Shortwave_W_m2']
    return [c for c in cands if c in df.columns]

def parse_list(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v))
        return p if isinstance(p, (list,tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in parse_list(v)]
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

def tune_threshold(prob_pos, y_true):
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true, (prob_pos>=th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

def compute_metrics(y_true, y_pred):
    yt, yp = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return dict(
        f1_macro     = f1_score(yt, yp, average='macro', zero_division=0),
        f1_0         = f1_score(yt, yp, pos_label=0, zero_division=0),
        f1_1         = f1_score(yt, yp, pos_label=1, zero_division=0),
        prec_0       = precision_score(yt, yp, pos_label=0, zero_division=0),
        rec_0        = recall_score(yt, yp, pos_label=0, zero_division=0),
        balanced_acc = balanced_accuracy_score(yt, yp),
        acc          = accuracy_score(yt, yp),
    )

# ═══════════════════════════════════════════════════════════════════════
# STTransformer MODEL CLASSES
# ═══════════════════════════════════════════════════════════════════════
class LocalSpatialAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.2):
        super().__init__()
        self.nhead = nhead; self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, neighbor_index):
        bsz, n_nodes, dim = x.shape
        k_count = neighbor_index.shape[1]
        q = self.q_proj(x).view(bsz, n_nodes, self.nhead, self.head_dim)
        k = self.k_proj(x).view(bsz, n_nodes, self.nhead, self.head_dim)
        v = self.v_proj(x).view(bsz, n_nodes, self.nhead, self.head_dim)
        valid_mask = neighbor_index >= 0
        safe_ni = neighbor_index.clamp(min=0)
        k_nb = k[:, safe_ni, :, :]
        v_nb = v[:, safe_ni, :, :]
        scores = (q.unsqueeze(2) * k_nb).sum(-1) * self.scale
        scores = scores.masked_fill(~valid_mask.view(1, n_nodes, k_count, 1), -1e9)
        attn = self.dropout(torch.softmax(scores, dim=2))
        out = (attn.unsqueeze(-1) * v_nb).sum(dim=2)
        return self.out_proj(out.reshape(bsz, n_nodes, dim))


class LocalSpatialTransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = LocalSpatialAttention(d_model, nhead, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model))
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, neighbor_index):
        x = x + self.drop1(self.attn(self.norm1(x), neighbor_index))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class STTransformerNoLeakBinaryClassifier(nn.Module):
    def __init__(self, dynamic_channels, static_dim, max_len=48, d_model=64,
                 nhead=4, num_temporal_layers=1, num_spatial_layers=2,
                 dim_feedforward=128, dropout=0.2, num_classes=2):
        super().__init__()
        self.max_len = max_len; self.d_model = d_model
        self.dynamic_proj = nn.Linear(dynamic_channels, d_model)
        self.static_proj  = nn.Linear(static_dim, d_model)
        self.time_embedding = nn.Parameter(torch.randn(1, 1, max_len, d_model) * 0.02)
        self.input_norm   = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True, activation='gelu')
        self.temporal_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_temporal_layers)
        self.spatial_blocks   = nn.ModuleList([
            LocalSpatialTransformerBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x_dyn, x_static, neighbor_index):
        bsz, n_nodes, steps, _ = x_dyn.shape
        dyn_emb    = self.dynamic_proj(x_dyn)
        static_emb = self.static_proj(x_static).unsqueeze(2)
        x = dyn_emb + static_emb + self.time_embedding[:, :, :steps, :]
        x = self.input_norm(x)
        x = x.reshape(bsz * n_nodes, steps, self.d_model)
        x = self.temporal_encoder(x)
        node_repr = x.mean(dim=1).reshape(bsz, n_nodes, self.d_model)
        for blk in self.spatial_blocks:
            node_repr = blk(node_repr, neighbor_index)
        return self.classifier(node_repr)


# ═══════════════════════════════════════════════════════════════════════
# DATA PREPARATION (time split: months 1-6 / 7-9 / 10-12)
# ═══════════════════════════════════════════════════════════════════════
print('\nLoading data...')
df = pd.read_csv(CSV_PATH)
df.columns = [str(c).strip() for c in df.columns]
df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
df = df.dropna(subset=[BIN_COL, SEQ_TC, SEQ_DM]).copy().reset_index(drop=True)
df[BIN_COL] = df[BIN_COL].astype(int)

sc      = get_static_cols(df)
lon_col = resolve_lon(df)
print(f'Rows: {len(df)}  static cols: {len(sc)}')

months = sorted(df[MONTH_COL].unique().tolist())
tr_m = set(months[:6]); va_m = set(months[6:9]); te_m = set(months[9:])
tr_idx = df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
va_idx = df.index[df[MONTH_COL].isin(va_m)].to_numpy()
te_idx = df.index[df[MONTH_COL].isin(te_m)].to_numpy()
print(f'Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')

# Scalers (fit on train)
static_raw = (df[sc].apply(pd.to_numeric, errors='coerce')
              .replace([np.inf,-np.inf], np.nan).fillna(0.).values.astype(np.float32))
static_scaler = StandardScaler().fit(static_raw[tr_idx])
static_sc     = static_scaler.transform(static_raw).astype(np.float32)

tc_raw = np.stack([to_fixed(v, MAX_FIXED_LEN) for v in df[SEQ_TC]])
dm_raw = np.stack([to_fixed(v, MAX_FIXED_LEN) for v in df[SEQ_DM]])
tc_scaler = StandardScaler().fit(tc_raw[tr_idx].reshape(-1,1))
dm_scaler = StandardScaler().fit(dm_raw[tr_idx].reshape(-1,1))
tc_sc = tc_scaler.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
dm_sc = dm_scaler.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

# Panel layout (all months × all grids)
grid_info = (df[[GRID_COL, LAT_COL, lon_col]]
             .drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True))
grid_ids  = grid_info[GRID_COL].tolist()
gmap  = {g:i for i,g in enumerate(grid_ids)}
mmap  = {m:i for i,m in enumerate(months)}
N, D, M = len(grid_ids), len(sc), len(months)

X_dyn_np    = np.zeros((M, N, MAX_FIXED_LEN, 2), dtype=np.float32)
X_static_np = np.zeros((M, N, D),               dtype=np.float32)
y_np        = np.full( (M, N), -1,              dtype=np.int64)
va_mask_np  = np.zeros((M, N), dtype=bool)
te_mask_np  = np.zeros((M, N), dtype=bool)
va_set = set(va_idx.tolist()); te_set = set(te_idx.tolist())

for ri, row in df.iterrows():
    m, n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
    X_dyn_np[m,n,:,0] = tc_sc[ri]
    X_dyn_np[m,n,:,1] = dm_sc[ri]
    X_static_np[m,n]  = static_sc[ri]
    y_np[m,n]          = int(row[BIN_COL])
    if ri in va_set:   va_mask_np[m,n] = True
    elif ri in te_set: te_mask_np[m,n] = True

# Spatial graph (k-NN), include self as first neighbor
coords  = grid_info[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
k_eff   = min(K_NEIGHBORS+1, N)
_, neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
A = np.zeros((N,N), dtype=np.float32)
for i,ns in enumerate(neigh):
    for j in ns[1:]: A[i,j] = A[j,i] = 1.
max_deg = max((A[i]>0).sum()+1 for i in range(N))
ni_np   = np.full((N,max_deg), -1, dtype=np.int64)
for i in range(N):
    nb = [i] + [j for j in np.where(A[i]>0)[0].tolist()]
    ni_np[i,:len(nb)] = nb

# Keep static features as tensor (small), dynamic stays as numpy
X_static = torch.tensor(X_static_np, device=DEVICE)
ni_t     = torch.tensor(ni_np,       device=DEVICE)

tc_var = tc_raw[tr_idx].var()
dm_var = dm_raw[tr_idx].var()

# Pre-compute row→(month_idx, node_idx) for fast panel rebuild
row_m = np.array([mmap[df.at[ri, MONTH_COL]] for ri in range(len(df))], dtype=np.int64)
row_n = np.array([gmap[df.at[ri, GRID_COL]]  for ri in range(len(df))], dtype=np.int64)

print(f'Panel: M={M}, N={N}, D={D}')
print(f'Val: {int(va_mask_np.sum())}  Test: {int(te_mask_np.sum())}')

# ═══════════════════════════════════════════════════════════════════════
# LOAD CHECKPOINT
# ═══════════════════════════════════════════════════════════════════════
print('\nLoading STTransformer checkpoint...')
ckpt = torch.load(ST_CKPT, map_location=DEVICE, weights_only=False)
cfg  = ckpt['config']

st_model = STTransformerNoLeakBinaryClassifier(
    dynamic_channels=2,
    static_dim=D,
    max_len=cfg['fixed_len'],
    d_model=cfg['d_model'],
    nhead=cfg['nhead'],
    num_temporal_layers=cfg['num_temporal_layers'],
    num_spatial_layers=cfg['num_spatial_layers'],
    dim_feedforward=cfg['dim_feedforward'],
    dropout=cfg['dropout'],
).to(DEVICE)
st_model.load_state_dict(ckpt['model_state_dict'])
st_model.eval()
print(f'  STTransformer loaded (T={T_ST}, d_model={cfg["d_model"]})')

# ═══════════════════════════════════════════════════════════════════════
# HELPERS: PERTURBATION + INFERENCE
# ═══════════════════════════════════════════════════════════════════════
def perturb(tc_a, dm_a, scenario, level):
    tc_p = tc_a.copy(); dm_p = dm_a.copy()
    rng  = np.random.default_rng(None)
    if scenario == 'missing_data':
        for arr in [tc_p, dm_p]:
            mask_p = rng.random(arr.shape) < level
            arr[mask_p] = 0.
    elif scenario == 'gaussian_noise':
        tc_p += rng.normal(0, level*np.sqrt(tc_var), tc_a.shape).astype(np.float32)
        dm_p += rng.normal(0, level*np.sqrt(dm_var), dm_a.shape).astype(np.float32)
    elif scenario == 'point_outliers':
        tc_sig = np.sqrt(tc_var); dm_sig = np.sqrt(dm_var)
        for arr, sig in [(tc_p, tc_sig), (dm_p, dm_sig)]:
            mask_p = rng.random(arr.shape) < level
            signs  = rng.choice([-1.,1.], size=mask_p.sum())
            arr[mask_p] = signs * OUTLIER_MAG * sig
    return tc_p, dm_p

def rebuild_panel(tc_a, dm_a, T_len):
    tc_s = tc_scaler.transform(tc_a.reshape(-1,1)).reshape(tc_a.shape).astype(np.float32)
    dm_s = dm_scaler.transform(dm_a.reshape(-1,1)).reshape(dm_a.shape).astype(np.float32)
    Xd = np.zeros((M, N, T_len, 2), dtype=np.float32)
    Xd[row_m, row_n, :, 0] = tc_s[:, :T_len]
    Xd[row_m, row_n, :, 1] = dm_s[:, :T_len]
    return Xd

def infer_panel(model, Xd_np, T_len):
    """Run forward month-by-month to limit peak memory."""
    probs = np.zeros((M, N), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for mi in range(M):
            xd = torch.tensor(Xd_np[mi:mi+1], device=DEVICE)   # [1,N,T,2]
            xs = X_static[mi:mi+1]                               # [1,N,D]
            logit = model(xd, xs, ni_t)                          # [1,N,2]
            probs[mi] = torch.softmax(logit, -1)[0, :, 1].cpu().numpy()
    return probs

# ═══════════════════════════════════════════════════════════════════════
# THRESHOLD TUNING ON VAL SET
# ═══════════════════════════════════════════════════════════════════════
print('\nTuning threshold on val set...')
Xd_clean_np = X_dyn_np[:, :, :T_ST, :]
prob_clean  = infer_panel(st_model, Xd_clean_np, T_ST)

p_va_np = prob_clean[va_mask_np]
y_va_np = y_np[va_mask_np]
ST_TH, _ = tune_threshold(p_va_np, y_va_np)

p_te_np = prob_clean[te_mask_np]
y_te_np = y_np[te_mask_np]
m_clean = compute_metrics(y_te_np, (p_te_np >= ST_TH).astype(int))
print(f'  threshold={ST_TH:.3f}  clean test F1_macro={m_clean["f1_macro"]:.4f}  F1_c0={m_clean["f1_0"]:.4f}')

# ═══════════════════════════════════════════════════════════════════════
# ROBUSTNESS LOOP
# ═══════════════════════════════════════════════════════════════════════
scenarios = {
    'missing_data':   MISSING_RATES,
    'gaussian_noise': NOISE_SIGMAS,
    'point_outliers': OUTLIER_RATES,
}

records = []
for scenario, levels in scenarios.items():
    print(f'\n--- {scenario} ---')
    for level in levels:
        for seed_i in range(N_SEEDS):
            set_seed(seed_i)
            tc_p, dm_p = perturb(tc_raw.copy(), dm_raw.copy(), scenario, level)
            Xd_p = rebuild_panel(tc_p, dm_p, T_ST)
            prob_p = infer_panel(st_model, Xd_p, T_ST)
            p_te_p = prob_p[te_mask_np]
            m_p = compute_metrics(y_te_np, (p_te_p >= ST_TH).astype(int))
            records.append({'model':'STTransformer', 'scenario':scenario,
                            'level':level, 'seed':seed_i, **m_p})

        sub  = [r for r in records if r['scenario']==scenario and r['level']==level]
        vals = [r['f1_macro'] for r in sub]
        print(f'  STTransformer  level={level:.2f}  F1_macro={np.mean(vals):.4f}±{np.std(vals):.4f}')

st_df = pd.DataFrame(records)
st_csv = ROB_DIR / 'robustness_st_timesplit.csv'
st_df.to_csv(st_csv, index=False)
print(f'\nSTTransformer robustness saved: {st_csv}')

# ═══════════════════════════════════════════════════════════════════════
# COMBINED PLOT: DRAG-NET, STGCN, GAT, STTransformer
# ═══════════════════════════════════════════════════════════════════════
print('\nGenerating combined robustness plot...')
existing = pd.read_csv(EXISTING_CSV)
existing = existing[existing['model'] != 'DualRNN'].copy()
existing['model'] = existing['model'].replace({'AGG-DGRU': 'DRAG-NET'})

combined = pd.concat([existing, st_df], ignore_index=True)
agg = (combined.groupby(['model','scenario','level'])['f1_macro']
       .agg(['mean','std']).reset_index())

COLORS = {
    'DRAG-NET':      '#e74c3c',
    'STGCN':         '#2ecc71',
    'GAT':           '#f39c12',
    'STTransformer': '#9b59b6',
}
ORDER = ['DRAG-NET', 'STGCN', 'GAT', 'STTransformer']
MARKERS = {'DRAG-NET':'o','STGCN':'s','GAT':'^','STTransformer':'D'}

SCEN_LABELS = {
    'missing_data':   'Missing Data',
    'gaussian_noise': 'Gaussian Noise',
    'point_outliers': 'Point Outliers',
}

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (scenario, levels) in zip(axes, scenarios.items()):
    for mdl in ORDER:
        sub = agg[(agg['model']==mdl) & (agg['scenario']==scenario)].sort_values('level')
        if sub.empty: continue
        ax.plot(sub['level'], sub['mean'],
                color=COLORS[mdl], lw=2, marker=MARKERS[mdl], ms=5, label=mdl)
        ax.fill_between(sub['level'], sub['mean']-sub['std'], sub['mean']+sub['std'],
                        color=COLORS[mdl], alpha=0.12)
    ax.set_title(SCEN_LABELS[scenario], fontsize=12)
    ax.set_xlabel('Perturbation Level', fontsize=11)
    ax.set_ylabel('F1-macro', fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

fig.suptitle('Robustness Evaluation — DRAG-NET vs Baselines', fontsize=13, fontweight='bold')
plt.tight_layout()
out_png = ROB_DIR / 'robustness_dragnet_vs_baselines.png'
fig.savefig(out_png, dpi=150, bbox_inches='tight')
plt.close()
print(f'Combined plot saved: {out_png}')
print('Done.')
