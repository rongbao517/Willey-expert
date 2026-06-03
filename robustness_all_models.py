# -*- coding: utf-8 -*-
"""
Multi-model robustness evaluation: STGCN, GAT, AGG-DGRU, DualRNN.

Three perturbation scenarios applied to raw TC+DM sequences (target='both'):
  1. missing_data  — zero out random timesteps  (rates 0–50%)
  2. gaussian_noise — add N(0, σ²·var_train) noise  (σ 0–3)
  3. point_outliers — replace random timesteps with ±5σ  (rates 0–30%)

For each (model, scenario, level) → N_SEEDS runs → mean ± std of F1-macro,
F1-class0, precision-class0, recall-class0, balanced-acc.
"""

import os, ast, random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, classification_report, confusion_matrix,
)

# ── CONFIG ──────────────────────────────────────────────────────────────────
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42
N_SEEDS     = 5

CSV_PATH = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_robustness'
os.makedirs(SAVE_DIR, exist_ok=True)

CKPTS = {
    'STGCN':    '/home/b5by/zhirong.b5by/work/willey revise/saved_models_stgcn_250/best_stgcn_binary.pt',
    'GAT':      '/home/b5by/zhirong.b5by/work/willey revise/saved_models_gat_250/best_gat_binary.pt',
    'AGG-DGRU': '/home/b5by/zhirong.b5by/work/willey revise/saved_models_optuna/agg_dgru_trialbest_val_f1_macro_0.9892.pt',
    'DualRNN':  '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn/dual_rnn_server_val_f1_macro_1.0000.pt',
}

MISSING_RATES  = [0.0, 0.1, 0.2, 0.3, 0.5]
NOISE_SIGMAS   = [0.0, 0.5, 1.0, 2.0, 3.0]
OUTLIER_RATES  = [0.0, 0.05, 0.10, 0.20, 0.30]
OUTLIER_MAG    = 5.0

LABEL_MAP          = {0: 0, 1: 1, 2: 1}
LAT_COL            = 'Latitude'
LON_COL_CANDIDATES = ['Longtitude', 'Longitude']
GRID_COL           = 'Grid ID'
MONTH_COL          = 'month'
LABEL_COL          = 'label'
SEQ_COL_TC         = 'Traffic Congestion'
SEQ_COL_DM         = 'Demand'
BIN_COL            = '_binary_label'
K_NEIGHBORS        = 8
MAX_FIXED_LEN      = 64

print(f'Device: {DEVICE}')

# ── UTILS ───────────────────────────────────────────────────────────────────
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def resolve_lon(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError('Longitude not found')

def get_static_cols(df):
    lon = resolve_lon(df)
    cols = [LAT_COL, lon, 'Area Type', 'Dist_km', 'Avg_House_Price',
            'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
            'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    return [c for c in cols if c in df.columns]

def parse_list(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v))
        return p if isinstance(p, (list, tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in parse_list(v)]
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

def load_df():
    df = pd.read_csv(CSV_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BIN_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BIN_COL] = df[BIN_COL].astype(int)
    return df

def time_split(df):
    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_te = max(1, int(np.ceil(len(months)*0.2)))
    n_va = max(1, int(np.ceil(len(months)*0.2)))
    te_m = set(months[-n_te:])
    va_m = set(months[-(n_te+n_va):-n_te])
    tr_m = set(months[:-(n_te+n_va)])
    tr = df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
    va = df.index[df[MONTH_COL].isin(va_m)].to_numpy()
    te = df.index[df[MONTH_COL].isin(te_m)].to_numpy()
    print(f'  Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')
    return tr, va, te

def compute_metrics(yt, yp):
    yt, yp = np.asarray(yt).astype(int), np.asarray(yp).astype(int)
    return {
        'f1_macro':    float(f1_score(yt, yp, average='macro',   zero_division=0)),
        'f1_0':        float(f1_score(yt, yp, pos_label=0,        zero_division=0)),
        'f1_1':        float(f1_score(yt, yp, pos_label=1,        zero_division=0)),
        'prec_0':      float(precision_score(yt, yp, pos_label=0, zero_division=0)),
        'prec_1':      float(precision_score(yt, yp, pos_label=1, zero_division=0)),
        'rec_0':       float(recall_score(yt, yp, pos_label=0,    zero_division=0)),
        'rec_1':       float(recall_score(yt, yp, pos_label=1,    zero_division=0)),
        'balanced_acc':float(balanced_accuracy_score(yt, yp)),
        'acc':         float(accuracy_score(yt, yp)),
    }

def tune_threshold(prob_pos, y_true):
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true, (prob_pos >= th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

def build_adjacency(coords, k=K_NEIGHBORS):
    N = len(coords); k_eff = min(k+1, N)
    _, neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
    A = np.zeros((N,N), dtype=np.float32)
    for i, ns in enumerate(neigh):
        for j in ns[1:]: A[i,j] = A[j,i] = 1.
    return A

def normalize_adj(A):
    A_tilde = A + np.eye(len(A), dtype=np.float32)
    deg = A_tilde.sum(1)
    inv_sqrt = np.where(deg>0, 1./np.sqrt(deg), 0.)
    return (inv_sqrt[:,None]*A_tilde*inv_sqrt[None,:]).astype(np.float32)

def build_neighbor_index(A):
    N = A.shape[0]
    max_deg = max((A[i]>0).sum()+1 for i in range(N))
    ni = np.full((N, max_deg), -1, dtype=np.int64)
    for i in range(N):
        nb = [i]+[j for j in np.where(A[i]>0)[0].tolist() if j!=i]
        ni[i,:len(nb)] = nb
    return ni

# ── CORRUPTION FUNCTIONS ─────────────────────────────────────────────────────
def corrupt_missing(tc, dm, rate, rng):
    tc_c, dm_c = tc.copy(), dm.copy()
    if rate > 0:
        tc_c[rng.random(tc_c.shape) < rate] = 0.
        dm_c[rng.random(dm_c.shape) < rate] = 0.
    return tc_c, dm_c

def corrupt_noise(tc, dm, sigma, rng, tc_std, dm_std):
    tc_c = tc + rng.normal(0, sigma*tc_std, tc.shape).astype(np.float32)
    dm_c = dm + rng.normal(0, sigma*dm_std, dm.shape).astype(np.float32)
    return tc_c, dm_c

def corrupt_outlier(tc, dm, rate, rng, tc_std, dm_std, mag=OUTLIER_MAG):
    tc_c, dm_c = tc.copy(), dm.copy()
    if rate > 0:
        for arr, std in [(tc_c, tc_std), (dm_c, dm_std)]:
            mask = rng.random(arr.shape) < rate
            arr[mask] = rng.choice([-1,1], mask.sum()) * mag * std
    return tc_c, dm_c

# ── MODEL DEFINITIONS ────────────────────────────────────────────────────────

class GraphConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__(); self.linear = nn.Linear(in_c, out_c)
    def forward(self, x, A): return self.linear(torch.einsum('ij,bjtc->bitc', A, x))

class TemporalConv(nn.Module):
    def __init__(self, in_c, out_c, k=3):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, (1,k), padding=(0,k//2))
    def forward(self, x): return self.conv(x.permute(0,3,1,2)).permute(0,2,3,1)

class STGCNBlock(nn.Module):
    def __init__(self, in_c, hid, drop=0.3):
        super().__init__()
        self.tconv1 = TemporalConv(in_c, hid); self.gconv = GraphConv(hid, hid)
        self.tconv2 = TemporalConv(hid, hid);  self.norm  = nn.LayerNorm(hid)
        self.dropout = nn.Dropout(drop)
        self.res_proj = nn.Linear(in_c, hid) if in_c!=hid else nn.Identity()
    def forward(self, x, A):
        res = self.res_proj(x)
        x = F.relu(self.tconv1(x)); x = F.relu(self.gconv(x, A))
        x = self.norm(self.tconv2(x)+res); x = F.relu(x); return self.dropout(x)

class STGCNBinaryClassifier(nn.Module):
    def __init__(self, dynamic_channels, static_dim, hidden_channels=64,
                 static_hidden=32, num_blocks=2, dropout=0.3, num_classes=2):
        super().__init__()
        blocks, in_c = [], dynamic_channels
        for _ in range(num_blocks):
            blocks.append(STGCNBlock(in_c, hidden_channels, dropout)); in_c = hidden_channels
        self.blocks = nn.ModuleList(blocks)
        self.static_mlp = nn.Sequential(nn.Linear(static_dim, static_hidden), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels+static_hidden, hidden_channels), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_channels, num_classes))
    def forward(self, x_dyn, x_static, A):
        x = x_dyn
        for b in self.blocks: x = b(x, A)
        return self.classifier(torch.cat([x.mean(2), self.static_mlp(x_static)], -1))

class GATBinaryClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, heads=4,
                 num_layers=2, dropout=0.3, num_classes=2):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads,
                                  concat=True, dropout=dropout, add_self_loops=True))
        for _ in range(num_layers-2):
            self.convs.append(GATConv(hidden_channels*heads, hidden_channels, heads=heads,
                                      concat=True, dropout=dropout, add_self_loops=True))
        self.out_conv = GATConv(hidden_channels*heads, num_classes, heads=1,
                                concat=False, dropout=dropout, add_self_loops=True)
    def forward(self, x, edge_index):
        for c in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.elu(c(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.out_conv(x, edge_index)

class TemporalAttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d,d), nn.Tanh(), nn.Linear(d,1))
    def forward(self, x):
        w = torch.softmax(self.score(x).squeeze(-1), 1)
        return (x*w.unsqueeze(-1)).sum(1), w

class LocalSpatialAttn(nn.Module):
    def __init__(self, d, h, drop=0.1):
        super().__init__()
        self.h=h; self.hd=d//h; self.sc=self.hd**-.5
        self.q_proj=nn.Linear(d,d); self.k_proj=nn.Linear(d,d)
        self.v_proj=nn.Linear(d,d); self.out_proj=nn.Linear(d,d)
        self.dropout=nn.Dropout(drop)
    def forward(self, x, ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q_proj(x).view(B,N,self.h,self.hd)
        k=self.k_proj(x).view(B,N,self.h,self.hd)
        v=self.v_proj(x).view(B,N,self.h,self.hd)
        valid=ni>=0; idx=ni.clamp(0)
        sc=(q.unsqueeze(2)*k[:,idx]).sum(-1)*self.sc
        sc=sc.masked_fill(~valid.view(1,N,K,1),-1e9)
        a=self.dropout(torch.softmax(sc,2))
        return self.out_proj((a.unsqueeze(-1)*v[:,idx]).sum(2).reshape(B,N,D))

class GatedSpatialBlock(nn.Module):
    def __init__(self, d, h, ff, drop):
        super().__init__()
        self.norm1=nn.LayerNorm(d); self.attn=LocalSpatialAttn(d,h,drop)
        self.spatial_gate=nn.Sequential(nn.Linear(d*2,d), nn.Sigmoid())
        self.dropout1=nn.Dropout(drop); self.norm2=nn.LayerNorm(d)
        self.ffn=nn.Sequential(nn.Linear(d,ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff,d))
        self.dropout2=nn.Dropout(drop)
    def forward(self, x, ni):
        s=self.attn(self.norm1(x), ni)
        x=x+self.dropout1(self.spatial_gate(torch.cat([x,s],-1))*s)
        return x+self.dropout2(self.ffn(self.norm2(x)))

class AdaptiveGraphGatedDualGRUClassifier(nn.Module):
    def __init__(self, num_nodes, static_dim, rnn_type='gru', hidden_size=64,
                 num_layers=1, bidirectional=False, d_model=64, nhead=4,
                 num_spatial_layers=2, dim_feedforward=128, dropout=0.1, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type.lower()=='lstm' else nn.GRU
        self.rod = hidden_size*(2 if bidirectional else 1)
        kw = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                  dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1, hidden_size, **kw); self.rnn_dm=RNN(1, hidden_size, **kw)
        self.pool_tc=TemporalAttnPool(self.rod); self.pool_dm=TemporalAttnPool(self.rod)
        self.static_encoder=nn.Sequential(nn.LayerNorm(static_dim),
            nn.Linear(static_dim,self.rod), nn.GELU(), nn.Dropout(dropout))
        self.cross_modal_gate=nn.Sequential(nn.Linear(self.rod*3,self.rod), nn.Sigmoid())
        self.fusion_proj=nn.Sequential(nn.LayerNorm(self.rod*2),
            nn.Linear(self.rod*2,d_model), nn.GELU(), nn.Dropout(dropout))
        self.spatial_blocks=nn.ModuleList([
            GatedSpatialBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier=nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model,d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))
    def forward(self, x_dyn, x_static, ni):
        B,N,T,_=x_dyn.shape
        tc=x_dyn[...,0:1].reshape(B*N,T,1); dm=x_dyn[...,1:2].reshape(B*N,T,1)
        st=x_static.reshape(B*N,-1)
        e_tc,_=self.pool_tc(self.rnn_tc(tc)[0]); e_dm,_=self.pool_dm(self.rnn_dm(dm)[0])
        e_st=self.static_encoder(st)
        gate=self.cross_modal_gate(torch.cat([e_tc,e_dm,e_st],-1))
        fused=self.fusion_proj(torch.cat([gate*e_tc+(1-gate)*e_dm, e_st],-1))
        nr=fused.reshape(B,N,-1)
        for b in self.spatial_blocks: nr=b(nr, ni)
        return self.classifier(nr)

class DualRNNClassifier(nn.Module):
    def __init__(self, rnn_type, hidden_size, num_layers, bidirectional,
                 dropout, static_dim, mlp_hidden, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type=='lstm' else nn.GRU
        kw = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                  dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1, hidden_size, **kw); self.rnn_dm=RNN(1, hidden_size, **kw)
        rod=hidden_size*(2 if bidirectional else 1)
        self.mlp=nn.Sequential(
            nn.Linear(rod*2+static_dim, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes))
    def forward(self, tc, dm, st):
        return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],
                                   self.rnn_dm(dm)[0][:,-1,:], st], 1))

class UAMDataset(Dataset):
    def __init__(self, tc, dm, st, y):
        self.tc = torch.tensor(tc).unsqueeze(-1)
        self.dm = torch.tensor(dm).unsqueeze(-1)
        self.st = torch.tensor(st)
        self.y  = torch.tensor(y).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.tc[i], self.dm[i], self.st[i], self.y[i]

# ── DATA LOADING ─────────────────────────────────────────────────────────────
set_seed(RANDOM_SEED)
print('\nLoading data...')
df  = load_df()
sc  = get_static_cols(df)
lon = resolve_lon(df)
tr_idx, va_idx, te_idx = time_split(df)
print(f'  train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}')

# Raw sequences (unscaled) — used for corruption
tc_raw = np.stack([to_fixed(x, MAX_FIXED_LEN) for x in df[SEQ_COL_TC]])  # (N, T)
dm_raw = np.stack([to_fixed(x, MAX_FIXED_LEN) for x in df[SEQ_COL_DM]])  # (N, T)

# Reference std from training set (for noise/outlier magnitude)
tc_std_ref = tc_raw[tr_idx].std()
dm_std_ref = dm_raw[tr_idx].std()
print(f'  TC std_train={tc_std_ref:.4f}, DM std_train={dm_std_ref:.4f}')

# ── BUILD PANEL (shared by STGCN + AGG-DGRU) ────────────────────────────────
months_list = sorted(df[MONTH_COL].unique().tolist())
M = len(months_list); mmap = {m:i for i,m in enumerate(months_list)}
grid_info = df[[GRID_COL, LAT_COL, lon]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
grid_ids  = grid_info[GRID_COL].tolist(); gmap = {g:i for i,g in enumerate(grid_ids)}
N_grids   = len(grid_ids)

# Scaler fit on train rows
static_raw = df[sc].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
static_ss  = StandardScaler().fit(static_raw[tr_idx])
static_sc  = static_ss.transform(static_raw).astype(np.float32)
D_static   = static_sc.shape[1]

# Scalers for sequences
tc_ss = StandardScaler().fit(tc_raw[tr_idx].reshape(-1,1))
dm_ss = StandardScaler().fit(dm_raw[tr_idx].reshape(-1,1))

def build_panel_from_raw(tc_arr, dm_arr):
    """Build (M,N,T,2) panel tensor from (possibly corrupted) raw sequences."""
    tc_s = tc_ss.transform(tc_arr.reshape(-1,1)).reshape(tc_arr.shape).astype(np.float32)
    dm_s = dm_ss.transform(dm_arr.reshape(-1,1)).reshape(dm_arr.shape).astype(np.float32)
    X_dyn    = np.zeros((M, N_grids, MAX_FIXED_LEN, 2), dtype=np.float32)
    X_static = np.zeros((M, N_grids, D_static),          dtype=np.float32)
    y_panel  = np.full((M, N_grids), -1,                  dtype=np.int64)
    for row_i, row in df.iterrows():
        m, n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        X_dyn[m,n,:,0] = tc_s[row_i]; X_dyn[m,n,:,1] = dm_s[row_i]
        X_static[m,n]  = static_sc[row_i]
        y_panel[m,n]   = int(row[BIN_COL])
    return X_dyn, X_static, y_panel

# Panel masks
def make_panel_masks(df, mmap, gmap, tr_idx, va_idx, te_idx):
    tr_s,va_s,te_s = set(tr_idx.tolist()),set(va_idx.tolist()),set(te_idx.tolist())
    tm=np.zeros((M,N_grids),bool); vm=np.zeros((M,N_grids),bool); em=np.zeros((M,N_grids),bool)
    for row_i, row in df.iterrows():
        m,n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        if row_i in tr_s:   tm[m,n]=True
        elif row_i in va_s: vm[m,n]=True
        elif row_i in te_s: em[m,n]=True
    return tm, vm, em

tr_mask_np, va_mask_np, te_mask_np = make_panel_masks(df, mmap, gmap, tr_idx, va_idx, te_idx)
tr_mask_t = torch.tensor(tr_mask_np, device=DEVICE)
va_mask_t = torch.tensor(va_mask_np, device=DEVICE)
te_mask_t = torch.tensor(te_mask_np, device=DEVICE)

coords = grid_info[[LAT_COL, lon]].apply(pd.to_numeric, errors='coerce').fillna(0.).values
A      = build_adjacency(coords)
A_norm = torch.tensor(normalize_adj(A), device=DEVICE)
ni_t   = torch.tensor(build_neighbor_index(A), device=DEVICE)

# ── BUILD GAT FEATURES ───────────────────────────────────────────────────────
def build_gat_x(tc_arr, dm_arr):
    """Build GAT node features from (possibly corrupted) raw sequences."""
    L48 = 48
    tc_48  = tc_arr[:, :L48].astype(np.float32)
    dm_48  = dm_arr[:, :L48].astype(np.float32)
    tc_stats = np.stack([tc_48.mean(1), tc_48.std(1), tc_48.max(1), tc_48.sum(1)], 1)
    dm_stats = np.stack([dm_48.mean(1), dm_48.std(1), dm_48.max(1), dm_48.sum(1)], 1)
    raw = np.concatenate([static_raw, tc_48, dm_48, tc_stats, dm_stats], 1).astype(np.float32)
    return raw

gat_raw_clean = build_gat_x(tc_raw, dm_raw)
gat_sc_fitter = StandardScaler().fit(gat_raw_clean[tr_idx])

# Build GAT edge index (clean, fixed topology)
edge_set = set()
for _, part in df.groupby(MONTH_COL, sort=False):
    if len(part)<=1: continue
    c2   = part[[LAT_COL, lon]].apply(pd.to_numeric, errors='coerce').fillna(0.).values
    nids = part.index.to_numpy()
    k_eff = min(K_NEIGHBORS+1, len(part))
    _, neigh = NearestNeighbors(n_neighbors=k_eff).fit(c2).kneighbors(c2)
    for li, ns in enumerate(neigh):
        u=int(nids[li])
        for lj in ns[1:]:
            v=int(nids[lj])
            if u!=v: edge_set.add((u,v)); edge_set.add((v,u))
sdf = df.sort_values([GRID_COL, MONTH_COL])
for _, part in sdf.groupby(GRID_COL, sort=False):
    ids=part.index.to_list()
    for u,v in zip(ids[:-1],ids[1:]):
        if u!=v: edge_set.add((int(u),int(v))); edge_set.add((int(v),int(u)))
gat_edge = torch.tensor(sorted(edge_set), dtype=torch.long).t().contiguous().to(DEVICE)
gat_y    = torch.tensor(df[BIN_COL].values.astype(int), dtype=torch.long, device=DEVICE)
gat_va   = torch.zeros(len(df), dtype=torch.bool, device=DEVICE); gat_va[va_idx]=True
gat_te   = torch.zeros(len(df), dtype=torch.bool, device=DEVICE); gat_te[te_idx]=True

# ── DUAL RNN STATIC SCALER ───────────────────────────────────────────────────
dual_ckpt  = torch.load(CKPTS['DualRNN'], map_location=DEVICE, weights_only=False)
dual_p     = dual_ckpt['params']
dual_sc_cols = dual_ckpt['static_cols']
dual_scaler  = StandardScaler().fit(
    df.iloc[tr_idx][dual_sc_cols].apply(pd.to_numeric, errors='coerce')
    .replace([np.inf,-np.inf],np.nan).fillna(0.).values)
L_dual = dual_p['fixed_len']

def build_dual_data(tc_arr, dm_arr, idx):
    tc_l  = tc_arr[idx, :L_dual].astype(np.float32)
    dm_l  = dm_arr[idx, :L_dual].astype(np.float32)
    st    = dual_scaler.transform(
        df.iloc[idx][dual_sc_cols].apply(pd.to_numeric, errors='coerce')
        .replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32))
    y     = df[BIN_COL].values[idx].astype(int)
    return tc_l, dm_l, st.astype(np.float32), y

# ── LOAD ALL MODELS ──────────────────────────────────────────────────────────
print('\nLoading model checkpoints...')

# STGCN
stgcn_ckpt = torch.load(CKPTS['STGCN'], map_location=DEVICE, weights_only=False)
stgcn_cfg  = stgcn_ckpt['config']; T_stgcn = stgcn_cfg['fixed_len']
stgcn_model = STGCNBinaryClassifier(
    dynamic_channels=2, static_dim=D_static,
    hidden_channels=stgcn_cfg['hidden_channels'],
    static_hidden=stgcn_cfg['static_hidden'],
    num_blocks=stgcn_cfg['num_blocks'], dropout=stgcn_cfg['dropout']).to(DEVICE)
stgcn_model.load_state_dict(stgcn_ckpt['model_state_dict'])
stgcn_model.eval(); print('  STGCN loaded')

# GAT
gat_ckpt  = torch.load(CKPTS['GAT'], map_location=DEVICE, weights_only=False)
gat_cfg   = gat_ckpt['config']
gat_model = GATBinaryClassifier(
    in_channels=gat_cfg['in_channels'], hidden_channels=gat_cfg['hidden_channels'],
    heads=gat_cfg['heads'], num_layers=gat_cfg['num_layers'],
    dropout=gat_cfg['dropout']).to(DEVICE)
gat_model.load_state_dict(gat_ckpt['model_state_dict'])
gat_model.eval(); print('  GAT loaded')

# AGG-DGRU
agg_ckpt = torch.load(CKPTS['AGG-DGRU'], map_location=DEVICE, weights_only=False)
agg_p    = agg_ckpt['params']; T_agg = int(agg_p['fixed_len'])
agg_model = AdaptiveGraphGatedDualGRUClassifier(
    num_nodes=N_grids, static_dim=D_static,
    rnn_type=agg_p['rnn_type'], hidden_size=agg_p['hidden_size'],
    num_layers=agg_p['num_layers'], bidirectional=agg_p['bidirectional'],
    d_model=agg_p['d_model'], nhead=agg_p['nhead'],
    num_spatial_layers=agg_p['num_spatial_layers'],
    dim_feedforward=agg_p['dim_feedforward'], dropout=agg_p['dropout']).to(DEVICE)
agg_model.load_state_dict(agg_ckpt['model_state_dict'])
agg_model.eval(); print('  AGG-DGRU loaded')

# DualRNN
dual_model = DualRNNClassifier(
    rnn_type=dual_p['rnn_type'], hidden_size=dual_p['hidden_size'],
    num_layers=dual_p['num_layers'], bidirectional=dual_p['bidirectional'],
    dropout=dual_p['dropout'],
    static_dim=dual_scaler.n_features_in_,
    mlp_hidden=dual_p['mlp_hidden']).to(DEVICE)
dual_model.load_state_dict(dual_ckpt['model_state_dict'])
dual_model.eval(); print('  DualRNN loaded')

# ── CLEAN BASELINE + THRESHOLD TUNING ───────────────────────────────────────
print('\nComputing clean baselines and tuning thresholds...')

@torch.no_grad()
def get_panel_probs(model, extra_arg, X_dyn_panel, T_len, mask_t):
    Xd = torch.tensor(X_dyn_panel[:,:,:T_len,:], device=DEVICE)
    Xs = torch.tensor(
        build_panel_from_raw(tc_raw, dm_raw)[1], device=DEVICE)  # static (clean)
    logits = model(Xd, Xs, extra_arg)
    prob   = torch.softmax(logits, -1)[...,1]
    return prob[mask_t].cpu().numpy()

@torch.no_grad()
def get_gat_probs(tc_arr, dm_arr, mask_t):
    raw  = build_gat_x(tc_arr, dm_arr)
    x    = torch.tensor(gat_sc_fitter.transform(raw).astype(np.float32), device=DEVICE)
    prob = torch.softmax(gat_model(x, gat_edge), -1)[:,1]
    return prob[mask_t].cpu().numpy()

@torch.no_grad()
def get_dual_probs(tc_arr, dm_arr, idx):
    tc_l, dm_l, st, _ = build_dual_data(tc_arr, dm_arr, idx)
    ds  = UAMDataset(tc_l, dm_l, st, df[BIN_COL].values[idx].astype(int))
    ldr = DataLoader(ds, batch_size=512, shuffle=False)
    ps  = []
    for tc_b, dm_b, st_b, _ in ldr:
        p = torch.softmax(dual_model(tc_b.to(DEVICE), dm_b.to(DEVICE), st_b.to(DEVICE)),1)[:,1]
        ps.append(p.cpu().numpy())
    return np.concatenate(ps)

# Get clean panel (used for static part)
X_dyn_clean, X_static_clean, y_panel_clean = build_panel_from_raw(tc_raw, dm_raw)
X_static_t = torch.tensor(X_static_clean, device=DEVICE)
y_panel_t  = torch.tensor(y_panel_clean,  device=DEVICE)

THRESHOLDS = {}

for name, model, extra, T_len, va_m, te_m in [
    ('STGCN',    stgcn_model, A_norm, T_stgcn, va_mask_t, te_mask_t),
    ('AGG-DGRU', agg_model,   ni_t,   T_agg,   va_mask_t, te_mask_t),
]:
    with torch.no_grad():
        model.eval()
        Xd = torch.tensor(X_dyn_clean[:,:,:T_len,:], device=DEVICE)
        logits = model(Xd, X_static_t, extra)
        prob   = torch.softmax(logits,-1)[...,1]
        p_va   = prob[va_m].cpu().numpy(); y_va = y_panel_t[va_m].cpu().numpy()
        p_te   = prob[te_m].cpu().numpy(); y_te = y_panel_t[te_m].cpu().numpy()
    th, _ = tune_threshold(p_va, y_va)
    THRESHOLDS[name] = th
    m = compute_metrics(y_te, (p_te>=th).astype(int))
    print(f'  {name:<12} th={th:.3f}  F1_macro={m["f1_macro"]:.4f}  F1_0={m["f1_0"]:.4f}')

# GAT
p_va_gat = get_gat_probs(tc_raw, dm_raw, gat_va)
y_va_gat = gat_y[gat_va].cpu().numpy()
p_te_gat = get_gat_probs(tc_raw, dm_raw, gat_te)
y_te_gat = gat_y[gat_te].cpu().numpy()
th_gat, _ = tune_threshold(p_va_gat, y_va_gat)
THRESHOLDS['GAT'] = th_gat
m = compute_metrics(y_te_gat, (p_te_gat>=th_gat).astype(int))
print(f'  {"GAT":<12} th={th_gat:.3f}  F1_macro={m["f1_macro"]:.4f}  F1_0={m["f1_0"]:.4f}')

# DualRNN
p_va_dual = get_dual_probs(tc_raw, dm_raw, va_idx)
y_va_dual = df[BIN_COL].values[va_idx].astype(int)
p_te_dual = get_dual_probs(tc_raw, dm_raw, te_idx)
y_te_dual = df[BIN_COL].values[te_idx].astype(int)
th_dual, _ = tune_threshold(p_va_dual, y_va_dual)
THRESHOLDS['DualRNN'] = th_dual
m = compute_metrics(y_te_dual, (p_te_dual>=th_dual).astype(int))
print(f'  {"DualRNN":<12} th={th_dual:.3f}  F1_macro={m["f1_macro"]:.4f}  F1_0={m["f1_0"]:.4f}')

# ── EVALUATION UNDER CORRUPTION ─────────────────────────────────────────────
def eval_panel_corrupted(model, extra_arg, T_len, tc_c, dm_c, mask_t, y_panel_t, th):
    X_dyn_c, X_static_c, _ = build_panel_from_raw(tc_c, dm_c)
    with torch.no_grad():
        model.eval()
        Xd = torch.tensor(X_dyn_c[:,:,:T_len,:], device=DEVICE)
        Xs = torch.tensor(X_static_c, device=DEVICE)
        prob = torch.softmax(model(Xd, Xs, extra_arg),-1)[...,1]
        p    = prob[mask_t].cpu().numpy()
        y    = y_panel_t[mask_t].cpu().numpy()
    return compute_metrics(y, (p>=th).astype(int))

def eval_gat_corrupted(tc_c, dm_c, th):
    p = get_gat_probs(tc_c, dm_c, gat_te)
    return compute_metrics(y_te_gat, (p>=th).astype(int))

def eval_dual_corrupted(tc_c, dm_c, th):
    p = get_dual_probs(tc_c, dm_c, te_idx)
    return compute_metrics(y_te_dual, (p>=th).astype(int))

SCENARIOS = [
    ('missing',  MISSING_RATES,  'rate'),
    ('gaussian', NOISE_SIGMAS,   'sigma'),
    ('outlier',  OUTLIER_RATES,  'rate'),
]
MODEL_NAMES = ['STGCN', 'GAT', 'AGG-DGRU', 'DualRNN']

all_rows = []

for scenario, levels, level_label in SCENARIOS:
    print(f'\n{"="*60}\nScenario: {scenario}\n{"="*60}')
    for level in levels:
        print(f'  {level_label}={level}', end='', flush=True)
        seed_results = {mn: [] for mn in MODEL_NAMES}
        n_runs = 1 if level == 0.0 else N_SEEDS
        for seed in range(n_runs):
            rng = np.random.default_rng(seed)
            if scenario == 'missing':
                tc_c, dm_c = corrupt_missing(tc_raw, dm_raw, level, rng)
            elif scenario == 'gaussian':
                tc_c, dm_c = corrupt_noise(tc_raw, dm_raw, level, rng, tc_std_ref, dm_std_ref)
            else:
                tc_c, dm_c = corrupt_outlier(tc_raw, dm_raw, level, rng, tc_std_ref, dm_std_ref)

            m_stgcn = eval_panel_corrupted(stgcn_model, A_norm, T_stgcn, tc_c, dm_c,
                                            te_mask_t, y_panel_t, THRESHOLDS['STGCN'])
            m_gat   = eval_gat_corrupted(tc_c, dm_c, THRESHOLDS['GAT'])
            m_agg   = eval_panel_corrupted(agg_model, ni_t, T_agg, tc_c, dm_c,
                                            te_mask_t, y_panel_t, THRESHOLDS['AGG-DGRU'])
            m_dual  = eval_dual_corrupted(tc_c, dm_c, THRESHOLDS['DualRNN'])

            for mn, mm in [('STGCN',m_stgcn),('GAT',m_gat),('AGG-DGRU',m_agg),('DualRNN',m_dual)]:
                seed_results[mn].append(mm)

        for mn in MODEL_NAMES:
            runs = seed_results[mn]
            for metric in runs[0].keys():
                vals = [r[metric] for r in runs]
                all_rows.append({
                    'scenario': scenario, level_label: level,
                    'model': mn, 'metric': metric,
                    'mean': np.mean(vals), 'std': np.std(vals),
                })
        print(f' ✓')

results_df = pd.DataFrame(all_rows)
results_df.to_csv(f'{SAVE_DIR}/robustness_all_models.csv', index=False)
print(f'\nResults saved → {SAVE_DIR}/robustness_all_models.csv')

# ── SUMMARY TABLE ─────────────────────────────────────────────────────────────
print('\n' + '='*90)
print('ROBUSTNESS SUMMARY — F1 Macro (mean)')
print('='*90)
for scenario, levels, level_label in SCENARIOS:
    sub = results_df[(results_df['scenario']==scenario) & (results_df['metric']=='f1_macro')]
    pivot = sub.pivot_table(index=level_label, columns='model', values='mean')
    print(f'\n[{scenario}]')
    print(pivot.round(4).to_string())

# ── PLOTS ─────────────────────────────────────────────────────────────────────
COLORS = {'STGCN':'#E07B54', 'GAT':'#4C72B0', 'AGG-DGRU':'#55A868', 'DualRNN':'#8172B2'}
MARKERS= {'STGCN':'s',       'GAT':'D',        'AGG-DGRU':'^',        'DualRNN':'o'}

scenario_meta = [
    ('missing',  MISSING_RATES,  'rate',  'Missing Rate',      'Missing Data'),
    ('gaussian', NOISE_SIGMAS,   'sigma', 'Noise σ (×std)',    'Gaussian Noise'),
    ('outlier',  OUTLIER_RATES,  'rate',  'Outlier Rate',      'Point Outliers'),
]
metrics_plot = [
    ('f1_macro',    'F1 Macro'),
    ('f1_0',        'F1 – Class 0'),
    ('balanced_acc','Balanced Accuracy'),
]

fig, axes = plt.subplots(len(metrics_plot), len(scenario_meta),
                          figsize=(18, 12), sharex='col')
fig.suptitle('Robustness Comparison — All Models (TC+DM corrupted)',
             fontsize=14, fontweight='bold')

for row_i, (metric, metric_label) in enumerate(metrics_plot):
    for col_i, (scenario, levels, level_label, xlabel, title) in enumerate(scenario_meta):
        ax = axes[row_i][col_i]
        sub = results_df[(results_df['scenario']==scenario) & (results_df['metric']==metric)]
        for mn in MODEL_NAMES:
            msub = sub[sub['model']==mn].sort_values(level_label)
            ax.plot(msub[level_label], msub['mean'],
                    color=COLORS[mn], marker=MARKERS[mn], lw=1.8, ms=6, label=mn)
            if N_SEEDS > 1:
                ax.fill_between(msub[level_label],
                                msub['mean']-msub['std'], msub['mean']+msub['std'],
                                color=COLORS[mn], alpha=0.12)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(xlabel, fontsize=9)
        if col_i == 0: ax.set_ylabel(metric_label, fontsize=9)
        if row_i == 0: ax.set_title(title, fontsize=10, fontweight='bold')
        ax.grid(alpha=0.3, ls='--')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        if row_i == 0 and col_i == 2: ax.legend(fontsize=8, loc='lower left')

plt.tight_layout()
fig.savefig(f'{SAVE_DIR}/robustness_all_models.png', dpi=160, bbox_inches='tight')
plt.close()
print(f'Plot saved → {SAVE_DIR}/robustness_all_models.png')
print('\nDone.')
