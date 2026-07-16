# -*- coding: utf-8 -*-
"""
Unified re-evaluation of all models with threshold tuning on val set.

For each model:
  1. Load checkpoint
  2. Rebuild data in the exact format used during training
  3. Get softmax probabilities on val set → search optimal threshold (max f1_macro)
  4. Apply optimal threshold to test set → report metrics

Models evaluated on TIME split (test n=5535):
  STGCN, GAT, AGG-DGRU, DualRNN

Model evaluated on GRID split (test n≈4428, different split):
  ST-Transformer  (noted separately in table)
"""

import os, ast, random
from pathlib import Path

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
    classification_report, confusion_matrix, precision_score, recall_score,
)

DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED  = 42
CSV_PATH     = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR     = '/home/b5by/zhirong.b5by/work/willey revise/unified_eval_results'
os.makedirs(SAVE_DIR, exist_ok=True)

CKPTS = {
    'STGCN':          '/home/b5by/zhirong.b5by/work/willey revise/saved_models_stgcn_250/best_stgcn_binary.pt',
    'GAT':            '/home/b5by/zhirong.b5by/work/willey revise/saved_models_gat_250/best_gat_binary.pt',
    'AGG-DGRU':       '/home/b5by/zhirong.b5by/work/willey revise/saved_models_optuna/agg_dgru_trialbest_val_f1_macro_0.9892.pt',
    'DualRNN':        '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn/dual_rnn_server_val_f1_macro_1.0000.pt',
    'ST-Transformer': '/home/b5by/zhirong.b5by/work/willey revise/saved_models_st_no_leak/best_st_transformer_no_leak_grid_split.pt',
}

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

# ── SHARED UTILS ────────────────────────────────────────────────────────────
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

def load_df(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BIN_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BIN_COL] = df[BIN_COL].astype(int)
    return df

def parse_list(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v))
        return p if isinstance(p, (list, tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in parse_list(v)]
    return np.asarray(arr[:L] if len(arr) >= L else arr + [0.]*(L-len(arr)), dtype=np.float32)

def _split_once(idx, labels, ts, seed):
    idx = np.asarray(idx)
    ll  = np.asarray(labels).astype(int)[idx]
    cnt = np.bincount(ll, minlength=2)
    st  = ll if (len(np.unique(ll)) == 2 and np.all(cnt >= 2)) else None
    try:    return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True, stratify=st)
    except: return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True)

def time_split(df, test_size=0.2, val_size=0.2):
    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_te = max(1, int(np.ceil(len(months)*test_size)))
    n_va = max(1, int(np.ceil(len(months)*val_size)))
    if len(months) >= n_te + n_va + 1:
        te_m = set(months[-n_te:])
        va_m = set(months[-(n_te+n_va):-n_te])
        tr_m = set(months[:-(n_te+n_va)])
        tr = df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
        va = df.index[df[MONTH_COL].isin(va_m)].to_numpy()
        te = df.index[df[MONTH_COL].isin(te_m)].to_numpy()
        if min(len(tr),len(va),len(te)) > 0:
            print(f'  Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')
            return tr, va, te
    labels = df[BIN_COL].values.astype(int)
    all_idx = np.arange(len(df))
    tv, te = _split_once(all_idx, labels, test_size, RANDOM_SEED)
    vr = min(max(val_size/max(1e-12, 1-test_size), 1e-6), 1-1e-6)
    tr, va = _split_once(tv, labels, vr, RANDOM_SEED+1)
    return tr, va, te

def compute_metrics(yt, yp):
    yt, yp = np.asarray(yt).astype(int), np.asarray(yp).astype(int)
    return {
        'acc':           float(accuracy_score(yt, yp)),
        'balanced_acc':  float(balanced_accuracy_score(yt, yp)),
        'precision_0':   float(precision_score(yt, yp, pos_label=0, zero_division=0)),
        'recall_0':      float(recall_score(yt, yp, pos_label=0, zero_division=0)),
        'f1_0':          float(f1_score(yt, yp, pos_label=0, zero_division=0)),
        'precision_1':   float(precision_score(yt, yp, pos_label=1, zero_division=0)),
        'recall_1':      float(recall_score(yt, yp, pos_label=1, zero_division=0)),
        'f1_pos':        float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        'f1_macro':      float(f1_score(yt, yp, average='macro', zero_division=0)),
    }

def tune_threshold(prob_pos, y_true):
    """Search 181 thresholds on val set, return (best_th, best_f1_macro)."""
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true, (prob_pos >= th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

def build_adjacency(coords, k=K_NEIGHBORS):
    N = len(coords)
    k_eff = min(k+1, N)
    _, neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
    A = np.zeros((N, N), dtype=np.float32)
    for i, ns in enumerate(neigh):
        for j in ns[1:]: A[i,j] = A[j,i] = 1.
    return A

def normalize_adj(A):
    A_tilde = A + np.eye(len(A), dtype=np.float32)
    deg = A_tilde.sum(1)
    inv_sqrt = np.where(deg > 0, 1./np.sqrt(deg), 0.)
    return (inv_sqrt[:,None] * A_tilde * inv_sqrt[None,:]).astype(np.float32)

def build_neighbor_index(A):
    N = A.shape[0]
    max_deg = max((A[i]>0).sum()+1 for i in range(N))
    ni = np.full((N, max_deg), -1, dtype=np.int64)
    for i in range(N):
        nb = [i] + [j for j in np.where(A[i]>0)[0].tolist() if j!=i]
        ni[i, :len(nb)] = nb
    return ni

# ══════════════════════════════════════════════════════════════════════════
# PART A — Panel data  (STGCN, AGG-DGRU, ST-Transformer)
# ══════════════════════════════════════════════════════════════════════════
def build_panel(df, train_idx, sc, lon_col, split_label='time'):
    months_list = sorted(df[MONTH_COL].unique().tolist())
    M = len(months_list)
    mmap = {m: i for i, m in enumerate(months_list)}

    grid_info = df[[GRID_COL, LAT_COL, lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
    grid_ids  = grid_info[GRID_COL].tolist()
    gmap = {g: i for i, g in enumerate(grid_ids)}
    N = len(grid_ids)

    static_raw = df[sc].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan).fillna(0.).values.astype(np.float32)
    ss = StandardScaler().fit(static_raw[train_idx])
    static_sc = ss.transform(static_raw).astype(np.float32)
    D = static_sc.shape[1]

    tc_raw = np.stack([to_fixed(x, MAX_FIXED_LEN) for x in df[SEQ_COL_TC]])
    dm_raw = np.stack([to_fixed(x, MAX_FIXED_LEN) for x in df[SEQ_COL_DM]])
    tc_ss = StandardScaler().fit(tc_raw[train_idx].reshape(-1,1))
    dm_ss = StandardScaler().fit(dm_raw[train_idx].reshape(-1,1))
    tc = tc_ss.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
    dm = dm_ss.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

    X_dyn    = np.zeros((M, N, MAX_FIXED_LEN, 2), dtype=np.float32)
    X_static = np.zeros((M, N, D),                dtype=np.float32)
    y_panel  = np.full((M, N), -1,                dtype=np.int64)
    val_idx_from_ckpt = None  # not needed, we build from df
    tr_set = set(train_idx.tolist())

    val_idx_set  = set()
    test_idx_set = set()

    for row_i, row in df.iterrows():
        m, n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        X_dyn[m, n, :, 0] = tc[row_i]; X_dyn[m, n, :, 1] = dm[row_i]
        X_static[m, n]    = static_sc[row_i]
        y_panel[m, n]     = int(row[BIN_COL])

    # rebuild masks by row index
    val_mask_rows  = np.zeros(len(df), bool)
    test_mask_rows = np.zeros(len(df), bool)
    return {
        'X_dyn': X_dyn, 'X_static': X_static, 'y': y_panel,
        'grid_info': grid_info, 'grid_ids': grid_ids,
        'months': months_list, 'gmap': gmap, 'mmap': mmap,
        'N': N, 'D': D,
    }

def make_panel_masks(df, panel_info, tr_idx, va_idx, te_idx):
    M  = len(panel_info['months'])
    N  = panel_info['N']
    mmap = panel_info['mmap']; gmap = panel_info['gmap']
    tr_set, va_set, te_set = set(tr_idx.tolist()), set(va_idx.tolist()), set(te_idx.tolist())
    train_mask = np.zeros((M,N), bool)
    val_mask   = np.zeros((M,N), bool)
    test_mask  = np.zeros((M,N), bool)
    for row_i, row in df.iterrows():
        m, n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        if row_i in tr_set:   train_mask[m,n] = True
        elif row_i in va_set: val_mask[m,n]   = True
        elif row_i in te_set: test_mask[m,n]  = True
    return (torch.tensor(train_mask, device=DEVICE),
            torch.tensor(val_mask,   device=DEVICE),
            torch.tensor(test_mask,  device=DEVICE))

# ══════════════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS (inline to avoid import issues)
# ══════════════════════════════════════════════════════════════════════════

# ── STGCN ──────────────────────────────────────────────────────────────────
class GraphConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__(); self.linear = nn.Linear(in_c, out_c)
    def forward(self, x, A): return self.linear(torch.einsum('ij,bjtc->bitc', A, x))

class TemporalConv(nn.Module):
    def __init__(self, in_c, out_c, k=3):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, (1,k), padding=(0,k//2))
    def forward(self, x):
        return self.conv(x.permute(0,3,1,2)).permute(0,2,3,1)

class STGCNBlock(nn.Module):
    def __init__(self, in_c, hid, drop=0.3):
        super().__init__()
        self.tconv1  = TemporalConv(in_c, hid); self.gconv = GraphConv(hid, hid)
        self.tconv2  = TemporalConv(hid, hid);  self.norm  = nn.LayerNorm(hid)
        self.dropout = nn.Dropout(drop)
        self.res_proj = nn.Linear(in_c, hid) if in_c!=hid else nn.Identity()
    def forward(self, x, A):
        res = self.res_proj(x)
        x = F.relu(self.tconv1(x)); x = F.relu(self.gconv(x, A))
        x = self.norm(self.tconv2(x) + res); x = F.relu(x); return self.dropout(x)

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

# ── GAT ────────────────────────────────────────────────────────────────────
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

# ── AGG-DGRU ───────────────────────────────────────────────────────────────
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
        self.h = h; self.hd = d//h; self.sc = self.hd**-.5
        self.q_proj = nn.Linear(d,d); self.k_proj = nn.Linear(d,d)
        self.v_proj = nn.Linear(d,d); self.out_proj = nn.Linear(d,d)
        self.dropout = nn.Dropout(drop)
    def forward(self, x, ni):
        B,N,D = x.shape; K = ni.shape[1]
        q = self.q_proj(x).view(B,N,self.h,self.hd)
        k = self.k_proj(x).view(B,N,self.h,self.hd)
        v = self.v_proj(x).view(B,N,self.h,self.hd)
        valid = ni>=0; idx = ni.clamp(0)
        sc = (q.unsqueeze(2)*k[:,idx]).sum(-1)*self.sc
        sc = sc.masked_fill(~valid.view(1,N,K,1), -1e9)
        a  = self.dropout(torch.softmax(sc,2))
        return self.out_proj((a.unsqueeze(-1)*v[:,idx]).sum(2).reshape(B,N,D))

class GatedSpatialBlock(nn.Module):
    def __init__(self, d, h, ff, drop):
        super().__init__()
        self.norm1 = nn.LayerNorm(d); self.attn = LocalSpatialAttn(d,h,drop)
        self.spatial_gate = nn.Sequential(nn.Linear(d*2,d), nn.Sigmoid())
        self.dropout1 = nn.Dropout(drop); self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d,ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff,d))
        self.dropout2 = nn.Dropout(drop)
    def forward(self, x, ni):
        s = self.attn(self.norm1(x), ni)
        x = x + self.dropout1(self.spatial_gate(torch.cat([x,s],-1))*s)
        return x + self.dropout2(self.ffn(self.norm2(x)))

class AdaptiveGraphGatedDualGRUClassifier(nn.Module):
    def __init__(self, num_nodes, static_dim, rnn_type='gru', hidden_size=64,
                 num_layers=1, bidirectional=False, d_model=64, nhead=4,
                 num_spatial_layers=2, dim_feedforward=128, dropout=0.1, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type.lower()=='lstm' else nn.GRU
        self.rod = hidden_size*(2 if bidirectional else 1)
        kw = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                  dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw); self.rnn_dm = RNN(1, hidden_size, **kw)
        self.pool_tc = TemporalAttnPool(self.rod); self.pool_dm = TemporalAttnPool(self.rod)
        self.static_encoder = nn.Sequential(nn.LayerNorm(static_dim),
            nn.Linear(static_dim,self.rod), nn.GELU(), nn.Dropout(dropout))
        self.cross_modal_gate = nn.Sequential(nn.Linear(self.rod*3,self.rod), nn.Sigmoid())
        self.fusion_proj = nn.Sequential(nn.LayerNorm(self.rod*2),
            nn.Linear(self.rod*2,d_model), nn.GELU(), nn.Dropout(dropout))
        self.spatial_blocks = nn.ModuleList([
            GatedSpatialBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model,d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))
    def forward(self, x_dyn, x_static, ni):
        B,N,T,_ = x_dyn.shape
        tc = x_dyn[...,0:1].reshape(B*N,T,1); dm = x_dyn[...,1:2].reshape(B*N,T,1)
        st = x_static.reshape(B*N,-1)
        e_tc,_ = self.pool_tc(self.rnn_tc(tc)[0]); e_dm,_ = self.pool_dm(self.rnn_dm(dm)[0])
        e_st   = self.static_encoder(st)
        gate   = self.cross_modal_gate(torch.cat([e_tc,e_dm,e_st],-1))
        fused  = self.fusion_proj(torch.cat([gate*e_tc+(1-gate)*e_dm, e_st],-1))
        nr = fused.reshape(B,N,-1)
        for b in self.spatial_blocks: nr = b(nr, ni)
        return self.classifier(nr)

# ── DualRNN ─────────────────────────────────────────────────────────────────
class DualRNNClassifier(nn.Module):
    def __init__(self, rnn_type, hidden_size, num_layers, bidirectional,
                 dropout, static_dim, mlp_hidden, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type=='lstm' else nn.GRU
        kw  = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                   dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw); self.rnn_dm = RNN(1, hidden_size, **kw)
        rod = hidden_size*(2 if bidirectional else 1)
        self.mlp = nn.Sequential(
            nn.Linear(rod*2+static_dim, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes))
    def forward(self, tc, dm, st):
        return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],
                                   self.rnn_dm(dm)[0][:,-1,:], st], 1))

class UAMDataset(Dataset):
    def __init__(self, df, sc, L, scaler):
        self.tc = np.stack([to_fixed(x, L) for x in df[SEQ_COL_TC]])
        self.dm = np.stack([to_fixed(x, L) for x in df[SEQ_COL_DM]])
        raw = df[sc].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
        self.st = scaler.transform(raw).astype(np.float32)
        self.y  = df[BIN_COL].astype(int).values
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return (torch.tensor(self.tc[i]).unsqueeze(-1),
                torch.tensor(self.dm[i]).unsqueeze(-1),
                torch.tensor(self.st[i]),
                torch.tensor(self.y[i]).long())

# ── ST-Transformer ──────────────────────────────────────────────────────────
class STLocalSpatialAttn(nn.Module):
    def __init__(self, d, h, drop=0.2):
        super().__init__()
        self.h=h; self.hd=d//h; self.sc=self.hd**-.5
        self.q_proj=nn.Linear(d,d); self.k_proj=nn.Linear(d,d)
        self.v_proj=nn.Linear(d,d); self.out_proj=nn.Linear(d,d)
        self.dropout=nn.Dropout(drop)
    def forward(self, x, ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q_proj(x).view(B,N,self.h,self.hd); k=self.k_proj(x).view(B,N,self.h,self.hd)
        v=self.v_proj(x).view(B,N,self.h,self.hd)
        valid=ni>=0; idx=ni.clamp(0)
        sc=(q.unsqueeze(2)*k[:,idx]).sum(-1)*self.sc
        sc=sc.masked_fill(~valid.view(1,N,K,1),-1e9)
        a=self.dropout(torch.softmax(sc,2))
        return self.out_proj((a.unsqueeze(-1)*v[:,idx]).sum(2).reshape(B,N,D))

class STLocalSpatialBlock(nn.Module):
    def __init__(self, d, h, ff, drop):
        super().__init__()
        self.norm1=nn.LayerNorm(d); self.attn=STLocalSpatialAttn(d,h,drop); self.dropout1=nn.Dropout(drop)
        self.norm2=nn.LayerNorm(d)
        self.ffn=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d))
        self.dropout2=nn.Dropout(drop)
    def forward(self, x, ni):
        x=x+self.dropout1(self.attn(self.norm1(x),ni)); return x+self.dropout2(self.ffn(self.norm2(x)))

class STTransformerNoLeakBinaryClassifier(nn.Module):
    def __init__(self, dynamic_channels, static_dim, max_len=48, d_model=64,
                 nhead=4, num_temporal_layers=1, num_spatial_layers=2,
                 dim_feedforward=128, dropout=0.2, num_classes=2):
        super().__init__()
        self.max_len=max_len; self.d=d_model
        self.dynamic_proj=nn.Linear(dynamic_channels,d_model)
        self.static_proj=nn.Linear(static_dim,d_model)
        self.time_embedding=nn.Parameter(torch.randn(1,1,max_len,d_model)*0.02)
        self.input_norm=nn.LayerNorm(d_model)
        tl=nn.TransformerEncoderLayer(d_model=d_model,nhead=nhead,dim_feedforward=dim_feedforward,
            dropout=dropout,batch_first=True,norm_first=True,activation='gelu')
        self.temporal_encoder=nn.TransformerEncoder(tl,num_layers=num_temporal_layers)
        self.spatial_blocks=nn.ModuleList([
            STLocalSpatialBlock(d_model,nhead,dim_feedforward,dropout)
            for _ in range(num_spatial_layers)])
        self.classifier=nn.Sequential(nn.LayerNorm(d_model),nn.Linear(d_model,d_model),
            nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model,num_classes))
    def forward(self, x_dyn, x_static, ni):
        B,N,T,_=x_dyn.shape
        x=self.dynamic_proj(x_dyn)+self.static_proj(x_static).unsqueeze(2)
        x=self.input_norm(x+self.time_embedding[:,:,:T,:])
        x=self.temporal_encoder(x.reshape(B*N,T,self.d)).mean(1).reshape(B,N,-1)
        for b in self.spatial_blocks: x=b(x,ni)
        return self.classifier(x)

# ══════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════
set_seed()
print('\n=== Loading data ===')
df = load_df(CSV_PATH)
sc = get_static_cols(df)
lon_col = resolve_lon(df)

# ── Time split (shared by STGCN, GAT, AGG-DGRU, DualRNN) ──
tr_idx, va_idx, te_idx = time_split(df)
print(f'Time split: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}')
print('Train label dist:', np.bincount(df[BIN_COL].values[tr_idx], minlength=2).tolist())

# ── Panel (STGCN + AGG-DGRU) ──
print('\nBuilding panel tensors...')
panel = build_panel(df, tr_idx, sc, lon_col)
train_mask_p, val_mask_p, test_mask_p = make_panel_masks(df, panel, tr_idx, va_idx, te_idx)

coords = panel['grid_info'][[LAT_COL, lon_col]].apply(pd.to_numeric, errors='coerce').fillna(0.).values
A      = build_adjacency(coords)
A_norm = torch.tensor(normalize_adj(A), device=DEVICE)
ni_np  = build_neighbor_index(A)
ni     = torch.tensor(ni_np, device=DEVICE)

X_dyn    = torch.tensor(panel['X_dyn'],    device=DEVICE)
X_static = torch.tensor(panel['X_static'], device=DEVICE)
y_panel  = torch.tensor(panel['y'],        device=DEVICE)

# ── GAT data ──
print('Building GAT data...')
tc_raw = np.stack([to_fixed(x, 48) for x in df[SEQ_COL_TC]])
dm_raw = np.stack([to_fixed(x, 48) for x in df[SEQ_COL_DM]])
static_raw = df[sc].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
tc_stats = np.stack([tc_raw.mean(1), tc_raw.std(1), tc_raw.max(1), tc_raw.sum(1)], 1)
dm_stats = np.stack([dm_raw.mean(1), dm_raw.std(1), dm_raw.max(1), dm_raw.sum(1)], 1)
gat_raw = np.concatenate([static_raw, tc_raw, dm_raw, tc_stats, dm_stats], 1).astype(np.float32)
gat_sc  = StandardScaler().fit(gat_raw[tr_idx])
gat_x   = torch.tensor(gat_sc.transform(gat_raw).astype(np.float32), device=DEVICE)
gat_y   = torch.tensor(df[BIN_COL].values.astype(int), dtype=torch.long, device=DEVICE)

# Build full edge_index (for test inference, all nodes visible)
edge_set = set()
for _, part in df.groupby(MONTH_COL, sort=False):
    if len(part) <= 1: continue
    c2 = part[[LAT_COL, lon_col]].apply(pd.to_numeric, errors='coerce').fillna(0.).values
    nids = part.index.to_numpy()
    k_eff = min(K_NEIGHBORS+1, len(part))
    _, neigh = NearestNeighbors(n_neighbors=k_eff).fit(c2).kneighbors(c2)
    for li, ns in enumerate(neigh):
        u = int(nids[li])
        for lj in ns[1:]:
            v = int(nids[lj])
            if u!=v: edge_set.add((u,v)); edge_set.add((v,u))
sdf = df.sort_values([GRID_COL, MONTH_COL])
for _, part in sdf.groupby(GRID_COL, sort=False):
    ids = part.index.to_list()
    for u, v in zip(ids[:-1], ids[1:]):
        if u!=v: edge_set.add((int(u),int(v))); edge_set.add((int(v),int(u)))
gat_edge = torch.tensor(sorted(edge_set), dtype=torch.long).t().contiguous().to(DEVICE)

gat_tr_mask = torch.zeros(len(df), dtype=torch.bool, device=DEVICE)
gat_va_mask = torch.zeros(len(df), dtype=torch.bool, device=DEVICE)
gat_te_mask = torch.zeros(len(df), dtype=torch.bool, device=DEVICE)
gat_tr_mask[tr_idx] = True; gat_va_mask[va_idx] = True; gat_te_mask[te_idx] = True

# ── DualRNN DataLoaders ──
dual_ckpt  = torch.load(CKPTS['DualRNN'], map_location=DEVICE, weights_only=False)
dual_p     = dual_ckpt['params']
dual_sc_cols = dual_ckpt['static_cols']
dual_scaler  = StandardScaler().fit(
    df.iloc[tr_idx][dual_sc_cols].apply(pd.to_numeric, errors='coerce')
    .replace([np.inf,-np.inf],np.nan).fillna(0.).values)
L_dual = dual_p['fixed_len']
df_va  = df.iloc[va_idx].copy().reset_index(drop=True)
df_te  = df.iloc[te_idx].copy().reset_index(drop=True)
va_loader  = DataLoader(UAMDataset(df_va, dual_sc_cols, L_dual, dual_scaler), batch_size=256, shuffle=False)
te_loader  = DataLoader(UAMDataset(df_te, dual_sc_cols, L_dual, dual_scaler), batch_size=256, shuffle=False)

# ── ST-Transformer: grid split ──
print('Building ST-Transformer grid-split data...')
st_ckpt = torch.load(CKPTS['ST-Transformer'], map_location=DEVICE, weights_only=False)
st_cfg  = st_ckpt['config']

def grid_stratified_split(df, test_size=0.2, val_size=0.2, seed=42):
    grid_ids_all = np.array(sorted(df[GRID_COL].dropna().unique().tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(grid_ids_all)
    n_te = max(1, int(np.ceil(len(grid_ids_all)*test_size)))
    n_va = max(1, int(np.ceil(len(grid_ids_all)*val_size)))
    if len(grid_ids_all) >= n_te+n_va+1:
        te_g = set(grid_ids_all[:n_te])
        va_g = set(grid_ids_all[n_te:n_te+n_va])
        tr_g = set(grid_ids_all[n_te+n_va:])
        tr_i = df.index[df[GRID_COL].isin(tr_g)].to_numpy()
        va_i = df.index[df[GRID_COL].isin(va_g)].to_numpy()
        te_i = df.index[df[GRID_COL].isin(te_g)].to_numpy()
        print(f'  Grid split — train grids={len(tr_g)}, val={len(va_g)}, test={len(te_g)}')
        print(f'  Samples — train={len(tr_i)}, val={len(va_i)}, test={len(te_i)}')
        return tr_i, va_i, te_i
    raise ValueError('Not enough grids for split')

st_tr, st_va, st_te = grid_stratified_split(df)
st_panel  = build_panel(df, st_tr, sc, lon_col)
st_tr_m, st_va_m, st_te_m = make_panel_masks(df, st_panel, st_tr, st_va, st_te)
st_X_dyn    = torch.tensor(st_panel['X_dyn'],    device=DEVICE)
st_X_static = torch.tensor(st_panel['X_static'], device=DEVICE)
st_y        = torch.tensor(st_panel['y'],         device=DEVICE)
st_A = build_adjacency(
    st_panel['grid_info'][[LAT_COL, lon_col]].apply(pd.to_numeric, errors='coerce').fillna(0.).values)
st_ni = torch.tensor(build_neighbor_index(st_A), device=DEVICE)

# ══════════════════════════════════════════════════════════════════════════
# EVALUATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def eval_panel_model(model, X_dyn_eff, extra_arg, val_mask, test_mask, y):
    """For STGCN (extra_arg=A_norm) and AGG-DGRU (extra_arg=ni)."""
    model.eval()
    logits   = model(X_dyn_eff, X_static, extra_arg)
    prob_pos = torch.softmax(logits, -1)[..., 1]
    p_val  = prob_pos[val_mask].cpu().numpy()
    y_val  = y[val_mask].cpu().numpy()
    p_test = prob_pos[test_mask].cpu().numpy()
    y_test = y[test_mask].cpu().numpy()
    return p_val, y_val, p_test, y_test

@torch.no_grad()
def eval_gat_model(model, x, edge_index, va_mask, te_mask, y):
    model.eval()
    logits   = model(x, edge_index)
    prob_pos = torch.softmax(logits, -1)[:, 1]
    p_val  = prob_pos[va_mask].cpu().numpy(); y_val  = y[va_mask].cpu().numpy()
    p_test = prob_pos[te_mask].cpu().numpy(); y_test = y[te_mask].cpu().numpy()
    return p_val, y_val, p_test, y_test

@torch.no_grad()
def eval_dual_rnn(model, va_ldr, te_ldr):
    model.eval()
    def get_probs(ldr):
        ps, ys = [], []
        for tc, dm, st, y in ldr:
            tc, dm, st = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)
            p = torch.softmax(model(tc, dm, st), 1)[:,1].cpu().numpy()
            ps.append(p); ys.append(y.numpy())
        return np.concatenate(ps), np.concatenate(ys)
    return (*get_probs(va_ldr), *get_probs(te_ldr))

def run_eval(name, p_val, y_val, p_test, y_test):
    best_th, best_val_f1 = tune_threshold(p_val, y_val)
    pred_test = (p_test >= best_th).astype(int)
    m = compute_metrics(y_test, pred_test)
    m05 = compute_metrics(y_test, (p_test >= 0.5).astype(int))
    print(f'\n{"─"*60}')
    print(f'{name}')
    print(f'  Best threshold (val): {best_th:.3f}  val f1_macro={best_val_f1:.4f}')
    print(f'  Test (threshold={best_th:.3f}): {m}')
    print(f'  Test (threshold=0.50): {m05}')
    print(f'  Confusion matrix (threshold={best_th:.3f}):')
    print('  ', confusion_matrix(y_test, pred_test, labels=[0,1]))
    print(f'  Classification report:')
    print(classification_report(y_test, pred_test, digits=4, zero_division=0,
                                target_names=['class_0','class_1']))
    return {'model': name, 'threshold': best_th, 'val_f1_macro': best_val_f1,
            'n_test': len(y_test), **m}

# ══════════════════════════════════════════════════════════════════════════
# RUN ALL MODELS
# ══════════════════════════════════════════════════════════════════════════
results = []

# ── STGCN ──────────────────────────────────────────────────────────────────
print('\n=== STGCN ===')
stgcn_ckpt = torch.load(CKPTS['STGCN'], map_location=DEVICE, weights_only=False)
stgcn_cfg  = stgcn_ckpt['config']
T_stgcn    = stgcn_cfg['fixed_len']
stgcn_model = STGCNBinaryClassifier(
    dynamic_channels=2, static_dim=panel['D'],
    hidden_channels=stgcn_cfg['hidden_channels'],
    static_hidden=stgcn_cfg['static_hidden'],
    num_blocks=stgcn_cfg['num_blocks'],
    dropout=stgcn_cfg['dropout'],
).to(DEVICE)
stgcn_model.load_state_dict(stgcn_ckpt['model_state_dict'])
p_val, y_val, p_te, y_te = eval_panel_model(
    stgcn_model, X_dyn[:, :, :T_stgcn, :], A_norm, val_mask_p, test_mask_p, y_panel)
results.append(run_eval('STGCN (time split)', p_val, y_val, p_te, y_te))

# ── GAT ────────────────────────────────────────────────────────────────────
print('\n=== GAT ===')
gat_ckpt  = torch.load(CKPTS['GAT'], map_location=DEVICE, weights_only=False)
gat_cfg   = gat_ckpt['config']
gat_model = GATBinaryClassifier(
    in_channels=gat_cfg['in_channels'],
    hidden_channels=gat_cfg['hidden_channels'],
    heads=gat_cfg['heads'],
    num_layers=gat_cfg['num_layers'],
    dropout=gat_cfg['dropout'],
).to(DEVICE)
gat_model.load_state_dict(gat_ckpt['model_state_dict'])
p_val, y_val, p_te, y_te = eval_gat_model(
    gat_model, gat_x, gat_edge, gat_va_mask, gat_te_mask, gat_y)
results.append(run_eval('GAT (time split)', p_val, y_val, p_te, y_te))

# ── AGG-DGRU ───────────────────────────────────────────────────────────────
print('\n=== AGG-DGRU ===')
agg_ckpt = torch.load(CKPTS['AGG-DGRU'], map_location=DEVICE, weights_only=False)
agg_p    = agg_ckpt['params']
T_agg    = int(agg_p['fixed_len'])
agg_model = AdaptiveGraphGatedDualGRUClassifier(
    num_nodes=panel['N'], static_dim=panel['D'],
    rnn_type=agg_p['rnn_type'], hidden_size=agg_p['hidden_size'],
    num_layers=agg_p['num_layers'], bidirectional=agg_p['bidirectional'],
    d_model=agg_p['d_model'], nhead=agg_p['nhead'],
    num_spatial_layers=agg_p['num_spatial_layers'],
    dim_feedforward=agg_p['dim_feedforward'], dropout=agg_p['dropout'],
).to(DEVICE)
agg_model.load_state_dict(agg_ckpt['model_state_dict'])
p_val, y_val, p_te, y_te = eval_panel_model(
    agg_model, X_dyn[:, :, :T_agg, :], ni, val_mask_p, test_mask_p, y_panel)
results.append(run_eval('AGG-DGRU (time split)', p_val, y_val, p_te, y_te))

# ── DualRNN ─────────────────────────────────────────────────────────────────
print('\n=== DualRNN ===')
dual_model = DualRNNClassifier(
    rnn_type=dual_p['rnn_type'], hidden_size=dual_p['hidden_size'],
    num_layers=dual_p['num_layers'], bidirectional=dual_p['bidirectional'],
    dropout=dual_p['dropout'],
    static_dim=UAMDataset(df_va, dual_sc_cols, L_dual, dual_scaler).st.shape[1],
    mlp_hidden=dual_p['mlp_hidden'],
).to(DEVICE)
dual_model.load_state_dict(dual_ckpt['model_state_dict'])
p_val, y_val, p_te, y_te = eval_dual_rnn(dual_model, va_loader, te_loader)
results.append(run_eval('DualRNN (time split)', p_val, y_val, p_te, y_te))

# ── ST-Transformer (grid split) ─────────────────────────────────────────────
print('\n=== ST-Transformer (grid split — different test set) ===')
st_model = STTransformerNoLeakBinaryClassifier(
    dynamic_channels=2, static_dim=st_panel['D'],
    max_len=st_cfg['fixed_len'],
    d_model=st_cfg['d_model'], nhead=st_cfg['nhead'],
    num_temporal_layers=st_cfg['num_temporal_layers'],
    num_spatial_layers=st_cfg['num_spatial_layers'],
    dim_feedforward=st_cfg['dim_feedforward'],
    dropout=st_cfg['dropout'],
).to(DEVICE)
st_model.load_state_dict(st_ckpt['model_state_dict'])
T_st = st_cfg['fixed_len']

with torch.no_grad():
    st_model.eval()
    logits_st  = st_model(st_X_dyn[:,:,:T_st,:], st_X_static, st_ni)
    prob_st    = torch.softmax(logits_st, -1)[...,1]
    p_val_st   = prob_st[st_va_m].cpu().numpy(); y_val_st  = st_y[st_va_m].cpu().numpy()
    p_te_st    = prob_st[st_te_m].cpu().numpy(); y_te_st   = st_y[st_te_m].cpu().numpy()
results.append(run_eval('ST-Transformer (grid split)', p_val_st, y_val_st, p_te_st, y_te_st))

# ══════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE + PLOTS
# ══════════════════════════════════════════════════════════════════════════
cmp_df = pd.DataFrame(results)
cols_show = ['model','n_test','threshold','val_f1_macro',
             'acc','balanced_acc','precision_0','recall_0','f1_0','f1_macro']
print('\n' + '='*90)
print('UNIFIED EVALUATION SUMMARY (threshold tuned on val set)')
print('='*90)
print(cmp_df[cols_show].to_string(index=False))
cmp_df.to_csv(f'{SAVE_DIR}/unified_eval_results.csv', index=False)
print(f'\nSaved: {SAVE_DIR}/unified_eval_results.csv')

# ── Bar chart ───────────────────────────────────────────────────────────────
time_split_models = [r for r in results if 'time split' in r['model']]
names   = [r['model'].replace(' (time split)','') for r in time_split_models]
metrics = ['f1_macro', 'f1_0', 'precision_0', 'recall_0', 'balanced_acc']
titles  = ['Macro-F1', 'F1 (Class 0)', 'Precision (Class 0)', 'Recall (Class 0)', 'Balanced Acc']
colors  = ['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#CCB974']

fig, axes = plt.subplots(1, 5, figsize=(20, 5))
fig.suptitle('Unified Re-evaluation (threshold tuned on val set, time split)',
             fontsize=13, fontweight='bold')

for ax, met, title in zip(axes, metrics, titles):
    vals = [r[met] for r in time_split_models]
    bars = ax.bar(names, vals, color=colors, width=0.55, edgecolor='white', linewidth=1.2)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_ylim(0, 1.12); ax.set_xticklabels(names, rotation=25, ha='right', fontsize=8)
    ax.grid(axis='y', alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.01, f'{v:.3f}',
                ha='center', va='bottom', fontsize=7.5, fontweight='bold')

plt.tight_layout()
fig.savefig(f'{SAVE_DIR}/unified_eval_comparison.png', dpi=160, bbox_inches='tight')
plt.close()
print(f'Plot saved: {SAVE_DIR}/unified_eval_comparison.png')
print('\nDone.')
