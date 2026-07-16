# -*- coding: utf-8 -*-
"""
Grid-split unified evaluation for DualRNN and AGG-DGRU.

Why grid split:
  Labels are 100% static per grid (same 90 grids always class=0 across all 12 months).
  Time split leaks all class=0 grids into training; grid split holds out unseen grids.

Split design (stratified by binary label, 60/20/20):
  train: 54 class-0 + 1100 class-1 = 1154 grids × 12 months = 13,848 rows
  val:   18 class-0 +  367 class-1 =  385 grids × 12 months =  4,620 rows
  test:  18 class-0 +  367 class-1 =  385 grids × 12 months =  4,620 rows

DualRNN   – strictly inductive: only train-grid rows seen during training.
AGG-DGRU  – transductive: full spatial graph (all 1924 grids); loss/metrics
             computed only on respective grid-index masks.
"""

import os, ast, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, balanced_accuracy_score, confusion_matrix,
)

# ── CONFIG ────────────────────────────────────────────────────────────────────
CSV_PATH    = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR    = '/home/b5by/zhirong.b5by/work/willey revise/grid_split_results'
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED        = 42
GRID_SPLIT  = (0.6, 0.2, 0.2)     # train / val / test fraction of grids
MAX_EPOCHS  = 300
PATIENCE    = 50
K_NEIGHBORS = 8
T_EFF       = 32                   # sequence length (fixed_len)

LABEL_MAP  = {0: 0, 1: 1, 2: 1}
LAT_COL    = 'Latitude'
LON_CANDS  = ['Longtitude', 'Longitude']
GRID_COL   = 'Grid ID'
MONTH_COL  = 'month'
LABEL_COL  = 'label'
SEQ_TC     = 'Traffic Congestion'
SEQ_DM     = 'Demand'
BIN_COL    = '_binary_label'

DUAL_PARAMS = {
    'rnn_type': 'lstm', 'hidden_size': 64, 'num_layers': 2,
    'bidirectional': True, 'mlp_hidden': 128, 'dropout': 0.2,
    'lr': 5e-4, 'weight_decay': 1e-4, 'batch_size': 256,
}
AGG_PARAMS = {
    'd_model': 128, 'rnn_type': 'lstm', 'hidden_size': 64,
    'num_layers': 2, 'bidirectional': True,
    'nhead': 2, 'num_spatial_layers': 2, 'dim_feedforward': 192,
    'dropout': 0.17569616354472614,
    'lr': 0.0018146075082838495,
    'weight_decay': 3.670129882717633e-05,
    'focal_gamma': 1.288650461458149,
}

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')

# ── SEED ─────────────────────────────────────────────────────────────────────
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True

set_seed()

# ── DATA UTILS ───────────────────────────────────────────────────────────────
def resolve_lon(df):
    for c in LON_CANDS:
        if c in df.columns: return c
    raise ValueError('Longitude column not found')

def get_static_cols(df):
    lon = resolve_lon(df)
    candidates = [LAT_COL, lon, 'Area Type', 'Dist_km', 'Avg_House_Price',
                  'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
                  'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    return [c for c in candidates if c in df.columns]

def parse_seq(v):
    if isinstance(v, (list, np.ndarray)): return [float(x) for x in v]
    try:
        p = ast.literal_eval(str(v))
        return [float(x) for x in p] if isinstance(p, (list, tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = parse_seq(v)
    return np.array(arr[:L] if len(arr) >= L else arr + [0.]*(L-len(arr)), dtype=np.float32)

def load_df(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BIN_COL, SEQ_TC, SEQ_DM]).copy().reset_index(drop=True)
    df[BIN_COL] = df[BIN_COL].astype(int)
    return df

def metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        'f1_macro':     f1_score(y_true, y_pred, average='macro',   zero_division=0),
        'f1_0':         f1_score(y_true, y_pred, pos_label=0,        zero_division=0),
        'f1_1':         f1_score(y_true, y_pred, pos_label=1,        zero_division=0),
        'prec_0':       precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        'rec_0':        recall_score(y_true, y_pred,   pos_label=0,  zero_division=0),
        'balanced_acc': balanced_accuracy_score(y_true, y_pred),
        'acc':          accuracy_score(y_true, y_pred),
    }

def tune_threshold(prob_pos, y_true):
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true, (prob_pos >= th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

# ── GRID SPLIT ────────────────────────────────────────────────────────────────
def make_grid_split(df, train_frac=0.6, val_frac=0.2, seed=SEED):
    """Stratified grid split by binary label. Returns (train_grids, val_grids, test_grids) as sets."""
    grid_label = df.drop_duplicates(GRID_COL).set_index(GRID_COL)[BIN_COL].to_dict()
    c0 = np.array([g for g, l in grid_label.items() if l == 0])
    c1 = np.array([g for g, l in grid_label.items() if l == 1])

    rng = np.random.default_rng(seed)
    rng.shuffle(c0); rng.shuffle(c1)

    def _split(arr):
        n = len(arr)
        n_val  = max(1, round(n * val_frac))
        n_test = max(1, round(n * (1 - train_frac - val_frac)))
        return arr[n_val+n_test:], arr[:n_val], arr[n_val:n_val+n_test]

    tr_c0, va_c0, te_c0 = _split(c0)
    tr_c1, va_c1, te_c1 = _split(c1)

    train = set(tr_c0.tolist()) | set(tr_c1.tolist())
    val   = set(va_c0.tolist()) | set(va_c1.tolist())
    test  = set(te_c0.tolist()) | set(te_c1.tolist())

    print(f'Grid split — train: {len(train)} ({len(tr_c0)} c0 + {len(tr_c1)} c1)'
          f'  val: {len(val)} ({len(va_c0)} c0 + {len(va_c1)} c1)'
          f'  test: {len(test)} ({len(te_c0)} c0 + {len(te_c1)} c1)')
    return train, val, test

# ── FOCAL LOSS ────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer('weight', weight)
        self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        return ((1.0 - torch.exp(-ce)) ** self.gamma * ce).mean()

def make_class_weights(labels_np):
    counts  = np.bincount(labels_np.astype(int), minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 1: DualRNN  (strictly inductive)
# ═══════════════════════════════════════════════════════════════════════════════
class DualRNNClassifier(nn.Module):
    def __init__(self, hidden_size, num_layers, bidirectional, dropout,
                 static_dim, mlp_hidden, rnn_type='lstm'):
        super().__init__()
        RNN = nn.LSTM if rnn_type.lower() == 'lstm' else nn.GRU
        rod  = hidden_size * (2 if bidirectional else 1)
        kw   = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                    dropout=dropout if num_layers > 1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)
        self.mlp = nn.Sequential(
            nn.LayerNorm(rod * 2 + static_dim),
            nn.Linear(rod * 2 + static_dim, mlp_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 2))
    def forward(self, tc, dm, st):
        h_tc = self.rnn_tc(tc)[0][:, -1, :]
        h_dm = self.rnn_dm(dm)[0][:, -1, :]
        return self.mlp(torch.cat([h_tc, h_dm, st], dim=1))

class DualRNNDataset(Dataset):
    def __init__(self, df, static_cols, scaler):
        self.tc  = torch.tensor(
            np.stack([to_fixed(x, T_EFF) for x in df[SEQ_TC]]).reshape(-1, T_EFF, 1))
        self.dm  = torch.tensor(
            np.stack([to_fixed(x, T_EFF) for x in df[SEQ_DM]]).reshape(-1, T_EFF, 1))
        raw      = df[static_cols].apply(pd.to_numeric, errors='coerce') \
                     .replace([np.inf, -np.inf], np.nan).fillna(0.).values.astype(np.float32)
        self.st  = torch.tensor(scaler.transform(raw))
        self.y   = torch.tensor(df[BIN_COL].astype(int).values)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return self.tc[i], self.dm[i], self.st[i], self.y[i]

def train_dual_rnn(df, train_grids, val_grids, test_grids, static_cols):
    df_tr = df[df[GRID_COL].isin(train_grids)].reset_index(drop=True)
    df_va = df[df[GRID_COL].isin(val_grids)].reset_index(drop=True)
    df_te = df[df[GRID_COL].isin(test_grids)].reset_index(drop=True)

    scaler = StandardScaler().fit(
        df_tr[static_cols].apply(pd.to_numeric, errors='coerce')
        .replace([np.inf, -np.inf], np.nan).fillna(0.).values)

    ds_tr = DualRNNDataset(df_tr, static_cols, scaler)
    ds_va = DualRNNDataset(df_va, static_cols, scaler)
    ds_te = DualRNNDataset(df_te, static_cols, scaler)
    loader_tr = DataLoader(ds_tr, batch_size=DUAL_PARAMS['batch_size'], shuffle=True)
    loader_va = DataLoader(ds_va, batch_size=512, shuffle=False)
    loader_te = DataLoader(ds_te, batch_size=512, shuffle=False)

    p = DUAL_PARAMS
    model = DualRNNClassifier(
        hidden_size=p['hidden_size'], num_layers=p['num_layers'],
        bidirectional=p['bidirectional'], dropout=p['dropout'],
        static_dim=ds_tr.st.shape[1], mlp_hidden=p['mlp_hidden'],
        rnn_type=p['rnn_type']).to(DEVICE)

    cw        = make_class_weights(df_tr[BIN_COL].values)
    criterion = FocalLoss(weight=cw, gamma=AGG_PARAMS['focal_gamma'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=p['lr']*0.01)

    best_score, best_state, best_th, no_improve = -1., None, 0.5, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for tc, dm, st, y in loader_tr:
            tc, dm, st, y = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            FocalLoss(weight=cw, gamma=AGG_PARAMS['focal_gamma'])(model(tc, dm, st), y).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            probs_va, ys_va = [], []
            for tc, dm, st, y in loader_va:
                p_pos = torch.softmax(model(tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)), -1)[:, 1]
                probs_va.append(p_pos.cpu()); ys_va.append(y)
            probs_va = torch.cat(probs_va).numpy(); ys_va = torch.cat(ys_va).numpy()
            val_th, score = tune_threshold(probs_va, ys_va)

        if score > best_score:
            best_score, best_th, no_improve = score, val_th, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if epoch == 1 or epoch % 50 == 0:
            print(f'  [DualRNN] Epoch {epoch:03d} | val_f1={score:.4f} (th={val_th:.3f}) | no_improve={no_improve}/{PATIENCE}')
        if no_improve >= PATIENCE:
            print(f'  Early stop @ {epoch}. Best val_f1={best_score:.4f}')
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs_te, ys_te = [], []
        for tc, dm, st, y in loader_te:
            p_pos = torch.softmax(model(tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)), -1)[:, 1]
            probs_te.append(p_pos.cpu()); ys_te.append(y)
        probs_te = torch.cat(probs_te).numpy(); ys_te = torch.cat(ys_te).numpy()
    pred_te = (probs_te >= best_th).astype(int)
    m = metrics(ys_te, pred_te)
    print(f'\n  [DualRNN] Test → F1_macro={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  '
          f'Bal_acc={m["balanced_acc"]:.4f}')
    print(f'  Confusion matrix:\n  {confusion_matrix(ys_te, pred_te, labels=[0,1])}')
    return m

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 2: AGG-DGRU  (transductive grid split)
# ═══════════════════════════════════════════════════════════════════════════════
class LocalSpatialAttn(nn.Module):
    def __init__(self, d, nhead, dropout=0.1):
        super().__init__()
        self.h = nhead; self.hd = d // nhead; self.sc = self.hd ** -0.5
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d); self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
    def forward(self, x, ni):
        B, N, D = x.shape; K = ni.shape[1]
        q = self.q(x).view(B, N, self.h, self.hd)
        k = self.k(x).view(B, N, self.h, self.hd)
        v = self.v(x).view(B, N, self.h, self.hd)
        valid = ni >= 0; idx = ni.clamp(0)
        sc = (q.unsqueeze(2) * k[:, idx]).sum(-1) * self.sc
        sc = sc.masked_fill(~valid.view(1, N, K, 1), -1e9)
        a  = self.drop(torch.softmax(sc, dim=2))
        return self.out((a.unsqueeze(-1) * v[:, idx]).sum(2).reshape(B, N, D))

class SpatialBlock(nn.Module):
    def __init__(self, d, nhead, dim_ff, dropout):
        super().__init__()
        self.n1   = nn.LayerNorm(d)
        self.attn = LocalSpatialAttn(d, nhead, dropout)
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
        self.d1   = nn.Dropout(dropout)
        self.n2   = nn.LayerNorm(d)
        self.ffn  = nn.Sequential(nn.Linear(d, dim_ff), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(dim_ff, d))
        self.d2   = nn.Dropout(dropout)
    def forward(self, x, ni):
        s = self.attn(self.n1(x), ni)
        x = x + self.d1(self.gate(torch.cat([x, s], -1)) * s)
        return x + self.d2(self.ffn(self.n2(x)))

class TemporalAttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
    def forward(self, x):
        w = torch.softmax(self.score(x).squeeze(-1), dim=1)
        return (x * w.unsqueeze(-1)).sum(1)

class AGGDGRU(nn.Module):
    def __init__(self, static_dim, rnn_type='lstm', hidden_size=64, num_layers=2,
                 bidirectional=True, d_model=128, nhead=2, num_spatial_layers=2,
                 dim_feedforward=192, dropout=0.1):
        super().__init__()
        RNN = nn.LSTM if rnn_type.lower() == 'lstm' else nn.GRU
        rod  = hidden_size * (2 if bidirectional else 1)
        kw   = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                    dropout=dropout if num_layers > 1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)
        self.pool_tc = TemporalAttnPool(rod)
        self.pool_dm = TemporalAttnPool(rod)
        self.static_enc = nn.Sequential(
            nn.LayerNorm(static_dim), nn.Linear(static_dim, rod), nn.GELU(), nn.Dropout(dropout))
        self.cross_gate = nn.Sequential(nn.Linear(rod * 3, rod), nn.Sigmoid())
        self.fusion     = nn.Sequential(
            nn.LayerNorm(rod * 2), nn.Linear(rod * 2, d_model), nn.GELU(), nn.Dropout(dropout))
        self.spatial_blocks = nn.ModuleList([
            SpatialBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 2))
    def forward(self, x_dyn, x_static, ni):
        B, N, T, _ = x_dyn.shape
        tc = x_dyn[..., 0:1].reshape(B * N, T, 1)
        dm = x_dyn[..., 1:2].reshape(B * N, T, 1)
        st = x_static.reshape(B * N, -1)
        emb_tc = self.pool_tc(self.rnn_tc(tc)[0])
        emb_dm = self.pool_dm(self.rnn_dm(dm)[0])
        emb_st = self.static_enc(st)
        gate   = self.cross_gate(torch.cat([emb_tc, emb_dm, emb_st], -1))
        comb   = gate * emb_tc + (1 - gate) * emb_dm
        fused  = self.fusion(torch.cat([comb, emb_st], -1))
        h      = fused.reshape(B, N, -1)
        for blk in self.spatial_blocks:
            h = blk(h, ni)
        return self.classifier(h)   # [B, N, 2]

def build_panel(df, static_cols, static_scaler):
    """Build [M, N, T, 2] dynamic tensor and [M, N, D] static tensor."""
    lon_col   = resolve_lon(df)
    grid_info = df[[GRID_COL, LAT_COL, lon_col]].drop_duplicates(GRID_COL) \
                   .sort_values(GRID_COL).reset_index(drop=True)
    grid_ids  = grid_info[GRID_COL].tolist()
    gmap      = {g: i for i, g in enumerate(grid_ids)}
    months    = sorted(df[MONTH_COL].unique().tolist())
    mmap      = {m: i for i, m in enumerate(months)}
    M, N, D   = len(months), len(grid_ids), len(static_cols)

    X_dyn_np    = np.zeros((M, N, T_EFF, 2), dtype=np.float32)
    X_static_np = np.zeros((M, N, D),        dtype=np.float32)
    y_np        = np.full( (M, N),    -1,    dtype=np.int64)

    for _, row in df.iterrows():
        m = mmap[row[MONTH_COL]]; n = gmap[row[GRID_COL]]
        X_dyn_np[m, n, :, 0] = to_fixed(row[SEQ_TC], T_EFF)
        X_dyn_np[m, n, :, 1] = to_fixed(row[SEQ_DM], T_EFF)
        raw = row[static_cols].apply(pd.to_numeric).replace([np.inf,-np.inf], np.nan).fillna(0.)
        X_static_np[m, n]    = static_scaler.transform(raw.values.reshape(1, -1))[0]
        y_np[m, n]           = int(row[BIN_COL])

    coords = grid_info[[LAT_COL, lon_col]].apply(pd.to_numeric, errors='coerce').fillna(0.).values
    k_eff  = min(K_NEIGHBORS + 1, N)
    _, neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
    A = np.zeros((N, N), dtype=np.float32)
    for i, ns in enumerate(neigh):
        for j in ns[1:]: A[i, j] = A[j, i] = 1.0
    max_deg = max((A[i] > 0).sum() + 1 for i in range(N))
    ni_np   = np.full((N, max_deg), -1, dtype=np.int64)
    for i in range(N):
        nb = [i] + [j for j in np.where(A[i] > 0)[0].tolist()]
        ni_np[i, :len(nb)] = nb

    return X_dyn_np, X_static_np, y_np, grid_ids, ni_np

def train_agg_dgru(df, train_grids, val_grids, test_grids, static_cols):
    # Fit scaler on train-grid rows only
    train_rows = df[df[GRID_COL].isin(train_grids)]
    scaler = StandardScaler().fit(
        train_rows[static_cols].apply(pd.to_numeric, errors='coerce')
        .replace([np.inf, -np.inf], np.nan).fillna(0.).values)

    X_dyn_np, X_static_np, y_np, grid_ids, ni_np = build_panel(df, static_cols, scaler)

    # Grid index masks
    gmap       = {g: i for i, g in enumerate(grid_ids)}
    train_idx  = torch.tensor([gmap[g] for g in train_grids if g in gmap], dtype=torch.long)
    val_idx    = torch.tensor([gmap[g] for g in val_grids   if g in gmap], dtype=torch.long)
    test_idx   = torch.tensor([gmap[g] for g in test_grids  if g in gmap], dtype=torch.long)

    X_dyn    = torch.tensor(X_dyn_np,    device=DEVICE)
    X_static = torch.tensor(X_static_np, device=DEVICE)
    y        = torch.tensor(y_np,        device=DEVICE)
    ni       = torch.tensor(ni_np,       device=DEVICE)

    p = AGG_PARAMS
    model = AGGDGRU(
        static_dim=X_static.shape[-1], rnn_type=p['rnn_type'],
        hidden_size=p['hidden_size'], num_layers=p['num_layers'],
        bidirectional=p['bidirectional'], d_model=p['d_model'],
        nhead=p['nhead'], num_spatial_layers=p['num_spatial_layers'],
        dim_feedforward=p['dim_feedforward'], dropout=p['dropout']).to(DEVICE)

    # Class weights from train-grid labels (all months)
    y_train_flat = y[:, train_idx].reshape(-1).cpu().numpy()
    y_train_flat = y_train_flat[y_train_flat >= 0]
    cw        = make_class_weights(y_train_flat)
    criterion = FocalLoss(weight=cw, gamma=p['focal_gamma'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=p['lr']*0.01)

    best_score, best_state, best_th, no_improve = -1., None, 0.5, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_dyn, X_static, ni)                      # [M, N, 2]
        y_tr   = y[:, train_idx].reshape(-1)                     # [M * n_train]
        l_tr   = logits[:, train_idx, :].reshape(-1, 2)
        mask   = y_tr >= 0
        loss   = criterion(l_tr[mask], y_tr[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step(); scheduler.step()

        model.eval()
        with torch.no_grad():
            logits_all = model(X_dyn, X_static, ni)
            prob_all   = torch.softmax(logits_all, -1)[..., 1]   # [M, N]
            p_va       = prob_all[:, val_idx].reshape(-1).cpu().numpy()
            y_va       = y[:, val_idx].reshape(-1).cpu().numpy()
            mask_va    = y_va >= 0
            val_th, score = tune_threshold(p_va[mask_va], y_va[mask_va])

        if score > best_score:
            best_score, best_th, no_improve = score, val_th, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if epoch == 1 or epoch % 50 == 0:
            print(f'  [AGG-DGRU] Epoch {epoch:03d} | loss={loss.item():.4f} | '
                  f'val_f1={score:.4f} (th={val_th:.3f}) | no_improve={no_improve}/{PATIENCE}')
        if no_improve >= PATIENCE:
            print(f'  Early stop @ {epoch}. Best val_f1={best_score:.4f}')
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits_all = model(X_dyn, X_static, ni)
        prob_all   = torch.softmax(logits_all, -1)[..., 1]
        p_te       = prob_all[:, test_idx].reshape(-1).cpu().numpy()
        y_te       = y[:, test_idx].reshape(-1).cpu().numpy()
        mask_te    = y_te >= 0
    pred_te = (p_te[mask_te] >= best_th).astype(int)
    m = metrics(y_te[mask_te], pred_te)
    print(f'\n  [AGG-DGRU] Test → F1_macro={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  '
          f'Bal_acc={m["balanced_acc"]:.4f}')
    print(f'  Confusion matrix:\n  {confusion_matrix(y_te[mask_te], pred_te, labels=[0,1])}')
    return m

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('Grid-Split Unified Evaluation')
print('='*70)

df = load_df(CSV_PATH)
static_cols = get_static_cols(df)
print(f'Loaded {len(df)} rows  |  static features: {len(static_cols)}')

train_grids, val_grids, test_grids = make_grid_split(df)

results = {}

print('\n' + '-'*70)
print('Training DualRNN (inductive) ...')
set_seed()
results['DualRNN'] = train_dual_rnn(df, train_grids, val_grids, test_grids, static_cols)

print('\n' + '-'*70)
print('Training AGG-DGRU (transductive) ...')
set_seed()
results['AGG-DGRU'] = train_agg_dgru(df, train_grids, val_grids, test_grids, static_cols)

# ── COMPARISON TABLE ─────────────────────────────────────────────────────────
print('\n' + '='*85)
print('GRID-SPLIT EVALUATION RESULTS')
print('(test grids: 18 class-0 + ~367 class-1, never seen during training)')
print('='*85)
print(f"{'Model':<14} {'F1_macro':>9} {'F1_c0':>7} {'F1_c1':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('-'*85)
for name, m in results.items():
    print(f"{name:<14} {m['f1_macro']:>9.4f} {m['f1_0']:>7.4f} {m['f1_1']:>7.4f} "
          f"{m['prec_0']:>9.4f} {m['rec_0']:>8.4f} {m['balanced_acc']:>9.4f}")
print('='*85)

df_out = pd.DataFrame([{'model': k, **v} for k, v in results.items()])
out_csv = Path(SAVE_DIR) / 'grid_split_comparison.csv'
df_out.to_csv(out_csv, index=False)
print(f'\nSaved: {out_csv}')

# ── PLOT ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 5))
fig.suptitle('Grid-Split Evaluation — DualRNN vs AGG-DGRU', fontsize=12, fontweight='bold')
metrics_plot = [('f1_macro', 'F1 Macro'), ('f1_0', 'F1 Class-0'), ('balanced_acc', 'Balanced Acc')]
colors = ['#3498db', '#e74c3c']
for ax, (col, label) in zip(axes, metrics_plot):
    vals  = [results[m][col] for m in results]
    names = list(results.keys())
    bars  = ax.bar(names, vals, color=colors, edgecolor='white', width=0.5)
    ax.set_ylim(0, 1.1); ax.set_title(label, fontweight='bold')
    ax.set_ylabel('Score')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.02, f'{v:.4f}',
                ha='center', fontsize=10, fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, ls='--')
plt.tight_layout()
fig.savefig(Path(SAVE_DIR) / 'grid_split_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Plot saved.')
print('\nDone.')
