# -*- coding: utf-8 -*-
"""
Ablation study for AGG-DGRU (AdaptiveGraphGatedDualGRUClassifier).

Two categories of ablations:
  A) Inference-time input zeroing (no retraining) using the pre-trained v2 checkpoint.
  B) Structural ablations (retrain from scratch with the same v2 setup):
       - no_spatial      : remove all GatedLocalSpatialBlock layers (no graph)
       - no_cross_gate   : replace cross-modal gate with fixed 0.5 average
       - no_temp_attn    : replace temporal attention pooling with last hidden state
       - no_spatial_gate : remove gating inside GatedLocalSpatialBlock (plain attn residual)
"""

import os, ast, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, classification_report, confusion_matrix,
    precision_score, recall_score,
)

# ── CONFIG ───────────────────────────────────────────────────────────────────
CSV_PATH  = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
CKPT_V2   = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved_v2/agg_dgru_v2_test_f1_macro_0.9133.pt'
SAVE_DIR  = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved_v2'

DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED  = 42

MAX_FIXED_LEN = 64
K_NEIGHBORS   = 8
MAX_EPOCHS    = 300
PATIENCE      = 50

SPLIT_MODE = 'time'
TEST_SIZE  = 0.2
VAL_SIZE   = 0.2
LABEL_MAP  = {0: 0, 1: 1, 2: 1}

LAT_COL            = 'Latitude'
LON_COL_CANDIDATES = ['Longtitude', 'Longitude']
GRID_COL           = 'Grid ID'
MONTH_COL          = 'month'
LABEL_COL          = 'label'
SEQ_COL_TC         = 'Traffic Congestion'
SEQ_COL_DM         = 'Demand'
BINARY_LABEL_COL   = '_binary_label'

BEST_PARAMS = {
    'd_model': 128, 'rnn_type': 'lstm', 'hidden_size': 64,
    'num_layers': 2, 'bidirectional': True, 'fixed_len': 32,
    'nhead': 2, 'num_spatial_layers': 2, 'dim_feedforward': 192,
    'dropout': 0.17569616354472614,
    'lr': 0.0018146075082838495,
    'weight_decay': 3.670129882717633e-05,
    'focal_gamma': 1.288650461458149,
}

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')

# ── SEED ─────────────────────────────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

# ── DATA HELPERS ─────────────────────────────────────────────────────────────
def resolve_lon_col(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError(f'Longitude column not found: {LON_COL_CANDIDATES}')

def get_static_cols(df):
    lon_col = resolve_lon_col(df)
    cols = [LAT_COL, lon_col, 'Area Type', 'Dist_km', 'Avg_House_Price',
            'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
            'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    return [c for c in cols if c in df.columns]

def load_dataframe(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
    return df

def parse_list_like(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v))
        return p if isinstance(p, (list, tuple)) else []
    except Exception: return []

def to_fixed_len(v, L):
    arr = [float(x) for x in parse_list_like(v)]
    return np.asarray(arr[:L] if len(arr) >= L else arr + [0.0]*(L-len(arr)), dtype=np.float32)

def _split_once(indices, labels, test_size, seed):
    indices = np.asarray(indices)
    ll = np.asarray(labels).astype(int)[indices]
    counts = np.bincount(ll, minlength=2)
    strat = ll if (len(np.unique(ll)) == 2 and np.all(counts >= 2)) else None
    try:
        return train_test_split(indices, test_size=test_size, random_state=seed,
                                shuffle=True, stratify=strat)
    except ValueError:
        return train_test_split(indices, test_size=test_size, random_state=seed, shuffle=True)

def split_train_val_test(df):
    labels  = df[BINARY_LABEL_COL].values.astype(int)
    all_idx = np.arange(len(df))
    if SPLIT_MODE == 'time' and MONTH_COL in df.columns:
        months = sorted(df[MONTH_COL].dropna().unique().tolist())
        n_test = max(1, int(np.ceil(len(months) * TEST_SIZE)))
        n_val  = max(1, int(np.ceil(len(months) * VAL_SIZE)))
        if len(months) >= n_test + n_val + 1:
            test_m  = set(months[-n_test:])
            val_m   = set(months[-(n_test+n_val):-n_test])
            train_m = set(months[:-(n_test+n_val)])
            tr = df.index[df[MONTH_COL].isin(train_m)].to_numpy()
            va = df.index[df[MONTH_COL].isin(val_m)].to_numpy()
            te = df.index[df[MONTH_COL].isin(test_m)].to_numpy()
            if min(len(tr), len(va), len(te)) > 0:
                print(f'Time split — train {sorted(train_m)}, val {sorted(val_m)}, test {sorted(test_m)}')
                return tr, va, te
    tv, te = _split_once(all_idx, labels, TEST_SIZE, RANDOM_SEED)
    val_rel = min(max(VAL_SIZE / max(1e-12, 1-TEST_SIZE), 1e-6), 1-1e-6)
    tr, va  = _split_once(tv, labels, val_rel, RANDOM_SEED+1)
    return tr, va, te

# ── LOSS ─────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer('weight', weight)
        self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        return ((1.0 - torch.exp(-ce)) ** self.gamma * ce).mean()

# ── MODEL COMPONENTS ─────────────────────────────────────────────────────────
class TemporalAttentionPooling(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
    def forward(self, x):
        w = torch.softmax(self.score(x).squeeze(-1), dim=1)
        return (x * w.unsqueeze(-1)).sum(1), w

class LastStatePooling(nn.Module):
    """Ablation: replace temporal attention with last hidden state."""
    def forward(self, x):
        return x[:, -1, :], None

class RecencyBiasedAttentionPooling(nn.Module):
    """Redesign: single-layer scorer + learnable recency bias toward recent steps."""
    def __init__(self, d):
        super().__init__()
        self.score      = nn.Linear(d, 1)
        self.log_decay  = nn.Parameter(torch.zeros(1))  # learned recency weight
    def forward(self, x):
        T   = x.shape[1]
        pos = torch.arange(T, device=x.device).float() / T          # [T] 0→1, recent=large
        base = self.score(x).squeeze(-1)                              # [B, T]
        bias = torch.sigmoid(self.log_decay) * pos.unsqueeze(0)      # [B, T]
        w    = torch.softmax(base + bias, dim=1)
        return (x * w.unsqueeze(-1)).sum(1), w

class LocalSpatialAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.nhead = nhead; self.hd = d_model // nhead; self.scale = self.hd ** -0.5
        self.q = nn.Linear(d_model, d_model); self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model); self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
    def forward(self, x, ni):
        B, N, D = x.shape; K = ni.shape[1]
        q = self.q(x).view(B, N, self.nhead, self.hd)
        k = self.k(x).view(B, N, self.nhead, self.hd)
        v = self.v(x).view(B, N, self.nhead, self.hd)
        valid = ni >= 0; idx = ni.clamp(min=0)
        sc = (q.unsqueeze(2) * k[:, idx]).sum(-1) * self.scale
        sc = sc.masked_fill(~valid.view(1, N, K, 1), -1e9)
        a = self.drop(torch.softmax(sc, dim=2))
        return self.out((a.unsqueeze(-1) * v[:, idx]).sum(2).reshape(B, N, D))

class GatedLocalSpatialBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout, use_gate=True, use_semantic_gate=False):
        super().__init__()
        self.use_gate         = use_gate
        self.use_semantic_gate = use_semantic_gate
        self.n1   = nn.LayerNorm(d_model)
        self.attn = LocalSpatialAttention(d_model, nhead, dropout)
        if use_gate and not use_semantic_gate:
            self.spatial_gate = nn.Sequential(nn.Linear(d_model*2, d_model), nn.Sigmoid())
        self.d1 = nn.Dropout(dropout)
        self.n2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(dim_ff, d_model))
        self.d2 = nn.Dropout(dropout)
    def forward(self, x, ni):
        s = self.attn(self.n1(x), ni)
        if self.use_semantic_gate:
            # cosine similarity between node repr and spatial context as scalar gate
            sim = F.cosine_similarity(x, s, dim=-1).clamp(min=0).unsqueeze(-1)  # [B,N,1]
            x = x + self.d1(sim * s)
        elif self.use_gate:
            x = x + self.d1(self.spatial_gate(torch.cat([x, s], -1)) * s)
        else:
            x = x + self.d1(s)
        return x + self.d2(self.ffn(self.n2(x)))

# ── MAIN MODEL (fully configurable for ablations) ─────────────────────────────
class AGGDGRUAblation(nn.Module):
    """
    Configurable version of AdaptiveGraphGatedDualGRUClassifier.

    ablation_flags:
      no_spatial          : skip all spatial blocks
      no_cross_gate       : replace cross-modal gate with fixed 0.5 average
      no_temp_attn        : use last hidden state instead of attention pooling
      no_spatial_gate     : remove gating inside GatedLocalSpatialBlock
    redesign_flags:
      scalar_static_gate  : static-conditioned scalar gate for TC/DM fusion
      recency_attn        : recency-biased temporal attention
      semantic_spatial_gate: cosine-similarity spatial gating
    """
    def __init__(self, num_nodes, static_dim, rnn_type='gru', hidden_size=64,
                 num_layers=1, bidirectional=False, d_model=64, nhead=4,
                 num_spatial_layers=2, dim_feedforward=128, dropout=0.1, num_classes=2,
                 no_spatial=False, no_cross_gate=False, no_temp_attn=False,
                 no_spatial_gate=False,
                 scalar_static_gate=False, recency_attn=False, semantic_spatial_gate=False):
        super().__init__()
        self.no_spatial         = no_spatial
        self.no_cross_gate      = no_cross_gate
        self.scalar_static_gate = scalar_static_gate

        RNN = nn.LSTM if rnn_type.lower() == 'lstm' else nn.GRU
        rod  = hidden_size * (2 if bidirectional else 1)
        self.rnn_out_dim = rod
        kw = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                  dropout=dropout if num_layers > 1 else 0.0)

        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)

        if no_temp_attn:
            self.pool_tc = LastStatePooling()
            self.pool_dm = LastStatePooling()
        elif recency_attn:
            self.pool_tc = RecencyBiasedAttentionPooling(rod)
            self.pool_dm = RecencyBiasedAttentionPooling(rod)
        else:
            self.pool_tc = TemporalAttentionPooling(rod)
            self.pool_dm = TemporalAttentionPooling(rod)

        self.static_encoder = nn.Sequential(
            nn.LayerNorm(static_dim), nn.Linear(static_dim, rod),
            nn.GELU(), nn.Dropout(dropout))

        if scalar_static_gate:
            self.static_gate = nn.Linear(rod, 1)
        elif not no_cross_gate:
            self.cross_modal_gate = nn.Sequential(
                nn.Linear(rod * 3, rod), nn.Sigmoid())

        self.fusion_proj = nn.Sequential(
            nn.LayerNorm(rod * 2),
            nn.Linear(rod * 2, d_model), nn.GELU(), nn.Dropout(dropout))

        n_sp = 0 if no_spatial else num_spatial_layers
        use_gate = not no_spatial_gate
        self.spatial_blocks = nn.ModuleList([
            GatedLocalSpatialBlock(d_model, nhead, dim_feedforward, dropout,
                                   use_gate=use_gate, use_semantic_gate=semantic_spatial_gate)
            for _ in range(n_sp)])

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x_dyn, x_static, neighbor_index):
        B, N, T, _ = x_dyn.shape
        tc = x_dyn[..., 0:1].reshape(B*N, T, 1)
        dm = x_dyn[..., 1:2].reshape(B*N, T, 1)
        st = x_static.reshape(B*N, -1)

        emb_tc, _ = self.pool_tc(self.rnn_tc(tc)[0])
        emb_dm, _ = self.pool_dm(self.rnn_dm(dm)[0])
        emb_st    = self.static_encoder(st)

        if self.no_cross_gate:
            combined = 0.5 * emb_tc + 0.5 * emb_dm
        elif self.scalar_static_gate:
            alpha    = torch.sigmoid(self.static_gate(emb_st))       # [B*N, 1]
            combined = alpha * emb_tc + (1 - alpha) * emb_dm
        else:
            gate     = self.cross_modal_gate(torch.cat([emb_tc, emb_dm, emb_st], -1))
            combined = gate * emb_tc + (1 - gate) * emb_dm

        fused     = self.fusion_proj(torch.cat([combined, emb_st], -1))
        node_repr = fused.reshape(B, N, -1)

        for blk in self.spatial_blocks:
            node_repr = blk(node_repr, neighbor_index)

        return self.classifier(node_repr)

# ── METRICS ──────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return {
        'f1_macro':     f1_score(y_true, y_pred, average='macro',  zero_division=0),
        'f1_0':         f1_score(y_true, y_pred, pos_label=0,       zero_division=0),
        'f1_1':         f1_score(y_true, y_pred, pos_label=1,       zero_division=0),
        'prec_0':       precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        'rec_0':        recall_score(y_true, y_pred, pos_label=0,    zero_division=0),
        'balanced_acc': balanced_accuracy_score(y_true, y_pred),
        'acc':          accuracy_score(y_true, y_pred),
    }

def make_class_weights(labels_np):
    counts  = np.bincount(labels_np.astype(int), minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)

@torch.no_grad()
def find_best_threshold(prob_pos_np, y_true_np):
    best_th, best_sc = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true_np, (prob_pos_np >= th).astype(int),
                      average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

# ── BUILD PANEL ───────────────────────────────────────────────────────────────
print('\nBuilding panel tensors...')
df = load_dataframe(CSV_PATH)
sc = get_static_cols(df)
train_idx, val_idx, test_idx = split_train_val_test(df)
lon_col = resolve_lon_col(df)

months_list = sorted(df[MONTH_COL].unique().tolist())
M = len(months_list)
train_months_set = set(months_list[:6])
TR_IDX = [i for i, m in enumerate(months_list) if m in train_months_set]

static_raw = df[sc].apply(pd.to_numeric, errors='coerce').replace(
    [np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)
static_scaler = StandardScaler().fit(static_raw[train_idx])
static_scaled = static_scaler.transform(static_raw).astype(np.float32)

tc_raw = np.stack([to_fixed_len(x, MAX_FIXED_LEN) for x in df[SEQ_COL_TC]])
dm_raw = np.stack([to_fixed_len(x, MAX_FIXED_LEN) for x in df[SEQ_COL_DM]])
tc_sc  = StandardScaler().fit(tc_raw[train_idx].reshape(-1, 1))
dm_sc  = StandardScaler().fit(dm_raw[train_idx].reshape(-1, 1))
tc = tc_sc.transform(tc_raw.reshape(-1, 1)).reshape(tc_raw.shape).astype(np.float32)
dm = dm_sc.transform(dm_raw.reshape(-1, 1)).reshape(dm_raw.shape).astype(np.float32)

grid_info = df[[GRID_COL, LAT_COL, lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
grid_ids  = grid_info[GRID_COL].tolist()
gmap = {g: i for i, g in enumerate(grid_ids)}
mmap = {m: i for i, m in enumerate(months_list)}
N, D = len(grid_ids), static_scaled.shape[1]

X_dyn_np    = np.zeros((M, N, MAX_FIXED_LEN, 2), dtype=np.float32)
X_static_np = np.zeros((M, N, D),                dtype=np.float32)
y_np        = np.full((M, N), -1,                dtype=np.int64)
tr_set, va_set, te_set = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
train_mask_np = np.zeros((M, N), dtype=bool)
val_mask_np   = np.zeros((M, N), dtype=bool)
test_mask_np  = np.zeros((M, N), dtype=bool)

for row_i, row in df.iterrows():
    m, n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
    X_dyn_np[m, n, :, 0] = tc[row_i]; X_dyn_np[m, n, :, 1] = dm[row_i]
    X_static_np[m, n]    = static_scaled[row_i]
    y_np[m, n]           = int(row[BINARY_LABEL_COL])
    if row_i in tr_set:   train_mask_np[m, n] = True
    elif row_i in va_set: val_mask_np[m, n]   = True
    elif row_i in te_set: test_mask_np[m, n]  = True

coords = grid_info[[LAT_COL, lon_col]].apply(pd.to_numeric, errors='coerce').fillna(0.0).values
k_eff  = min(K_NEIGHBORS + 1, N)
nbrs   = NearestNeighbors(n_neighbors=k_eff).fit(coords)
_, neigh = nbrs.kneighbors(coords)
A = np.zeros((N, N), dtype=np.float32)
for i, ns in enumerate(neigh):
    for j in ns[1:]: A[i, j] = A[j, i] = 1.0
max_deg = max((A[i] > 0).sum() + 1 for i in range(N))
ni_np = np.full((N, max_deg), -1, dtype=np.int64)
for i in range(N):
    nb = [i] + [j for j in np.where(A[i] > 0)[0].tolist() if j != i]
    ni_np[i, :len(nb)] = nb

X_dyn          = torch.tensor(X_dyn_np,     device=DEVICE)
X_static       = torch.tensor(X_static_np,  device=DEVICE)
y              = torch.tensor(y_np,          device=DEVICE)
train_mask     = torch.tensor(train_mask_np, device=DEVICE)
val_mask       = torch.tensor(val_mask_np,   device=DEVICE)
test_mask      = torch.tensor(test_mask_np,  device=DEVICE)
neighbor_index = torch.tensor(ni_np,         device=DEVICE)

TR           = torch.tensor(TR_IDX, device=DEVICE)
X_dyn_tr     = X_dyn[TR]
X_static_tr  = X_static[TR]
train_mask_tr = train_mask[TR]
y_tr          = y[TR]

T_EFF = int(BEST_PARAMS['fixed_len'])
X_dyn_eff    = X_dyn[:, :, :T_EFF, :]
X_dyn_tr_eff = X_dyn_tr[:, :, :T_EFF, :]

print(f'Panel built. N={N} nodes, M={M} months, D={D} static dims, T_eff={T_EFF}')
print(f'Train: {int(train_mask.sum())}  Val: {int(val_mask.sum())}  Test: {int(test_mask.sum())}')

# ── TRAINING FUNCTION ─────────────────────────────────────────────────────────
def train_ablation_model(flags, label):
    set_seed(RANDOM_SEED)
    print(f'\n{"="*65}')
    print(f'  Retraining: {label}')
    print(f'  Flags: {flags}')
    print('='*65)

    model = AGGDGRUAblation(
        num_nodes=N, static_dim=D,
        rnn_type=BEST_PARAMS['rnn_type'], hidden_size=BEST_PARAMS['hidden_size'],
        num_layers=BEST_PARAMS['num_layers'], bidirectional=BEST_PARAMS['bidirectional'],
        d_model=BEST_PARAMS['d_model'], nhead=BEST_PARAMS['nhead'],
        num_spatial_layers=BEST_PARAMS['num_spatial_layers'],
        dim_feedforward=BEST_PARAMS['dim_feedforward'], dropout=BEST_PARAMS['dropout'],
        **flags,
    ).to(DEVICE)

    class_weights = make_class_weights(y_tr[train_mask_tr].cpu().numpy())
    criterion     = FocalLoss(weight=class_weights, gamma=float(BEST_PARAMS['focal_gamma']))
    optimizer     = torch.optim.AdamW(model.parameters(),
                                      lr=BEST_PARAMS['lr'],
                                      weight_decay=BEST_PARAMS['weight_decay'])
    scheduler     = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=BEST_PARAMS['lr'] * 0.01)

    best_score, best_epoch, best_state, best_th = -1.0, -1, None, 0.5
    no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits_tr = model(X_dyn_tr_eff, X_static_tr, neighbor_index)
        loss      = criterion(logits_tr[train_mask_tr], y_tr[train_mask_tr])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            model.eval()
            logits_all = model(X_dyn_eff, X_static, neighbor_index)
            prob_all   = torch.softmax(logits_all, -1)[..., 1]
            y_val_np   = y[val_mask].cpu().numpy()
            p_val_np   = prob_all[val_mask].cpu().numpy()
            val_th, score = find_best_threshold(p_val_np, y_val_np)

        if score > best_score:
            best_score, best_epoch, best_th = score, epoch, val_th
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 20 == 0:
            print(f"  Epoch {epoch:03d} | loss={loss.item():.4f} | "
                  f"val_f1={score:.4f} (th={val_th:.3f}) | "
                  f"no_improve={no_improve}/{PATIENCE}")

        if no_improve >= PATIENCE:
            print(f"  Early stop @ epoch {epoch}. Best epoch={best_epoch}, val_f1={best_score:.4f}")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits_all = model(X_dyn_eff, X_static, neighbor_index)
        prob_all   = torch.softmax(logits_all, -1)[..., 1]
        y_test_np  = y[test_mask].cpu().numpy()
        p_test_np  = prob_all[test_mask].cpu().numpy()
        pred_test  = (p_test_np >= best_th).astype(int)

    m = compute_metrics(y_test_np, pred_test)
    print(f'\n  Test metrics: F1_macro={m["f1_macro"]:.4f} | '
          f'F1_c0={m["f1_0"]:.4f} | Bal_acc={m["balanced_acc"]:.4f}')
    print(f'  Confusion matrix:\n  {confusion_matrix(y_test_np, pred_test, labels=[0,1])}')
    return m

# ═══════════════════════════════════════════════════════════════════════════════
# A) INFERENCE-TIME INPUT ABLATIONS (using pre-trained v2 checkpoint)
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('A) INFERENCE-TIME INPUT ABLATIONS (pre-trained checkpoint)')
print('='*70)

ckpt = torch.load(CKPT_V2, map_location=DEVICE, weights_only=False)
baseline_model = AGGDGRUAblation(
    num_nodes=N, static_dim=D,
    rnn_type=BEST_PARAMS['rnn_type'], hidden_size=BEST_PARAMS['hidden_size'],
    num_layers=BEST_PARAMS['num_layers'], bidirectional=BEST_PARAMS['bidirectional'],
    d_model=BEST_PARAMS['d_model'], nhead=BEST_PARAMS['nhead'],
    num_spatial_layers=BEST_PARAMS['num_spatial_layers'],
    dim_feedforward=BEST_PARAMS['dim_feedforward'], dropout=BEST_PARAMS['dropout'],
).to(DEVICE)
baseline_model.load_state_dict(ckpt['model_state_dict'])
baseline_model.eval()
baseline_th = float(ckpt.get('best_threshold', 0.5))
print(f'Loaded checkpoint: {CKPT_V2}')
print(f'Checkpoint threshold: {baseline_th:.3f}')

ZERO_TC = torch.zeros_like(X_dyn_eff[..., 0:1])
ZERO_DM = torch.zeros_like(X_dyn_eff[..., 1:2])

def X_dyn_override(zero_tc=False, zero_dm=False):
    tc_part = ZERO_TC if zero_tc else X_dyn_eff[..., 0:1]
    dm_part = ZERO_DM if zero_dm else X_dyn_eff[..., 1:2]
    return torch.cat([tc_part, dm_part], dim=-1)

ZERO_STATIC = torch.zeros_like(X_static)

@torch.no_grad()
def infer_variant(x_dyn_in, x_static_in):
    baseline_model.eval()
    logits   = baseline_model(x_dyn_in, x_static_in, neighbor_index)
    prob_pos = torch.softmax(logits, -1)[..., 1]
    y_test_np = y[test_mask].cpu().numpy()
    p_test_np = prob_pos[test_mask].cpu().numpy()
    pred      = (p_test_np >= baseline_th).astype(int)
    return compute_metrics(y_test_np, pred), y_test_np, pred

input_variants = [
    ('Full model (baseline)',         X_dyn_eff,                  X_static),
    ('No TC input (zero TC)',          X_dyn_override(zero_tc=True), X_static),
    ('No DM input (zero DM)',          X_dyn_override(zero_dm=True), X_static),
    ('No static features',             X_dyn_eff,                  ZERO_STATIC),
    ('TC only (no DM, no static)',     X_dyn_override(zero_dm=True), ZERO_STATIC),
    ('DM only (no TC, no static)',     X_dyn_override(zero_tc=True), ZERO_STATIC),
]

input_rows = []
print(f"\n{'Variant':<38} {'F1_macro':>9} {'F1_c0':>7} {'F1_c1':>7} {'Bal_Acc':>9} {'Δ F1_macro':>11}")
print('-'*83)
base_f1 = None
for name, xd, xs in input_variants:
    m, y_te, pred = infer_variant(xd, xs)
    if base_f1 is None: base_f1 = m['f1_macro']
    delta = f"{m['f1_macro']-base_f1:+.4f}" if base_f1 != m['f1_macro'] else '  baseline'
    print(f"{name:<38} {m['f1_macro']:>9.4f} {m['f1_0']:>7.4f} {m['f1_1']:>7.4f} "
          f"{m['balanced_acc']:>9.4f} {delta:>11}")
    input_rows.append({'variant': name, 'category': 'input', **m})

# ═══════════════════════════════════════════════════════════════════════════════
# B) STRUCTURAL ABLATIONS (retrain from scratch)
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('B) STRUCTURAL ABLATIONS (retrain from scratch, same hyperparams)')
print('='*70)

structural_variants = [
    ('Full model (retrained)',         {}),
    ('No spatial attention',          {'no_spatial': True}),
    ('No cross-modal gate (avg)',     {'no_cross_gate': True}),
    ('No temporal attn (last state)', {'no_temp_attn': True}),
    ('No spatial gating (plain attn)',{'no_spatial_gate': True}),
    # ── redesigned modules ──────────────────────────────────────────
    ('Static-gate fusion',            {'scalar_static_gate': True}),
    ('Recency-biased attn',           {'recency_attn': True}),
    ('Semantic spatial gate',         {'semantic_spatial_gate': True}),
    ('All redesigns combined',        {'scalar_static_gate': True,
                                       'recency_attn': True,
                                       'semantic_spatial_gate': True}),
]

structural_rows = []
for name, flags in structural_variants:
    m = train_ablation_model(flags, name)
    structural_rows.append({'variant': name, 'category': 'structural', **m})

# ═══════════════════════════════════════════════════════════════════════════════
# COMBINED RESULTS TABLE
# ═══════════════════════════════════════════════════════════════════════════════
all_rows = input_rows + structural_rows
df_out = pd.DataFrame(all_rows)

print('\n' + '='*95)
print('COMPLETE ABLATION RESULTS')
print('='*95)
print(f"{'Variant':<40} {'Category':<12} {'F1_macro':>9} {'F1_c0':>7} {'F1_c1':>7} "
      f"{'Bal_Acc':>9} {'Δ F1_macro':>11}")
print('-'*95)
base_inf      = df_out[df_out['variant'] == 'Full model (baseline)']['f1_macro'].values[0]
retrained_row = df_out[df_out['variant'] == 'Full model (retrained)']['f1_macro'].values
base_ret      = retrained_row[0] if len(retrained_row) > 0 else base_inf
for _, row in df_out.iterrows():
    if row['variant'] == 'Full model (baseline)':
        delta = '  baseline (ckpt)'
    elif row['variant'] == 'Full model (retrained)':
        delta = '  baseline (retrain)'
    elif row['category'] == 'input':
        delta = f"{row['f1_macro']-base_inf:+.4f}"
    else:
        delta = f"{row['f1_macro']-base_ret:+.4f}"
    print(f"{row['variant']:<40} {row['category']:<12} {row['f1_macro']:>9.4f} "
          f"{row['f1_0']:>7.4f} {row['f1_1']:>7.4f} {row['balanced_acc']:>9.4f} {delta:>11}")
print('='*95)

csv_path = str(Path(SAVE_DIR) / 'ablation_agg_gru.csv')
df_out.to_csv(csv_path, index=False)
print(f'\nSaved: {csv_path}')

# ── PLOT ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
fig.suptitle('AGG-DGRU Ablation Study — Component Contribution', fontsize=13, fontweight='bold')

metrics_to_plot = [('f1_macro','Macro F1'), ('f1_0','F1 Class-0'), ('balanced_acc','Balanced Acc')]

short_names = {
    'Full model (baseline)':          'Full model (ckpt)',
    'Full model (retrained)':         'Full model (retrain)',
    'No TC input (zero TC)':           'w/o TC input',
    'No DM input (zero DM)':           'w/o DM input',
    'No static features':              'w/o static feat.',
    'TC only (no DM, no static)':     'TC only',
    'DM only (no TC, no static)':     'DM only',
    'No spatial attention':           'w/o spatial attn',
    'No cross-modal gate (avg)':      'w/o cross-modal gate',
    'No temporal attn (last state)':  'w/o temporal attn',
    'No spatial gating (plain attn)': 'w/o spatial gating',
    'Static-gate fusion':             'Static-gate fusion (redesign)',
    'Recency-biased attn':            'Recency-biased attn (redesign)',
    'Semantic spatial gate':          'Semantic spatial gate (redesign)',
    'All redesigns combined':         'All redesigns combined',
}

n_rows  = len(df_out)
colors  = []
for _, row in df_out.iterrows():
    if row['variant'] in ('Full model (baseline)', 'Full model (retrained)'):
        colors.append('#2ecc71')
    elif row['category'] == 'input':
        colors.append('#3498db')
    else:
        colors.append('#e74c3c')

names = [short_names.get(v, v) for v in df_out['variant']]

for ax, (mcol, mlabel) in zip(axes, metrics_to_plot):
    vals = df_out[mcol].tolist()
    bars = ax.barh(names, vals, color=colors, edgecolor='white', height=0.65)
    ax.axvline(base_ret, color='#27ae60', ls='--', lw=1.5, label='Full model (retrained)')
    ax.set_xlim(0, 1.12)
    ax.set_title(mlabel, fontsize=11, fontweight='bold')
    ax.set_xlabel('Score')
    for bar, v in zip(bars, vals):
        ax.text(v + 0.008, bar.get_y() + bar.get_height()/2,
                f'{v:.4f}', va='center', fontsize=7.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3, ls='--')

from matplotlib.patches import Patch
legend_els = [
    Patch(color='#2ecc71', label='Full model (baseline)'),
    Patch(color='#3498db', label='Input ablations'),
    Patch(color='#e74c3c', label='Structural ablations'),
]
fig.legend(handles=legend_els, loc='lower center', ncol=3, fontsize=9,
           bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=[0, 0.04, 1, 1])
fig_path = str(Path(SAVE_DIR) / 'ablation_agg_gru.png')
fig.savefig(fig_path, dpi=160, bbox_inches='tight')
plt.close()
print(f'Plot saved: {fig_path}')
print('\nDone.')
