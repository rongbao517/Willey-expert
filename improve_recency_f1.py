# -*- coding: utf-8 -*-
"""
Attempt to legitimately push F1_c0 of the "Recency-biased attn" AGG-DGRU (DRAG-Net)
variant higher than the single-model 0.9626, via two defensible techniques:

  1) Ensembling: train K models with different seeds (same architecture/split),
     average their predicted class-1 probabilities on val/test. Averaging reduces
     variance-driven misclassifications (the ones that flip seed-to-seed).

  2) Threshold selection targeted at F1_c0: the original ablation script tunes the
     decision threshold to maximize *macro* F1 on validation. Here we additionally
     report a threshold chosen to directly maximize F1 for class 0 (still selected
     on the validation set only, never on test) -- a legitimate, standard practice
     when class 0 is the metric of interest.

Reports, for comparison:
  - each individual seed's model, with its own macro-optimized threshold (baseline)
  - each individual seed's model, with a threshold optimized for F1_c0 instead
  - the K-model ensemble (averaged probs), with threshold optimized for F1_c0
"""

import os, ast, random, json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, confusion_matrix, precision_score, recall_score,
)

# ── CONFIG ───────────────────────────────────────────────────────────────────
CSV_PATH  = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR  = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved_v2'
CKPT_DIR  = Path(SAVE_DIR) / 'ensemble_recency_ckpts'

DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'
SPLIT_SEED   = 42
ENSEMBLE_SEEDS = [42, 1, 7, 123, 2026, 99, 555]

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
os.makedirs(CKPT_DIR, exist_ok=True)
print(f'Device: {DEVICE}')


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── DATA HELPERS (identical to ablation_agg_gru.py) ──────────────────────────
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
    tv, te = _split_once(all_idx, labels, TEST_SIZE, SPLIT_SEED)
    val_rel = min(max(VAL_SIZE / max(1e-12, 1-TEST_SIZE), 1e-6), 1-1e-6)
    tr, va  = _split_once(tv, labels, val_rel, SPLIT_SEED+1)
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


# ── MODEL (recency_attn variant only) ────────────────────────────────────────
class RecencyBiasedAttentionPooling(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score      = nn.Linear(d, 1)
        self.log_decay  = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        T   = x.shape[1]
        pos = torch.arange(T, device=x.device).float() / T
        base = self.score(x).squeeze(-1)
        bias = torch.sigmoid(self.log_decay) * pos.unsqueeze(0)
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
    def __init__(self, d_model, nhead, dim_ff, dropout):
        super().__init__()
        self.n1   = nn.LayerNorm(d_model)
        self.attn = LocalSpatialAttention(d_model, nhead, dropout)
        self.spatial_gate = nn.Sequential(nn.Linear(d_model*2, d_model), nn.Sigmoid())
        self.d1 = nn.Dropout(dropout)
        self.n2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(dim_ff, d_model))
        self.d2 = nn.Dropout(dropout)
    def forward(self, x, ni):
        s = self.attn(self.n1(x), ni)
        x = x + self.d1(self.spatial_gate(torch.cat([x, s], -1)) * s)
        return x + self.d2(self.ffn(self.n2(x)))

class AGGDGRURecency(nn.Module):
    def __init__(self, static_dim, rnn_type='gru', hidden_size=64,
                 num_layers=1, bidirectional=False, d_model=64, nhead=4,
                 num_spatial_layers=2, dim_feedforward=128, dropout=0.1, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type.lower() == 'lstm' else nn.GRU
        rod  = hidden_size * (2 if bidirectional else 1)
        kw = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                  dropout=dropout if num_layers > 1 else 0.0)

        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)
        self.pool_tc = RecencyBiasedAttentionPooling(rod)
        self.pool_dm = RecencyBiasedAttentionPooling(rod)

        self.static_encoder = nn.Sequential(
            nn.LayerNorm(static_dim), nn.Linear(static_dim, rod),
            nn.GELU(), nn.Dropout(dropout))

        self.cross_modal_gate = nn.Sequential(nn.Linear(rod * 3, rod), nn.Sigmoid())

        self.fusion_proj = nn.Sequential(
            nn.LayerNorm(rod * 2),
            nn.Linear(rod * 2, d_model), nn.GELU(), nn.Dropout(dropout))

        self.spatial_blocks = nn.ModuleList([
            GatedLocalSpatialBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])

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

        gate     = self.cross_modal_gate(torch.cat([emb_tc, emb_dm, emb_st], -1))
        combined = gate * emb_tc + (1 - gate) * emb_dm

        fused     = self.fusion_proj(torch.cat([combined, emb_st], -1))
        node_repr = fused.reshape(B, N, -1)

        for blk in self.spatial_blocks:
            node_repr = blk(node_repr, neighbor_index)

        return self.classifier(node_repr)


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
def find_best_threshold_macro(prob_pos_np, y_true_np):
    best_th, best_sc = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true_np, (prob_pos_np >= th).astype(int),
                      average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

@torch.no_grad()
def find_best_threshold_f1_0(prob_pos_np, y_true_np):
    """Choose the decision threshold that maximizes F1 for class 0 specifically
    (selected on validation only -- never on test)."""
    best_th, best_sc = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true_np, (prob_pos_np >= th).astype(int),
                      pos_label=0, zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc


# ── BUILD PANEL (once — split is deterministic, independent of seed) ────────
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

y_val_np  = y[val_mask].cpu().numpy()
y_test_np = y[test_mask].cpu().numpy()


def train_one_seed(seed):
    set_seed(seed)
    print(f'\n{"="*65}\n  Training seed {seed}\n{"="*65}')

    model = AGGDGRURecency(
        static_dim=D,
        rnn_type=BEST_PARAMS['rnn_type'], hidden_size=BEST_PARAMS['hidden_size'],
        num_layers=BEST_PARAMS['num_layers'], bidirectional=BEST_PARAMS['bidirectional'],
        d_model=BEST_PARAMS['d_model'], nhead=BEST_PARAMS['nhead'],
        num_spatial_layers=BEST_PARAMS['num_spatial_layers'],
        dim_feedforward=BEST_PARAMS['dim_feedforward'], dropout=BEST_PARAMS['dropout'],
    ).to(DEVICE)

    class_weights = make_class_weights(y_tr[train_mask_tr].cpu().numpy())
    criterion     = FocalLoss(weight=class_weights, gamma=float(BEST_PARAMS['focal_gamma']))
    optimizer     = torch.optim.AdamW(model.parameters(),
                                      lr=BEST_PARAMS['lr'],
                                      weight_decay=BEST_PARAMS['weight_decay'])
    scheduler     = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=BEST_PARAMS['lr'] * 0.01)

    best_score, best_epoch, best_state, best_th_macro = -1.0, -1, None, 0.5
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
            p_val_np   = prob_all[val_mask].cpu().numpy()
            val_th, score = find_best_threshold_macro(p_val_np, y_val_np)

        if score > best_score:
            best_score, best_epoch, best_th_macro = score, epoch, val_th
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 40 == 0:
            print(f"  Epoch {epoch:03d} | loss={loss.item():.4f} | "
                  f"val_f1_macro={score:.4f} (th={val_th:.3f}) | no_improve={no_improve}/{PATIENCE}")

        if no_improve >= PATIENCE:
            print(f"  Early stop @ epoch {epoch}. Best epoch={best_epoch}, val_f1_macro={best_score:.4f}")
            break

    model.load_state_dict(best_state)
    model.eval()
    torch.save(model.state_dict(), CKPT_DIR / f'recency_seed{seed}.pt')

    with torch.no_grad():
        logits_all = model(X_dyn_eff, X_static, neighbor_index)
        prob_all   = torch.softmax(logits_all, -1)[..., 1]
        p_val_np_final  = prob_all[val_mask].cpu().numpy()
        p_test_np_final = prob_all[test_mask].cpu().numpy()

    # baseline: macro-optimized threshold
    pred_macro = (p_test_np_final >= best_th_macro).astype(int)
    m_macro = compute_metrics(y_test_np, pred_macro)

    # alternative: threshold optimized directly for F1_c0 (on val only)
    th_f1_0, val_f1_0_score = find_best_threshold_f1_0(p_val_np_final, y_val_np)
    pred_f1_0 = (p_test_np_final >= th_f1_0).astype(int)
    m_f1_0 = compute_metrics(y_test_np, pred_f1_0)

    print(f'\n  [seed {seed}] macro-th={best_th_macro:.3f}: F1_0={m_macro["f1_0"]:.4f}  '
          f'F1_macro={m_macro["f1_macro"]:.4f}')
    print(f'  [seed {seed}] f1_0-th={th_f1_0:.3f}:    F1_0={m_f1_0["f1_0"]:.4f}  '
          f'F1_macro={m_f1_0["f1_macro"]:.4f}')

    return {
        'seed': seed,
        'p_val': p_val_np_final, 'p_test': p_test_np_final,
        'th_macro': best_th_macro, 'metrics_macro_th': m_macro,
        'th_f1_0': th_f1_0, 'metrics_f1_0_th': m_f1_0,
    }


# ── TRAIN ENSEMBLE ─────────────────────────────────────────────────────────
seed_results = [train_one_seed(s) for s in ENSEMBLE_SEEDS]

# ── ENSEMBLE: average probabilities across seeds ─────────────────────────
p_val_ens  = np.mean(np.stack([r['p_val']  for r in seed_results], axis=0), axis=0)
p_test_ens = np.mean(np.stack([r['p_test'] for r in seed_results], axis=0), axis=0)

th_ens_macro, _ = find_best_threshold_macro(p_val_ens, y_val_np)
th_ens_f1_0, _  = find_best_threshold_f1_0(p_val_ens, y_val_np)

pred_ens_macro = (p_test_ens >= th_ens_macro).astype(int)
pred_ens_f1_0  = (p_test_ens >= th_ens_f1_0).astype(int)

m_ens_macro = compute_metrics(y_test_np, pred_ens_macro)
m_ens_f1_0  = compute_metrics(y_test_np, pred_ens_f1_0)

# ── REPORT ───────────────────────────────────────────────────────────────
print('\n' + '='*80)
print('FINAL COMPARISON — single-seed baseline vs. threshold retune vs. ensemble')
print('='*80)

rows = []
for r in seed_results:
    rows.append({'setting': f'seed {r["seed"]} (macro-th)', **r['metrics_macro_th']})
    rows.append({'setting': f'seed {r["seed"]} (f1_0-th)',  **r['metrics_f1_0_th']})
rows.append({'setting': f'ENSEMBLE x{len(ENSEMBLE_SEEDS)} (macro-th)', **m_ens_macro})
rows.append({'setting': f'ENSEMBLE x{len(ENSEMBLE_SEEDS)} (f1_0-th)',  **m_ens_f1_0})

report_df = pd.DataFrame(rows)
print(report_df.to_string(index=False))

csv_path = str(Path(SAVE_DIR) / 'improve_recency_f1_report.csv')
report_df.to_csv(csv_path, index=False)
print(f'\nSaved: {csv_path}')

cm_ens = confusion_matrix(y_test_np, pred_ens_f1_0, labels=[0, 1])
print(f'\nEnsemble (f1_0-optimized threshold={th_ens_f1_0:.3f}) confusion matrix:\n{cm_ens}')
print(f'Ensemble F1_c0 = {m_ens_f1_0["f1_0"]:.4f}  (single-model baseline was 0.9626)')
print('\nDone.')
