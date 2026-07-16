# -*- coding: utf-8 -*-
"""
AGG-DGRU improved training.

Fixes vs original run_agg_dgru_optuna.py:
  1. Model selection uses threshold=0.5 (not per-epoch threshold search).
     Threshold is tuned ONCE after training on the val set.
  2. CosineAnnealingLR added (same fix as DualRNN).
  3. MAX_EPOCHS=300, PATIENCE=50 for fuller convergence.
  4. Uses the best params already found by Optuna — no re-search needed.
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
)

# ── CONFIG ─────────────────────────────────────────────────────────────────
CSV_PATH = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved'

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42

MAX_FIXED_LEN = 64
K_NEIGHBORS   = 8

MAX_EPOCHS = 300
PATIENCE   = 50
SELECTION_METRIC = 'f1_macro'
LOSS_TYPE  = 'focal'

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

# Best params from existing Optuna study (50 trials, val f1_macro best=1.0)
BEST_PARAMS = {
    'd_model': 128, 'rnn_type': 'lstm', 'hidden_size': 64,
    'num_layers': 2, 'bidirectional': True, 'fixed_len': 32,
    'nhead': 2, 'num_spatial_layers': 2, 'dim_feedforward': 192,
    'dropout': 0.17569616354472614, 'lr': 0.0018146075082838495,
    'weight_decay': 3.670129882717633e-05, 'focal_gamma': 1.288650461458149,
}

os.makedirs(SAVE_DIR, exist_ok=True)
print('Device:', DEVICE)
print('SAVE_DIR:', SAVE_DIR)
print('MAX_EPOCHS:', MAX_EPOCHS, '| PATIENCE:', PATIENCE)
print('Best params:', BEST_PARAMS)

# ── SEED ───────────────────────────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

# ── DATA HELPERS ───────────────────────────────────────────────────────────
def resolve_lon_col(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError(f'Longitude column not found: {LON_COL_CANDIDATES}')

def get_static_cols(df):
    lon_col = resolve_lon_col(df)
    cols = [LAT_COL, lon_col, 'Area Type', 'Dist_km', 'Avg_House_Price',
            'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
            'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    static_cols = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing: print('Static columns skipped:', missing)
    return static_cols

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
    return np.asarray(arr[:L] if len(arr) >= L else arr + [0.0] * (L - len(arr)), dtype=np.float32)

def _split_once(indices, labels, test_size, seed):
    indices = np.asarray(indices)
    local_labels = np.asarray(labels).astype(int)[indices]
    counts = np.bincount(local_labels, minlength=2)
    stratify = local_labels if (len(np.unique(local_labels)) == 2 and np.all(counts >= 2)) else None
    try:
        return train_test_split(indices, test_size=test_size, random_state=seed,
                                shuffle=True, stratify=stratify)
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
            val_m   = set(months[-(n_test + n_val):-n_test])
            train_m = set(months[:-(n_test + n_val)])
            tr = df.index[df[MONTH_COL].isin(train_m)].to_numpy()
            va = df.index[df[MONTH_COL].isin(val_m)].to_numpy()
            te = df.index[df[MONTH_COL].isin(test_m)].to_numpy()
            if min(len(tr), len(va), len(te)) > 0:
                print(f'Time split — train {sorted(train_m)}, val {sorted(val_m)}, test {sorted(test_m)}')
                return tr, va, te
    tv, te = _split_once(all_idx, labels, TEST_SIZE, RANDOM_SEED)
    val_rel = min(max(VAL_SIZE / max(1e-12, 1 - TEST_SIZE), 1e-6), 1 - 1e-6)
    tr, va  = _split_once(tv, labels, val_rel, RANDOM_SEED + 1)
    return tr, va, te

# ── MODEL ──────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer('weight', weight)
        self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()

class TemporalAttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))
    def forward(self, x):
        w = torch.softmax(self.score(x).squeeze(-1), dim=1)
        return (x * w.unsqueeze(-1)).sum(1), w

class LocalSpatialAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.nhead = nhead; self.head_dim = d_model // nhead; self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model); self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model); self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, neighbor_index):
        B, N, D = x.shape; K = neighbor_index.shape[1]
        q = self.q_proj(x).view(B, N, self.nhead, self.head_dim)
        k = self.k_proj(x).view(B, N, self.nhead, self.head_dim)
        v = self.v_proj(x).view(B, N, self.nhead, self.head_dim)
        valid = neighbor_index >= 0
        idx   = neighbor_index.clamp(min=0)
        scores = (q.unsqueeze(2) * k[:, idx]).sum(-1) * self.scale
        scores = scores.masked_fill(~valid.view(1, N, K, 1), -1e9)
        attn = self.dropout(torch.softmax(scores, dim=2))
        return self.out_proj((attn.unsqueeze(-1) * v[:, idx]).sum(2).reshape(B, N, D))

class GatedLocalSpatialBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = LocalSpatialAttention(d_model, nhead, dropout)
        self.spatial_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model))
        self.drop2 = nn.Dropout(dropout)
    def forward(self, x, ni):
        s = self.attn(self.norm1(x), ni)
        x = x + self.drop1(self.spatial_gate(torch.cat([x, s], -1)) * s)
        return x + self.drop2(self.ffn(self.norm2(x)))

class AdaptiveGraphGatedDualGRUClassifier(nn.Module):
    def __init__(self, num_nodes, static_dim, rnn_type='gru', hidden_size=64,
                 num_layers=1, bidirectional=False, d_model=64, nhead=4,
                 num_spatial_layers=2, dim_feedforward=128, dropout=0.1, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type.lower() == 'lstm' else nn.GRU
        self.rnn_out_dim = hidden_size * (2 if bidirectional else 1)
        kw = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                  dropout=dropout if num_layers > 1 else 0.0)
        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)
        self.pool_tc = TemporalAttentionPooling(self.rnn_out_dim)
        self.pool_dm = TemporalAttentionPooling(self.rnn_out_dim)
        self.static_encoder = nn.Sequential(nn.LayerNorm(static_dim),
            nn.Linear(static_dim, self.rnn_out_dim), nn.GELU(), nn.Dropout(dropout))
        self.cross_modal_gate = nn.Sequential(
            nn.Linear(self.rnn_out_dim * 3, self.rnn_out_dim), nn.Sigmoid())
        self.fusion_proj = nn.Sequential(nn.LayerNorm(self.rnn_out_dim * 2),
            nn.Linear(self.rnn_out_dim * 2, d_model), nn.GELU(), nn.Dropout(dropout))
        self.spatial_blocks = nn.ModuleList([
            GatedLocalSpatialBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x_dyn, x_static, neighbor_index):
        B, N, T, _ = x_dyn.shape
        tc = x_dyn[..., 0:1].reshape(B * N, T, 1)
        dm = x_dyn[..., 1:2].reshape(B * N, T, 1)
        st = x_static.reshape(B * N, -1)
        emb_tc, _ = self.pool_tc(self.rnn_tc(tc)[0])
        emb_dm, _ = self.pool_dm(self.rnn_dm(dm)[0])
        emb_st    = self.static_encoder(st)
        gate      = self.cross_modal_gate(torch.cat([emb_tc, emb_dm, emb_st], -1))
        fused     = self.fusion_proj(torch.cat([gate * emb_tc + (1 - gate) * emb_dm, emb_st], -1))
        node_repr = fused.reshape(B, N, -1)
        for blk in self.spatial_blocks:
            node_repr = blk(node_repr, neighbor_index)
        return self.classifier(node_repr)

# ── METRICS ────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return {
        'acc':          accuracy_score(y_true, y_pred),
        'balanced_acc': balanced_accuracy_score(y_true, y_pred),
        'f1_0':         f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        'f1_pos':       f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        'f1_macro':     f1_score(y_true, y_pred, average='macro', zero_division=0),
    }

def make_class_weights(labels_np):
    counts = np.bincount(np.asarray(labels_np).astype(int), minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)

@torch.no_grad()
def evaluate_mask(model, X_dyn_eff, threshold=0.5):
    model.eval()
    logits   = model(X_dyn_eff, X_static, neighbor_index)
    prob_pos = torch.softmax(logits, dim=-1)[..., 1]
    results  = {}
    for name, mask in [('train', train_mask), ('val', val_mask), ('test', test_mask)]:
        yt = y[mask].cpu().numpy()
        pp = prob_pos[mask].cpu().numpy()
        yp = (pp >= threshold).astype(int)
        results[name] = compute_metrics(yt, yp)
    return results, prob_pos

@torch.no_grad()
def tune_threshold(model, X_dyn_eff):
    """Search threshold on val set once after training."""
    model.eval()
    logits   = model(X_dyn_eff, X_static, neighbor_index)
    prob_pos = torch.softmax(logits, -1)[..., 1]
    y_val    = y[val_mask].cpu().numpy()
    p_val    = prob_pos[val_mask].cpu().numpy()
    best_th, best_score = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        score = f1_score(y_val, (p_val >= th).astype(int), average='macro', zero_division=0)
        if score > best_score:
            best_score, best_th = score, float(th)
    return best_th, best_score

# ── BUILD PANEL ─────────────────────────────────────────────────────────────
print('\nBuilding panel tensors...')
df = load_dataframe(CSV_PATH)
sc = get_static_cols(df)
train_idx, val_idx, test_idx = split_train_val_test(df)
lon_col = resolve_lon_col(df)

print(f'Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}')
print('Train label dist:', np.bincount(df[BINARY_LABEL_COL].values[train_idx], minlength=2).tolist())

static_raw = df[sc].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)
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
months    = sorted(df[MONTH_COL].unique().tolist())
gmap = {g: i for i, g in enumerate(grid_ids)}
mmap = {m: i for i, m in enumerate(months)}

M, N, T, D = len(months), len(grid_ids), MAX_FIXED_LEN, static_scaled.shape[1]
X_dyn_np    = np.zeros((M, N, T, 2), dtype=np.float32)
X_static_np = np.zeros((M, N, D),    dtype=np.float32)
y_np        = np.full((M, N), -1,    dtype=np.int64)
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

X_dyn          = torch.tensor(X_dyn_np,       device=DEVICE)
X_static       = torch.tensor(X_static_np,    device=DEVICE)
y              = torch.tensor(y_np,            device=DEVICE)
train_mask     = torch.tensor(train_mask_np,   device=DEVICE)
val_mask       = torch.tensor(val_mask_np,     device=DEVICE)
test_mask      = torch.tensor(test_mask_np,    device=DEVICE)
neighbor_index = torch.tensor(ni_np,           device=DEVICE)

print(f'X_dyn: {tuple(X_dyn.shape)}  X_static: {tuple(X_static.shape)}')
print(f'Train nodes: {int(train_mask.sum())}  Val: {int(val_mask.sum())}  Test: {int(test_mask.sum())}')

# ── TRAIN ──────────────────────────────────────────────────────────────────
def train_model(params):
    set_seed(RANDOM_SEED)
    T_eff    = int(params['fixed_len'])
    X_dyn_eff = X_dyn[:, :, :T_eff, :]

    model = AdaptiveGraphGatedDualGRUClassifier(
        num_nodes=N, static_dim=D,
        rnn_type=params['rnn_type'], hidden_size=params['hidden_size'],
        num_layers=params['num_layers'], bidirectional=params['bidirectional'],
        d_model=params['d_model'], nhead=params['nhead'],
        num_spatial_layers=params['num_spatial_layers'],
        dim_feedforward=params['dim_feedforward'], dropout=params['dropout'],
    ).to(DEVICE)

    class_weights = make_class_weights(y[train_mask].cpu().numpy())
    criterion     = FocalLoss(weight=class_weights, gamma=float(params.get('focal_gamma', 2.0)))
    optimizer     = torch.optim.AdamW(model.parameters(),
                                      lr=params['lr'], weight_decay=params['weight_decay'])
    # FIX 2: cosine LR decay
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=params['lr'] * 0.01)

    best_score, best_epoch, best_state = -1.0, -1, None
    no_improve = 0
    history    = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_dyn_eff, X_static, neighbor_index)
        loss   = criterion(logits[train_mask], y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        # FIX 1: use fixed threshold=0.5 for model selection — no per-epoch search
        metrics, _ = evaluate_mask(model, X_dyn_eff, threshold=0.5)
        score = metrics['val'][SELECTION_METRIC]

        history.append({
            'epoch': epoch,
            'train_loss': float(loss.item()),
            'lr': scheduler.get_last_lr()[0],
            **{f'train_{k}': v for k, v in metrics['train'].items()},
            **{f'val_{k}':   v for k, v in metrics['val'].items()},
        })

        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | loss={loss.item():.4f} | "
                  f"lr={scheduler.get_last_lr()[0]:.2e} | "
                  f"train_f1={metrics['train']['f1_macro']:.4f} | "
                  f"val_f1={metrics['val']['f1_macro']:.4f} | "
                  f"no_improve={no_improve}/{PATIENCE}")

        if no_improve >= PATIENCE:
            print(f"Early stopping @ epoch {epoch}. "
                  f"Best epoch {best_epoch}, val {SELECTION_METRIC}={best_score:.4f}")
            break

    return model, best_state, pd.DataFrame(history), best_epoch, best_score, X_dyn_eff

# ── RUN ─────────────────────────────────────────────────────────────────────
print(f'\n{"="*60}')
print('Training AGG-DGRU (improved) with best Optuna params...')
model, best_state, history_df, best_epoch, best_val_score, X_dyn_eff = train_model(BEST_PARAMS)

# Load best weights
model.load_state_dict(best_state)
model.eval()

# FIX 1 cont'd: tune threshold ONCE on val after training
print('\nTuning threshold on val set (one-time)...')
best_threshold, tuned_val_score = tune_threshold(model, X_dyn_eff)
print(f'Tuned threshold: {best_threshold:.3f} | val {SELECTION_METRIC}: {tuned_val_score:.4f}')

# Evaluate on test with both thresholds
metrics_05, _  = evaluate_mask(model, X_dyn_eff, threshold=0.5)
metrics_tuned, prob_pos = evaluate_mask(model, X_dyn_eff, threshold=best_threshold)

print(f'\nResults with threshold=0.5:')
print(f"  Val  {SELECTION_METRIC}: {metrics_05['val'][SELECTION_METRIC]:.4f}")
print(f"  Test {SELECTION_METRIC}: {metrics_05['test'][SELECTION_METRIC]:.4f}")
print(f'\nResults with tuned threshold={best_threshold:.3f}:')
print(f"  Val  {SELECTION_METRIC}: {metrics_tuned['val'][SELECTION_METRIC]:.4f}")
print(f"  Test {SELECTION_METRIC}: {metrics_tuned['test'][SELECTION_METRIC]:.4f}")

# Use whichever threshold gives better val score
if tuned_val_score > metrics_05['val'][SELECTION_METRIC]:
    final_threshold = best_threshold
    final_metrics   = metrics_tuned
    print(f'\nUsing tuned threshold={final_threshold:.3f}')
else:
    final_threshold = 0.5
    final_metrics   = metrics_05
    print('\nUsing default threshold=0.5')

# Confusion matrix & report
y_test  = y[test_mask].cpu().numpy()
p_test  = (prob_pos[test_mask].cpu().numpy() >= final_threshold).astype(int)
print('\nVal  metrics:', final_metrics['val'])
print('Test metrics:', final_metrics['test'])
print('\nTest confusion matrix:')
print(confusion_matrix(y_test, p_test, labels=[0, 1]))
print('\nTest classification report:')
print(classification_report(y_test, p_test, digits=4, zero_division=0))

# ── SAVE CHECKPOINT ────────────────────────────────────────────────────────
test_f1 = final_metrics['test'][SELECTION_METRIC]
ckpt_path = str(Path(SAVE_DIR) / f'agg_dgru_improved_test_{SELECTION_METRIC}_{test_f1:.4f}.pt')
torch.save({
    'model_state_dict': best_state,
    'params':           BEST_PARAMS,
    'static_cols':      sc,
    'grid_ids':         grid_ids,
    'months':           months,
    'label_map':        LABEL_MAP,
    'split_mode':       SPLIT_MODE,
    'best_epoch':       best_epoch,
    'best_val_score':   best_val_score,
    'best_threshold':   final_threshold,
    'test_metrics':     final_metrics['test'],
    'max_epochs':       MAX_EPOCHS,
    'patience':         PATIENCE,
    'csv_path':         CSV_PATH,
}, ckpt_path)
print(f'\nCheckpoint saved: {ckpt_path}')

hist_path = str(Path(SAVE_DIR) / 'agg_dgru_improved_history.csv')
history_df.to_csv(hist_path, index=False)
print(f'History saved: {hist_path}')

# ── TRAINING CURVES ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
fig.suptitle('AGG-DGRU Improved Training Curves', fontsize=13, fontweight='bold')

axes[0].plot(history_df['epoch'], history_df['train_loss'], color='#E07B54', lw=1.8)
axes[0].set_title('Training Loss'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')

axes[1].plot(history_df['epoch'], history_df['train_f1_macro'],
             color='#4C72B0', lw=1.8, label='Train Macro-F1')
axes[1].plot(history_df['epoch'], history_df['val_f1_macro'],
             color='#E07B54', lw=1.8, ls='--', label='Val Macro-F1')
axes[1].set_title('Macro-F1 (threshold=0.5)'); axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Macro-F1'); axes[1].legend(fontsize=9)

axes[2].plot(history_df['epoch'], history_df['lr'], color='#55A868', lw=1.8)
axes[2].set_title('Learning Rate (Cosine)'); axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('LR')

for ax in axes:
    ax.grid(True, alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
fig_path = str(Path(SAVE_DIR) / 'agg_dgru_improved_training_curves.png')
fig.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f'Training curves saved: {fig_path}')
