# %% Cell 2
# Optional: mount Google Drive when running in Google Colab.
try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception as exc:
    print('Google Drive mount skipped:', exc)


# %% Cell 3
# Optuna is disabled in this server run because sqlite3 is unavailable in python3.11.
print('Skipping Optuna install/import for server run; RUN_OPTUNA=False')


# %% Cell 4
# ---------------- CONFIG ----------------
import os
import ast
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix

try:
    import optuna
except Exception as exc:
    optuna = None
    print('Optuna unavailable:', exc)

CSV_PATH = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models'

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42

MAX_FIXED_LEN = 64
K_NEIGHBORS = 8
USE_GRID_ID_AS_FEATURE = False

RUN_OPTUNA = False
N_TRIALS = 0
MAX_EPOCHS = 200
PATIENCE = 35
SELECTION_METRIC = 'f1_macro'
LOSS_TYPE = 'focal'  # 'focal' or 'ce'

SPLIT_MODE = 'time'  # 'time', 'grid', or 'random'
TEST_SIZE = 0.2
VAL_SIZE = 0.2
LABEL_MAP = {0: 0, 1: 1, 2: 1}

LAT_COL = 'Latitude'
LON_COL_CANDIDATES = ['Longtitude', 'Longitude']
GRID_COL = 'Grid ID'
MONTH_COL = 'month'
LABEL_COL = 'label'
SEQ_COL_TC = 'Traffic Congestion'
SEQ_COL_DM = 'Demand'
BINARY_LABEL_COL = '_binary_label'

os.makedirs(SAVE_DIR, exist_ok=True)
print('Device:', DEVICE)
print('Save dir:', SAVE_DIR)
print('Split mode:', SPLIT_MODE)


# %% Cell 5
# ---------------- DATA HELPERS ----------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)


def resolve_lon_col(df):
    for col in LON_COL_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(f'Cannot find longitude column. Tried: {LON_COL_CANDIDATES}')


def get_static_cols(df):
    lon_col = resolve_lon_col(df)
    cols = [
        LAT_COL, lon_col, 'Area Type', 'Dist_km',
        'Avg_House_Price', 'month_sin', 'month_cos', 'Avg_Temp',
        'Avg_Wind_km_h', 'Avg_Humidity_%', 'Avg_Visibility_km',
        'Avg_Cloud_%', 'Avg_Shortwave_W_m2',
    ]
    if USE_GRID_ID_AS_FEATURE:
        cols.insert(2, GRID_COL)
    static_cols = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print('Static columns not found and skipped:', missing)
    if not USE_GRID_ID_AS_FEATURE and GRID_COL in df.columns:
        print('Grid ID is used for splitting and graph construction, but excluded from static features.')
    return static_cols


def load_dataframe(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    lon_col = resolve_lon_col(df)
    required = [LAT_COL, lon_col, GRID_COL, MONTH_COL, LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    df = df.copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
    return df


def parse_list_like(value):
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    try:
        parsed = ast.literal_eval(str(value))
        return parsed if isinstance(parsed, (list, tuple, np.ndarray)) else []
    except Exception:
        return []


def to_fixed_len(value, length):
    arr = [float(v) for v in parse_list_like(value)]
    if len(arr) >= length:
        arr = arr[:length]
    else:
        arr = arr + [0.0] * (length - len(arr))
    return np.asarray(arr, dtype=np.float32)


def _split_once(indices, labels, test_size, seed):
    indices = np.asarray(indices)
    labels = np.asarray(labels).astype(int)
    local_labels = labels[indices]
    counts = np.bincount(local_labels, minlength=2)
    stratify = local_labels if (len(np.unique(local_labels)) == 2 and np.all(counts >= 2)) else None
    try:
        left, right = train_test_split(indices, test_size=test_size, random_state=seed, shuffle=True, stratify=stratify)
    except ValueError as exc:
        print(f'Warning: stratified split failed ({exc}); falling back to unstratified split.')
        left, right = train_test_split(indices, test_size=test_size, random_state=seed, shuffle=True)
    return np.asarray(left), np.asarray(right)


def split_train_val_test(df):
    labels = df[BINARY_LABEL_COL].values.astype(int)
    all_idx = np.arange(len(df))
    mode = str(SPLIT_MODE).lower()

    if mode == 'time' and MONTH_COL in df.columns:
        months = sorted(df[MONTH_COL].dropna().unique().tolist())
        n_months = len(months)
        n_test = max(1, int(np.ceil(n_months * TEST_SIZE)))
        n_val = max(1, int(np.ceil(n_months * VAL_SIZE)))
        if n_months >= (n_test + n_val + 1):
            test_months = set(months[-n_test:])
            val_months = set(months[-(n_test + n_val):-n_test])
            train_months = set(months[:-(n_test + n_val)])
            train_idx = df.index[df[MONTH_COL].isin(train_months)].to_numpy()
            val_idx = df.index[df[MONTH_COL].isin(val_months)].to_numpy()
            test_idx = df.index[df[MONTH_COL].isin(test_months)].to_numpy()
            if min(len(train_idx), len(val_idx), len(test_idx)) > 0:
                print(f'Time split -> train months={sorted(train_months)}, val months={sorted(val_months)}, test months={sorted(test_months)}')
                return train_idx, val_idx, test_idx
        print('Warning: time split is not feasible; falling back to random split.')

    if mode == 'grid' and GRID_COL in df.columns:
        grid_ids = np.asarray(sorted(df[GRID_COL].dropna().unique().tolist()))
        rng = np.random.default_rng(RANDOM_SEED)
        rng.shuffle(grid_ids)
        n_test = max(1, int(np.ceil(len(grid_ids) * TEST_SIZE)))
        n_val = max(1, int(np.ceil(len(grid_ids) * VAL_SIZE)))
        if len(grid_ids) >= (n_test + n_val + 1):
            test_grids = set(grid_ids[:n_test])
            val_grids = set(grid_ids[n_test:n_test + n_val])
            train_grids = set(grid_ids[n_test + n_val:])
            train_idx = df.index[df[GRID_COL].isin(train_grids)].to_numpy()
            val_idx = df.index[df[GRID_COL].isin(val_grids)].to_numpy()
            test_idx = df.index[df[GRID_COL].isin(test_grids)].to_numpy()
            if min(len(train_idx), len(val_idx), len(test_idx)) > 0:
                print(f'Grid split -> train grids={len(train_grids)}, val grids={len(val_grids)}, test grids={len(test_grids)}')
                return train_idx, val_idx, test_idx
        print('Warning: grid split is not feasible; falling back to random split.')

    train_val_idx, test_idx = _split_once(all_idx, labels, test_size=TEST_SIZE, seed=RANDOM_SEED)
    val_relative = VAL_SIZE / max(1e-12, (1.0 - TEST_SIZE))
    val_relative = min(max(val_relative, 1e-6), 1.0 - 1e-6)
    train_idx, val_idx = _split_once(train_val_idx, labels, test_size=val_relative, seed=RANDOM_SEED + 1)
    print(f'Random split -> train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}')
    return train_idx, val_idx, test_idx


# %% Cell 6
# ---------------- PANEL TENSORS AND KNN GRAPH ----------------
def build_adjacency_from_grid_info(grid_info, lon_col, k_neighbors):
    N = len(grid_info)
    A = np.zeros((N, N), dtype=np.float32)
    if N <= 1:
        return A
    coords = grid_info[[LAT_COL, lon_col]].apply(pd.to_numeric, errors='coerce').fillna(0.0).values
    k_eff = min(k_neighbors + 1, N)
    nbrs = NearestNeighbors(n_neighbors=k_eff, metric='euclidean')
    nbrs.fit(coords)
    _, neigh = nbrs.kneighbors(coords)
    for i, neighbors in enumerate(neigh):
        for j in neighbors[1:]:
            if i != int(j):
                A[i, int(j)] = 1.0
                A[int(j), i] = 1.0
    return A


def build_neighbor_index_from_adjacency(A):
    N = A.shape[0]
    neighbor_lists = []
    for i in range(N):
        neighbors = np.where(A[i] > 0)[0].astype(int).tolist()
        neighbors = [j for j in neighbors if j != i]
        neighbors = [i] + neighbors
        neighbor_lists.append(neighbors)
    max_degree = max(len(x) for x in neighbor_lists)
    neighbor_index = np.full((N, max_degree), fill_value=-1, dtype=np.int64)
    for i, neighbors in enumerate(neighbor_lists):
        neighbor_index[i, :len(neighbors)] = neighbors
    return neighbor_index


def build_panel_tensors(csv_path, max_fixed_len):
    df = load_dataframe(csv_path)
    train_idx, val_idx, test_idx = split_train_val_test(df)
    static_cols = get_static_cols(df)

    static_raw = df[static_cols].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)
    static_scaler = StandardScaler().fit(static_raw[train_idx])
    static_scaled = static_scaler.transform(static_raw).astype(np.float32)

    tc_raw = np.stack([to_fixed_len(x, max_fixed_len) for x in df[SEQ_COL_TC]], axis=0)
    dm_raw = np.stack([to_fixed_len(x, max_fixed_len) for x in df[SEQ_COL_DM]], axis=0)
    tc_scaler = StandardScaler().fit(tc_raw[train_idx].reshape(-1, 1))
    dm_scaler = StandardScaler().fit(dm_raw[train_idx].reshape(-1, 1))
    tc = tc_scaler.transform(tc_raw.reshape(-1, 1)).reshape(tc_raw.shape).astype(np.float32)
    dm = dm_scaler.transform(dm_raw.reshape(-1, 1)).reshape(dm_raw.shape).astype(np.float32)

    lon_col = resolve_lon_col(df)
    grid_info = df[[GRID_COL, LAT_COL, lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
    grid_ids = grid_info[GRID_COL].tolist()
    months = sorted(df[MONTH_COL].unique().tolist())
    grid_to_idx = {gid: i for i, gid in enumerate(grid_ids)}
    month_to_idx = {m: i for i, m in enumerate(months)}

    M, N, T, D = len(months), len(grid_ids), max_fixed_len, static_scaled.shape[1]
    X_dyn = np.zeros((M, N, T, 2), dtype=np.float32)
    X_static = np.zeros((M, N, D), dtype=np.float32)
    y = np.full((M, N), fill_value=-1, dtype=np.int64)
    valid_mask = np.zeros((M, N), dtype=bool)
    train_mask = np.zeros((M, N), dtype=bool)
    val_mask = np.zeros((M, N), dtype=bool)
    test_mask = np.zeros((M, N), dtype=bool)
    train_set, val_set, test_set = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())

    for row_i, row in df.iterrows():
        m_idx = month_to_idx[row[MONTH_COL]]
        n_idx = grid_to_idx[row[GRID_COL]]
        X_dyn[m_idx, n_idx, :, 0] = tc[row_i]
        X_dyn[m_idx, n_idx, :, 1] = dm[row_i]
        X_static[m_idx, n_idx, :] = static_scaled[row_i]
        y[m_idx, n_idx] = int(row[BINARY_LABEL_COL])
        valid_mask[m_idx, n_idx] = True
        if row_i in train_set:
            train_mask[m_idx, n_idx] = True
        elif row_i in val_set:
            val_mask[m_idx, n_idx] = True
        elif row_i in test_set:
            test_mask[m_idx, n_idx] = True

    A = build_adjacency_from_grid_info(grid_info, lon_col, K_NEIGHBORS)
    neighbor_index = build_neighbor_index_from_adjacency(A)
    return {
        'X_dyn': X_dyn, 'X_static': X_static, 'y': y,
        'valid_mask': valid_mask, 'train_mask': train_mask, 'val_mask': val_mask, 'test_mask': test_mask,
        'neighbor_index': neighbor_index,
        'meta': {
            'df': df, 'grid_info': grid_info, 'grid_ids': grid_ids, 'months': months,
            'static_cols': static_cols, 'train_idx': train_idx, 'val_idx': val_idx, 'test_idx': test_idx,
            'static_scaler': static_scaler, 'tc_scaler': tc_scaler, 'dm_scaler': dm_scaler, 'A': A,
        },
    }


panel = build_panel_tensors(CSV_PATH, MAX_FIXED_LEN)
X_dyn = torch.tensor(panel['X_dyn'], dtype=torch.float32, device=DEVICE)
X_static = torch.tensor(panel['X_static'], dtype=torch.float32, device=DEVICE)
y = torch.tensor(panel['y'], dtype=torch.long, device=DEVICE)
train_mask = torch.tensor(panel['train_mask'], dtype=torch.bool, device=DEVICE)
val_mask = torch.tensor(panel['val_mask'], dtype=torch.bool, device=DEVICE)
test_mask = torch.tensor(panel['test_mask'], dtype=torch.bool, device=DEVICE)
valid_mask = torch.tensor(panel['valid_mask'], dtype=torch.bool, device=DEVICE)
neighbor_index = torch.tensor(panel['neighbor_index'], dtype=torch.long, device=DEVICE)

print('X_dyn:', tuple(X_dyn.shape), '[months, grids, time_steps, channels]')
print('X_static:', tuple(X_static.shape))
print('y:', tuple(y.shape))
print('Neighbor index:', tuple(neighbor_index.shape))
print('Train labels:', int(train_mask.sum()))
print('Val labels:', int(val_mask.sum()))
print('Test labels:', int(test_mask.sum()))
print('Label counts:', np.bincount(panel['y'][panel['valid_mask']].reshape(-1), minlength=2).tolist())


# %% Cell 7
# ---------------- MODEL: AGG-DGRU ----------------
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer('weight', weight if weight is not None else None)
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


class TemporalAttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, sequence_output):
        scores = self.score(sequence_output).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(sequence_output * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class LocalSpatialAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        assert d_model % nhead == 0, 'd_model must be divisible by nhead.'
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, neighbor_index):
        B, N, D = x.shape
        K = neighbor_index.shape[1]
        q = self.q_proj(x).view(B, N, self.nhead, self.head_dim)
        k = self.k_proj(x).view(B, N, self.nhead, self.head_dim)
        v = self.v_proj(x).view(B, N, self.nhead, self.head_dim)
        valid_mask = neighbor_index >= 0
        safe_neighbor_index = neighbor_index.clamp(min=0)
        k_neighbors = k[:, safe_neighbor_index, :, :]
        v_neighbors = v[:, safe_neighbor_index, :, :]
        scores = (q.unsqueeze(2) * k_neighbors).sum(dim=-1) * self.scale
        scores = scores.masked_fill(~valid_mask.view(1, N, K, 1), -1e9)
        attn = self.dropout(torch.softmax(scores, dim=2))
        out = (attn.unsqueeze(-1) * v_neighbors).sum(dim=2)
        return self.out_proj(out.reshape(B, N, D))


class GatedLocalSpatialBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = LocalSpatialAttention(d_model, nhead, dropout)
        self.spatial_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model)
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, neighbor_index):
        spatial = self.attn(self.norm1(x), neighbor_index)
        gate = self.spatial_gate(torch.cat([x, spatial], dim=-1))
        x = x + self.dropout1(gate * spatial)
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x


class AdaptiveGraphGatedDualGRUClassifier(nn.Module):
    def __init__(
        self, num_nodes, static_dim, rnn_type='gru', hidden_size=64, num_layers=1,
        bidirectional=False, d_model=64, nhead=4, num_spatial_layers=2,
        dim_feedforward=128, dropout=0.1, num_classes=2,
    ):
        super().__init__()
        RNN = nn.LSTM if str(rnn_type).lower() == 'lstm' else nn.GRU
        self.rnn_out_dim = hidden_size * (2 if bidirectional else 1)
        self.rnn_tc = RNN(1, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        self.rnn_dm = RNN(1, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        self.pool_tc = TemporalAttentionPooling(self.rnn_out_dim)
        self.pool_dm = TemporalAttentionPooling(self.rnn_out_dim)
        self.static_encoder = nn.Sequential(nn.LayerNorm(static_dim), nn.Linear(static_dim, self.rnn_out_dim), nn.GELU(), nn.Dropout(dropout))
        self.cross_modal_gate = nn.Sequential(nn.Linear(self.rnn_out_dim * 3, self.rnn_out_dim), nn.Sigmoid())
        self.fusion_proj = nn.Sequential(nn.LayerNorm(self.rnn_out_dim * 2), nn.Linear(self.rnn_out_dim * 2, d_model), nn.GELU(), nn.Dropout(dropout))
        self.spatial_blocks = nn.ModuleList([
            GatedLocalSpatialBlock(d_model, nhead, dim_feedforward, dropout) for _ in range(num_spatial_layers)
        ])
        self.classifier = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x_dyn, x_static, neighbor_index):
        B, N, T, C = x_dyn.shape
        tc = x_dyn[..., 0:1].reshape(B * N, T, 1)
        dm = x_dyn[..., 1:2].reshape(B * N, T, 1)
        st = x_static.reshape(B * N, -1)
        out_tc, _ = self.rnn_tc(tc)
        out_dm, _ = self.rnn_dm(dm)
        emb_tc, _ = self.pool_tc(out_tc)
        emb_dm, _ = self.pool_dm(out_dm)
        emb_static = self.static_encoder(st)
        gate = self.cross_modal_gate(torch.cat([emb_tc, emb_dm, emb_static], dim=-1))
        temporal_fused = gate * emb_tc + (1.0 - gate) * emb_dm
        fused = self.fusion_proj(torch.cat([temporal_fused, emb_static], dim=-1))
        node_repr = fused.reshape(B, N, -1)
        for block in self.spatial_blocks:
            node_repr = block(node_repr, neighbor_index)
        return self.classifier(node_repr)


# %% Cell 8
# ---------------- METRICS AND THRESHOLD TUNING ----------------
def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        'acc': accuracy_score(y_true, y_pred),
        'balanced_acc': balanced_accuracy_score(y_true, y_pred),
        'f1_0': f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        'f1_pos': f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
    }


def make_class_weights(labels_np):
    counts = np.bincount(np.asarray(labels_np).astype(int), minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def find_best_threshold(y_true, prob_pos, metric='f1_macro'):
    best_threshold, best_score = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        pred = (prob_pos >= th).astype(int)
        score = compute_metrics(y_true, pred)[metric]
        if score > best_score:
            best_score = score
            best_threshold = float(th)
    return best_threshold, best_score


@torch.no_grad()
def evaluate_mask(model, X_dyn_eff, X_static, neighbor_index, y, mask, threshold=None, tune_threshold=False):
    model.eval()
    logits = model(X_dyn_eff, X_static, neighbor_index)
    prob_pos = torch.softmax(logits, dim=-1)[..., 1]
    y_true = y[mask].detach().cpu().numpy()
    prob = prob_pos[mask].detach().cpu().numpy()
    if tune_threshold:
        threshold, _ = find_best_threshold(y_true, prob, metric=SELECTION_METRIC)
    elif threshold is None:
        threshold = 0.5
    y_pred = (prob >= threshold).astype(int)
    metrics = compute_metrics(y_true, y_pred)
    return metrics, y_true, y_pred, float(threshold)


# %% Cell 9
# ---------------- TRAINING ----------------
def build_model_from_params(params):
    return AdaptiveGraphGatedDualGRUClassifier(
        num_nodes=X_dyn.shape[1],
        static_dim=X_static.shape[-1],
        rnn_type=params['rnn_type'],
        hidden_size=params['hidden_size'],
        num_layers=params['num_layers'],
        bidirectional=params['bidirectional'],
        d_model=params['d_model'],
        nhead=params['nhead'],
        num_spatial_layers=params['num_spatial_layers'],
        dim_feedforward=params['dim_feedforward'],
        dropout=params['dropout'],
        num_classes=2,
    ).to(DEVICE)


def train_model(params, trial_id=None, save_checkpoint=True, verbose=False):
    set_seed(RANDOM_SEED + (0 if trial_id is None or not isinstance(trial_id, int) else trial_id))
    T_eff = int(params['fixed_len'])
    X_dyn_eff = X_dyn[:, :, :T_eff, :]
    model = build_model_from_params(params)
    class_weights = make_class_weights(y[train_mask].detach().cpu().numpy())
    criterion = FocalLoss(weight=class_weights, gamma=float(params.get('focal_gamma', 2.0))) if LOSS_TYPE == 'focal' else nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])

    best_score, best_epoch, best_state, best_threshold = -1.0, -1, None, 0.5
    no_improve = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_dyn_eff, X_static, neighbor_index)
        loss = criterion(logits[train_mask], y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        train_metrics, _, _, _ = evaluate_mask(model, X_dyn_eff, X_static, neighbor_index, y, train_mask, threshold=0.5)
        val_metrics, _, _, val_threshold = evaluate_mask(model, X_dyn_eff, X_static, neighbor_index, y, val_mask, tune_threshold=True)
        score = val_metrics[SELECTION_METRIC]
        history.append({
            'epoch': epoch, 'train_loss': float(loss.item()),
            'train_acc': train_metrics['acc'], 'train_balanced_acc': train_metrics['balanced_acc'],
            'train_f1_0': train_metrics['f1_0'], 'train_f1_pos': train_metrics['f1_pos'], 'train_f1_macro': train_metrics['f1_macro'],
            'val_acc': val_metrics['acc'], 'val_balanced_acc': val_metrics['balanced_acc'],
            'val_f1_0': val_metrics['f1_0'], 'val_f1_pos': val_metrics['f1_pos'], 'val_f1_macro': val_metrics['f1_macro'],
            'val_threshold': val_threshold,
        })

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_threshold = val_threshold
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"Epoch {epoch:03d} | loss={loss.item():.4f} | train_macro_f1={train_metrics['f1_macro']:.4f} | val_macro_f1={val_metrics['f1_macro']:.4f} | val_th={val_threshold:.3f}")

        if no_improve >= PATIENCE:
            if verbose:
                print(f'Early stopping at epoch {epoch}. Best epoch: {best_epoch}, best val {SELECTION_METRIC}: {best_score:.4f}')
            break

    history_df = pd.DataFrame(history)
    ckpt_path = None
    if save_checkpoint and best_state is not None:
        ckpt_name = f"agg_dgru_trial{trial_id if trial_id is not None else 'final'}_val_{SELECTION_METRIC}_{best_score:.4f}.pt"
        ckpt_path = str(Path(SAVE_DIR) / ckpt_name)
        torch.save({
            'model_state_dict': best_state,
            'params': params,
            'static_cols': panel['meta']['static_cols'],
            'grid_ids': panel['meta']['grid_ids'],
            'months': panel['meta']['months'],
            'label_map': LABEL_MAP,
            'split_mode': SPLIT_MODE,
            'test_size': TEST_SIZE,
            'val_size': VAL_SIZE,
            'selection_metric': SELECTION_METRIC,
            'best_epoch': best_epoch,
            'best_val_score': best_score,
            'best_threshold': best_threshold,
            'k_neighbors': K_NEIGHBORS,
            'max_fixed_len': MAX_FIXED_LEN,
            'loss_type': LOSS_TYPE,
            'csv_path': CSV_PATH,
        }, ckpt_path)
    return best_score, history_df, ckpt_path, best_threshold


# %% Cell 10
# ---------------- OPTUNA SEARCH + FINAL TRAINING ----------------
def objective(trial):
    d_model = trial.suggest_categorical('d_model', [64, 96, 128])
    possible_heads = [h for h in [2, 4, 8] if d_model % h == 0]
    params = {
        'rnn_type': trial.suggest_categorical('rnn_type', ['gru', 'lstm']),
        'hidden_size': trial.suggest_categorical('hidden_size', [32, 64, 96, 128]),
        'num_layers': trial.suggest_int('num_layers', 1, 2),
        'bidirectional': trial.suggest_categorical('bidirectional', [False, True]),
        'fixed_len': trial.suggest_categorical('fixed_len', [32, 48, 64]),
        'd_model': d_model,
        'nhead': trial.suggest_categorical('nhead', possible_heads),
        'num_spatial_layers': trial.suggest_int('num_spatial_layers', 1, 3),
        'dim_feedforward': trial.suggest_categorical('dim_feedforward', [128, 192, 256]),
        'dropout': trial.suggest_float('dropout', 0.0, 0.35),
        'lr': trial.suggest_float('lr', 1e-4, 5e-3, log=True),
        'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
        'focal_gamma': trial.suggest_float('focal_gamma', 1.0, 3.0),
    }
    score, _, _, _ = train_model(params, trial_id=trial.number, save_checkpoint=False, verbose=False)
    return score


def default_params():
    return {
        'rnn_type': 'gru', 'hidden_size': 64, 'num_layers': 1, 'bidirectional': False,
        'fixed_len': 48, 'd_model': 64, 'nhead': 4, 'num_spatial_layers': 2,
        'dim_feedforward': 128, 'dropout': 0.1, 'lr': 1e-3,
        'weight_decay': 1e-4, 'focal_gamma': 2.0,
    }

if RUN_OPTUNA:
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=N_TRIALS)
    best_params = study.best_trial.params
    print('Best trial params:', best_params)
    print(f'Best validation {SELECTION_METRIC}:', study.best_trial.value)
else:
    best_params = default_params()
    print('Using default params:', best_params)

best_score, history_df, best_model_path, best_threshold = train_model(best_params, trial_id='best', save_checkpoint=True, verbose=True)
history_path = str(Path(SAVE_DIR) / 'agg_dgru_training_history.csv')
history_df.to_csv(history_path, index=False)
print('Best model saved to:', best_model_path)
print('Training history saved to:', history_path)
print('Best validation threshold:', best_threshold)


# %% Cell 11
# ---------------- HELD-OUT TEST EVALUATION ----------------
checkpoint = torch.load(best_model_path, map_location=DEVICE, weights_only=False)
params = checkpoint['params']
T_eff = int(params['fixed_len'])
X_dyn_eff = X_dyn[:, :, :T_eff, :]

best_model = build_model_from_params(params)
best_model.load_state_dict(checkpoint['model_state_dict'])
best_threshold = float(checkpoint.get('best_threshold', 0.5))

val_metrics, y_val, pred_val, _ = evaluate_mask(best_model, X_dyn_eff, X_static, neighbor_index, y, val_mask, threshold=best_threshold)
test_metrics, y_test, pred_test, _ = evaluate_mask(best_model, X_dyn_eff, X_static, neighbor_index, y, test_mask, threshold=best_threshold)

print('Checkpoint:', best_model_path)
print('Best epoch:', checkpoint['best_epoch'])
print('Best validation threshold:', best_threshold)
print('Validation metrics:', val_metrics)
print('Test metrics:', test_metrics)
print('\nTest confusion matrix:')
print(confusion_matrix(y_test, pred_test, labels=[0, 1]))
print('\nTest classification report:')
print(classification_report(y_test, pred_test, digits=4, zero_division=0))


# %% Cell 12
# ---------------- TRAINING CURVES ----------------
display(history_df.tail())

ax = history_df.plot(x='epoch', y=['train_loss'], figsize=(7, 4))
plt.title('AGG-DGRU Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

ax = history_df.plot(x='epoch', y=['train_f1_macro', 'val_f1_macro', 'train_balanced_acc', 'val_balanced_acc'], figsize=(7, 4))
plt.title('AGG-DGRU Metrics')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.grid(True)
plt.show()


# %% Cell 13
# ---------------- OPTIONAL PROFILING ----------------
@torch.no_grad()
def profile_inference(model, params, n_values=None, repeats=30):
    model.eval()
    T_eff = int(params['fixed_len'])
    use_cuda = X_dyn.device.type == 'cuda'
    if n_values is None:
        n_values = [100, 300, 600, 900, 1200, 1500, X_dyn.shape[1]]
    rows = []
    for N_eff in n_values:
        N_eff = min(int(N_eff), X_dyn.shape[1])
        x_dyn_sub = X_dyn[:, :N_eff, :T_eff, :]
        x_static_sub = X_static[:, :N_eff, :]
        neigh_sub = neighbor_index[:N_eff, :].clone()
        neigh_sub = torch.where(neigh_sub < N_eff, neigh_sub, torch.full_like(neigh_sub, -1))
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        _ = model(x_dyn_sub, x_static_sub, neigh_sub)
        if use_cuda:
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                _ = model(x_dyn_sub, x_static_sub, neigh_sub)
            end.record()
            torch.cuda.synchronize()
            elapsed_ms = start.elapsed_time(end) / repeats
            peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
        else:
            start_time = time.perf_counter()
            for _ in range(repeats):
                _ = model(x_dyn_sub, x_static_sub, neigh_sub)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0 / repeats
            peak_mem_mb = np.nan
        rows.append({'N': N_eff, 'inference_time_ms': elapsed_ms, 'peak_memory_mb': peak_mem_mb})
    return pd.DataFrame(rows)

profile_df = profile_inference(best_model, params)
display(profile_df)

plt.figure(figsize=(7, 4))
plt.plot(profile_df['N'], profile_df['inference_time_ms'], marker='o')
plt.xlabel('Number of grid nodes N')
plt.ylabel('Inference time per run (ms)')
plt.title('AGG-DGRU inference time vs grid nodes')
plt.grid(True)
plt.show()

if profile_df['peak_memory_mb'].notna().any():
    plt.figure(figsize=(7, 4))
    plt.plot(profile_df['N'], profile_df['peak_memory_mb'], marker='o', color='orange')
    plt.xlabel('Number of grid nodes N')
    plt.ylabel('Peak GPU memory (MB)')
    plt.title('AGG-DGRU peak memory vs grid nodes')
    plt.grid(True)
    plt.show()

