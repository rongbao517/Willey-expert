# -*- coding: utf-8 -*-
"""
Model comparison: AGG-DGRU  vs  DualRNN
Metrics: #params, inference time (ms), peak GPU memory (MB),
         test acc / balanced_acc / f1_0 / f1_pos / f1_macro
"""

import os, ast, random, time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, classification_report, confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── PATHS ──────────────────────────────────────────────────────────────────
BASE    = "/home/b5by/zhirong.b5by/work/willey revise"
CSV_PATH = f"{BASE}/Beijing Data_V2_Calendar (2).csv"

CKPT_AGG   = f"{BASE}/saved_models_optuna/agg_dgru_trialbest_val_f1_macro_0.9892.pt"
CKPT_DUAL  = f"{BASE}/saved_models_dual_rnn/dual_rnn_server_val_f1_macro_0.9981.pt"
SAVE_DIR   = f"{BASE}/model_comparison_results"
os.makedirs(SAVE_DIR, exist_ok=True)

DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED  = 42
REPEATS      = 50   # inference timing repeats
SPLIT_MODE   = "time"
TEST_SIZE    = 0.2
VAL_SIZE     = 0.2
LABEL_MAP    = {0: 0, 1: 1, 2: 1}
K_NEIGHBORS  = 8
MAX_FIXED_LEN = 64

LAT_COL           = "Latitude"
LON_COL_CANDIDATES = ["Longtitude", "Longitude"]
GRID_COL          = "Grid ID"
MONTH_COL         = "month"
LABEL_COL         = "label"
SEQ_COL_TC        = "Traffic Congestion"
SEQ_COL_DM        = "Demand"
BINARY_LABEL_COL  = "_binary_label"

print(f"Device: {DEVICE}")
print(f"AGG-DGRU  checkpoint: {CKPT_AGG}")
print(f"DualRNN   checkpoint: {CKPT_DUAL}")

# ── SHARED HELPERS ─────────────────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

def resolve_lon_col(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError(f"Longitude column not found: {LON_COL_CANDIDATES}")

def get_static_cols(df):
    lon_col = resolve_lon_col(df)
    cols = [LAT_COL, lon_col, "Area Type", "Dist_km", "Avg_House_Price",
            "month_sin", "month_cos", "Avg_Temp", "Avg_Wind_km_h",
            "Avg_Humidity_%", "Avg_Visibility_km", "Avg_Cloud_%", "Avg_Shortwave_W_m2"]
    return [c for c in cols if c in df.columns]

def load_dataframe(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
    return df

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
    if SPLIT_MODE == "time" and MONTH_COL in df.columns:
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
                print(f"Time split — train {sorted(train_m)}, val {sorted(val_m)}, test {sorted(test_m)}")
                return tr, va, te
    tv, te = _split_once(all_idx, labels, TEST_SIZE, RANDOM_SEED)
    val_rel = min(max(VAL_SIZE / max(1e-12, 1 - TEST_SIZE), 1e-6), 1 - 1e-6)
    tr, va  = _split_once(tv, labels, val_rel, RANDOM_SEED + 1)
    return tr, va, te

def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return {
        "acc":          float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_0":         float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_pos":       float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro":     float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

def count_params(model):
    return sum(p.numel() for p in model.parameters())

# ── LOAD DATA (once, shared) ───────────────────────────────────────────────
print("\nLoading data...")
df = load_dataframe(CSV_PATH)
static_cols = get_static_cols(df)
train_idx, val_idx, test_idx = split_train_val_test(df)
df_train = df.iloc[train_idx].copy().reset_index(drop=True)
df_val   = df.iloc[val_idx].copy().reset_index(drop=True)
df_test  = df.iloc[test_idx].copy().reset_index(drop=True)
print(f"Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}")


# ══════════════════════════════════════════════════════════════════════════
# PART 1 — DualRNN
# ══════════════════════════════════════════════════════════════════════════
def try_eval_list(x):
    if isinstance(x, (list, np.ndarray)): return list(x)
    try: return ast.literal_eval(str(x))
    except Exception: return []

def to_fixed_len(arr, L):
    arr = [float(v) for v in list(arr)]
    return np.array((arr[:L] if len(arr) >= L else arr + [0.0] * (L - len(arr))), dtype=np.float32)

class UAMSeqDataset(Dataset):
    def __init__(self, df, sc, fixed_len, scaler):
        self.tc = np.stack([to_fixed_len(try_eval_list(x), fixed_len) for x in df[SEQ_COL_TC]])
        self.dm = np.stack([to_fixed_len(try_eval_list(x), fixed_len) for x in df[SEQ_COL_DM]])
        raw = (df[sc].apply(pd.to_numeric, errors="coerce")
               .replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32))
        self.static = scaler.transform(raw).astype(np.float32)
        self.labels = df[BINARY_LABEL_COL].astype(int).values
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        return (torch.tensor(self.tc[idx]).unsqueeze(-1),
                torch.tensor(self.dm[idx]).unsqueeze(-1),
                torch.tensor(self.static[idx]),
                torch.tensor(self.labels[idx]).long())

class DualRNNClassifier(nn.Module):
    def __init__(self, rnn_type, hidden_size, num_layers, bidirectional,
                 dropout, static_dim, mlp_hidden, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type == "lstm" else nn.GRU
        kw  = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                   dropout=dropout if num_layers > 1 else 0.0)
        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)
        rnn_out = hidden_size * (2 if bidirectional else 1)
        self.mlp = nn.Sequential(
            nn.Linear(rnn_out * 2 + static_dim, mlp_hidden),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )
    def forward(self, tc, dm, st):
        emb_tc = self.rnn_tc(tc)[0][:, -1, :]
        emb_dm = self.rnn_dm(dm)[0][:, -1, :]
        return self.mlp(torch.cat([emb_tc, emb_dm, st], dim=1))

print("\n--- Loading DualRNN ---")
dual_ckpt = torch.load(CKPT_DUAL, map_location=DEVICE, weights_only=False)
dual_params  = dual_ckpt["params"]
dual_sc      = dual_ckpt["static_cols"]
L_dual       = dual_params["fixed_len"]

dual_scaler = StandardScaler().fit(
    df_train[dual_sc].apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan).fillna(0.0).values)

ds_test_dual  = UAMSeqDataset(df_test, dual_sc, L_dual, dual_scaler)
test_loader_dual = DataLoader(ds_test_dual, batch_size=dual_params["batch_size"], shuffle=False)

dual_model = DualRNNClassifier(
    rnn_type=dual_params["rnn_type"], hidden_size=dual_params["hidden_size"],
    num_layers=dual_params["num_layers"], bidirectional=dual_params["bidirectional"],
    dropout=dual_params["dropout"], static_dim=ds_test_dual.static.shape[1],
    mlp_hidden=dual_params["mlp_hidden"],
).to(DEVICE)
dual_model.load_state_dict(dual_ckpt["model_state_dict"])
dual_model.eval()
print(f"DualRNN params: {count_params(dual_model):,}")
print(f"DualRNN config: {dual_params}")


# ══════════════════════════════════════════════════════════════════════════
# PART 2 — AGG-DGRU
# ══════════════════════════════════════════════════════════════════════════
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer("weight", weight); self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()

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
    def __init__(self, d_model, nhead, dim_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model); self.attn = LocalSpatialAttention(d_model, nhead, dropout)
        self.spatial_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model))
        self.drop2 = nn.Dropout(dropout)
    def forward(self, x, ni):
        s = self.attn(self.norm1(x), ni)
        x = x + self.drop1(self.spatial_gate(torch.cat([x, s], -1)) * s)
        return x + self.drop2(self.ffn(self.norm2(x)))

class AdaptiveGraphGatedDualGRUClassifier(nn.Module):
    def __init__(self, num_nodes, static_dim, rnn_type="gru", hidden_size=64, num_layers=1,
                 bidirectional=False, d_model=64, nhead=4, num_spatial_layers=2,
                 dim_feedforward=128, dropout=0.1, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type.lower() == "lstm" else nn.GRU
        self.rnn_out_dim = hidden_size * (2 if bidirectional else 1)
        self.rnn_tc = RNN(1, hidden_size, num_layers=num_layers, batch_first=True,
                          bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        self.rnn_dm = RNN(1, hidden_size, num_layers=num_layers, batch_first=True,
                          bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        self.pool_tc = TemporalAttentionPooling(self.rnn_out_dim)
        self.pool_dm = TemporalAttentionPooling(self.rnn_out_dim)
        self.static_encoder = nn.Sequential(nn.LayerNorm(static_dim),
            nn.Linear(static_dim, self.rnn_out_dim), nn.GELU(), nn.Dropout(dropout))
        self.cross_modal_gate = nn.Sequential(nn.Linear(self.rnn_out_dim * 3, self.rnn_out_dim), nn.Sigmoid())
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

# Build panel tensors for AGG-DGRU
def build_panel(csv_path):
    df = load_dataframe(csv_path)
    tr_idx, va_idx, te_idx = split_train_val_test(df)
    sc = get_static_cols(df)
    lon_col = resolve_lon_col(df)

    static_raw = df[sc].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)
    static_scaler = StandardScaler().fit(static_raw[tr_idx])
    static_scaled = static_scaler.transform(static_raw).astype(np.float32)

    tc_raw = np.stack([to_fixed_len(try_eval_list(x), MAX_FIXED_LEN) for x in df[SEQ_COL_TC]])
    dm_raw = np.stack([to_fixed_len(try_eval_list(x), MAX_FIXED_LEN) for x in df[SEQ_COL_DM]])
    tc_sc = StandardScaler().fit(tc_raw[tr_idx].reshape(-1, 1))
    dm_sc = StandardScaler().fit(dm_raw[tr_idx].reshape(-1, 1))
    tc = tc_sc.transform(tc_raw.reshape(-1, 1)).reshape(tc_raw.shape).astype(np.float32)
    dm = dm_sc.transform(dm_raw.reshape(-1, 1)).reshape(dm_raw.shape).astype(np.float32)

    grid_info = df[[GRID_COL, LAT_COL, lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
    grid_ids  = grid_info[GRID_COL].tolist()
    months    = sorted(df[MONTH_COL].unique().tolist())
    gmap = {g: i for i, g in enumerate(grid_ids)}
    mmap = {m: i for i, m in enumerate(months)}

    M, N, T, D = len(months), len(grid_ids), MAX_FIXED_LEN, static_scaled.shape[1]
    X_dyn    = np.zeros((M, N, T, 2), dtype=np.float32)
    X_static = np.zeros((M, N, D),    dtype=np.float32)
    y        = np.full((M, N), -1,    dtype=np.int64)
    tr_set, va_set, te_set = set(tr_idx.tolist()), set(va_idx.tolist()), set(te_idx.tolist())
    train_mask = np.zeros((M, N), dtype=bool)
    val_mask   = np.zeros((M, N), dtype=bool)
    test_mask  = np.zeros((M, N), dtype=bool)

    for row_i, row in df.iterrows():
        m, n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        X_dyn[m, n, :, 0] = tc[row_i]; X_dyn[m, n, :, 1] = dm[row_i]
        X_static[m, n]    = static_scaled[row_i]
        y[m, n]           = int(row[BINARY_LABEL_COL])
        if row_i in tr_set:  train_mask[m, n] = True
        elif row_i in va_set: val_mask[m, n]  = True
        elif row_i in te_set: test_mask[m, n] = True

    coords = grid_info[[LAT_COL, lon_col]].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    k_eff  = min(K_NEIGHBORS + 1, N)
    from sklearn.neighbors import NearestNeighbors as KNN
    nbrs = KNN(n_neighbors=k_eff).fit(coords)
    _, neigh = nbrs.kneighbors(coords)
    A = np.zeros((N, N), dtype=np.float32)
    for i, ns in enumerate(neigh):
        for j in ns[1:]: A[i, j] = A[j, i] = 1.0
    max_deg = max((A[i] > 0).sum() + 1 for i in range(N))
    ni = np.full((N, max_deg), -1, dtype=np.int64)
    for i in range(N):
        nb = [i] + [j for j in np.where(A[i] > 0)[0].tolist() if j != i]
        ni[i, :len(nb)] = nb

    return {
        "X_dyn": torch.tensor(X_dyn, device=DEVICE),
        "X_static": torch.tensor(X_static, device=DEVICE),
        "y": torch.tensor(y, device=DEVICE),
        "train_mask": torch.tensor(train_mask, device=DEVICE),
        "val_mask":   torch.tensor(val_mask,   device=DEVICE),
        "test_mask":  torch.tensor(test_mask,  device=DEVICE),
        "neighbor_index": torch.tensor(ni, device=DEVICE),
        "static_dim": D,
        "num_nodes": N,
    }

print("\n--- Building panel tensors for AGG-DGRU ---")
panel = build_panel(CSV_PATH)

print("\n--- Loading AGG-DGRU ---")
agg_ckpt   = torch.load(CKPT_AGG, map_location=DEVICE, weights_only=False)
agg_params = agg_ckpt["params"]
T_eff      = int(agg_params["fixed_len"])
agg_threshold = float(agg_ckpt.get("best_threshold", 0.5))

agg_model = AdaptiveGraphGatedDualGRUClassifier(
    num_nodes=panel["num_nodes"], static_dim=panel["static_dim"],
    rnn_type=agg_params["rnn_type"], hidden_size=agg_params["hidden_size"],
    num_layers=agg_params["num_layers"], bidirectional=agg_params["bidirectional"],
    d_model=agg_params["d_model"], nhead=agg_params["nhead"],
    num_spatial_layers=agg_params["num_spatial_layers"],
    dim_feedforward=agg_params["dim_feedforward"], dropout=agg_params["dropout"],
).to(DEVICE)
agg_model.load_state_dict(agg_ckpt["model_state_dict"])
agg_model.eval()
print(f"AGG-DGRU params: {count_params(agg_model):,}")
print(f"AGG-DGRU config: {agg_params}")

X_dyn_eff = panel["X_dyn"][:, :, :T_eff, :]


# ══════════════════════════════════════════════════════════════════════════
# PART 3 — PROFILING
# ══════════════════════════════════════════════════════════════════════════
def gpu_time_and_mem(fn, repeats=REPEATS):
    """Returns (mean_ms, peak_mem_mb). fn() must be a callable."""
    if DEVICE == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        fn()  # warmup
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end   = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats): fn()
        end.record()
        torch.cuda.synchronize()
        ms      = start.elapsed_time(end) / repeats
        mem_mb  = torch.cuda.max_memory_allocated() / 1024 ** 2
    else:
        fn()
        t0 = time.perf_counter()
        for _ in range(repeats): fn()
        ms = (time.perf_counter() - t0) * 1000 / repeats
        mem_mb = float("nan")
    return ms, mem_mb

# --- DualRNN inference ---
print("\n--- Profiling DualRNN ---")

@torch.no_grad()
def dual_infer():
    preds, gts = [], []
    for tc, dm, st, y in test_loader_dual:
        tc, dm, st = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)
        preds.append(dual_model(tc, dm, st).argmax(1).cpu())
        gts.append(y)
    return torch.cat(preds).numpy(), torch.cat(gts).numpy()

dual_ms, dual_mem = gpu_time_and_mem(lambda: dual_infer())
dual_preds, dual_gt = dual_infer()
dual_metrics = compute_metrics(dual_gt, dual_preds)
print(f"DualRNN  | time={dual_ms:.2f}ms | mem={dual_mem:.1f}MB | {dual_metrics}")

# --- AGG-DGRU inference ---
print("\n--- Profiling AGG-DGRU ---")

@torch.no_grad()
def agg_infer():
    logits = agg_model(X_dyn_eff, panel["X_static"], panel["neighbor_index"])
    prob   = torch.softmax(logits, -1)[..., 1]
    mask   = panel["test_mask"]
    return (prob[mask].cpu().numpy() >= agg_threshold).astype(int), \
            panel["y"][mask].cpu().numpy()

agg_ms, agg_mem = gpu_time_and_mem(lambda: agg_infer())
agg_preds, agg_gt = agg_infer()
agg_metrics = compute_metrics(agg_gt, agg_preds)
print(f"AGG-DGRU | time={agg_ms:.2f}ms | mem={agg_mem:.1f}MB | {agg_metrics}")


# ══════════════════════════════════════════════════════════════════════════
# PART 4 — SUMMARY TABLE + PLOTS
# ══════════════════════════════════════════════════════════════════════════
results = {
    "DualRNN (baseline)": {
        "params":       count_params(dual_model),
        "infer_ms":     round(dual_ms, 2),
        "peak_mem_mb":  round(dual_mem, 1),
        **dual_metrics,
    },
    "AGG-DGRU (proposed)": {
        "params":       count_params(agg_model),
        "infer_ms":     round(agg_ms, 2),
        "peak_mem_mb":  round(agg_mem, 1),
        **agg_metrics,
    },
}

cmp_df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
cmp_df["params"] = cmp_df["params"].astype(int)
print("\n" + "=" * 70)
print("COMPARISON TABLE")
print("=" * 70)
print(cmp_df.to_string(index=False))

csv_path = f"{SAVE_DIR}/model_comparison_v2.csv"
cmp_df.to_csv(csv_path, index=False)
print(f"\nSaved to: {csv_path}")

# Confusion matrices
print("\nDualRNN test confusion matrix:")
print(confusion_matrix(dual_gt, dual_preds, labels=[0, 1]))
print("\nDualRNN classification report:")
print(classification_report(dual_gt, dual_preds, digits=4, zero_division=0))

print("\nAGG-DGRU test confusion matrix:")
print(confusion_matrix(agg_gt, agg_preds, labels=[0, 1]))
print("\nAGG-DGRU classification report:")
print(classification_report(agg_gt, agg_preds, digits=4, zero_division=0))

# ── PLOTS ──────────────────────────────────────────────────────────────────
models   = ["DualRNN\n(baseline)", "AGG-DGRU\n(proposed)"]
colors   = ["#4C72B0", "#E07B54"]
BLUE, RED = "#4C72B0", "#E07B54"

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("DualRNN vs AGG-DGRU: Model Comparison", fontsize=14, fontweight="bold")

def bar(ax, vals, title, ylabel, fmt=".4f", highlight_high=True):
    bars = ax.bar(models, vals, color=colors, width=0.45, edgecolor="white", linewidth=1.2)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.01,
                f"{v:{fmt}}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

# Row 0: accuracy metrics
bar(axes[0, 0], [dual_metrics["f1_macro"],     agg_metrics["f1_macro"]],     "Test Macro-F1",        "F1 Macro")
bar(axes[0, 1], [dual_metrics["f1_0"],         agg_metrics["f1_0"]],         "Test F1 (Class 0)",    "F1 Score")
bar(axes[0, 2], [dual_metrics["balanced_acc"], agg_metrics["balanced_acc"]], "Test Balanced Acc",    "Balanced Accuracy")

# Row 1: efficiency metrics
bar(axes[1, 0], [count_params(dual_model) / 1e3, count_params(agg_model) / 1e3],
    "Parameter Count", "# Params (K)", fmt=".1f")
bar(axes[1, 1], [dual_ms, agg_ms],
    f"Inference Time ({REPEATS} runs avg)", "Time (ms)", fmt=".2f")
bar(axes[1, 2], [dual_mem, agg_mem],
    "Peak GPU Memory", "Memory (MB)", fmt=".1f")

plt.tight_layout()
fig_path = f"{SAVE_DIR}/model_comparison_full_v2.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nComparison plot saved to: {fig_path}")

# ── Radar chart ────────────────────────────────────────────────────────────
from matplotlib.patches import FancyArrowPatch

cats   = ["Macro-F1", "F1 (cls 0)", "F1 (cls 1)", "Balanced\nAcc", "Accuracy"]
d_vals = [dual_metrics["f1_macro"], dual_metrics["f1_0"],  dual_metrics["f1_pos"],
          dual_metrics["balanced_acc"], dual_metrics["acc"]]
a_vals = [agg_metrics["f1_macro"],  agg_metrics["f1_0"],   agg_metrics["f1_pos"],
          agg_metrics["balanced_acc"], agg_metrics["acc"]]

N_cats = len(cats)
angles = np.linspace(0, 2 * np.pi, N_cats, endpoint=False).tolist() + [0]
d_vals_r = d_vals + [d_vals[0]]
a_vals_r = a_vals + [a_vals[0]]

fig2, ax2 = plt.subplots(1, 1, figsize=(6, 6), subplot_kw=dict(polar=True))
ax2.plot(angles, d_vals_r, "o-", color=BLUE,  lw=2,   label="DualRNN (baseline)")
ax2.fill(angles, d_vals_r, alpha=0.15, color=BLUE)
ax2.plot(angles, a_vals_r, "s-", color=RED,   lw=2,   label="AGG-DGRU (proposed)")
ax2.fill(angles, a_vals_r, alpha=0.15, color=RED)
ax2.set_xticks(angles[:-1]); ax2.set_xticklabels(cats, fontsize=9)
ax2.set_ylim(0.5, 1.05); ax2.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
ax2.set_title("Performance Radar", fontsize=12, fontweight="bold", pad=15)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
radar_path = f"{SAVE_DIR}/model_comparison_radar_v2.png"
fig2.savefig(radar_path, dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"Radar chart saved to: {radar_path}")

print("\nDone.")
