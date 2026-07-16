"""
Local memory analysis script for STTransformer Binary Classification.
- Loads local CSV, builds panel tensors, instantiates model
- Skips training (CPU environment, no GPU)
- Runs memory analysis and saves figures
"""
import os, ast, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix,
)

# ---- CONFIG ----
CSV_PATH  = "/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv"
SAVE_DIR  = "/home/b5by/zhirong.b5by/work/willey revise/STTransformer-Binary-output"
DEVICE    = "cpu"
RANDOM_SEED = 42
LABEL_MAP = {0: 0, 1: 1, 2: 1}
SPLIT_MODE = "time"
TEST_SIZE  = 0.2
VAL_SIZE   = 0.2
SELECTION_METRIC = "f1_macro"
FIXED_LEN  = 48
K_NEIGHBORS = 8
USE_GRID_ID_AS_FEATURE = False
LAT_COL  = "Latitude"
LON_COL_CANDIDATES = ["Longtitude", "Longitude"]
GRID_COL = "Grid ID"
MONTH_COL = "month"
LABEL_COL = "label"
SEQ_COL_TC = "Traffic Congestion"
SEQ_COL_DM = "Demand"
BINARY_LABEL_COL = "_binary_label"

os.makedirs(SAVE_DIR, exist_ok=True)

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def parse_list_like(value):
    if isinstance(value, (list, np.ndarray)):
        return list(value)
    try:
        return ast.literal_eval(str(value))
    except Exception:
        return []

def to_fixed_len(values, length=FIXED_LEN):
    values = [float(x) for x in parse_list_like(values)]
    if len(values) >= length:
        values = values[:length]
    else:
        values = values + [0.0] * (length - len(values))
    return np.asarray(values, dtype=np.float32)

def resolve_lon_col(df):
    for col in LON_COL_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError("Longitude column not found")

def load_dataframe(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    lon_col = resolve_lon_col(df)
    df = df.copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
    dup = df.duplicated([GRID_COL, MONTH_COL]).sum()
    if dup > 0:
        print(f"Warning: {dup} duplicate Grid ID-month rows, keeping first.")
        df = df.drop_duplicates([GRID_COL, MONTH_COL], keep="first").reset_index(drop=True)
    return df

def get_static_cols(df):
    lon_col = resolve_lon_col(df)
    candidates = [LAT_COL, lon_col, "Area Type", "Dist_km", "Avg_House_Price",
                  "month_sin", "month_cos", "Avg_Temp", "Avg_Wind_km_h",
                  "Avg_Humidity_%", "Avg_Visibility_km", "Avg_Cloud_%", "Avg_Shortwave_W_m2"]
    return [c for c in candidates if c in df.columns]

def _split_once(indices, labels, test_size, seed):
    indices = np.asarray(indices); labels = np.asarray(labels).astype(int)
    local_labels = labels[indices]
    counts = np.bincount(local_labels, minlength=2)
    stratify = local_labels if (len(np.unique(local_labels))==2 and np.all(counts>=2)) else None
    return train_test_split(indices, test_size=test_size, random_state=seed, shuffle=True, stratify=stratify)

def split_train_val_test(df, labels):
    labels = np.asarray(labels).astype(int)
    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_months = len(months)
    n_test = max(1, int(np.ceil(n_months * TEST_SIZE)))
    n_val  = max(1, int(np.ceil(n_months * VAL_SIZE)))
    test_months  = set(months[-n_test:])
    val_months   = set(months[-(n_test+n_val):-n_test])
    train_months = set(months[:-(n_test+n_val)])
    train_idx = df.index[df[MONTH_COL].isin(train_months)].to_numpy()
    val_idx   = df.index[df[MONTH_COL].isin(val_months)].to_numpy()
    test_idx  = df.index[df[MONTH_COL].isin(test_months)].to_numpy()
    print(f"Time split -> train {sorted(train_months)}, val {sorted(val_months)}, test {sorted(test_months)}")
    return train_idx, val_idx, test_idx

def build_adjacency(grid_info, lon_col, k):
    N = len(grid_info)
    A = np.zeros((N, N), dtype=np.float32)
    coords = grid_info[[LAT_COL, lon_col]].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    k_eff = min(k+1, N)
    nbrs = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(coords)
    _, neigh = nbrs.kneighbors(coords)
    for i, neighbors in enumerate(neigh):
        for j in neighbors[1:]:
            if i != int(j):
                A[i, int(j)] = 1.0; A[int(j), i] = 1.0
    return A

def normalize_adj(A):
    A = A.astype(np.float32)
    A_tilde = A + np.eye(A.shape[0], dtype=np.float32)
    d = A_tilde.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    return (inv_sqrt[:, None] * A_tilde * inv_sqrt[None, :]).astype(np.float32)

def build_neighbor_index(A):
    N = A.shape[0]
    neighbor_lists = []
    for i in range(N):
        ns = np.where(A[i]>0)[0].astype(int).tolist()
        ns = [j for j in ns if j!=i]
        neighbor_lists.append([i]+ns)
    max_deg = max(len(x) for x in neighbor_lists)
    idx = np.full((N, max_deg), -1, dtype=np.int64)
    for i, ns in enumerate(neighbor_lists):
        idx[i, :len(ns)] = ns
    return torch.tensor(idx, dtype=torch.long, device=DEVICE)

# ---- Model definition ----
class LocalSpatialAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.2):
        super().__init__()
        self.nhead = nhead; self.head_dim = d_model // nhead
        self.scale  = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(self, x, neighbor_index):
        B, N, D = x.shape; K = neighbor_index.shape[1]
        q = self.q_proj(x).view(B, N, self.nhead, self.head_dim)
        k = self.k_proj(x).view(B, N, self.nhead, self.head_dim)
        v = self.v_proj(x).view(B, N, self.nhead, self.head_dim)
        valid = neighbor_index >= 0
        safe  = neighbor_index.clamp(min=0)
        k_n   = k[:, safe, :, :]; v_n = v[:, safe, :, :]
        scores = (q.unsqueeze(2) * k_n).sum(-1) * self.scale
        scores = scores.masked_fill(~valid.view(1, N, K, 1), -1e9)
        attn = torch.softmax(scores, dim=2); attn = self.dropout(attn)
        out  = (attn.unsqueeze(-1) * v_n).sum(2).reshape(B, N, D)
        return self.out_proj(out)

class LocalSpatialTransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = LocalSpatialAttention(d_model, nhead, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model))
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, neighbor_index):
        x = x + self.drop1(self.attn(self.norm1(x), neighbor_index))
        return x + self.drop2(self.ffn(self.norm2(x)))

class STTransformerBinaryClassifier(nn.Module):
    def __init__(self, num_nodes, dynamic_channels, static_dim, max_len=48,
                 d_model=64, nhead=4, num_temporal_layers=1, num_spatial_layers=2,
                 dim_feedforward=128, dropout=0.2, num_classes=2):
        super().__init__()
        self.num_nodes = num_nodes; self.max_len = max_len; self.d_model = d_model
        self.dynamic_proj = nn.Linear(dynamic_channels, d_model)
        self.static_proj  = nn.Linear(static_dim, d_model)
        self.time_embedding = nn.Parameter(torch.randn(1, 1, max_len, d_model) * 0.02)
        self.node_embedding = nn.Parameter(torch.randn(1, num_nodes, 1, d_model) * 0.02)
        self.input_norm = nn.LayerNorm(d_model)
        temporal_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True,
            norm_first=True, activation="gelu")
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=num_temporal_layers)
        self.spatial_blocks   = nn.ModuleList([
            LocalSpatialTransformerBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x_dyn, x_static, neighbor_index):
        B, N, T, C = x_dyn.shape
        dyn_emb    = self.dynamic_proj(x_dyn)
        static_emb = self.static_proj(x_static).unsqueeze(2)
        x = dyn_emb + static_emb + self.time_embedding[:, :, :T, :] + self.node_embedding[:, :N, :, :]
        x = self.input_norm(x).reshape(B*N, T, self.d_model)
        x = self.temporal_encoder(x)
        node_repr = x.mean(dim=1).reshape(B, N, self.d_model)
        for block in self.spatial_blocks:
            node_repr = block(node_repr, neighbor_index)
        return self.classifier(node_repr)

# ================================================================
# MAIN
# ================================================================
set_seed(RANDOM_SEED)

print("Loading data …")
df = load_dataframe(CSV_PATH)
labels = df[BINARY_LABEL_COL].values.astype(int)
train_idx, val_idx, test_idx = split_train_val_test(df, labels)

static_cols = get_static_cols(df)
print("Static cols:", static_cols)
static_raw = (df[static_cols].apply(pd.to_numeric, errors="coerce")
              .replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32))
scaler      = StandardScaler().fit(static_raw[train_idx])
static_sc   = scaler.transform(static_raw).astype(np.float32)

print("Parsing sequence columns …")
tc = np.stack([to_fixed_len(x) for x in df[SEQ_COL_TC]], axis=0)
dm = np.stack([to_fixed_len(x) for x in df[SEQ_COL_DM]], axis=0)
tc = StandardScaler().fit(tc[train_idx].reshape(-1,1)).transform(tc.reshape(-1,1)).reshape(tc.shape).astype(np.float32)
dm = StandardScaler().fit(dm[train_idx].reshape(-1,1)).transform(dm.reshape(-1,1)).reshape(dm.shape).astype(np.float32)

lon_col   = resolve_lon_col(df)
grid_info = (df[[GRID_COL, LAT_COL, lon_col]].drop_duplicates(GRID_COL)
             .sort_values(GRID_COL).reset_index(drop=True))
grid_ids  = grid_info[GRID_COL].tolist()
months    = sorted(df[MONTH_COL].unique().tolist())
grid_to_idx  = {gid: i for i, gid in enumerate(grid_ids)}
month_to_idx = {m: i for i, m in enumerate(months)}

M = len(months); N = len(grid_ids); D = static_sc.shape[1]; T = FIXED_LEN

X_dyn    = np.zeros((M, N, T, 2), dtype=np.float32)
X_static = np.zeros((M, N, D),    dtype=np.float32)
y_np     = np.full((M, N), -1,    dtype=np.int64)
train_m  = np.zeros((M, N), dtype=bool)
val_m    = np.zeros((M, N), dtype=bool)
test_m   = np.zeros((M, N), dtype=bool)
valid_m  = np.zeros((M, N), dtype=bool)

train_set = set(train_idx.tolist()); val_set = set(val_idx.tolist()); test_set = set(test_idx.tolist())

print(f"Building panel tensors: {M} months x {N} grids …")
for row_i, row in df.iterrows():
    mi = month_to_idx[row[MONTH_COL]]; ni = grid_to_idx[row[GRID_COL]]
    X_dyn[mi, ni, :, 0] = tc[row_i]; X_dyn[mi, ni, :, 1] = dm[row_i]
    X_static[mi, ni]    = static_sc[row_i]
    y_np[mi, ni]        = int(row[BINARY_LABEL_COL])
    valid_m[mi, ni]     = True
    if   row_i in train_set: train_m[mi, ni] = True
    elif row_i in val_set:   val_m[mi, ni]   = True
    elif row_i in test_set:  test_m[mi, ni]  = True

print("Building adjacency graph …")
A      = build_adjacency(grid_info, lon_col, K_NEIGHBORS)
A_norm = normalize_adj(A)

X_dyn     = torch.tensor(X_dyn,     dtype=torch.float32)
X_static  = torch.tensor(X_static,  dtype=torch.float32)
y_t       = torch.tensor(y_np,      dtype=torch.long)
A_norm_t  = torch.tensor(A_norm,    dtype=torch.float32)
train_mask = torch.tensor(train_m,  dtype=torch.bool)
val_mask   = torch.tensor(val_m,    dtype=torch.bool)
test_mask  = torch.tensor(test_m,   dtype=torch.bool)
valid_mask = torch.tensor(valid_m,  dtype=torch.bool)
neighbor_index = build_neighbor_index(A)

print("X_dyn:", tuple(X_dyn.shape))
print("X_static:", tuple(X_static.shape))
print("A_norm:", tuple(A_norm_t.shape))
print("Neighbor index:", tuple(neighbor_index.shape))

print("\nInstantiating model …")
model = STTransformerBinaryClassifier(
    num_nodes=N, dynamic_channels=2, static_dim=D,
    max_len=FIXED_LEN, d_model=64, nhead=4,
    num_temporal_layers=1, num_spatial_layers=2,
    dim_feedforward=128, dropout=0.2,
)
model.eval()

# ================================================================
# MEMORY ANALYSIS
# ================================================================
def get_tensor_mb(t):
    return t.element_size() * t.nelement() / (1024**2)

tensor_info = {
    "X_dyn [M,N,T,2]":      X_dyn,
    "X_static [M,N,D]":     X_static,
    "y [M,N]":               y_t,
    "A_norm [N,N]":          A_norm_t,
    "neighbor_index [N,K]":  neighbor_index,
    "train_mask":            train_mask.float(),
    "val_mask":              val_mask.float(),
    "test_mask":             test_mask.float(),
}

print("\n" + "="*62)
print("TENSOR MEMORY")
print("="*62)
total_tensor_mb = 0
tensor_names, tensor_mbs = [], []
for name, t in tensor_info.items():
    mb = get_tensor_mb(t)
    total_tensor_mb += mb
    tensor_names.append(name); tensor_mbs.append(mb)
    print(f"  {name:<35} {str(tuple(t.shape)):<25} {mb:>8.3f} MB")
print(f"\n  Total tensor memory: {total_tensor_mb:.2f} MB")

print("\n" + "="*62)
print("MODEL PARAMETERS")
print("="*62)
total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
model_size_mb    = sum(p.element_size() * p.numel() for p in model.parameters()) / (1024**2)
print(f"  Total parameters:     {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print(f"  Model size (fp32):    {model_size_mb:.4f} MB")

module_params = {}
for name, mod in model.named_modules():
    if len(list(mod.children())) == 0:
        n = sum(p.numel() for p in mod.parameters())
        if n > 0:
            module_params[name] = n

print("\n  Per-leaf-module parameter count:")
for name, n in sorted(module_params.items(), key=lambda x: -x[1]):
    print(f"    {name:<50} {n:>10,}")

print("\n" + "="*62)
print("GPU MEMORY")
print("="*62)
if torch.cuda.is_available():
    allocated     = torch.cuda.memory_allocated()     / (1024**2)
    reserved      = torch.cuda.memory_reserved()      / (1024**2)
    max_allocated = torch.cuda.max_memory_allocated()  / (1024**2)
    print(f"  Currently allocated:  {allocated:.2f} MB")
    print(f"  Currently reserved:   {reserved:.2f} MB")
    print(f"  Peak allocated:       {max_allocated:.2f} MB")
else:
    print("  Running on CPU (no GPU available on this server).")
    import sys
    # Estimate CPU memory
    import tracemalloc
    tracemalloc.start()
    _ = model(X_dyn, X_static, neighbor_index)
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"  CPU peak for one forward pass: {peak/(1024**2):.2f} MB  (tracemalloc)")

# ================================================================
# VISUALIZATION
# ================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Memory & Model Analysis — STTransformer Binary", fontsize=14, fontweight="bold")

# (1) Tensor memory
ax1 = axes[0]
short_names = [n.split("[")[0].strip() for n in tensor_names]
colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(short_names)))
bars = ax1.barh(short_names, tensor_mbs, color=colors)
for bar, mb in zip(bars, tensor_mbs):
    ax1.text(bar.get_width()*1.01, bar.get_y()+bar.get_height()/2,
             f"{mb:.2f} MB", va="center", fontsize=8)
ax1.set_xlabel("Memory (MB)")
ax1.set_title("Tensor Memory Breakdown")
ax1.set_xlim(0, max(tensor_mbs)*1.35)

# (2) Module parameters
ax2 = axes[1]
sorted_mods  = sorted(module_params.items(), key=lambda x: -x[1])[:12]
mod_labels   = [n.split(".")[-1] for n, _ in sorted_mods]
mod_counts   = [v for _, v in sorted_mods]
colors2 = plt.cm.Oranges(np.linspace(0.4, 0.9, len(mod_labels)))
bars2 = ax2.barh(range(len(mod_labels)), mod_counts, color=colors2)
ax2.set_yticks(range(len(mod_labels)))
ax2.set_yticklabels(mod_labels, fontsize=8)
for bar, n in zip(bars2, mod_counts):
    ax2.text(bar.get_width()*1.01, bar.get_y()+bar.get_height()/2,
             f"{n:,}", va="center", fontsize=7)
ax2.set_xlabel("Parameter Count")
ax2.set_title("Top Leaf Modules by Parameter Count")
ax2.set_xlim(0, max(mod_counts)*1.4)

# (3) Summary table
ax3 = axes[2]
ax3.axis("off")
rows = [
    ["Total Parameters",      f"{total_params:,}"],
    ["Trainable Parameters",  f"{trainable_params:,}"],
    ["Model Size (fp32)",      f"{model_size_mb:.4f} MB"],
    ["Total Tensor Memory",   f"{total_tensor_mb:.2f} MB"],
    ["X_dyn Shape (M,N,T,C)", str(tuple(X_dyn.shape))],
    ["X_static Shape",        str(tuple(X_static.shape))],
    ["Num Grids (N)",         f"{N:,}"],
    ["Num Months (M)",        f"{M}"],
    ["Seq Length (T)",        f"{T}"],
    ["d_model",               "64"],
    ["KNN Neighbors (K)",     f"{K_NEIGHBORS}"],
    ["Avg node degree",       f"{(neighbor_index>=0).float().sum(1).mean().item():.2f}"],
    ["Device",                DEVICE],
]
tbl = ax3.table(cellText=rows, colLabels=["Metric", "Value"],
                loc="center", cellLoc="left")
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1.1, 1.55)
ax3.set_title("Summary Statistics")

plt.tight_layout()
out_path = str(Path(SAVE_DIR) / "memory_analysis.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nFigure saved: {out_path}")
