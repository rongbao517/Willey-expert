# Optional: mount Google Drive when running in Google Colab.
try:
    from google.colab import drive
    drive.mount("/content/drive")
except Exception as exc:
    print("Google Drive mount skipped:", exc)


# Core imports
import os
import ast
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
# Fallback for running notebook code as a plain server script.
try:
    display
except NameError:
    def display(obj):
        print(obj)



# ---------------- CONFIG ----------------
CSV_PATH = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_stgcn_focal'

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42

# The original labels are mapped to binary labels.
# Keep this consistent across all notebooks.
LABEL_MAP = {0: 0, 1: 1, 2: 1}

# More rigorous default for spatio-temporal data.
# Options: "time" (recommended), "grid", "random".
# - time: earlier months train, middle months validation, later months test.
# - grid: disjoint Grid ID split.
# - random: stratified row-level split; fastest but easiest to overestimate.
SPLIT_MODE = "time"
TEST_SIZE = 0.2
VAL_SIZE = 0.2
SELECTION_METRIC = "f1_macro"  # best checkpoint is selected by validation macro-F1

FIXED_LEN = 48
K_NEIGHBORS = 8
USE_GRID_ID_AS_FEATURE = False  # avoid direct Grid ID memorization

NUM_EPOCHS = 300
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 50
FOCAL_GAMMA = 2.0
WARMUP_EPOCHS = 20

# Column names
LAT_COL = "Latitude"
LON_COL_CANDIDATES = ["Longtitude", "Longitude"]  # Keep compatibility with the typo in the current CSV.
GRID_COL = "Grid ID"
MONTH_COL = "month"
LABEL_COL = "label"

SEQ_COL_TC = "Traffic Congestion"
SEQ_COL_DM = "Demand"
BINARY_LABEL_COL = "_binary_label"

os.makedirs(SAVE_DIR, exist_ok=True)
print("Device:", DEVICE)
print("Save dir:", SAVE_DIR)
print("Split mode:", SPLIT_MODE)
print("Selection metric:", SELECTION_METRIC)


def set_seed(seed: int = 42):
    """Make the experiment more reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_list_like(value):
    """Parse a Python-list-like string from the CSV."""
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    try:
        return ast.literal_eval(str(value))
    except Exception:
        return []


def to_fixed_len(values, length: int = FIXED_LEN):
    """Pad or truncate a sequence to a fixed length."""
    values = list(parse_list_like(values))
    values = [float(x) for x in values]
    if len(values) >= length:
        values = values[:length]
    else:
        values = values + [0.0] * (length - len(values))
    return np.asarray(values, dtype=np.float32)


def resolve_lon_col(df: pd.DataFrame) -> str:
    for col in LON_COL_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(f"Cannot find longitude column. Tried: {LON_COL_CANDIDATES}")


def load_dataframe(csv_path: str) -> pd.DataFrame:
    """Load CSV, clean column names, and construct binary labels."""
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    lon_col = resolve_lon_col(df)

    required_cols = [
        LAT_COL, lon_col, GRID_COL, MONTH_COL, LABEL_COL,
        SEQ_COL_TC, SEQ_COL_DM,
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)

    # Keep one sample per Grid ID and month if duplicates exist.
    duplicate_count = df.duplicated([GRID_COL, MONTH_COL]).sum()
    if duplicate_count > 0:
        print(f"Warning: found {duplicate_count} duplicated Grid ID-month rows. Keeping the first one.")
        df = df.drop_duplicates([GRID_COL, MONTH_COL], keep="first").reset_index(drop=True)

    return df


def get_static_cols(df: pd.DataFrame):
    lon_col = resolve_lon_col(df)
    candidate_cols = [
        LAT_COL, lon_col, "Area Type", "Dist_km",
        "Avg_House_Price", "month_sin", "month_cos", "Avg_Temp",
        "Avg_Wind_km_h", "Avg_Humidity_%", "Avg_Visibility_km",
        "Avg_Cloud_%", "Avg_Shortwave_W_m2",
    ]
    if USE_GRID_ID_AS_FEATURE:
        candidate_cols.insert(2, GRID_COL)
    static_cols = [c for c in candidate_cols if c in df.columns]
    missing = [c for c in candidate_cols if c not in df.columns]
    if missing:
        print("Static columns not found and skipped:", missing)
    if not USE_GRID_ID_AS_FEATURE and GRID_COL in df.columns:
        print("Grid ID is used for graph construction/splitting, but excluded from model features.")
    return static_cols


def _split_once(indices, labels, test_size, seed):
    """Split once, using stratification when it is feasible."""
    indices = np.asarray(indices)
    labels = np.asarray(labels).astype(int)
    local_labels = labels[indices]
    counts = np.bincount(local_labels, minlength=2)
    stratify = local_labels if (len(np.unique(local_labels)) == 2 and np.all(counts >= 2)) else None
    try:
        left, right = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            shuffle=True,
            stratify=stratify,
        )
    except ValueError as exc:
        print(f"Warning: stratified split failed ({exc}); falling back to unstratified split.")
        left, right = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            shuffle=True,
            stratify=None,
        )
    return np.asarray(left), np.asarray(right)


def split_train_val_test(df: pd.DataFrame, labels, split_mode: str = SPLIT_MODE):
    """
    Return row indices for train/validation/test.

    TEST_SIZE and VAL_SIZE are fractions of the full dataset.
    For SPLIT_MODE='time', the split is chronological by month.
    For SPLIT_MODE='grid', Grid IDs are disjoint across splits.
    For SPLIT_MODE='random', rows are randomly split with stratification when possible.
    """
    labels = np.asarray(labels).astype(int)
    all_idx = np.arange(len(labels))
    mode = str(split_mode).lower()

    if mode == "time" and MONTH_COL in df.columns:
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
                print(f"Time split -> train months={sorted(train_months)}, val months={sorted(val_months)}, test months={sorted(test_months)}")
                return train_idx, val_idx, test_idx
        print("Warning: time split is not feasible; falling back to random split.")

    if mode == "grid" and GRID_COL in df.columns:
        grid_ids = np.asarray(sorted(df[GRID_COL].dropna().unique().tolist()))
        if len(grid_ids) >= 3:
            rng = np.random.default_rng(RANDOM_SEED)
            grid_ids = grid_ids.copy()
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
                    print(f"Grid split -> train grids={len(train_grids)}, val grids={len(val_grids)}, test grids={len(test_grids)}")
                    return train_idx, val_idx, test_idx
        print("Warning: grid split is not feasible; falling back to random split.")

    train_val_idx, test_idx = _split_once(all_idx, labels, test_size=TEST_SIZE, seed=RANDOM_SEED)
    val_relative = VAL_SIZE / max(1e-12, (1.0 - TEST_SIZE))
    val_relative = min(max(val_relative, 1e-6), 1.0 - 1e-6)
    train_idx, val_idx = _split_once(train_val_idx, labels, test_size=val_relative, seed=RANDOM_SEED + 1)
    print(f"Random split -> train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    return train_idx, val_idx, test_idx


def make_class_weights(labels):
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if len(y_true) == 0:
        return {
            "acc": np.nan,
            "balanced_acc": np.nan,
            "f1_0": np.nan,
            "f1_pos": np.nan,
            "f1_macro": np.nan,
        }
    return {
        "acc": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1_0": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_pos": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


set_seed(RANDOM_SEED)


def build_panel_tensors(csv_path: str):
    """
    Build graph-snapshot tensors for spatio-temporal models.

    Output shapes:
    - X_dyn:    [M, N, T, 2]    where M=number of months, N=number of grids
    - X_static: [M, N, D]
    - y:        [M, N]
    - masks:    [M, N]
    """
    df = load_dataframe(csv_path)
    labels = df[BINARY_LABEL_COL].values.astype(int)

    train_idx, val_idx, test_idx = split_train_val_test(
        df,
        labels,
        split_mode=SPLIT_MODE,
    )

    static_cols = get_static_cols(df)
    static_raw = (
        df[static_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .values
        .astype(np.float32)
    )

    # Fit static scaler only on training rows.
    scaler = StandardScaler()
    scaler.fit(static_raw[train_idx])
    static_scaled = scaler.transform(static_raw).astype(np.float32)

    tc = np.stack([to_fixed_len(x, FIXED_LEN) for x in df[SEQ_COL_TC]], axis=0)
    dm = np.stack([to_fixed_len(x, FIXED_LEN) for x in df[SEQ_COL_DM]], axis=0)

    # Fit dynamic scalers only on training rows as well.
    tc_scaler = StandardScaler().fit(tc[train_idx].reshape(-1, 1))
    dm_scaler = StandardScaler().fit(dm[train_idx].reshape(-1, 1))
    tc = tc_scaler.transform(tc.reshape(-1, 1)).reshape(tc.shape).astype(np.float32)
    dm = dm_scaler.transform(dm.reshape(-1, 1)).reshape(dm.shape).astype(np.float32)

    lon_col = resolve_lon_col(df)

    grid_info = (
        df[[GRID_COL, LAT_COL, lon_col]]
        .drop_duplicates(GRID_COL)
        .sort_values(GRID_COL)
        .reset_index(drop=True)
    )
    grid_ids = grid_info[GRID_COL].tolist()
    months = sorted(df[MONTH_COL].unique().tolist())

    grid_to_idx = {gid: i for i, gid in enumerate(grid_ids)}
    month_to_idx = {m: i for i, m in enumerate(months)}

    M = len(months)
    N = len(grid_ids)
    D = static_scaled.shape[1]
    T = FIXED_LEN

    X_dyn = np.zeros((M, N, T, 2), dtype=np.float32)
    X_static = np.zeros((M, N, D), dtype=np.float32)
    y = np.full((M, N), fill_value=-1, dtype=np.int64)

    valid_mask = np.zeros((M, N), dtype=bool)
    train_mask = np.zeros((M, N), dtype=bool)
    val_mask = np.zeros((M, N), dtype=bool)
    test_mask = np.zeros((M, N), dtype=bool)

    train_set = set(train_idx.tolist())
    val_set = set(val_idx.tolist())
    test_set = set(test_idx.tolist())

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
    A_norm = normalize_adjacency(A)

    meta = {
        "df": df,
        "grid_info": grid_info,
        "grid_ids": grid_ids,
        "months": months,
        "static_cols": static_cols,
        "scaler": scaler,
        "tc_scaler": tc_scaler,
        "dm_scaler": dm_scaler,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "A": A,
        "A_norm": A_norm,
    }

    return {
        "X_dyn": X_dyn,
        "X_static": X_static,
        "y": y,
        "valid_mask": valid_mask,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "meta": meta,
    }


def build_adjacency_from_grid_info(grid_info: pd.DataFrame, lon_col: str, k_neighbors: int):
    """Build spatial KNN adjacency among grid nodes."""
    N = len(grid_info)
    A = np.zeros((N, N), dtype=np.float32)

    if N <= 1:
        return A

    coords = (
        grid_info[[LAT_COL, lon_col]]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .values
    )
    k_eff = min(k_neighbors + 1, N)

    nbrs = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nbrs.fit(coords)
    _, neigh = nbrs.kneighbors(coords)

    for i, neighbors in enumerate(neigh):
        for j in neighbors[1:]:
            if i != int(j):
                A[i, int(j)] = 1.0
                A[int(j), i] = 1.0

    return A


def normalize_adjacency(A: np.ndarray):
    """Symmetric normalization: D^{-1/2}(A+I)D^{-1/2}."""
    A = A.astype(np.float32)
    A_tilde = A + np.eye(A.shape[0], dtype=np.float32)
    degree = A_tilde.sum(axis=1)
    inv_sqrt_degree = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    A_norm = inv_sqrt_degree[:, None] * A_tilde * inv_sqrt_degree[None, :]
    return A_norm.astype(np.float32)


panel = build_panel_tensors(CSV_PATH)

X_dyn = torch.tensor(panel["X_dyn"], dtype=torch.float32, device=DEVICE)
X_static = torch.tensor(panel["X_static"], dtype=torch.float32, device=DEVICE)
y = torch.tensor(panel["y"], dtype=torch.long, device=DEVICE)
train_mask = torch.tensor(panel["train_mask"], dtype=torch.bool, device=DEVICE)
val_mask = torch.tensor(panel["val_mask"], dtype=torch.bool, device=DEVICE)
test_mask = torch.tensor(panel["test_mask"], dtype=torch.bool, device=DEVICE)
valid_mask = torch.tensor(panel["valid_mask"], dtype=torch.bool, device=DEVICE)
A_norm = torch.tensor(panel["meta"]["A_norm"], dtype=torch.float32, device=DEVICE)

print("X_dyn:", tuple(X_dyn.shape), "  [months, grids, time_steps, channels]")
print("X_static:", tuple(X_static.shape))
print("y:", tuple(y.shape))
print("A_norm:", tuple(A_norm.shape))
print("Train labels:", int(train_mask.sum()))
print("Val labels:", int(val_mask.sum()))
print("Test labels:", int(test_mask.sum()))
print("Valid labels:", int(valid_mask.sum()))
print("Label counts:", np.bincount(panel["y"][panel["valid_mask"]].reshape(-1), minlength=2).tolist())


class GraphConv(nn.Module):
    """Simple dense graph convolution using a pre-normalized adjacency matrix."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)

    def forward(self, x, A_norm):
        # x: [B, N, T, C]
        # A_norm: [N, N]
        x = torch.einsum("ij,bjtc->bitc", A_norm, x)
        x = self.linear(x)
        return x


class TemporalConv(nn.Module):
    """Temporal convolution over the T dimension."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(1, kernel_size),
            padding=(0, padding),
        )

    def forward(self, x):
        # x: [B, N, T, C] -> [B, C, N, T]
        x = x.permute(0, 3, 1, 2)
        x = self.conv(x)
        # [B, C, N, T] -> [B, N, T, C]
        x = x.permute(0, 2, 3, 1)
        return x


class STGCNBlock(nn.Module):
    """Temporal convolution -> graph convolution -> temporal convolution."""

    def __init__(self, in_channels: int, hidden_channels: int, dropout: float = 0.3):
        super().__init__()
        self.tconv1 = TemporalConv(in_channels, hidden_channels)
        self.gconv = GraphConv(hidden_channels, hidden_channels)
        self.tconv2 = TemporalConv(hidden_channels, hidden_channels)
        self.norm = nn.LayerNorm(hidden_channels)
        self.dropout = nn.Dropout(dropout)
        self.res_proj = nn.Linear(in_channels, hidden_channels) if in_channels != hidden_channels else nn.Identity()

    def forward(self, x, A_norm):
        residual = self.res_proj(x)
        x = F.relu(self.tconv1(x))
        x = F.relu(self.gconv(x, A_norm))
        x = self.tconv2(x)
        x = self.norm(x + residual)
        x = F.relu(x)
        x = self.dropout(x)
        return x


class STGCNBinaryClassifier(nn.Module):
    """STGCN for node-level binary classification on monthly graph snapshots."""

    def __init__(
        self,
        dynamic_channels: int,
        static_dim: int,
        hidden_channels: int = 64,
        static_hidden: int = 32,
        num_blocks: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()

        blocks = []
        in_channels = dynamic_channels
        for _ in range(num_blocks):
            blocks.append(STGCNBlock(in_channels, hidden_channels, dropout))
            in_channels = hidden_channels
        self.blocks = nn.ModuleList(blocks)

        self.static_mlp = nn.Sequential(
            nn.Linear(static_dim, static_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels + static_hidden, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes),
        )

    def forward(self, x_dyn, x_static, A_norm):
        # x_dyn: [B, N, T, 2]
        # x_static: [B, N, D]
        x = x_dyn
        for block in self.blocks:
            x = block(x, A_norm)

        temporal_emb = x.mean(dim=2)  # [B, N, hidden]
        static_emb = self.static_mlp(x_static)
        node_emb = torch.cat([temporal_emb, static_emb], dim=-1)
        logits = self.classifier(node_emb)  # [B, N, 2]
        return logits


model = STGCNBinaryClassifier(
    dynamic_channels=X_dyn.shape[-1],
    static_dim=X_static.shape[-1],
    hidden_channels=64,
    static_hidden=32,
    num_blocks=2,
    dropout=0.3,
).to(DEVICE)

print(model)


@torch.no_grad()
def evaluate_mask(model, X_dyn, X_static, A_norm, y, mask):
    model.eval()
    logits = model(X_dyn, X_static, A_norm)
    pred = logits[mask].argmax(dim=1).detach().cpu().numpy()
    true = y[mask].detach().cpu().numpy()
    metrics = compute_metrics(true, pred)
    return metrics, true, pred


def train_stgcn(model):
    train_labels = y[train_mask].detach().cpu().numpy()
    class_weights = make_class_weights(train_labels).to(DEVICE)

    criterion = FocalLoss(weight=class_weights, gamma=FOCAL_GAMMA)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS, eta_min=LEARNING_RATE * 0.01)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[WARMUP_EPOCHS])

    best_val_score = -1.0
    best_epoch = -1
    no_improve = 0
    history = []

    best_path = Path(SAVE_DIR) / "best_stgcn_focal.pt"

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(X_dyn, X_static, A_norm)
        loss = criterion(logits[train_mask], y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        train_metrics, _, _ = evaluate_mask(model, X_dyn, X_static, A_norm, y, train_mask)
        val_metrics, _, _ = evaluate_mask(model, X_dyn, X_static, A_norm, y, val_mask)

        row = {
            "epoch": epoch,
            "train_loss": float(loss.item()),
            "train_acc": train_metrics["acc"],
            "train_balanced_acc": train_metrics["balanced_acc"],
            "train_f1_0": train_metrics["f1_0"],
            "train_f1_pos": train_metrics["f1_pos"],
            "train_f1_macro": train_metrics["f1_macro"],
            "val_acc": val_metrics["acc"],
            "val_balanced_acc": val_metrics["balanced_acc"],
            "val_f1_0": val_metrics["f1_0"],
            "val_f1_pos": val_metrics["f1_pos"],
            "val_f1_macro": val_metrics["f1_macro"],
        }
        history.append(row)

        val_score = val_metrics[SELECTION_METRIC]
        if val_score > best_val_score:
            best_val_score = val_score
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "dynamic_channels": int(X_dyn.shape[-1]),
                        "static_dim": int(X_static.shape[-1]),
                        "hidden_channels": 64,
                        "static_hidden": 32,
                        "num_blocks": 2,
                        "dropout": 0.3,
                        "fixed_len": FIXED_LEN,
                        "k_neighbors": K_NEIGHBORS,
                        "label_map": LABEL_MAP,
                        "split_mode": SPLIT_MODE,
                        "test_size": TEST_SIZE,
                        "val_size": VAL_SIZE,
                        "selection_metric": SELECTION_METRIC,
                        "use_grid_id_as_feature": USE_GRID_ID_AS_FEATURE,
                        "focal_gamma": FOCAL_GAMMA,
                    },
                    "best_epoch": best_epoch,
                    "best_val_score": best_val_score,
                    "best_val_f1_macro": val_metrics["f1_macro"],
                    "best_val_f1_pos": val_metrics["f1_pos"],
                    "static_cols": panel["meta"]["static_cols"],
                    "grid_ids": panel["meta"]["grid_ids"],
                    "months": panel["meta"]["months"],
                },
                best_path,
            )
        else:
            no_improve += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | loss={loss.item():.4f} "
                f"| lr={scheduler.get_last_lr()[0]:.2e} "
                f"| train_f1={train_metrics['f1_macro']:.4f} "
                f"| val_f1={val_metrics['f1_macro']:.4f} "
                f"| no_improve={no_improve}/{PATIENCE}"
            )

        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}, best val {SELECTION_METRIC}: {best_val_score:.4f}")
            break

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(Path(SAVE_DIR) / "stgcn_training_history.csv", index=False)
    return hist_df, best_path


history_df, best_model_path = train_stgcn(model)
print("Best model saved to:", best_model_path)

print(history_df.tail().to_string())

# Save training curves
matplotlib.use("Agg")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("STGCN Focal Training Curves", fontweight="bold")
axes[0].plot(history_df["epoch"], history_df["train_loss"], color="#E07B54", lw=1.5)
axes[0].set_title("Training Loss"); axes[0].set_xlabel("Epoch")
axes[1].plot(history_df["epoch"], history_df["train_f1_macro"], color="#4C72B0", lw=1.5, label="Train")
axes[1].plot(history_df["epoch"], history_df["val_f1_macro"], color="#E07B54", lw=1.5, ls="--", label="Val")
axes[1].set_title("Macro-F1"); axes[1].set_xlabel("Epoch"); axes[1].legend(fontsize=8)
axes[2].plot(history_df["epoch"], history_df.get("lr", [0]*len(history_df)), color="#55A868", lw=1.5)
axes[2].set_title("Learning Rate"); axes[2].set_xlabel("Epoch")
for ax in axes:
    ax.grid(True, alpha=0.3, ls="--"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(Path(SAVE_DIR) / "stgcn_focal_training_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Training curves saved.")

# Load best checkpoint
checkpoint = torch.load(best_model_path, map_location=DEVICE, weights_only=False)
best_model = STGCNBinaryClassifier(
    dynamic_channels=checkpoint["config"]["dynamic_channels"],
    static_dim=checkpoint["config"]["static_dim"],
    hidden_channels=checkpoint["config"]["hidden_channels"],
    static_hidden=checkpoint["config"]["static_hidden"],
    num_blocks=checkpoint["config"]["num_blocks"],
    dropout=checkpoint["config"]["dropout"],
).to(DEVICE)
best_model.load_state_dict(checkpoint["model_state_dict"])

# Threshold=0.5 evaluation
val_metrics, y_val, pred_val = evaluate_mask(best_model, X_dyn, X_static, A_norm, y, val_mask)
test_metrics, y_true, y_pred = evaluate_mask(best_model, X_dyn, X_static, A_norm, y, test_mask)
print("\nBest epoch:", checkpoint["best_epoch"])
print("Val  metrics (th=0.5):", val_metrics)
print("Test metrics (th=0.5):", test_metrics)

# Threshold tuning on val set
@torch.no_grad()
def tune_threshold(model, mask):
    model.eval()
    logits = model(X_dyn, X_static, A_norm)
    prob = torch.softmax(logits, -1)[..., 1][mask].cpu().numpy()
    yt   = y[mask].cpu().numpy()
    best_th, best_sc = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(yt, (prob >= th).astype(int), average="macro", zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc, prob, yt

best_th, best_val_f1, p_val, y_val_np = tune_threshold(best_model, val_mask)
print(f"\nTuned threshold: {best_th:.3f}  val f1_macro={best_val_f1:.4f}")

# Test with tuned threshold
with torch.no_grad():
    best_model.eval()
    logits_all = best_model(X_dyn, X_static, A_norm)
    prob_test = torch.softmax(logits_all, -1)[..., 1][test_mask].cpu().numpy()
    y_test_np = y[test_mask].cpu().numpy()
pred_tuned = (prob_test >= best_th).astype(int)
from sklearn.metrics import precision_score, recall_score
print(f"Test metrics (th={best_th:.3f}):")
print(f"  acc={accuracy_score(y_test_np, pred_tuned):.4f} "
      f"  balanced_acc={balanced_accuracy_score(y_test_np, pred_tuned):.4f} "
      f"  f1_macro={f1_score(y_test_np, pred_tuned, average='macro', zero_division=0):.4f}")
print(f"  precision_0={precision_score(y_test_np, pred_tuned, pos_label=0, zero_division=0):.4f} "
      f"  recall_0={recall_score(y_test_np, pred_tuned, pos_label=0, zero_division=0):.4f} "
      f"  f1_0={f1_score(y_test_np, pred_tuned, pos_label=0, zero_division=0):.4f}")
print("\nTest confusion matrix:")
print(confusion_matrix(y_test_np, pred_tuned, labels=[0, 1]))
print("\nTest classification report:")
print(classification_report(y_test_np, pred_tuned, digits=4, zero_division=0))

