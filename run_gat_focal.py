# Optional: mount Google Drive when running in Google Colab.
try:
    from google.colab import drive
    drive.mount("/content/drive")
except Exception as exc:
    print("Google Drive mount skipped:", exc)


# Install PyTorch Geometric if it is not available.
import sys
import subprocess

try:
    import torch_geometric
    print("torch_geometric is already installed:", torch_geometric.__version__)
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch-geometric"])
    import torch_geometric
    print("torch_geometric installed:", torch_geometric.__version__)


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

from torch_geometric.data import Data
from torch_geometric.nn import GATConv
# Fallback for running notebook code as a plain server script.
try:
    display
except NameError:
    def display(obj):
        print(obj)



# ---------------- CONFIG ----------------
CSV_PATH = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_gat_focal'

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


def build_gat_raw_features(df: pd.DataFrame, fixed_len: int = FIXED_LEN):
    """Build row-level features for GAT."""
    static_cols = get_static_cols(df)

    static = (
        df[static_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .values
        .astype(np.float32)
    )

    tc = np.stack([to_fixed_len(x, fixed_len) for x in df[SEQ_COL_TC]], axis=0)
    dm = np.stack([to_fixed_len(x, fixed_len) for x in df[SEQ_COL_DM]], axis=0)

    tc_stats = np.stack(
        [tc.mean(axis=1), tc.std(axis=1), tc.max(axis=1), tc.sum(axis=1)],
        axis=1,
    )
    dm_stats = np.stack(
        [dm.mean(axis=1), dm.std(axis=1), dm.max(axis=1), dm.sum(axis=1)],
        axis=1,
    )

    x_raw = np.concatenate([static, tc, dm, tc_stats, dm_stats], axis=1).astype(np.float32)

    feature_names = (
        static_cols
        + [f"tc_t{i}" for i in range(fixed_len)]
        + [f"dm_t{i}" for i in range(fixed_len)]
        + ["tc_mean", "tc_std", "tc_max", "tc_sum"]
        + ["dm_mean", "dm_std", "dm_max", "dm_sum"]
    )
    return x_raw, feature_names


def build_spatiotemporal_edges(df: pd.DataFrame, k_neighbors: int = K_NEIGHBORS):
    """Build a giant graph: spatial KNN edges within each month + temporal edges for the same grid."""
    lon_col = resolve_lon_col(df)
    edge_set = set()

    # Spatial edges inside each month.
    for _, part in df.groupby(MONTH_COL, sort=False):
        if len(part) <= 1:
            continue
        coords = part[[LAT_COL, lon_col]].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
        node_ids = part.index.to_numpy()
        k_eff = min(k_neighbors + 1, len(part))
        nbrs = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
        nbrs.fit(coords)
        _, neigh = nbrs.kneighbors(coords)

        for local_i, neighbors in enumerate(neigh):
            u = int(node_ids[local_i])
            for local_j in neighbors[1:]:
                v = int(node_ids[local_j])
                if u != v:
                    edge_set.add((u, v))
                    edge_set.add((v, u))

    # Temporal edges across adjacent months for the same grid.
    sorted_df = df.sort_values([GRID_COL, MONTH_COL])
    for _, part in sorted_df.groupby(GRID_COL, sort=False):
        ids = part.index.to_list()
        for u, v in zip(ids[:-1], ids[1:]):
            if u != v:
                edge_set.add((int(u), int(v)))
                edge_set.add((int(v), int(u)))

    if len(edge_set) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    edge_index = torch.tensor(sorted(edge_set), dtype=torch.long).t().contiguous()
    return edge_index


def build_pyg_data(csv_path: str):
    df = load_dataframe(csv_path)
    labels = df[BINARY_LABEL_COL].values.astype(int)

    train_idx, val_idx, test_idx = split_train_val_test(
        df,
        labels,
        split_mode=SPLIT_MODE,
    )

    x_raw, feature_names = build_gat_raw_features(df, FIXED_LEN)

    # Fit scaler only on training rows to reduce validation leakage.
    scaler = StandardScaler()
    scaler.fit(x_raw[train_idx])
    x_scaled = scaler.transform(x_raw).astype(np.float32)

    edge_index = build_spatiotemporal_edges(df, K_NEIGHBORS)

    y = torch.tensor(labels, dtype=torch.long)
    x = torch.tensor(x_scaled, dtype=torch.float32)

    train_mask = torch.zeros(len(df), dtype=torch.bool)
    val_mask = torch.zeros(len(df), dtype=torch.bool)
    test_mask = torch.zeros(len(df), dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    def filter_edge_index(edge_index, node_mask):
        if edge_index.numel() == 0:
            return edge_index
        edge_keep = node_mask[edge_index[0]] & node_mask[edge_index[1]]
        return edge_index[:, edge_keep]

    # Training uses only train-train edges to reduce feature leakage from validation/test nodes.
    train_edge_index = filter_edge_index(edge_index, train_mask)
    # Validation uses train+validation nodes, but not held-out test nodes.
    val_node_mask = train_mask | val_mask
    val_edge_index = filter_edge_index(edge_index, val_node_mask)

    data = Data(
        x=x,
        edge_index=edge_index,
        train_edge_index=train_edge_index,
        val_edge_index=val_edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )

    meta = {
        "df": df,
        "scaler": scaler,
        "feature_names": feature_names,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }
    return data, meta


data, meta = build_pyg_data(CSV_PATH)
data = data.to(DEVICE)

print(data)
print("Feature dim:", data.x.shape[1])
print("Edges:", data.edge_index.shape[1])
print("Train-only edges:", data.train_edge_index.shape[1])
print("Train+val edges:", data.val_edge_index.shape[1])
print("Train samples:", int(data.train_mask.sum()))
print("Val samples:", int(data.val_mask.sum()))
print("Test samples:", int(data.test_mask.sum()))
print("Label counts:", torch.bincount(data.y.cpu(), minlength=2).tolist())


class GATBinaryClassifier(nn.Module):
    """GAT for binary node classification on the spatio-temporal grid graph."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()
        assert num_layers >= 2, "num_layers must be at least 2."

        self.dropout = dropout
        self.convs = nn.ModuleList()

        self.convs.append(
            GATConv(
                in_channels,
                hidden_channels,
                heads=heads,
                concat=True,
                dropout=dropout,
                add_self_loops=True,
            )
        )

        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(
                    hidden_channels * heads,
                    hidden_channels,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    add_self_loops=True,
                )
            )

        self.out_conv = GATConv(
            hidden_channels * heads,
            num_classes,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )

    def forward(self, data, edge_index=None):
        x = data.x
        if edge_index is None:
            edge_index = data.edge_index
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)
            x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        logits = self.out_conv(x, edge_index)
        return logits


model = GATBinaryClassifier(
    in_channels=data.x.shape[1],
    hidden_channels=64,
    heads=4,
    num_layers=2,
    dropout=0.3,
).to(DEVICE)

print(model)


@torch.no_grad()
def evaluate(model, data, mask, edge_index=None):
    model.eval()
    logits = model(data, edge_index=edge_index)
    pred = logits[mask].argmax(dim=1).detach().cpu().numpy()
    true = data.y[mask].detach().cpu().numpy()
    metrics = compute_metrics(true, pred)
    return metrics, true, pred


def train_gat(model, data):
    train_labels = data.y[data.train_mask].detach().cpu().numpy()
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

    best_path = Path(SAVE_DIR) / "best_gat_focal.pt"

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(data, edge_index=data.train_edge_index)
        loss = criterion(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        train_metrics, _, _ = evaluate(model, data, data.train_mask, edge_index=data.train_edge_index)
        val_metrics, _, _ = evaluate(model, data, data.val_mask, edge_index=data.val_edge_index)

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
                        "in_channels": data.x.shape[1],
                        "hidden_channels": 64,
                        "heads": 4,
                        "num_layers": 2,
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
                    "feature_names": meta["feature_names"],
                    "best_epoch": best_epoch,
                    "best_val_score": best_val_score,
                    "best_val_f1_macro": val_metrics["f1_macro"],
                    "best_val_f1_pos": val_metrics["f1_pos"],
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
    hist_df.to_csv(Path(SAVE_DIR) / "gat_training_history.csv", index=False)
    return hist_df, best_path


history_df, best_model_path = train_gat(model, data)
print("Best model saved to:", best_model_path)

print(history_df.tail().to_string())

# Save training curves
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("GAT Focal Training Curves", fontweight="bold")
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
fig.savefig(Path(SAVE_DIR) / "gat_focal_training_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Training curves saved.")

# Load best checkpoint
checkpoint = torch.load(best_model_path, map_location=DEVICE, weights_only=False)
best_model = GATBinaryClassifier(
    in_channels=checkpoint["config"]["in_channels"],
    hidden_channels=checkpoint["config"]["hidden_channels"],
    heads=checkpoint["config"]["heads"],
    num_layers=checkpoint["config"]["num_layers"],
    dropout=checkpoint["config"]["dropout"],
).to(DEVICE)
best_model.load_state_dict(checkpoint["model_state_dict"])

# Threshold=0.5 evaluation
val_metrics, y_val, pred_val = evaluate(best_model, data, data.val_mask, edge_index=data.val_edge_index)
test_metrics, y_true, y_pred = evaluate(best_model, data, data.test_mask, edge_index=data.edge_index)
print("\nBest epoch:", checkpoint["best_epoch"])
print("Val  metrics (th=0.5):", val_metrics)
print("Test metrics (th=0.5):", test_metrics)

# Threshold tuning on val set
@torch.no_grad()
def tune_threshold_gat(model, mask, edge_index):
    model.eval()
    logits = model(data, edge_index=edge_index)
    prob = torch.softmax(logits, -1)[:, 1][mask].cpu().numpy()
    yt   = data.y[mask].cpu().numpy()
    best_th, best_sc = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(yt, (prob >= th).astype(int), average="macro", zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc, prob, yt

best_th, best_val_f1, p_val, y_val_np = tune_threshold_gat(best_model, data.val_mask, data.val_edge_index)
print(f"\nTuned threshold: {best_th:.3f}  val f1_macro={best_val_f1:.4f}")

with torch.no_grad():
    best_model.eval()
    logits_all = best_model(data, edge_index=data.edge_index)
    prob_test = torch.softmax(logits_all, -1)[:, 1][data.test_mask].cpu().numpy()
    y_test_np = data.y[data.test_mask].cpu().numpy()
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

