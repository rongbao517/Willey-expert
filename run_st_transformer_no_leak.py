import ast
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


CSV_PATH = "/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv"
SAVE_DIR = "/home/b5by/zhirong.b5by/work/willey revise/saved_models_st_no_leak"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42

LABEL_MAP = {0: 0, 1: 1, 2: 1}
TEST_SIZE = 0.2
VAL_SIZE = 0.2

FIXED_LEN = 48
K_NEIGHBORS = 8

NUM_EPOCHS = 300
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 40
SELECTION_METRIC = "f1_macro"

LAT_COL = "Latitude"
LON_COL_CANDIDATES = ["Longtitude", "Longitude"]
GRID_COL = "Grid ID"
MONTH_COL = "month"
LABEL_COL = "label"
SEQ_COL_TC = "Traffic Congestion"
SEQ_COL_DM = "Demand"
BINARY_LABEL_COL = "_binary_label"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_list_like(value):
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    try:
        return ast.literal_eval(str(value))
    except Exception:
        return []


def to_fixed_len(values, length: int = FIXED_LEN):
    values = [float(x) for x in list(parse_list_like(values))]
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
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    lon_col = resolve_lon_col(df)
    required_cols = [
        LAT_COL,
        lon_col,
        GRID_COL,
        MONTH_COL,
        LABEL_COL,
        SEQ_COL_TC,
        SEQ_COL_DM,
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy()
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)

    duplicate_count = df.duplicated([GRID_COL, MONTH_COL]).sum()
    if duplicate_count > 0:
        print(
            f"Warning: found {duplicate_count} duplicated Grid ID-month rows. "
            "Keeping the first one.",
            flush=True,
        )
        df = df.drop_duplicates([GRID_COL, MONTH_COL], keep="first")

    return df.reset_index(drop=True)


def get_static_cols(df: pd.DataFrame):
    lon_col = resolve_lon_col(df)
    candidate_cols = [
        LAT_COL,
        lon_col,
        "Area Type",
        "Dist_km",
        "Avg_House_Price",
        "month_sin",
        "month_cos",
        "Avg_Temp",
        "Avg_Wind_km_h",
        "Avg_Humidity_%",
        "Avg_Visibility_km",
        "Avg_Cloud_%",
        "Avg_Shortwave_W_m2",
    ]
    return [c for c in candidate_cols if c in df.columns]


def split_grids_stratified(df: pd.DataFrame):
    grid_labels = df.groupby(GRID_COL)[BINARY_LABEL_COL].agg(lambda x: int(np.bincount(x, minlength=2).argmax()))
    grid_ids = grid_labels.index.to_numpy()
    labels = grid_labels.to_numpy()

    train_val_grids, test_grids, y_train_val, _ = train_test_split(
        grid_ids,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        shuffle=True,
        stratify=labels,
    )
    val_relative = VAL_SIZE / (1.0 - TEST_SIZE)
    train_grids, val_grids = train_test_split(
        train_val_grids,
        test_size=val_relative,
        random_state=RANDOM_SEED + 1,
        shuffle=True,
        stratify=y_train_val,
    )
    return set(train_grids), set(val_grids), set(test_grids)


def build_adjacency_from_grid_info(grid_info: pd.DataFrame, lon_col: str, k_neighbors: int):
    n_nodes = len(grid_info)
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    if n_nodes <= 1:
        return adjacency

    coords = (
        grid_info[[LAT_COL, lon_col]]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .values
    )
    k_eff = min(k_neighbors + 1, n_nodes)
    nbrs = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nbrs.fit(coords)
    _, neigh = nbrs.kneighbors(coords)

    for i, neighbors in enumerate(neigh):
        for j in neighbors[1:]:
            if i != int(j):
                adjacency[i, int(j)] = 1.0
                adjacency[int(j), i] = 1.0
    return adjacency


def build_neighbor_index_from_adjacency(adjacency: np.ndarray, device):
    n_nodes = adjacency.shape[0]
    neighbor_lists = []
    for i in range(n_nodes):
        neighbors = np.where(adjacency[i] > 0)[0].astype(int).tolist()
        neighbors = [j for j in neighbors if j != i]
        neighbors = [i] + neighbors
        neighbor_lists.append(neighbors)

    max_degree = max(len(x) for x in neighbor_lists)
    neighbor_index = np.full((n_nodes, max_degree), fill_value=-1, dtype=np.int64)
    for i, neighbors in enumerate(neighbor_lists):
        neighbor_index[i, : len(neighbors)] = neighbors
    return torch.tensor(neighbor_index, dtype=torch.long, device=device)


def fit_scalers(df_train: pd.DataFrame, static_cols):
    static_raw = (
        df_train[static_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .values
        .astype(np.float32)
    )
    static_scaler = StandardScaler().fit(static_raw)

    tc = np.stack([to_fixed_len(x, FIXED_LEN) for x in df_train[SEQ_COL_TC]], axis=0)
    dm = np.stack([to_fixed_len(x, FIXED_LEN) for x in df_train[SEQ_COL_DM]], axis=0)
    tc_scaler = StandardScaler().fit(tc.reshape(-1, 1))
    dm_scaler = StandardScaler().fit(dm.reshape(-1, 1))
    return static_scaler, tc_scaler, dm_scaler


def build_split_panel(df_split, static_cols, static_scaler, tc_scaler, dm_scaler, lon_col, device):
    grid_info = (
        df_split[[GRID_COL, LAT_COL, lon_col]]
        .drop_duplicates(GRID_COL)
        .sort_values(GRID_COL)
        .reset_index(drop=True)
    )
    grid_ids = grid_info[GRID_COL].tolist()
    months = sorted(df_split[MONTH_COL].unique().tolist())
    grid_to_idx = {gid: i for i, gid in enumerate(grid_ids)}
    month_to_idx = {m: i for i, m in enumerate(months)}

    m_count = len(months)
    n_count = len(grid_ids)
    d_static = len(static_cols)

    x_dyn = np.zeros((m_count, n_count, FIXED_LEN, 2), dtype=np.float32)
    x_static = np.zeros((m_count, n_count, d_static), dtype=np.float32)
    y = np.full((m_count, n_count), fill_value=-1, dtype=np.int64)
    mask = np.zeros((m_count, n_count), dtype=bool)

    static_raw = (
        df_split[static_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .values
        .astype(np.float32)
    )
    static_scaled = static_scaler.transform(static_raw).astype(np.float32)

    tc_raw = np.stack([to_fixed_len(x, FIXED_LEN) for x in df_split[SEQ_COL_TC]], axis=0)
    dm_raw = np.stack([to_fixed_len(x, FIXED_LEN) for x in df_split[SEQ_COL_DM]], axis=0)
    tc = tc_scaler.transform(tc_raw.reshape(-1, 1)).reshape(tc_raw.shape).astype(np.float32)
    dm = dm_scaler.transform(dm_raw.reshape(-1, 1)).reshape(dm_raw.shape).astype(np.float32)

    for local_i, (_, row) in enumerate(df_split.iterrows()):
        m_idx = month_to_idx[row[MONTH_COL]]
        n_idx = grid_to_idx[row[GRID_COL]]
        x_dyn[m_idx, n_idx, :, 0] = tc[local_i]
        x_dyn[m_idx, n_idx, :, 1] = dm[local_i]
        x_static[m_idx, n_idx, :] = static_scaled[local_i]
        y[m_idx, n_idx] = int(row[BINARY_LABEL_COL])
        mask[m_idx, n_idx] = True

    adjacency = build_adjacency_from_grid_info(grid_info, lon_col, K_NEIGHBORS)
    neighbor_index = build_neighbor_index_from_adjacency(adjacency, device)
    return {
        "X_dyn": torch.tensor(x_dyn, dtype=torch.float32, device=device),
        "X_static": torch.tensor(x_static, dtype=torch.float32, device=device),
        "y": torch.tensor(y, dtype=torch.long, device=device),
        "mask": torch.tensor(mask, dtype=torch.bool, device=device),
        "neighbor_index": neighbor_index,
        "grid_ids": grid_ids,
        "months": months,
        "adjacency": adjacency,
    }


class LocalSpatialAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.2):
        super().__init__()
        assert d_model % nhead == 0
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
        bsz, n_nodes, dim = x.shape
        k_count = neighbor_index.shape[1]
        q = self.q_proj(x).view(bsz, n_nodes, self.nhead, self.head_dim)
        k = self.k_proj(x).view(bsz, n_nodes, self.nhead, self.head_dim)
        v = self.v_proj(x).view(bsz, n_nodes, self.nhead, self.head_dim)

        valid_mask = neighbor_index >= 0
        safe_neighbor_index = neighbor_index.clamp(min=0)
        k_neighbors = k[:, safe_neighbor_index, :, :]
        v_neighbors = v[:, safe_neighbor_index, :, :]

        scores = (q.unsqueeze(2) * k_neighbors).sum(dim=-1) * self.scale
        scores = scores.masked_fill(~valid_mask.view(1, n_nodes, k_count, 1), -1e9)
        attn = self.dropout(torch.softmax(scores, dim=2))
        out = (attn.unsqueeze(-1) * v_neighbors).sum(dim=2)
        return self.out_proj(out.reshape(bsz, n_nodes, dim))


class LocalSpatialTransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 128, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = LocalSpatialAttention(d_model, nhead, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, neighbor_index):
        x = x + self.dropout1(self.attn(self.norm1(x), neighbor_index))
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x


class STTransformerNoLeakBinaryClassifier(nn.Module):
    """ST-Transformer without node ID embeddings, so it can generalize to unseen grids."""

    def __init__(
        self,
        dynamic_channels: int,
        static_dim: int,
        max_len: int = 48,
        d_model: int = 64,
        nhead: int = 4,
        num_temporal_layers: int = 1,
        num_spatial_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        num_classes: int = 2,
    ):
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.dynamic_proj = nn.Linear(dynamic_channels, d_model)
        self.static_proj = nn.Linear(static_dim, d_model)
        self.time_embedding = nn.Parameter(torch.randn(1, 1, max_len, d_model) * 0.02)
        self.input_norm = nn.LayerNorm(d_model)

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=num_temporal_layers)
        self.spatial_blocks = nn.ModuleList(
            [
                LocalSpatialTransformerBlock(d_model, nhead, dim_feedforward, dropout)
                for _ in range(num_spatial_layers)
            ]
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x_dyn, x_static, neighbor_index):
        bsz, n_nodes, steps, _ = x_dyn.shape
        if steps > self.max_len:
            raise ValueError(f"Input sequence length {steps} exceeds max_len={self.max_len}.")

        dyn_emb = self.dynamic_proj(x_dyn)
        static_emb = self.static_proj(x_static).unsqueeze(2)
        x = dyn_emb + static_emb
        x = x + self.time_embedding[:, :, :steps, :]
        x = self.input_norm(x)

        x = x.reshape(bsz * n_nodes, steps, self.d_model)
        x = self.temporal_encoder(x)
        node_repr = x.mean(dim=1).reshape(bsz, n_nodes, self.d_model)

        for block in self.spatial_blocks:
            node_repr = block(node_repr, neighbor_index)
        return self.classifier(node_repr)


def compute_metrics(y_true, y_pred):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1_0": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_pos": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def make_class_weights(labels_np):
    counts = np.bincount(np.asarray(labels_np).astype(int), minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


@torch.no_grad()
def evaluate_panel(model, panel):
    model.eval()
    logits = model(panel["X_dyn"], panel["X_static"], panel["neighbor_index"])
    pred = logits[panel["mask"]].argmax(dim=1).detach().cpu().numpy()
    true = panel["y"][panel["mask"]].detach().cpu().numpy()
    return compute_metrics(true, pred), true, pred


def train_model(model, train_panel, val_panel):
    train_labels = train_panel["y"][train_panel["mask"]].detach().cpu().numpy()
    criterion = nn.CrossEntropyLoss(weight=make_class_weights(train_labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_score = -1.0
    best_epoch = -1
    best_state = None
    no_improve = 0
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(train_panel["X_dyn"], train_panel["X_static"], train_panel["neighbor_index"])
        loss = criterion(logits[train_panel["mask"]], train_panel["y"][train_panel["mask"]])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        train_metrics, _, _ = evaluate_panel(model, train_panel)
        val_metrics, _, _ = evaluate_panel(model, val_panel)
        row = {
            "epoch": epoch,
            "train_loss": float(loss.item()),
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        score = val_metrics[SELECTION_METRIC]

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | loss={loss.item():.4f} "
                f"| train_macro_f1={train_metrics['f1_macro']:.4f} "
                f"| val_macro_f1={val_metrics['f1_macro']:.4f} "
                f"| val_acc={val_metrics['acc']:.4f}",
                flush=True,
            )

        if no_improve >= PATIENCE:
            print(
                f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}, "
                f"best val {SELECTION_METRIC}: {best_score:.4f}",
                flush=True,
            )
            break

    return pd.DataFrame(history), best_state, best_epoch, best_score


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    set_seed(RANDOM_SEED)
    print("Device:", DEVICE, flush=True)
    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0), flush=True)
    print("Save dir:", SAVE_DIR, flush=True)

    df = load_dataframe(CSV_PATH)
    lon_col = resolve_lon_col(df)
    static_cols = get_static_cols(df)

    grid_label_nunique = df.groupby(GRID_COL)[BINARY_LABEL_COL].nunique()
    print(
        "Leakage diagnostic: constant binary-label grids:",
        int((grid_label_nunique == 1).sum()),
        "/",
        len(grid_label_nunique),
        flush=True,
    )

    train_grids, val_grids, test_grids = split_grids_stratified(df)
    print(
        "Grid split sizes -> train:",
        len(train_grids),
        "val:",
        len(val_grids),
        "test:",
        len(test_grids),
        flush=True,
    )
    print(
        "Grid overlap train/val/test:",
        len(train_grids & val_grids),
        len(train_grids & test_grids),
        len(val_grids & test_grids),
        flush=True,
    )

    df_train = df[df[GRID_COL].isin(train_grids)].copy().reset_index(drop=True)
    df_val = df[df[GRID_COL].isin(val_grids)].copy().reset_index(drop=True)
    df_test = df[df[GRID_COL].isin(test_grids)].copy().reset_index(drop=True)
    print(
        "Row split sizes -> train:",
        len(df_train),
        "val:",
        len(df_val),
        "test:",
        len(df_test),
        flush=True,
    )
    print(
        "Label counts train/val/test:",
        np.bincount(df_train[BINARY_LABEL_COL], minlength=2).tolist(),
        np.bincount(df_val[BINARY_LABEL_COL], minlength=2).tolist(),
        np.bincount(df_test[BINARY_LABEL_COL], minlength=2).tolist(),
        flush=True,
    )

    static_scaler, tc_scaler, dm_scaler = fit_scalers(df_train, static_cols)
    train_panel = build_split_panel(df_train, static_cols, static_scaler, tc_scaler, dm_scaler, lon_col, DEVICE)
    val_panel = build_split_panel(df_val, static_cols, static_scaler, tc_scaler, dm_scaler, lon_col, DEVICE)
    test_panel = build_split_panel(df_test, static_cols, static_scaler, tc_scaler, dm_scaler, lon_col, DEVICE)

    for name, panel in [("train", train_panel), ("val", val_panel), ("test", test_panel)]:
        print(
            f"{name} panel X_dyn={tuple(panel['X_dyn'].shape)} "
            f"X_static={tuple(panel['X_static'].shape)} "
            f"neighbor_index={tuple(panel['neighbor_index'].shape)}",
            flush=True,
        )

    model = STTransformerNoLeakBinaryClassifier(
        dynamic_channels=2,
        static_dim=len(static_cols),
        max_len=FIXED_LEN,
        d_model=64,
        nhead=4,
        num_temporal_layers=1,
        num_spatial_layers=2,
        dim_feedforward=128,
        dropout=0.2,
    ).to(DEVICE)
    print(model, flush=True)

    history_df, best_state, best_epoch, best_val_score = train_model(model, train_panel, val_panel)
    history_path = Path(SAVE_DIR) / "st_transformer_no_leak_training_history.csv"
    history_df.to_csv(history_path, index=False)

    model.load_state_dict(best_state)
    val_metrics, y_val, pred_val = evaluate_panel(model, val_panel)
    test_metrics, y_test, pred_test = evaluate_panel(model, test_panel)

    ckpt_path = Path(SAVE_DIR) / "best_st_transformer_no_leak_grid_split.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_score": best_val_score,
            "config": {
                "split_mode": "grid_stratified_inductive",
                "removed_node_embedding": True,
                "train_val_test_subgraphs_are_disjoint": True,
                "fixed_len": FIXED_LEN,
                "k_neighbors": K_NEIGHBORS,
                "d_model": 64,
                "nhead": 4,
                "num_temporal_layers": 1,
                "num_spatial_layers": 2,
                "dim_feedforward": 128,
                "dropout": 0.2,
                "static_cols": static_cols,
            },
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
        ckpt_path,
    )

    print("Best epoch:", best_epoch, flush=True)
    print("Best validation score:", best_val_score, flush=True)
    print("Validation metrics:", val_metrics, flush=True)
    print("Test metrics:", test_metrics, flush=True)
    print("Test confusion matrix:", flush=True)
    print(confusion_matrix(y_test, pred_test, labels=[0, 1]), flush=True)
    print("\nTest classification report:", flush=True)
    print(classification_report(y_test, pred_test, digits=4, zero_division=0), flush=True)
    print("Checkpoint saved to:", ckpt_path, flush=True)
    print("History saved to:", history_path, flush=True)


if __name__ == "__main__":
    main()
