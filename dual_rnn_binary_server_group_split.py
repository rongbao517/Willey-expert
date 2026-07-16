# -*- coding: utf-8 -*-
"""
DualRNN (LSTM/GRU) Binary Classification — Server version.
Optuna is disabled (sqlite3 unavailable in this Python build).
Uses default params + early stopping for full convergence.
"""

import os, ast, random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, classification_report, confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── CONFIG ─────────────────────────────────────────────────────────────────
CSV_PATH = "/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv"
SAVE_DIR = "/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn_group_split"

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42
MAX_EPOCHS  = 200
PATIENCE    = 35
SELECTION_METRIC = "f1_macro"
SPLIT_MODE  = "group"   # "group" prevents the same Grid ID from appearing in train/val/test
TEST_SIZE   = 0.2
VAL_SIZE    = 0.2

LABEL_MAP           = {0: 0, 1: 1, 2: 1}
USE_GRID_ID_AS_FEATURE = False

LAT_COL          = "Latitude"
LON_COL_CANDIDATES = ["Longtitude", "Longitude"]
GRID_COL         = "Grid ID"
MONTH_COL        = "month"
LABEL_COL        = "label"
SEQ_COL_TC       = "Traffic Congestion"
SEQ_COL_DM       = "Demand"
BINARY_LABEL_COL = "_binary_label"
GROUP_SPLIT_COL  = GRID_COL

os.makedirs(SAVE_DIR, exist_ok=True)
print("Device:", DEVICE)
print(f"MAX_EPOCHS={MAX_EPOCHS}, PATIENCE={PATIENCE}")

# ── SEED ───────────────────────────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

# ── DATA HELPERS ───────────────────────────────────────────────────────────
def resolve_lon_col(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError(f"Longitude column not found. Tried: {LON_COL_CANDIDATES}")

def get_static_cols(df):
    lon_col = resolve_lon_col(df)
    cols = [LAT_COL, lon_col, "Area Type", "Dist_km", "Avg_House_Price",
            "month_sin", "month_cos", "Avg_Temp", "Avg_Wind_km_h",
            "Avg_Humidity_%", "Avg_Visibility_km", "Avg_Cloud_%", "Avg_Shortwave_W_m2"]
    if USE_GRID_ID_AS_FEATURE:
        cols.insert(2, GRID_COL)
    static_cols = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print("Static columns skipped (not found):", missing)
    return static_cols

def load_dataframe(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    lon_col = resolve_lon_col(df)
    required = [LAT_COL, lon_col, GRID_COL, MONTH_COL, LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
    return df

def try_eval_list(x):
    if isinstance(x, (list, np.ndarray)): return list(x)
    try: return ast.literal_eval(str(x))
    except Exception: return []

def to_fixed_len(arr, L=48):
    arr = [float(v) for v in list(arr)]
    return np.array((arr[:L] if len(arr) >= L else arr + [0.0] * (L - len(arr))), dtype=np.float32)

# ── DATASET ────────────────────────────────────────────────────────────────
class UAMSeqDataset(Dataset):
    def __init__(self, df, static_cols, fixed_len, scaler):
        self.tc = np.stack([to_fixed_len(try_eval_list(x), fixed_len) for x in df[SEQ_COL_TC]])
        self.dm = np.stack([to_fixed_len(try_eval_list(x), fixed_len) for x in df[SEQ_COL_DM]])
        raw = (df[static_cols].apply(pd.to_numeric, errors="coerce")
               .replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32))
        self.static = scaler.transform(raw).astype(np.float32)
        self.labels = df[BINARY_LABEL_COL].astype(int).values

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return (torch.tensor(self.tc[idx]).unsqueeze(-1),
                torch.tensor(self.dm[idx]).unsqueeze(-1),
                torch.tensor(self.static[idx]),
                torch.tensor(self.labels[idx]).long())

# ── SPLIT ──────────────────────────────────────────────────────────────────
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


def _label_counts(labels, indices):
    labels = np.asarray(labels).astype(int)
    return np.bincount(labels[np.asarray(indices)], minlength=2)


def _labels_ok(labels, indices, min_count_per_class=1):
    """Require each split to contain both binary classes when the full dataset has both."""
    labels = np.asarray(labels).astype(int)
    full_unique = np.unique(labels)
    if len(full_unique) < 2:
        return True
    counts = _label_counts(labels, indices)
    return np.all(counts[:2] >= min_count_per_class)


def _group_sets(df, indices, group_col):
    return set(df.iloc[np.asarray(indices)][group_col].fillna("__NA__").astype(str).tolist())


def _print_group_split_diagnostics(df, tr, va, te, group_col):
    labels = df[BINARY_LABEL_COL].values.astype(int)
    g_tr = _group_sets(df, tr, group_col)
    g_va = _group_sets(df, va, group_col)
    g_te = _group_sets(df, te, group_col)

    print("\nGroup split diagnostics")
    print(f"Group column: {group_col}")
    print(f"Rows   — train={len(tr)}, val={len(va)}, test={len(te)}")
    print(f"Groups — train={len(g_tr)}, val={len(g_va)}, test={len(g_te)}")
    print("Label dist train:", _label_counts(labels, tr).tolist())
    print("Label dist val:  ", _label_counts(labels, va).tolist())
    print("Label dist test: ", _label_counts(labels, te).tolist())
    print("Group overlap train-val:", len(g_tr & g_va))
    print("Group overlap train-test:", len(g_tr & g_te))
    print("Group overlap val-test:", len(g_va & g_te))

    if (g_tr & g_va) or (g_tr & g_te) or (g_va & g_te):
        raise RuntimeError("Group leakage detected: at least one group appears in multiple splits.")


def _save_split_assignment(df, tr, va, te, group_col):
    """Save row-level split assignment for later leakage auditing."""
    split_name = np.array(["unused"] * len(df), dtype=object)
    split_name[np.asarray(tr)] = "train"
    split_name[np.asarray(va)] = "val"
    split_name[np.asarray(te)] = "test"

    cols = [group_col, BINARY_LABEL_COL]
    if MONTH_COL in df.columns:
        cols.append(MONTH_COL)
    out = df[cols].copy()
    out.insert(0, "row_index", np.arange(len(df)))
    out.insert(1, "split", split_name)
    path = Path(SAVE_DIR) / "group_split_assignment.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print("Split assignment saved to:", path)


def split_train_val_test_group(df, group_col=GROUP_SPLIT_COL, max_attempts=200):
    """Split rows by group, so the same Grid ID cannot appear in train/val/test.

    This is the key leakage-control split. It tests generalization to unseen grids,
    instead of testing future months of grids already seen during training.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group split column not found: {group_col}")

    labels = df[BINARY_LABEL_COL].values.astype(int)
    groups = df[group_col].fillna("__NA__").astype(str).values
    all_pos = np.arange(len(df))
    n_groups = len(np.unique(groups))
    if n_groups < 3:
        raise ValueError(f"Need at least 3 unique groups for train/val/test group split, got {n_groups}.")

    val_rel = min(max(VAL_SIZE / max(1e-12, 1.0 - TEST_SIZE), 1e-6), 1.0 - 1e-6)
    last_split = None

    for attempt in range(max_attempts):
        seed = RANDOM_SEED + attempt

        # First split: train_val groups vs test groups.
        gss_test = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
        train_val_pos, test_pos = next(gss_test.split(all_pos, labels, groups))

        # Second split: train groups vs val groups within train_val.
        groups_tv = groups[train_val_pos]
        labels_tv = labels[train_val_pos]
        rel_pos = np.arange(len(train_val_pos))
        gss_val = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=seed + 10000)
        train_rel_pos, val_rel_pos = next(gss_val.split(rel_pos, labels_tv, groups_tv))

        tr = train_val_pos[train_rel_pos]
        va = train_val_pos[val_rel_pos]
        te = test_pos
        last_split = (tr, va, te)

        if (_labels_ok(labels, tr) and _labels_ok(labels, va) and _labels_ok(labels, te)):
            print(f"Group split succeeded on attempt {attempt + 1}/{max_attempts}.")
            _print_group_split_diagnostics(df, tr, va, te, group_col)
            _save_split_assignment(df, tr, va, te, group_col)
            return tr, va, te

    tr, va, te = last_split
    print("WARNING: Could not find a group split where train/val/test all contain both classes.")
    print("Using the last attempted group split. Check label distributions carefully.")
    _print_group_split_diagnostics(df, tr, va, te, group_col)
    _save_split_assignment(df, tr, va, te, group_col)

    if not _labels_ok(labels, tr):
        raise RuntimeError("Training split does not contain both classes; class_weight training would be invalid.")
    return tr, va, te


def split_train_val_test(df):
    labels  = df[BINARY_LABEL_COL].values.astype(int)
    all_idx = np.arange(len(df))
    mode    = SPLIT_MODE.lower()

    if mode in {"group", "grid", "grid_id", "group_grid"}:
        return split_train_val_test_group(df, group_col=GROUP_SPLIT_COL)

    if mode == "time" and MONTH_COL in df.columns:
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
        print("Time split not feasible, falling back to random.")

    tv, te = _split_once(all_idx, labels, TEST_SIZE, RANDOM_SEED)
    val_rel = min(max(VAL_SIZE / max(1e-12, 1 - TEST_SIZE), 1e-6), 1 - 1e-6)
    tr, va  = _split_once(tv, labels, val_rel, RANDOM_SEED + 1)
    print(f"Random split — train={len(tr)}, val={len(va)}, test={len(te)}")
    return tr, va, te

# ── MODEL ──────────────────────────────────────────────────────────────────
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

# ── METRICS ────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return {
        "acc":          accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1_0":         f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_pos":       f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro":     f1_score(y_true, y_pred, average="macro", zero_division=0),
    }

@torch.no_grad()
def evaluate_loader(model, loader):
    model.eval()
    preds, gts = [], []
    for tc, dm, st, y in loader:
        tc, dm, st = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)
        preds.append(model(tc, dm, st).cpu().argmax(1).numpy())
        gts.append(y.numpy())
    return compute_metrics(np.concatenate(gts), np.concatenate(preds)), \
           np.concatenate(gts), np.concatenate(preds)

# ── TRAIN ──────────────────────────────────────────────────────────────────
def train_model(df_train, df_val, df_test, static_cols, params, save_checkpoint=True):
    set_seed(RANDOM_SEED)

    scaler = StandardScaler().fit(
        df_train[static_cols].apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan).fillna(0.0).values)

    L = params["fixed_len"]
    ds_train = UAMSeqDataset(df_train, static_cols, L, scaler)
    ds_val   = UAMSeqDataset(df_val,   static_cols, L, scaler)
    ds_test  = UAMSeqDataset(df_test,  static_cols, L, scaler)

    bs = params["batch_size"]
    train_loader = DataLoader(ds_train, batch_size=bs, shuffle=True)
    val_loader   = DataLoader(ds_val,   batch_size=bs, shuffle=False)
    test_loader  = DataLoader(ds_test,  batch_size=bs, shuffle=False)

    y_train = df_train[BINARY_LABEL_COL].astype(int).values
    cls_w   = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    weight  = torch.tensor(cls_w, dtype=torch.float32, device=DEVICE)

    model = DualRNNClassifier(
        rnn_type    = params["rnn_type"],
        hidden_size = params["hidden_size"],
        num_layers  = params["num_layers"],
        bidirectional = params["bidirectional"],
        dropout     = params["dropout"],
        static_dim  = ds_train.static.shape[1],
        mlp_hidden  = params["mlp_hidden"],
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=params["lr"], weight_decay=params["weight_decay"])
    criterion = nn.CrossEntropyLoss(weight=weight)

    WARMUP_EPOCHS = 20
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS - WARMUP_EPOCHS, eta_min=params["lr"] * 0.01)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[WARMUP_EPOCHS])

    best_score, best_epoch, best_state, no_improve = -1.0, -1, None, 0
    history = []

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss, n_seen = 0.0, 0
        for tc, dm, st, y in train_loader:
            tc, dm, st, y = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(tc, dm, st), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(y); n_seen += len(y)
        scheduler.step()

        train_m, _, _ = evaluate_loader(model, train_loader)
        val_m,   _, _ = evaluate_loader(model, val_loader)
        score = val_m[SELECTION_METRIC]

        history.append({
            "epoch": ep, "train_loss": total_loss / max(1, n_seen),
            "lr": scheduler.get_last_lr()[0],
            "train_acc": train_m["acc"], "train_balanced_acc": train_m["balanced_acc"],
            "train_f1_0": train_m["f1_0"], "train_f1_pos": train_m["f1_pos"],
            "train_f1_macro": train_m["f1_macro"],
            "val_acc": val_m["acc"], "val_balanced_acc": val_m["balanced_acc"],
            "val_f1_0": val_m["f1_0"], "val_f1_pos": val_m["f1_pos"],
            "val_f1_macro": val_m["f1_macro"],
        })

        if score > best_score:
            best_score, best_epoch = score, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if ep == 1 or ep % 10 == 0:
            print(f"Epoch {ep:03d} | loss={history[-1]['train_loss']:.4f} | "
                  f"lr={scheduler.get_last_lr()[0]:.2e} | "
                  f"train_f1={train_m['f1_macro']:.4f} | val_f1={val_m['f1_macro']:.4f} | "
                  f"no_improve={no_improve}/{PATIENCE}")

        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {ep}. Best epoch: {best_epoch}, "
                  f"best val {SELECTION_METRIC}: {best_score:.4f}")
            break

    history_df = pd.DataFrame(history)

    ckpt_path = None
    if save_checkpoint and best_state is not None:
        name = f"dual_rnn_server_val_{SELECTION_METRIC}_{best_score:.4f}.pt"
        ckpt_path = str(Path(SAVE_DIR) / name)
        torch.save({
            "model_state_dict": best_state,
            "params": params,
            "static_cols": static_cols,
            "label_map": LABEL_MAP,
            "split_mode": SPLIT_MODE,
            "test_size": TEST_SIZE, "val_size": VAL_SIZE,
            "selection_metric": SELECTION_METRIC,
            "best_epoch": best_epoch,
            "best_val_score": best_score,
            "csv_path": CSV_PATH,
        }, ckpt_path)

    return best_score, history_df, ckpt_path, scaler, ds_train, val_loader, test_loader

# ── DEFAULT PARAMS ─────────────────────────────────────────────────────────
# Colab Optuna (50 trials, 15 epochs each) found best val f1_macro=0.6668.
# With proper early stopping the model will converge further.
# Trying two candidate configs; the one with higher val f1 is kept.
CANDIDATE_PARAMS = [
    {   # Config A — matches Colab Optuna spirit (bidirectional GRU)
        "rnn_type": "gru", "hidden_size": 96, "num_layers": 2,
        "bidirectional": True, "dropout": 0.2, "mlp_hidden": 192,
        "lr": 8e-4, "weight_decay": 1e-4, "batch_size": 128, "fixed_len": 48,
    },
    {   # Config B — LSTM, deeper MLP, slightly higher regularisation
        "rnn_type": "lstm", "hidden_size": 64, "num_layers": 2,
        "bidirectional": True, "dropout": 0.3, "mlp_hidden": 128,
        "lr": 1e-3, "weight_decay": 5e-4, "batch_size": 64, "fixed_len": 64,
    },
]

# ── MAIN ───────────────────────────────────────────────────────────────────
df = load_dataframe(CSV_PATH)
static_cols = get_static_cols(df)
train_idx, val_idx, test_idx = split_train_val_test(df)

df_train = df.iloc[train_idx].copy().reset_index(drop=True)
df_val   = df.iloc[val_idx].copy().reset_index(drop=True)
df_test  = df.iloc[test_idx].copy().reset_index(drop=True)

print(f"\nSplit — train: {len(df_train)}, val: {len(df_val)}, test: {len(df_test)}")
print("Train label dist:", np.bincount(df_train[BINARY_LABEL_COL], minlength=2).tolist())
print("Val   label dist:", np.bincount(df_val[BINARY_LABEL_COL],   minlength=2).tolist())
print("Test  label dist:", np.bincount(df_test[BINARY_LABEL_COL],  minlength=2).tolist())

# Train both candidates, keep the better one
results = []
for i, params in enumerate(CANDIDATE_PARAMS):
    print(f"\n{'='*60}")
    print(f"Config {chr(65+i)}: {params}")
    score, hist, ckpt, scaler, ds_train, val_loader, test_loader = train_model(
        df_train, df_val, df_test, static_cols, params, save_checkpoint=True)
    results.append((score, hist, ckpt, params, scaler, val_loader, test_loader))
    print(f"Config {chr(65+i)} best val {SELECTION_METRIC}: {score:.4f}")

# Pick winner
best_idx   = int(np.argmax([r[0] for r in results]))
best_score, history_df, best_ckpt, best_params, best_scaler, val_loader, test_loader = results[best_idx]
print(f"\nWinner: Config {chr(65+best_idx)} — val {SELECTION_METRIC}: {best_score:.4f}")

# Save training history
hist_path = str(Path(SAVE_DIR) / "dual_rnn_training_history.csv")
history_df.to_csv(hist_path, index=False)
print("Training history saved to:", hist_path)

# ── FINAL EVALUATION ───────────────────────────────────────────────────────
ckpt = torch.load(best_ckpt, map_location=DEVICE, weights_only=False)
params = ckpt["params"]

L       = params["fixed_len"]
scaler2 = StandardScaler().fit(
    df_train[ckpt["static_cols"]].apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan).fillna(0.0).values)
ds_train2 = UAMSeqDataset(df_train, ckpt["static_cols"], L, scaler2)
ds_val2   = UAMSeqDataset(df_val,   ckpt["static_cols"], L, scaler2)
ds_test2  = UAMSeqDataset(df_test,  ckpt["static_cols"], L, scaler2)
val_loader2  = DataLoader(ds_val2,  batch_size=params["batch_size"], shuffle=False)
test_loader2 = DataLoader(ds_test2, batch_size=params["batch_size"], shuffle=False)

best_model = DualRNNClassifier(
    rnn_type=params["rnn_type"], hidden_size=params["hidden_size"],
    num_layers=params["num_layers"], bidirectional=params["bidirectional"],
    dropout=params["dropout"], static_dim=ds_train2.static.shape[1],
    mlp_hidden=params["mlp_hidden"],
).to(DEVICE)
best_model.load_state_dict(ckpt["model_state_dict"])

val_m,  y_val,  p_val  = evaluate_loader(best_model, val_loader2)
test_m, y_test, p_test = evaluate_loader(best_model, test_loader2)

print("\nCheckpoint:", best_ckpt)
print("Best epoch:", ckpt["best_epoch"])
print("Val  metrics:", val_m)
print("Test metrics:", test_m)
print("\nTest confusion matrix:")
print(confusion_matrix(y_test, p_test, labels=[0, 1]))
print("\nTest classification report:")
print(classification_report(y_test, p_test, digits=4, zero_division=0))

# ── TRAINING CURVES ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
fig.suptitle("DualRNN Server Training Curves", fontsize=13, fontweight="bold")

axes[0].plot(history_df["epoch"], history_df["train_loss"], color="#E07B54", lw=1.8)
axes[0].set_title("Training Loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")

axes[1].plot(history_df["epoch"], history_df["train_f1_macro"],
             color="#4C72B0", lw=1.8, label="Train Macro-F1")
axes[1].plot(history_df["epoch"], history_df["val_f1_macro"],
             color="#E07B54", lw=1.8, ls="--", label="Val Macro-F1")
axes[1].set_title("Macro-F1"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Macro-F1")
axes[1].legend(loc="lower right", fontsize=9)

axes[2].plot(history_df["epoch"], history_df["lr"], color="#55A868", lw=1.8)
axes[2].set_title("Learning Rate (Cosine)"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("LR")

for ax in axes:
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

plt.tight_layout()
fig_path = str(Path(SAVE_DIR) / "dual_rnn_server_training_curves.png")
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Training curves saved to:", fig_path)
