# -*- coding: utf-8 -*-
"""
DualRNN (LSTM/GRU) Binary Classification — Optuna hyperparam search.
Python: /opt/cray/pe/python/3.11.7/bin/python  (has optuna, sqlite3, torch)
"""

import os, ast, random, time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import optuna
from optuna.samplers import TPESampler

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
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
SAVE_DIR = "/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn_optuna"

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42

# Optuna settings
N_TRIALS        = 60
TRIAL_MAX_EPOCHS = 60   # short budget per trial
TRIAL_PATIENCE   = 12

# Final training (best params)
FINAL_MAX_EPOCHS = 200
FINAL_PATIENCE   = 35

SELECTION_METRIC = "f1_macro"
LOSS_TYPE        = "focal"   # "focal" or "ce"

SPLIT_MODE = "time"
TEST_SIZE  = 0.2
VAL_SIZE   = 0.2
LABEL_MAP  = {0: 0, 1: 1, 2: 1}

LAT_COL           = "Latitude"
LON_COL_CANDIDATES = ["Longtitude", "Longitude"]
GRID_COL          = "Grid ID"
MONTH_COL         = "month"
LABEL_COL         = "label"
SEQ_COL_TC        = "Traffic Congestion"
SEQ_COL_DM        = "Demand"
BINARY_LABEL_COL  = "_binary_label"
USE_GRID_ID_AS_FEATURE = False

os.makedirs(SAVE_DIR, exist_ok=True)
print("Device:", DEVICE)
print(f"N_TRIALS={N_TRIALS}, TRIAL_MAX_EPOCHS={TRIAL_MAX_EPOCHS}, FINAL_MAX_EPOCHS={FINAL_MAX_EPOCHS}")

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

def to_fixed_len(arr, L):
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

def split_train_val_test(df):
    labels  = df[BINARY_LABEL_COL].values.astype(int)
    all_idx = np.arange(len(df))
    if SPLIT_MODE.lower() == "time" and MONTH_COL in df.columns:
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
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()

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
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden // 2, num_classes),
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
    return compute_metrics(np.concatenate(gts), np.concatenate(preds))

@torch.no_grad()
def find_best_threshold(model, loader):
    """Tune prediction threshold on val set to maximise SELECTION_METRIC."""
    model.eval()
    all_prob, all_gt = [], []
    for tc, dm, st, y in loader:
        tc, dm, st = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)
        prob = torch.softmax(model(tc, dm, st), dim=1)[:, 1].cpu().numpy()
        all_prob.append(prob); all_gt.append(y.numpy())
    prob_pos = np.concatenate(all_prob)
    y_true   = np.concatenate(all_gt)
    best_th, best_score = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 181):
        score = compute_metrics(y_true, (prob_pos >= th).astype(int))[SELECTION_METRIC]
        if score > best_score:
            best_score, best_th = score, float(th)
    return best_th, best_score

# ── TRAIN ──────────────────────────────────────────────────────────────────
def build_loaders(df_train, df_val, df_test, static_cols, params):
    scaler = StandardScaler().fit(
        df_train[static_cols].apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan).fillna(0.0).values)
    L = params["fixed_len"]
    ds_train = UAMSeqDataset(df_train, static_cols, L, scaler)
    ds_val   = UAMSeqDataset(df_val,   static_cols, L, scaler)
    ds_test  = UAMSeqDataset(df_test,  static_cols, L, scaler)
    bs = params["batch_size"]
    return (DataLoader(ds_train, batch_size=bs, shuffle=True),
            DataLoader(ds_val,   batch_size=bs, shuffle=False),
            DataLoader(ds_test,  batch_size=bs, shuffle=False),
            scaler, ds_train.static.shape[1])

def build_criterion(df_train, focal_gamma):
    y_train = df_train[BINARY_LABEL_COL].astype(int).values
    cls_w   = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    weight  = torch.tensor(cls_w, dtype=torch.float32, device=DEVICE)
    if LOSS_TYPE == "focal":
        return FocalLoss(weight=weight, gamma=focal_gamma)
    return nn.CrossEntropyLoss(weight=weight)

def train_one_config(df_train, df_val, df_test, static_cols, params,
                     max_epochs, patience, trial_id=None,
                     save_checkpoint=False, verbose=False):
    set_seed(RANDOM_SEED + (0 if trial_id is None or not isinstance(trial_id, int) else trial_id))
    train_loader, val_loader, test_loader, scaler, static_dim = \
        build_loaders(df_train, df_val, df_test, static_cols, params)

    model = DualRNNClassifier(
        rnn_type=params["rnn_type"], hidden_size=params["hidden_size"],
        num_layers=params["num_layers"], bidirectional=params["bidirectional"],
        dropout=params["dropout"], static_dim=static_dim,
        mlp_hidden=params["mlp_hidden"],
    ).to(DEVICE)

    criterion = build_criterion(df_train, params.get("focal_gamma", 2.0))
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=params["lr"], weight_decay=params["weight_decay"])

    best_score, best_epoch, best_state, best_threshold = -1.0, -1, None, 0.5
    no_improve = 0
    history = []

    for ep in range(1, max_epochs + 1):
        model.train()
        total_loss, n_seen = 0.0, 0
        for tc, dm, st, y in train_loader:
            tc, dm, st, y = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(tc, dm, st), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * len(y); n_seen += len(y)

        train_m = evaluate_loader(model, train_loader)
        # tune threshold on val each epoch
        best_th, score = find_best_threshold(model, val_loader)

        history.append({
            "epoch": ep,
            "train_loss": total_loss / max(1, n_seen),
            "train_f1_macro": train_m["f1_macro"],
            "train_balanced_acc": train_m["balanced_acc"],
            "val_f1_macro": score,
            "val_threshold": best_th,
        })

        if score > best_score:
            best_score, best_epoch, best_threshold = score, ep, best_th
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (ep == 1 or ep % 10 == 0):
            print(f"Epoch {ep:03d} | loss={history[-1]['train_loss']:.4f} | "
                  f"train_f1={train_m['f1_macro']:.4f} | val_f1={score:.4f} | "
                  f"th={best_th:.3f} | no_improve={no_improve}/{patience}")

        if no_improve >= patience:
            if verbose:
                print(f"Early stop @ epoch {ep}. Best epoch {best_epoch}, "
                      f"val {SELECTION_METRIC}={best_score:.4f}")
            break

    history_df = pd.DataFrame(history)
    ckpt_path  = None

    if save_checkpoint and best_state is not None:
        tag = f"trial{trial_id}" if trial_id is not None else "final"
        name = f"dual_rnn_{tag}_val_{SELECTION_METRIC}_{best_score:.4f}.pt"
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
            "best_threshold": best_threshold,
            "loss_type": LOSS_TYPE,
            "csv_path": CSV_PATH,
        }, ckpt_path)

    return best_score, history_df, ckpt_path, best_threshold, scaler

# ── LOAD DATA (once, shared across all trials) ─────────────────────────────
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

# ── OPTUNA OBJECTIVE ───────────────────────────────────────────────────────
def objective(trial):
    params = {
        "rnn_type":     trial.suggest_categorical("rnn_type",     ["gru", "lstm"]),
        "hidden_size":  trial.suggest_categorical("hidden_size",  [32, 64, 96, 128]),
        "num_layers":   trial.suggest_int("num_layers",           1, 3),
        "bidirectional":trial.suggest_categorical("bidirectional",[True, False]),
        "dropout":      trial.suggest_float("dropout",            0.0, 0.4),
        "mlp_hidden":   trial.suggest_categorical("mlp_hidden",   [64, 128, 192, 256]),
        "lr":           trial.suggest_float("lr",                 1e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay",       1e-6, 1e-3, log=True),
        "batch_size":   trial.suggest_categorical("batch_size",   [64, 128, 256]),
        "fixed_len":    trial.suggest_categorical("fixed_len",    [32, 48, 64]),
        "focal_gamma":  trial.suggest_float("focal_gamma",        1.0, 3.0),
    }
    score, _, _, _, _ = train_one_config(
        df_train, df_val, df_test, static_cols, params,
        max_epochs=TRIAL_MAX_EPOCHS, patience=TRIAL_PATIENCE,
        trial_id=trial.number, save_checkpoint=False, verbose=False,
    )
    return score

# ── RUN OPTUNA ─────────────────────────────────────────────────────────────
db_path = str(Path(SAVE_DIR) / "dual_rnn_optuna.db")
study = optuna.create_study(
    study_name="dual_rnn_binary",
    direction="maximize",
    sampler=TPESampler(seed=RANDOM_SEED),
    storage=f"sqlite:///{db_path}",
    load_if_exists=True,
)

print(f"\nStarting Optuna search: {N_TRIALS} trials, "
      f"up to {TRIAL_MAX_EPOCHS} epochs each.")

t0 = time.time()
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
print(f"Optuna finished in {(time.time() - t0) / 60:.1f} min")

best_params = study.best_trial.params
print(f"\nBest trial #{study.best_trial.number}")
print(f"Best val {SELECTION_METRIC}: {study.best_trial.value:.4f}")
print("Best params:", best_params)

# Save all trial results
trials_df = study.trials_dataframe()
trials_path = str(Path(SAVE_DIR) / "optuna_trials.csv")
trials_df.to_csv(trials_path, index=False)
print("All trials saved to:", trials_path)

# ── FINAL TRAINING WITH BEST PARAMS ───────────────────────────────────────
print(f"\n{'='*60}")
print(f"Final training with best params (up to {FINAL_MAX_EPOCHS} epochs)...")

best_score, history_df, best_ckpt, best_threshold, best_scaler = train_one_config(
    df_train, df_val, df_test, static_cols, best_params,
    max_epochs=FINAL_MAX_EPOCHS, patience=FINAL_PATIENCE,
    trial_id="best", save_checkpoint=True, verbose=True,
)

hist_path = str(Path(SAVE_DIR) / "dual_rnn_optuna_training_history.csv")
history_df.to_csv(hist_path, index=False)
print("Training history saved to:", hist_path)

# ── FINAL EVALUATION ───────────────────────────────────────────────────────
ckpt = torch.load(best_ckpt, map_location=DEVICE, weights_only=False)
params = ckpt["params"]
L = params["fixed_len"]
threshold = float(ckpt.get("best_threshold", 0.5))

scaler2 = StandardScaler().fit(
    df_train[ckpt["static_cols"]].apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan).fillna(0.0).values)

def loader_from_df(df_split):
    ds = UAMSeqDataset(df_split, ckpt["static_cols"], L, scaler2)
    return DataLoader(ds, batch_size=params["batch_size"], shuffle=False), ds

val_loader2,  ds_val2  = loader_from_df(df_val)
test_loader2, ds_test2 = loader_from_df(df_test)

best_model = DualRNNClassifier(
    rnn_type=params["rnn_type"], hidden_size=params["hidden_size"],
    num_layers=params["num_layers"], bidirectional=params["bidirectional"],
    dropout=params["dropout"], static_dim=ds_val2.static.shape[1],
    mlp_hidden=params["mlp_hidden"],
).to(DEVICE)
best_model.load_state_dict(ckpt["model_state_dict"])

@torch.no_grad()
def predict_with_threshold(model, loader, th):
    model.eval()
    probs, gts = [], []
    for tc, dm, st, y in loader:
        tc, dm, st = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)
        p = torch.softmax(model(tc, dm, st), dim=1)[:, 1].cpu().numpy()
        probs.append(p); gts.append(y.numpy())
    prob_pos = np.concatenate(probs)
    y_true   = np.concatenate(gts)
    return y_true, (prob_pos >= th).astype(int)

y_val,  p_val  = predict_with_threshold(best_model, val_loader2,  threshold)
y_test, p_test = predict_with_threshold(best_model, test_loader2, threshold)

val_m  = compute_metrics(y_val,  p_val)
test_m = compute_metrics(y_test, p_test)

print("\nCheckpoint:", best_ckpt)
print(f"Best epoch: {ckpt['best_epoch']}")
print(f"Best threshold: {threshold:.3f}")
print("Val  metrics:", val_m)
print("Test metrics:", test_m)
print("\nTest confusion matrix:")
print(confusion_matrix(y_test, p_test, labels=[0, 1]))
print("\nTest classification report:")
print(classification_report(y_test, p_test, digits=4, zero_division=0))

# ── PLOTS ──────────────────────────────────────────────────────────────────
# 1. Training curves
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
fig.suptitle("DualRNN Optuna — Final Training Curves", fontsize=13, fontweight="bold")

axes[0].plot(history_df["epoch"], history_df["train_loss"], color="#E07B54", lw=1.8)
axes[0].set_title("Training Loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")

axes[1].plot(history_df["epoch"], history_df["train_f1_macro"],
             color="#4C72B0", lw=1.8, label="Train Macro-F1")
axes[1].plot(history_df["epoch"], history_df["val_f1_macro"],
             color="#E07B54", lw=1.8, ls="--", label="Val Macro-F1")
axes[1].set_title("Macro-F1"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Macro-F1")
axes[1].legend(fontsize=9)

for ax in axes:
    ax.grid(True, alpha=0.3, ls="--")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

plt.tight_layout()
curve_path = str(Path(SAVE_DIR) / "dual_rnn_optuna_training_curves.png")
fig.savefig(curve_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Training curves saved to:", curve_path)

# 2. Optuna importance / history
try:
    importances = optuna.importance.get_param_importances(study)
    imp_df = pd.DataFrame({"param": list(importances.keys()),
                           "importance": list(importances.values())}).sort_values("importance")
    fig2, ax = plt.subplots(figsize=(7, max(3, len(imp_df) * 0.4)))
    ax.barh(imp_df["param"], imp_df["importance"], color="#4C72B0")
    ax.set_xlabel("Importance"); ax.set_title("Optuna Hyperparameter Importance")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    imp_path = str(Path(SAVE_DIR) / "optuna_param_importance.png")
    fig2.savefig(imp_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print("Param importance saved to:", imp_path)
except Exception as e:
    print(f"Param importance plot skipped: {e}")

# 3. Optuna trial history
fig3, ax = plt.subplots(figsize=(9, 4))
trial_vals = [t.value for t in study.trials if t.value is not None]
ax.plot(range(len(trial_vals)), trial_vals, "o", color="#4C72B0", ms=4, alpha=0.6)
ax.axhline(study.best_trial.value, color="#E07B54", ls="--", lw=1.5,
           label=f"Best = {study.best_trial.value:.4f}")
ax.set_xlabel("Trial"); ax.set_ylabel(f"Val {SELECTION_METRIC}")
ax.set_title("Optuna Trial History"); ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, ls="--")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
hist_fig_path = str(Path(SAVE_DIR) / "optuna_trial_history.png")
fig3.savefig(hist_fig_path, dpi=150, bbox_inches="tight")
plt.close(fig3)
print("Trial history plot saved to:", hist_fig_path)
