# -*- coding: utf-8 -*-
"""
GAT Optuna hyperparameter search.
Search space: hidden_channels, heads, num_layers, dropout, lr, focal_gamma.
Data is built once and shared across all trials.
"""

import os, ast, random, time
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
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix,
    precision_score, recall_score,
)

from torch_geometric.data import Data
from torch_geometric.nn import GATConv

import optuna
from optuna.samplers import TPESampler

# ── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH  = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR  = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_gat_optuna'

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42

FIXED_LEN  = 48
K_NEIGHBORS = 8

N_TRIALS          = 0   # trials already done, skip search
TRIAL_MAX_EPOCHS  = 100
TRIAL_PATIENCE    = 25

FINAL_MAX_EPOCHS  = 350
FINAL_PATIENCE    = 70
WARMUP_EPOCHS     = 20

SELECTION_METRIC = 'f1_macro'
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
USE_GRID_ID_AS_FEATURE = False

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')
print(f'N_TRIALS={N_TRIALS}, TRIAL_MAX_EPOCHS={TRIAL_MAX_EPOCHS}, FINAL_MAX_EPOCHS={FINAL_MAX_EPOCHS}')

# ── SEED ────────────────────────────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

# ── DATA HELPERS (copied from run_gat_250.py) ───────────────────────────────
def resolve_lon_col(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError(f'Longitude not found: {LON_COL_CANDIDATES}')

def get_static_cols(df):
    lon = resolve_lon_col(df)
    cols = [LAT_COL, lon, 'Area Type', 'Dist_km', 'Avg_House_Price',
            'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
            'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    if USE_GRID_ID_AS_FEATURE: cols.insert(2, GRID_COL)
    return [c for c in cols if c in df.columns]

def parse_list_like(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v))
        return p if isinstance(p, (list, tuple)) else []
    except: return []

def to_fixed_len(v, L):
    arr = [float(x) for x in parse_list_like(v)]
    return np.asarray(arr[:L] if len(arr) >= L else arr + [0.]*(L-len(arr)), dtype=np.float32)

def load_dataframe(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
    dup = df.duplicated([GRID_COL, MONTH_COL]).sum()
    if dup > 0: df = df.drop_duplicates([GRID_COL, MONTH_COL], keep='first').reset_index(drop=True)
    return df

def _split_once(idx, labels, ts, seed):
    idx = np.asarray(idx)
    ll  = np.asarray(labels).astype(int)[idx]
    cnt = np.bincount(ll, minlength=2)
    st  = ll if (len(np.unique(ll)) == 2 and np.all(cnt >= 2)) else None
    try:    return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True, stratify=st)
    except: return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True)

def split_train_val_test(df, labels):
    labels  = np.asarray(labels).astype(int)
    all_idx = np.arange(len(labels))
    if SPLIT_MODE == 'time' and MONTH_COL in df.columns:
        months = sorted(df[MONTH_COL].dropna().unique().tolist())
        n_te = max(1, int(np.ceil(len(months)*TEST_SIZE)))
        n_va = max(1, int(np.ceil(len(months)*VAL_SIZE)))
        if len(months) >= n_te + n_va + 1:
            te_m = set(months[-n_te:])
            va_m = set(months[-(n_te+n_va):-n_te])
            tr_m = set(months[:-(n_te+n_va)])
            tr = df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
            va = df.index[df[MONTH_COL].isin(va_m)].to_numpy()
            te = df.index[df[MONTH_COL].isin(te_m)].to_numpy()
            if min(len(tr),len(va),len(te)) > 0:
                print(f'Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')
                return tr, va, te
    tv, te = _split_once(all_idx, labels, TEST_SIZE, RANDOM_SEED)
    vr = min(max(VAL_SIZE/max(1e-12, 1-TEST_SIZE), 1e-6), 1-1e-6)
    tr, va = _split_once(tv, labels, vr, RANDOM_SEED+1)
    return tr, va, te

def make_class_weights(labels):
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)

def compute_metrics(yt, yp):
    yt, yp = np.asarray(yt).astype(int), np.asarray(yp).astype(int)
    return {
        'acc':          float(accuracy_score(yt, yp)),
        'balanced_acc': float(balanced_accuracy_score(yt, yp)),
        'f1_0':         float(f1_score(yt, yp, pos_label=0, zero_division=0)),
        'f1_pos':       float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        'f1_macro':     float(f1_score(yt, yp, average='macro', zero_division=0)),
    }

def tune_threshold(prob_pos, y_true):
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true, (prob_pos >= th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

# ── LOSS ────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer('weight', weight)
        self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()

# ── MODEL ────────────────────────────────────────────────────────────────────
class GATBinaryClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, heads=4,
                 num_layers=2, dropout=0.3, num_classes=2):
        super().__init__()
        assert num_layers >= 2
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads,
                                  concat=True, dropout=dropout, add_self_loops=True))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels*heads, hidden_channels, heads=heads,
                                      concat=True, dropout=dropout, add_self_loops=True))
        self.out_conv = GATConv(hidden_channels*heads, num_classes, heads=1,
                                concat=False, dropout=dropout, add_self_loops=True)
    def forward(self, data, edge_index=None):
        x = data.x
        if edge_index is None: edge_index = data.edge_index
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.elu(conv(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.out_conv(x, edge_index)

# ── BUILD DATA (once, shared) ────────────────────────────────────────────────
def build_gat_raw_features(df):
    static_cols = get_static_cols(df)
    static = (df[static_cols].apply(pd.to_numeric, errors='coerce')
              .replace([np.inf,-np.inf], np.nan).fillna(0.).values.astype(np.float32))
    tc = np.stack([to_fixed_len(x, FIXED_LEN) for x in df[SEQ_COL_TC]])
    dm = np.stack([to_fixed_len(x, FIXED_LEN) for x in df[SEQ_COL_DM]])
    tc_stats = np.stack([tc.mean(1), tc.std(1), tc.max(1), tc.sum(1)], 1)
    dm_stats = np.stack([dm.mean(1), dm.std(1), dm.max(1), dm.sum(1)], 1)
    return np.concatenate([static, tc, dm, tc_stats, dm_stats], 1).astype(np.float32)

def build_spatiotemporal_edges(df):
    lon_col = resolve_lon_col(df)
    edge_set = set()
    for _, part in df.groupby(MONTH_COL, sort=False):
        if len(part) <= 1: continue
        coords = part[[LAT_COL, lon_col]].apply(pd.to_numeric, errors='coerce').fillna(0.).values
        nids = part.index.to_numpy()
        k_eff = min(K_NEIGHBORS+1, len(part))
        _, neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
        for li, ns in enumerate(neigh):
            u = int(nids[li])
            for lj in ns[1:]:
                v = int(nids[lj])
                if u != v: edge_set.add((u,v)); edge_set.add((v,u))
    sdf = df.sort_values([GRID_COL, MONTH_COL])
    for _, part in sdf.groupby(GRID_COL, sort=False):
        ids = part.index.to_list()
        for u, v in zip(ids[:-1], ids[1:]):
            if u != v: edge_set.add((int(u),int(v))); edge_set.add((int(v),int(u)))
    if not edge_set: return torch.empty((2,0), dtype=torch.long)
    return torch.tensor(sorted(edge_set), dtype=torch.long).t().contiguous()

print('\nBuilding GAT data...')
df_raw = load_dataframe(CSV_PATH)
labels_raw = df_raw[BINARY_LABEL_COL].values.astype(int)
train_idx, val_idx, test_idx = split_train_val_test(df_raw, labels_raw)

x_raw = build_gat_raw_features(df_raw)
scaler = StandardScaler().fit(x_raw[train_idx])
x_scaled = scaler.transform(x_raw).astype(np.float32)
edge_index = build_spatiotemporal_edges(df_raw)

y_all    = torch.tensor(labels_raw, dtype=torch.long)
x_all    = torch.tensor(x_scaled, dtype=torch.float32)
tr_mask  = torch.zeros(len(df_raw), dtype=torch.bool)
va_mask  = torch.zeros(len(df_raw), dtype=torch.bool)
te_mask  = torch.zeros(len(df_raw), dtype=torch.bool)
tr_mask[train_idx] = True; va_mask[val_idx] = True; te_mask[test_idx] = True

def filter_ei(ei, mask):
    if ei.numel() == 0: return ei
    keep = mask[ei[0]] & mask[ei[1]]
    return ei[:, keep]

tr_ei  = filter_ei(edge_index, tr_mask)
val_ei = filter_ei(edge_index, tr_mask | va_mask)

data = Data(x=x_all, edge_index=edge_index,
            train_edge_index=tr_ei, val_edge_index=val_ei,
            y=y_all, train_mask=tr_mask, val_mask=va_mask, test_mask=te_mask
            ).to(DEVICE)

class_weights = make_class_weights(y_all[tr_mask].numpy()).to(DEVICE)

print(f'Features: {data.x.shape[1]}  Edges: {data.edge_index.shape[1]}')
print(f'Train={int(tr_mask.sum())}  Val={int(va_mask.sum())}  Test={int(te_mask.sum())}')
print(f'Label dist (train): {torch.bincount(data.y[tr_mask].cpu(), minlength=2).tolist()}')

# ── TRAIN FUNCTION ───────────────────────────────────────────────────────────
def train_one(params, max_epochs, patience, trial_id=None,
              save_ckpt=False, verbose=False):
    set_seed(RANDOM_SEED + (trial_id if isinstance(trial_id, int) else 0))

    model = GATBinaryClassifier(
        in_channels=data.x.shape[1],
        hidden_channels=params['hidden_channels'],
        heads=params['heads'],
        num_layers=params['num_layers'],
        dropout=params['dropout'],
    ).to(DEVICE)

    gamma = params.get('focal_gamma', 0.0)
    criterion = FocalLoss(weight=class_weights, gamma=gamma)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=params['lr'], weight_decay=params['weight_decay'])
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(max_epochs - WARMUP_EPOCHS, 1), eta_min=params['lr'] * 0.01)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[WARMUP_EPOCHS])

    best_score, best_epoch, best_state = -1., -1, None
    no_improve = 0
    history = []

    for ep in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data, edge_index=data.train_edge_index)
        loss   = criterion(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            model.eval()
            logits_val = model(data, edge_index=data.val_edge_index)
            prob_val = torch.softmax(logits_val, -1)[:, 1]
            p_val = prob_val[data.val_mask].cpu().numpy()
            y_val = data.y[data.val_mask].cpu().numpy()
            th, score = tune_threshold(p_val, y_val)

            train_pred = logits[data.train_mask].argmax(1).cpu().numpy()
            train_m = compute_metrics(data.y[data.train_mask].cpu().numpy(), train_pred)

        history.append({
            'epoch': ep, 'train_loss': float(loss.item()),
            'lr': scheduler.get_last_lr()[0],
            'train_f1_macro': train_m['f1_macro'],
            'val_f1_macro': score, 'val_threshold': th,
        })

        if score > best_score:
            best_score, best_epoch = score, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (ep == 1 or ep % 20 == 0):
            print(f"Epoch {ep:03d} | loss={loss.item():.4f} | lr={scheduler.get_last_lr()[0]:.2e} "
                  f"| train_f1={train_m['f1_macro']:.4f} | val_f1={score:.4f} (th={th:.3f}) "
                  f"| no_improve={no_improve}/{patience}")

        if no_improve >= patience:
            if verbose:
                print(f"Early stop @ epoch {ep}. Best epoch {best_epoch}, val f1={best_score:.4f}")
            break

    ckpt_path = None
    if save_ckpt and best_state is not None:
        tag  = f'trial{trial_id}' if trial_id is not None else 'final'
        name = f'gat_{tag}_val_{SELECTION_METRIC}_{best_score:.4f}.pt'
        ckpt_path = str(Path(SAVE_DIR) / name)
        torch.save({
            'model_state_dict': best_state,
            'params': params,
            'config': {
                'in_channels': data.x.shape[1],
                'hidden_channels': params['hidden_channels'],
                'heads': params['heads'],
                'num_layers': params['num_layers'],
                'dropout': params['dropout'],
                'fixed_len': FIXED_LEN,
                'k_neighbors': K_NEIGHBORS,
                'focal_gamma': gamma,
            },
            'best_epoch': best_epoch,
            'best_val_score': best_score,
            'selection_metric': SELECTION_METRIC,
        }, ckpt_path)

    return best_score, pd.DataFrame(history), ckpt_path, best_state

# ── OPTUNA ───────────────────────────────────────────────────────────────────
def objective(trial):
    heads = trial.suggest_categorical('heads', [2, 4, 8])
    params = {
        'hidden_channels': trial.suggest_categorical('hidden_channels', [64, 128, 256]),
        'heads':           heads,
        'num_layers':      trial.suggest_int('num_layers', 2, 4),
        'dropout':         trial.suggest_float('dropout', 0.1, 0.5),
        'lr':              trial.suggest_float('lr', 1e-4, 5e-3, log=True),
        'weight_decay':    trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
        'focal_gamma':     trial.suggest_float('focal_gamma', 0.0, 2.5),
    }
    score, _, _, _ = train_one(params, TRIAL_MAX_EPOCHS, TRIAL_PATIENCE,
                                trial_id=trial.number, save_ckpt=False, verbose=False)
    return score

db_path = str(Path(SAVE_DIR) / 'gat_optuna.db')
study = optuna.create_study(
    study_name='gat_binary',
    direction='maximize',
    sampler=TPESampler(seed=RANDOM_SEED),
    storage=f'sqlite:///{db_path}',
    load_if_exists=True,
)

print(f'\nStarting Optuna: {N_TRIALS} trials × up to {TRIAL_MAX_EPOCHS} epochs each')
t0 = time.time()
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
print(f'Optuna finished in {(time.time()-t0)/60:.1f} min')

best_params = study.best_trial.params
print(f'\nBest trial #{study.best_trial.number}')
print(f'Best val {SELECTION_METRIC}: {study.best_trial.value:.4f}')
print('Best params:', best_params)

trials_df = study.trials_dataframe()
trials_df.to_csv(str(Path(SAVE_DIR) / 'gat_optuna_trials.csv'), index=False)
print('All trials saved.')

# ── FINAL TRAINING ────────────────────────────────────────────────────────────
print(f'\n{"="*60}')
print(f'Final training with best params (up to {FINAL_MAX_EPOCHS} epochs)...')

best_score, history_df, best_ckpt, best_state = train_one(
    best_params, FINAL_MAX_EPOCHS, FINAL_PATIENCE,
    trial_id='final', save_ckpt=True, verbose=True,
)

history_df.to_csv(str(Path(SAVE_DIR) / 'gat_optuna_training_history.csv'), index=False)
print(f'\nBest val {SELECTION_METRIC}: {best_score:.4f}')

# ── FINAL EVALUATION ─────────────────────────────────────────────────────────
ckpt = torch.load(best_ckpt, map_location=DEVICE, weights_only=False)
cfg  = ckpt['config']
best_model = GATBinaryClassifier(
    in_channels=cfg['in_channels'], hidden_channels=cfg['hidden_channels'],
    heads=cfg['heads'], num_layers=cfg['num_layers'], dropout=cfg['dropout'],
).to(DEVICE)
best_model.load_state_dict(ckpt['model_state_dict'])
best_model.eval()

with torch.no_grad():
    logits_all = best_model(data, edge_index=data.edge_index)
    prob_all   = torch.softmax(logits_all, -1)[:, 1]

# Val threshold tuning (one final time)
p_val = prob_all[data.val_mask].cpu().numpy()
y_val = data.y[data.val_mask].cpu().numpy()
best_th, best_val_f1 = tune_threshold(p_val, y_val)
print(f'\nTuned threshold: {best_th:.3f}  val {SELECTION_METRIC}={best_val_f1:.4f}')

# Test evaluation
p_test = prob_all[data.test_mask].cpu().numpy()
y_test = data.y[data.test_mask].cpu().numpy()
pred_05  = (p_test >= 0.5).astype(int)
pred_tun = (p_test >= best_th).astype(int)

print(f'\nTest (th=0.5):')
m05 = compute_metrics(y_test, pred_05)
print(f"  acc={m05['acc']:.4f}  balanced_acc={m05['balanced_acc']:.4f}  f1_macro={m05['f1_macro']:.4f}")
print(f"  precision_0={precision_score(y_test,pred_05,pos_label=0,zero_division=0):.4f}  "
      f"recall_0={recall_score(y_test,pred_05,pos_label=0,zero_division=0):.4f}  "
      f"f1_0={m05['f1_0']:.4f}")

print(f'\nTest (th={best_th:.3f}):')
mt = compute_metrics(y_test, pred_tun)
print(f"  acc={mt['acc']:.4f}  balanced_acc={mt['balanced_acc']:.4f}  f1_macro={mt['f1_macro']:.4f}")
print(f"  precision_0={precision_score(y_test,pred_tun,pos_label=0,zero_division=0):.4f}  "
      f"recall_0={recall_score(y_test,pred_tun,pos_label=0,zero_division=0):.4f}  "
      f"f1_0={mt['f1_0']:.4f}")

print('\nTest confusion matrix:')
print(confusion_matrix(y_test, pred_tun, labels=[0, 1]))
print('\nTest classification report:')
print(classification_report(y_test, pred_tun, digits=4, zero_division=0))

# ── PLOTS ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('GAT Optuna — Final Training Curves', fontweight='bold')
axes[0].plot(history_df['epoch'], history_df['train_loss'], color='#E07B54', lw=1.5)
axes[0].set_title('Training Loss'); axes[0].set_xlabel('Epoch')
axes[1].plot(history_df['epoch'], history_df['train_f1_macro'], color='#4C72B0', lw=1.5, label='Train')
axes[1].plot(history_df['epoch'], history_df['val_f1_macro'],   color='#E07B54', lw=1.5, ls='--', label='Val')
axes[1].set_title('Macro-F1'); axes[1].set_xlabel('Epoch'); axes[1].legend(fontsize=8)
axes[2].plot(history_df['epoch'], history_df['lr'], color='#55A868', lw=1.5)
axes[2].set_title('Learning Rate'); axes[2].set_xlabel('Epoch')
for ax in axes:
    ax.grid(True, alpha=0.3, ls='--'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
fig.savefig(str(Path(SAVE_DIR) / 'gat_optuna_training_curves.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# Optuna trial history plot
fig2, ax2 = plt.subplots(figsize=(9, 4))
trial_vals = [t.value for t in study.trials if t.value is not None]
ax2.plot(range(len(trial_vals)), trial_vals, 'o', color='#4C72B0', ms=4, alpha=0.6)
ax2.axhline(study.best_trial.value, color='#E07B54', ls='--', lw=1.5,
            label=f'Best={study.best_trial.value:.4f}')
ax2.set_xlabel('Trial'); ax2.set_ylabel(f'Val {SELECTION_METRIC}')
ax2.set_title('Optuna Trial History'); ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3, ls='--')
plt.tight_layout()
fig2.savefig(str(Path(SAVE_DIR) / 'gat_optuna_trial_history.png'), dpi=150, bbox_inches='tight')
plt.close(fig2)
print('\nPlots saved. Done.')
