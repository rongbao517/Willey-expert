# -*- coding: utf-8 -*-
"""
DualRNN Optuna — final training only.
Loads best params from existing SQLite study, trains 200 epochs, reports test metrics.
Completely standalone — does NOT import dual_rnn_optuna.py.
"""

import os, ast, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import optuna

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix,
)

# ── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH  = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR  = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_dual_rnn_optuna'
DB_PATH   = f'{SAVE_DIR}/dual_rnn_optuna.db'

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42
MAX_EPOCHS  = 200
PATIENCE    = 35
SELECTION_METRIC = 'f1_macro'
SPLIT_MODE  = 'time'
TEST_SIZE   = 0.2
VAL_SIZE    = 0.2
LABEL_MAP   = {0: 0, 1: 1, 2: 1}

LAT_COL            = 'Latitude'
LON_COL_CANDIDATES = ['Longtitude', 'Longitude']
GRID_COL           = 'Grid ID'
MONTH_COL          = 'month'
LABEL_COL          = 'label'
SEQ_COL_TC         = 'Traffic Congestion'
SEQ_COL_DM         = 'Demand'
BINARY_LABEL_COL   = '_binary_label'

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')

# ── SEED ────────────────────────────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

# ── DATA HELPERS ─────────────────────────────────────────────────────────────
def resolve_lon(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError('Longitude not found')

def get_static_cols(df):
    lon = resolve_lon(df)
    cols = [LAT_COL, lon, 'Area Type', 'Dist_km', 'Avg_House_Price',
            'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
            'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    return [c for c in cols if c in df.columns]

def load_df(path):
    df = pd.read_csv(path); df.columns = [str(c).strip() for c in df.columns]
    df[BINARY_LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BINARY_LABEL_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BINARY_LABEL_COL] = df[BINARY_LABEL_COL].astype(int)
    return df

def try_eval(x):
    if isinstance(x, (list, np.ndarray)): return list(x)
    try: return ast.literal_eval(str(x))
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in try_eval(v)]
    return np.asarray(arr[:L] if len(arr) >= L else arr + [0.]*(L-len(arr)), dtype=np.float32)

def _split_once(idx, labels, ts, seed):
    idx = np.asarray(idx)
    ll  = np.asarray(labels).astype(int)[idx]
    cnt = np.bincount(ll, minlength=2)
    st  = ll if (len(np.unique(ll)) == 2 and np.all(cnt >= 2)) else None
    try:    return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True, stratify=st)
    except: return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True)

def time_split(df):
    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_te = max(1, int(np.ceil(len(months)*TEST_SIZE)))
    n_va = max(1, int(np.ceil(len(months)*VAL_SIZE)))
    if len(months) >= n_te+n_va+1:
        te_m = set(months[-n_te:]); va_m = set(months[-(n_te+n_va):-n_te])
        tr_m = set(months[:-(n_te+n_va)])
        tr = df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
        va = df.index[df[MONTH_COL].isin(va_m)].to_numpy()
        te = df.index[df[MONTH_COL].isin(te_m)].to_numpy()
        if min(len(tr),len(va),len(te)) > 0:
            print(f'Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')
            return tr, va, te
    labels = df[BINARY_LABEL_COL].values.astype(int)
    all_idx = np.arange(len(df))
    tv, te = _split_once(all_idx, labels, TEST_SIZE, RANDOM_SEED)
    vr = min(max(VAL_SIZE/max(1e-12, 1-TEST_SIZE), 1e-6), 1-1e-6)
    tr, va = _split_once(tv, labels, vr, RANDOM_SEED+1)
    return tr, va, te

# ── DATASET ──────────────────────────────────────────────────────────────────
class UAMSeqDataset(Dataset):
    def __init__(self, df, sc, L, scaler):
        self.tc = np.stack([to_fixed(x, L) for x in df[SEQ_COL_TC]])
        self.dm = np.stack([to_fixed(x, L) for x in df[SEQ_COL_DM]])
        raw = df[sc].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
        self.st = scaler.transform(raw).astype(np.float32)
        self.y  = df[BINARY_LABEL_COL].astype(int).values
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return (torch.tensor(self.tc[i]).unsqueeze(-1),
                torch.tensor(self.dm[i]).unsqueeze(-1),
                torch.tensor(self.st[i]),
                torch.tensor(self.y[i]).long())

# ── MODEL ────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer('weight', weight); self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()

class DualRNNClassifier(nn.Module):
    def __init__(self, rnn_type, hidden_size, num_layers, bidirectional,
                 dropout, static_dim, mlp_hidden, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type == 'lstm' else nn.GRU
        kw  = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                   dropout=dropout if num_layers > 1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw); self.rnn_dm = RNN(1, hidden_size, **kw)
        rod = hidden_size*(2 if bidirectional else 1)
        self.mlp = nn.Sequential(
            nn.Linear(rod*2+static_dim, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden//2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden//2, num_classes))
    def forward(self, tc, dm, st):
        return self.mlp(torch.cat([self.rnn_tc(tc)[0][:,-1,:],
                                   self.rnn_dm(dm)[0][:,-1,:], st], 1))

# ── METRICS ──────────────────────────────────────────────────────────────────
def compute_metrics(yt, yp):
    yt, yp = np.asarray(yt).astype(int), np.asarray(yp).astype(int)
    return {'acc': accuracy_score(yt,yp), 'balanced_acc': balanced_accuracy_score(yt,yp),
            'f1_0': f1_score(yt,yp,pos_label=0,zero_division=0),
            'f1_pos': f1_score(yt,yp,pos_label=1,zero_division=0),
            'f1_macro': f1_score(yt,yp,average='macro',zero_division=0)}

@torch.no_grad()
def find_threshold(model, loader):
    model.eval()
    probs, gts = [], []
    for tc, dm, st, y in loader:
        tc, dm, st = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)
        probs.append(torch.softmax(model(tc,dm,st),1)[:,1].cpu().numpy()); gts.append(y.numpy())
    p = np.concatenate(probs); yt = np.concatenate(gts)
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(yt, (p>=th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

@torch.no_grad()
def predict(model, loader, th):
    model.eval()
    probs, gts = [], []
    for tc, dm, st, y in loader:
        tc, dm, st = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)
        probs.append(torch.softmax(model(tc,dm,st),1)[:,1].cpu().numpy()); gts.append(y.numpy())
    p = np.concatenate(probs); yt = np.concatenate(gts)
    return yt, (p >= th).astype(int)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print('\nLoading data...')
df = load_df(CSV_PATH)
sc = get_static_cols(df)
tr_idx, va_idx, te_idx = time_split(df)
df_tr = df.iloc[tr_idx].copy().reset_index(drop=True)
df_va = df.iloc[va_idx].copy().reset_index(drop=True)
df_te = df.iloc[te_idx].copy().reset_index(drop=True)
print(f'Train={len(df_tr)}, Val={len(df_va)}, Test={len(df_te)}')

# ── LOAD BEST PARAMS FROM STUDY ───────────────────────────────────────────────
print(f'\nLoading study from {DB_PATH}')
study = optuna.load_study(study_name='dual_rnn_binary', storage=f'sqlite:///{DB_PATH}')
complete = [t for t in study.trials if t.state.name == 'COMPLETE']
print(f'Complete trials: {len(complete)}')
print(f'Best trial #{study.best_trial.number}  val {SELECTION_METRIC}={study.best_trial.value:.4f}')
best_params = study.best_trial.params
print('Best params:', best_params)

# ── FINAL TRAINING ────────────────────────────────────────────────────────────
set_seed(RANDOM_SEED)
L  = best_params['fixed_len']
bs = best_params['batch_size']

scaler = StandardScaler().fit(
    df_tr[sc].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values)

tr_loader = DataLoader(UAMSeqDataset(df_tr, sc, L, scaler), batch_size=bs, shuffle=True)
va_loader = DataLoader(UAMSeqDataset(df_va, sc, L, scaler), batch_size=bs, shuffle=False)
te_loader = DataLoader(UAMSeqDataset(df_te, sc, L, scaler), batch_size=bs, shuffle=False)

static_dim = UAMSeqDataset(df_va, sc, L, scaler).st.shape[1]

cls_w  = compute_class_weight('balanced', classes=np.array([0,1]),
                               y=df_tr[BINARY_LABEL_COL].astype(int).values)
weight = torch.tensor(cls_w, dtype=torch.float32, device=DEVICE)
gamma  = float(best_params.get('focal_gamma', 2.0))
criterion = FocalLoss(weight=weight, gamma=gamma)

model = DualRNNClassifier(
    rnn_type=best_params['rnn_type'], hidden_size=best_params['hidden_size'],
    num_layers=best_params['num_layers'], bidirectional=best_params['bidirectional'],
    dropout=best_params['dropout'], static_dim=static_dim,
    mlp_hidden=best_params['mlp_hidden'],
).to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(),
                               lr=best_params['lr'], weight_decay=best_params['weight_decay'])
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=MAX_EPOCHS, eta_min=best_params['lr']*0.01)

print(f'\nFinal training: up to {MAX_EPOCHS} epochs, patience={PATIENCE}')
best_score, best_epoch, best_state, best_threshold = -1., -1, None, 0.5
no_improve = 0
history = []

for ep in range(1, MAX_EPOCHS + 1):
    model.train()
    total_loss, n = 0., 0
    for tc, dm, st, y in tr_loader:
        tc, dm, st, y = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(tc,dm,st), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()*len(y); n += len(y)
    scheduler.step()

    th, score = find_threshold(model, va_loader)
    history.append({'epoch': ep, 'train_loss': total_loss/max(1,n),
                    'lr': scheduler.get_last_lr()[0],
                    'val_f1_macro': score, 'val_threshold': th})

    if score > best_score:
        best_score, best_epoch, best_threshold = score, ep, th
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1

    if ep == 1 or ep % 10 == 0:
        print(f"Epoch {ep:03d} | loss={total_loss/max(1,n):.4f} | lr={scheduler.get_last_lr()[0]:.2e} "
              f"| val_f1={score:.4f} (th={th:.3f}) | no_improve={no_improve}/{PATIENCE}")

    if no_improve >= PATIENCE:
        print(f"Early stop @ epoch {ep}. Best epoch {best_epoch}, val f1={best_score:.4f}")
        break

history_df = pd.DataFrame(history)

# Save checkpoint
ckpt_path = str(Path(SAVE_DIR) / f'dual_rnn_optuna_final_val_{SELECTION_METRIC}_{best_score:.4f}.pt')
torch.save({'model_state_dict': best_state, 'params': best_params, 'static_cols': sc,
            'label_map': LABEL_MAP, 'split_mode': SPLIT_MODE,
            'best_epoch': best_epoch, 'best_val_score': best_score,
            'best_threshold': best_threshold, 'focal_gamma': gamma,
            'csv_path': CSV_PATH}, ckpt_path)
history_df.to_csv(str(Path(SAVE_DIR) / 'dual_rnn_optuna_training_history.csv'), index=False)
print(f'\nCheckpoint: {ckpt_path}')

# ── EVALUATION ────────────────────────────────────────────────────────────────
model.load_state_dict(best_state)
y_val,  p_val  = predict(model, va_loader,  best_threshold)
y_test, p_test = predict(model, te_loader,  best_threshold)

print(f'\nBest epoch: {best_epoch}  threshold: {best_threshold:.3f}')
print('Val  metrics:', compute_metrics(y_val,  p_val))
print('Test metrics:', compute_metrics(y_test, p_test))
print('\nTest confusion matrix:')
print(confusion_matrix(y_test, p_test, labels=[0,1]))
print('\nTest classification report:')
print(classification_report(y_test, p_test, digits=4, zero_division=0))

# ── PLOTS ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('DualRNN Optuna — Final Training Curves', fontweight='bold')
axes[0].plot(history_df['epoch'], history_df['train_loss'], color='#E07B54', lw=1.5)
axes[0].set_title('Loss'); axes[0].set_xlabel('Epoch')
axes[1].plot(history_df['epoch'], history_df['val_f1_macro'], color='#4C72B0', lw=1.5, label='Val F1 (tuned th)')
axes[1].set_title('Val Macro-F1'); axes[1].set_xlabel('Epoch'); axes[1].legend(fontsize=8)
axes[2].plot(history_df['epoch'], history_df['lr'], color='#55A868', lw=1.5)
axes[2].set_title('Learning Rate'); axes[2].set_xlabel('Epoch')
for ax in axes:
    ax.grid(True, alpha=0.3, ls='--'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
fig.savefig(str(Path(SAVE_DIR) / 'dual_rnn_optuna_training_curves.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('Curves saved. Done.')
