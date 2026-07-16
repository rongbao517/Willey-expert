# -*- coding: utf-8 -*-
"""
CM-DualRNN (Cross-Modal Dual RNN) — Optuna hyperparameter search + final training.

Architecture improvements over baseline DualRNN:
  1. Temporal Attention Pooling  — attention over all time steps instead of last-only
  2. Cross-Modal Gating          — learned gate weights TC vs DM using static context
  3. Static Feature Encoder      — LayerNorm + projection for static features

These are the core innovations of AGG-DGRU minus the spatial graph component.
"""

import os, ast, random, time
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
from optuna.samplers import TPESampler

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix,
    precision_score, recall_score,
)

# ── CONFIG ──────────────────────────────────────────────────────────────────
CSV_PATH = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_cm_dualrnn'

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
RANDOM_SEED = 42

N_TRIALS          = 60
TRIAL_MAX_EPOCHS  = 60
TRIAL_PATIENCE    = 12
FINAL_MAX_EPOCHS  = 200
FINAL_PATIENCE    = 35

SELECTION_METRIC = 'f1_macro'
SPLIT_MODE = 'time'; TEST_SIZE = 0.2; VAL_SIZE = 0.2
LABEL_MAP  = {0: 0, 1: 1, 2: 1}

LAT_COL            = 'Latitude'
LON_COL_CANDIDATES = ['Longtitude', 'Longitude']
GRID_COL           = 'Grid ID'
MONTH_COL          = 'month'
LABEL_COL          = 'label'
SEQ_COL_TC         = 'Traffic Congestion'
SEQ_COL_DM         = 'Demand'
BIN_COL            = '_binary_label'

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')
print(f'N_TRIALS={N_TRIALS}, TRIAL_MAX_EPOCHS={TRIAL_MAX_EPOCHS}, FINAL_MAX_EPOCHS={FINAL_MAX_EPOCHS}')

# ── SEED ────────────────────────────────────────────────────────────────────
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

# ── DATA ─────────────────────────────────────────────────────────────────────
def resolve_lon(df):
    for c in LON_COL_CANDIDATES:
        if c in df.columns: return c

def get_static_cols(df):
    lon = resolve_lon(df)
    cols = [LAT_COL, lon, 'Area Type', 'Dist_km', 'Avg_House_Price',
            'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
            'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    return [c for c in cols if c in df.columns]

def load_df(path):
    df = pd.read_csv(path); df.columns = [str(c).strip() for c in df.columns]
    df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BIN_COL, SEQ_COL_TC, SEQ_COL_DM]).copy().reset_index(drop=True)
    df[BIN_COL] = df[BIN_COL].astype(int); return df

def try_eval(x):
    if isinstance(x, (list, np.ndarray)): return list(x)
    try: return ast.literal_eval(str(x))
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in try_eval(v)]
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

def _split_once(idx, labels, ts, seed):
    idx = np.asarray(idx); ll = np.asarray(labels).astype(int)[idx]
    cnt = np.bincount(ll, minlength=2); st = ll if (len(np.unique(ll))==2 and np.all(cnt>=2)) else None
    try:    return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True, stratify=st)
    except: return train_test_split(idx, test_size=ts, random_state=seed, shuffle=True)

def time_split(df):
    months = sorted(df[MONTH_COL].dropna().unique().tolist())
    n_te=max(1,int(np.ceil(len(months)*TEST_SIZE))); n_va=max(1,int(np.ceil(len(months)*VAL_SIZE)))
    if len(months)>=n_te+n_va+1:
        te_m=set(months[-n_te:]); va_m=set(months[-(n_te+n_va):-n_te]); tr_m=set(months[:-(n_te+n_va)])
        tr=df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
        va=df.index[df[MONTH_COL].isin(va_m)].to_numpy()
        te=df.index[df[MONTH_COL].isin(te_m)].to_numpy()
        if min(len(tr),len(va),len(te))>0:
            print(f'Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')
            return tr,va,te
    labels=df[BIN_COL].values.astype(int); all_idx=np.arange(len(df))
    tv,te=_split_once(all_idx,labels,TEST_SIZE,RANDOM_SEED)
    vr=min(max(VAL_SIZE/max(1e-12,1-TEST_SIZE),1e-6),1-1e-6)
    tr,va=_split_once(tv,labels,vr,RANDOM_SEED+1); return tr,va,te

class UAMSeqDataset(Dataset):
    def __init__(self, df_s, sc, L, scaler):
        self.tc=np.stack([to_fixed(x,L) for x in df_s[SEQ_COL_TC]])
        self.dm=np.stack([to_fixed(x,L) for x in df_s[SEQ_COL_DM]])
        raw=df_s[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
        self.st=scaler.transform(raw).astype(np.float32)
        self.y=df_s[BIN_COL].astype(int).values
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        return (torch.tensor(self.tc[i]).unsqueeze(-1),
                torch.tensor(self.dm[i]).unsqueeze(-1),
                torch.tensor(self.st[i]),
                torch.tensor(self.y[i]).long())

# ── MODEL ─────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__(); self.register_buffer('weight', weight); self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        return ((1-torch.exp(-ce))**self.gamma * ce).mean()

class TemporalAttentionPooling(nn.Module):
    """Attention-weighted sum over time steps."""
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
    def forward(self, x):           # x: [B, T, d]
        w = torch.softmax(self.score(x).squeeze(-1), dim=1)   # [B, T]
        return (x * w.unsqueeze(-1)).sum(dim=1)                # [B, d]

class CMDualRNNClassifier(nn.Module):
    """
    Cross-Modal DualRNN:
      - Dual RNN encoders (TC + DM)
      - Temporal attention pooling over all time steps
      - Cross-modal gating: gate = σ(W · [emb_tc, emb_dm, emb_st])
      - fused = gate * emb_tc + (1-gate) * emb_dm
      - MLP classifier on (fused || emb_st)
    """
    def __init__(self, rnn_type, hidden_size, num_layers, bidirectional,
                 dropout, static_dim, mlp_hidden, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type == 'lstm' else nn.GRU
        kw  = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                   dropout=dropout if num_layers > 1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)

        rod = hidden_size * (2 if bidirectional else 1)

        # Temporal attention pooling
        self.pool_tc = TemporalAttentionPooling(rod)
        self.pool_dm = TemporalAttentionPooling(rod)

        # Static feature encoder
        self.static_encoder = nn.Sequential(
            nn.LayerNorm(static_dim),
            nn.Linear(static_dim, rod),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Cross-modal gate (uses all three embeddings as context)
        self.cross_modal_gate = nn.Sequential(
            nn.Linear(rod * 3, rod),
            nn.Sigmoid(),
        )

        # Classifier on (fused || static)
        self.classifier = nn.Sequential(
            nn.Linear(rod * 2, mlp_hidden),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden // 2, num_classes),
        )

    def forward(self, tc, dm, st):
        # Encode each modality with temporal attention pooling
        emb_tc = self.pool_tc(self.rnn_tc(tc)[0])   # [B, rod]
        emb_dm = self.pool_dm(self.rnn_dm(dm)[0])   # [B, rod]
        emb_st = self.static_encoder(st)              # [B, rod]

        # Cross-modal gate: learns context-dependent TC/DM balance
        gate   = self.cross_modal_gate(torch.cat([emb_tc, emb_dm, emb_st], dim=-1))
        fused  = gate * emb_tc + (1.0 - gate) * emb_dm   # [B, rod]

        return self.classifier(torch.cat([fused, emb_st], dim=-1))

# ── TRAIN / EVAL HELPERS ──────────────────────────────────────────────────────
def compute_metrics(yt, yp):
    yt, yp = np.asarray(yt).astype(int), np.asarray(yp).astype(int)
    return {
        'acc':          float(accuracy_score(yt, yp)),
        'balanced_acc': float(balanced_accuracy_score(yt, yp)),
        'f1_macro':     float(f1_score(yt, yp, average='macro', zero_division=0)),
        'f1_0':         float(f1_score(yt, yp, pos_label=0, zero_division=0)),
        'f1_pos':       float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        'precision_0':  float(precision_score(yt, yp, pos_label=0, zero_division=0)),
        'recall_0':     float(recall_score(yt, yp, pos_label=0, zero_division=0)),
    }

@torch.no_grad()
def find_threshold(model, loader):
    model.eval(); probs, gts = [], []
    for tc, dm, st, y in loader:
        tc, dm, st = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)
        probs.append(torch.softmax(model(tc,dm,st),1)[:,1].cpu().numpy())
        gts.append(y.numpy())
    p = np.concatenate(probs); yt = np.concatenate(gts)
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(yt, (p>=th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

@torch.no_grad()
def predict(model, loader, th):
    model.eval(); probs, gts = [], []
    for tc, dm, st, y in loader:
        tc, dm, st = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE)
        probs.append(torch.softmax(model(tc,dm,st),1)[:,1].cpu().numpy())
        gts.append(y.numpy())
    p = np.concatenate(probs); yt = np.concatenate(gts)
    return yt, (p >= th).astype(int)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print('\nLoading data...')
df = load_df(CSV_PATH); sc = get_static_cols(df)
tr_idx, va_idx, te_idx = time_split(df)
df_tr=df.iloc[tr_idx].copy().reset_index(drop=True)
df_va=df.iloc[va_idx].copy().reset_index(drop=True)
df_te=df.iloc[te_idx].copy().reset_index(drop=True)
print(f'Train={len(df_tr)}, Val={len(df_va)}, Test={len(df_te)}')
print('Train label dist:', np.bincount(df_tr[BIN_COL].values, minlength=2).tolist())

# ── TRAIN FUNCTION ────────────────────────────────────────────────────────────
def train_one(params, max_epochs, patience, trial_id=None, save_ckpt=False, verbose=False):
    set_seed(RANDOM_SEED + (trial_id if isinstance(trial_id, int) else 0))
    L = params['fixed_len']; bs = params['batch_size']

    scaler = StandardScaler().fit(
        df_tr[sc].apply(pd.to_numeric, errors='coerce')
        .replace([np.inf,-np.inf], np.nan).fillna(0.).values)

    tr_loader = DataLoader(UAMSeqDataset(df_tr, sc, L, scaler), batch_size=bs, shuffle=True)
    va_loader = DataLoader(UAMSeqDataset(df_va, sc, L, scaler), batch_size=bs, shuffle=False)
    te_loader = DataLoader(UAMSeqDataset(df_te, sc, L, scaler), batch_size=bs, shuffle=False)
    static_dim = UAMSeqDataset(df_va, sc, L, scaler).st.shape[1]

    model = CMDualRNNClassifier(
        rnn_type=params['rnn_type'], hidden_size=params['hidden_size'],
        num_layers=params['num_layers'], bidirectional=params['bidirectional'],
        dropout=params['dropout'], static_dim=static_dim,
        mlp_hidden=params['mlp_hidden'],
    ).to(DEVICE)

    cls_w = compute_class_weight('balanced', classes=np.array([0,1]),
                                  y=df_tr[BIN_COL].values)
    criterion = FocalLoss(weight=torch.tensor(cls_w, dtype=torch.float32, device=DEVICE),
                          gamma=params.get('focal_gamma', 2.0))
    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=params['lr'], weight_decay=params['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=params['lr'] * 0.01)

    best_score, best_epoch, best_state, best_threshold = -1., -1, None, 0.5
    no_improve = 0; history = []

    for ep in range(1, max_epochs+1):
        model.train(); total, n = 0., 0
        for tc, dm, st, y in tr_loader:
            tc, dm, st, y = tc.to(DEVICE), dm.to(DEVICE), st.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(); loss = criterion(model(tc,dm,st), y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); total += loss.item()*len(y); n += len(y)
        scheduler.step()

        th, score = find_threshold(model, va_loader)
        history.append({'epoch':ep, 'train_loss':total/max(1,n),
                        'lr':scheduler.get_last_lr()[0],
                        'val_f1_macro':score, 'val_threshold':th})

        if score > best_score:
            best_score, best_epoch, best_threshold = score, ep, th
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (ep==1 or ep%10==0):
            print(f"Epoch {ep:03d} | loss={total/max(1,n):.4f} | lr={scheduler.get_last_lr()[0]:.2e} "
                  f"| val_f1={score:.4f} (th={th:.3f}) | no_improve={no_improve}/{patience}")

        if no_improve >= patience:
            if verbose: print(f"Early stop @ epoch {ep}. Best epoch {best_epoch}, val f1={best_score:.4f}")
            break

    ckpt_path = None
    if save_ckpt and best_state is not None:
        tag  = f'trial{trial_id}' if isinstance(trial_id, int) else str(trial_id)
        name = f'cm_dualrnn_{tag}_val_{SELECTION_METRIC}_{best_score:.4f}.pt'
        ckpt_path = str(Path(SAVE_DIR) / name)
        torch.save({
            'model_state_dict': best_state, 'params': params,
            'static_cols': sc, 'label_map': LABEL_MAP,
            'split_mode': SPLIT_MODE, 'best_epoch': best_epoch,
            'best_val_score': best_score, 'best_threshold': best_threshold,
            'focal_gamma': params.get('focal_gamma', 2.0),
            'csv_path': CSV_PATH,
        }, ckpt_path)

    return best_score, pd.DataFrame(history), ckpt_path, best_threshold

# ── OPTUNA ────────────────────────────────────────────────────────────────────
def objective(trial):
    params = {
        'rnn_type':     trial.suggest_categorical('rnn_type',     ['gru', 'lstm']),
        'hidden_size':  trial.suggest_categorical('hidden_size',  [32, 64, 96, 128]),
        'num_layers':   trial.suggest_int('num_layers',           1, 3),
        'bidirectional':trial.suggest_categorical('bidirectional',[True, False]),
        'dropout':      trial.suggest_float('dropout',            0.05, 0.4),
        'mlp_hidden':   trial.suggest_categorical('mlp_hidden',   [128, 192, 256]),
        'lr':           trial.suggest_float('lr',                 1e-4, 5e-3, log=True),
        'weight_decay': trial.suggest_float('weight_decay',       1e-6, 1e-3, log=True),
        'batch_size':   trial.suggest_categorical('batch_size',   [128, 256]),
        'fixed_len':    trial.suggest_categorical('fixed_len',    [32, 48]),
        'focal_gamma':  trial.suggest_float('focal_gamma',        1.0, 3.0),
    }
    score, _, _, _ = train_one(params, TRIAL_MAX_EPOCHS, TRIAL_PATIENCE,
                                trial_id=trial.number, save_ckpt=False, verbose=False)
    return score

db_path = str(Path(SAVE_DIR) / 'cm_dualrnn_optuna.db')
study = optuna.create_study(
    study_name='cm_dualrnn', direction='maximize',
    sampler=TPESampler(seed=RANDOM_SEED),
    storage=f'sqlite:///{db_path}', load_if_exists=True,
)

print(f'\nStarting Optuna: {N_TRIALS} trials × up to {TRIAL_MAX_EPOCHS} epochs')
t0 = time.time()
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
print(f'Optuna finished in {(time.time()-t0)/60:.1f} min')

best_params = study.best_trial.params
print(f'\nBest trial #{study.best_trial.number}  val {SELECTION_METRIC}={study.best_trial.value:.4f}')
print('Best params:', best_params)

trials_df = study.trials_dataframe()
trials_df.to_csv(str(Path(SAVE_DIR)/'cm_optuna_trials.csv'), index=False)
print('All trials saved.')

# ── FINAL TRAINING ────────────────────────────────────────────────────────────
print(f'\n{"="*60}')
print(f'Final training ({FINAL_MAX_EPOCHS} epochs, patience={FINAL_PATIENCE})...')
best_score, history_df, best_ckpt, best_threshold = train_one(
    best_params, FINAL_MAX_EPOCHS, FINAL_PATIENCE,
    trial_id='final', save_ckpt=True, verbose=True,
)
history_df.to_csv(str(Path(SAVE_DIR)/'cm_dualrnn_training_history.csv'), index=False)
print(f'\nBest val {SELECTION_METRIC}: {best_score:.4f}  threshold: {best_threshold:.3f}')

# ── FINAL EVALUATION ──────────────────────────────────────────────────────────
ckpt = torch.load(best_ckpt, map_location=DEVICE, weights_only=False)
pp   = ckpt['params']; L = pp['fixed_len']
scaler2 = StandardScaler().fit(
    df_tr[ckpt['static_cols']].apply(pd.to_numeric,errors='coerce')
    .replace([np.inf,-np.inf],np.nan).fillna(0.).values)

def make_loader(df_s):
    ds = UAMSeqDataset(df_s, ckpt['static_cols'], L, scaler2)
    return DataLoader(ds, batch_size=pp['batch_size'], shuffle=False), ds

va_ldr, ds_va = make_loader(df_va)
te_ldr, ds_te = make_loader(df_te)

final_model = CMDualRNNClassifier(
    rnn_type=pp['rnn_type'], hidden_size=pp['hidden_size'],
    num_layers=pp['num_layers'], bidirectional=pp['bidirectional'],
    dropout=pp['dropout'], static_dim=ds_va.st.shape[1],
    mlp_hidden=pp['mlp_hidden'],
).to(DEVICE)
final_model.load_state_dict(ckpt['model_state_dict'])

y_val,  p_val  = predict(final_model, va_ldr, best_threshold)
y_test, p_test = predict(final_model, te_ldr, best_threshold)

val_m  = compute_metrics(y_val,  p_val)
test_m = compute_metrics(y_test, p_test)
n_params = sum(x.numel() for x in final_model.parameters())

print(f'\n{"="*60}')
print(f'CM-DualRNN Final Results')
print(f'{"="*60}')
print(f'Model params: {n_params:,}')
print(f'Best epoch: {ckpt["best_epoch"]}  threshold: {best_threshold:.3f}')
print(f'Val  metrics: {val_m}')
print(f'Test metrics: {test_m}')
print(f'\nTest confusion matrix:')
print(confusion_matrix(y_test, p_test, labels=[0,1]))
print(f'\nTest classification report:')
print(classification_report(y_test, p_test, digits=4, zero_division=0))

print(f'\n{"="*60}')
print(f'COMPARISON vs DualRNN baseline (test f1_macro=0.9981):')
print(f'  CM-DualRNN test f1_macro = {test_m["f1_macro"]:.4f}')
delta = test_m["f1_macro"] - 0.9981
print(f'  Δ = {delta:+.4f}  ({"↑ improvement" if delta>0 else "↓ degradation"})')

# ── TRAINING CURVES ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle('CM-DualRNN Training Curves', fontsize=13, fontweight='bold')
axes[0].plot(history_df['epoch'], history_df['train_loss'], color='#E07B54', lw=1.8)
axes[0].set_title('Training Loss'); axes[0].set_xlabel('Epoch')
axes[1].plot(history_df['epoch'], history_df['val_f1_macro'], color='#4C72B0', lw=1.8, label='Val F1 (tuned th)')
axes[1].axhline(0.9981, color='gray', ls='--', lw=1.2, label='DualRNN baseline')
axes[1].set_title('Val Macro-F1'); axes[1].set_xlabel('Epoch'); axes[1].legend(fontsize=8)
axes[2].plot(history_df['epoch'], history_df['lr'], color='#55A868', lw=1.8)
axes[2].set_title('Learning Rate'); axes[2].set_xlabel('Epoch')
for ax in axes:
    ax.grid(True, alpha=0.3, ls='--'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
fig_path = str(Path(SAVE_DIR)/'cm_dualrnn_training_curves.png')
fig.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close(fig)

# Optuna trial history
fig2, ax2 = plt.subplots(figsize=(9,4))
trial_vals = [t.value for t in study.trials if t.value is not None]
ax2.plot(range(len(trial_vals)), trial_vals, 'o', color='#4C72B0', ms=4, alpha=0.6)
ax2.axhline(study.best_trial.value, color='#E07B54', ls='--', lw=1.5,
            label=f'Best={study.best_trial.value:.4f}')
ax2.set_xlabel('Trial'); ax2.set_ylabel(f'Val {SELECTION_METRIC}')
ax2.set_title('Optuna Trial History'); ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3, ls='--')
plt.tight_layout()
fig2.savefig(str(Path(SAVE_DIR)/'cm_dualrnn_optuna_trials.png'), dpi=150, bbox_inches='tight')
plt.close(fig2)
print(f'\nPlots saved. Done.')
