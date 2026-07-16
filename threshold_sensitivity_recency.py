# -*- coding: utf-8 -*-
"""
Threshold sensitivity analysis for the Recency-biased AGG-DGRU model
(checkpoint: saved_models_agg_improved_v2/agg_dgru_recency_best.pt, time split).

Sweeps the classification threshold over [0.01, 0.99] and reports
Accuracy, Precision (class 0), Recall (class 0), F1 (class 0), Macro-F1
on the held-out test set (months 10-12).
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score,
)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
CSV_PATH = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
CKPT     = '/home/b5by/zhirong.b5by/work/willey revise/saved_models_agg_improved_v2/agg_dgru_recency_best.pt'
OUT_DIR  = Path('/home/b5by/zhirong.b5by/work/willey revise/sensitivity_figs')
OUT_DIR.mkdir(exist_ok=True)

DEVICE      = 'cpu'
K_NEIGHBORS = 8
MAX_FIXED_LEN = 64

LABEL_MAP = {0:0, 1:1, 2:1}
LAT_COL   = 'Latitude'; LON_CANDS = ['Longtitude','Longitude']
GRID_COL  = 'Grid ID';  MONTH_COL = 'month'; LABEL_COL = 'label'
SEQ_TC    = 'Traffic Congestion'; SEQ_DM = 'Demand'
BIN_COL   = '_binary_label'

# ═══════════════════════════════════════════════════════════════════════════════
# UTILS
# ═══════════════════════════════════════════════════════════════════════════════
def resolve_lon(df):
    for c in LON_CANDS:
        if c in df.columns: return c
    raise ValueError('Longitude not found')

def parse_list(v):
    if isinstance(v, (list, np.ndarray)): return list(v)
    try:
        p = ast.literal_eval(str(v))
        return p if isinstance(p, (list,tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = [float(x) for x in parse_list(v)]
    return np.asarray(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

def load_df():
    df = pd.read_csv(CSV_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BIN_COL, SEQ_TC, SEQ_DM]).copy().reset_index(drop=True)
    df[BIN_COL] = df[BIN_COL].astype(int)
    return df

def compute_metrics(y_true, y_pred):
    yt, yp = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return dict(
        acc        = accuracy_score(yt, yp),
        prec_0     = precision_score(yt, yp, pos_label=0, zero_division=0),
        rec_0      = recall_score(yt, yp, pos_label=0, zero_division=0),
        f1_0       = f1_score(yt, yp, pos_label=0, zero_division=0),
        f1_macro   = f1_score(yt, yp, average='macro', zero_division=0),
        balanced_acc = balanced_accuracy_score(yt, yp),
    )

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL (Recency-biased AGG-DGRU) — copied from run_recency_train_robust.py
# ═══════════════════════════════════════════════════════════════════════════════
class RecencyBiasedAttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score     = nn.Linear(d, 1)
        self.log_decay = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        T    = x.shape[1]
        pos  = torch.arange(T, device=x.device).float() / T
        base = self.score(x).squeeze(-1)
        bias = torch.sigmoid(self.log_decay) * pos.unsqueeze(0)
        w    = torch.softmax(base + bias, dim=1)
        return (x * w.unsqueeze(-1)).sum(1), w

class GatedSpatialBlock(nn.Module):
    def __init__(self, d, nhead, ff, drop):
        super().__init__()
        hd = d // nhead; self.nhead=nhead; self.hd=hd; self.scale=hd**-.5
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d); self.v=nn.Linear(d,d); self.o=nn.Linear(d,d)
        self.dr=nn.Dropout(drop)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid()); self.d1=nn.Dropout(drop)
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.ffn=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d))
        self.d2=nn.Dropout(drop)
    def _attn(self, x, ni):
        B,N,D=x.shape; K=ni.shape[1]; H,HD=self.nhead,self.hd
        q=self.q(x).view(B,N,H,HD); k=self.k(x).view(B,N,H,HD); v=self.v(x).view(B,N,H,HD)
        valid=ni>=0; idx=ni.clamp(0)
        sc=(q.unsqueeze(2)*k[:,idx]).sum(-1)*self.scale
        sc=sc.masked_fill(~valid.view(1,N,K,1),-1e9)
        a=self.dr(torch.softmax(sc,2))
        return self.o((a.unsqueeze(-1)*v[:,idx]).sum(2).reshape(B,N,D))
    def forward(self, x, ni):
        s=self._attn(self.n1(x), ni)
        x=x+self.d1(self.gate(torch.cat([x,s],-1))*s)
        return x+self.d2(self.ffn(self.n2(x)))

class AGGDGRURecency(nn.Module):
    def __init__(self, num_nodes, static_dim, rnn_type='lstm', hidden_size=64,
                 num_layers=2, bidirectional=True, d_model=128, nhead=2,
                 num_spatial_layers=2, dim_feedforward=192, dropout=0.1, num_classes=2):
        super().__init__()
        RNN = nn.LSTM if rnn_type.lower()=='lstm' else nn.GRU
        rod  = hidden_size*(2 if bidirectional else 1)
        kw   = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                    dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)
        self.pool_tc = RecencyBiasedAttnPool(rod)
        self.pool_dm = RecencyBiasedAttnPool(rod)
        self.static_encoder = nn.Sequential(
            nn.LayerNorm(static_dim), nn.Linear(static_dim, rod), nn.GELU(), nn.Dropout(dropout))
        self.cross_modal_gate = nn.Sequential(nn.Linear(rod*3, rod), nn.Sigmoid())
        self.fusion_proj = nn.Sequential(
            nn.LayerNorm(rod*2), nn.Linear(rod*2, d_model), nn.GELU(), nn.Dropout(dropout))
        self.spatial_blocks = nn.ModuleList([
            GatedSpatialBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))
    def forward(self, x_dyn, x_static, ni):
        B,N,T,_ = x_dyn.shape
        tc=x_dyn[...,0:1].reshape(B*N,T,1); dm=x_dyn[...,1:2].reshape(B*N,T,1)
        st=x_static.reshape(B*N,-1)
        e_tc,_=self.pool_tc(self.rnn_tc(tc)[0]); e_dm,_=self.pool_dm(self.rnn_dm(dm)[0])
        e_st=self.static_encoder(st)
        gate=self.cross_modal_gate(torch.cat([e_tc,e_dm,e_st],-1))
        fused=self.fusion_proj(torch.cat([gate*e_tc+(1-gate)*e_dm,e_st],-1))
        nr=fused.reshape(B,N,-1)
        for b in self.spatial_blocks: nr=b(nr,ni)
        return self.classifier(nr)

# ═══════════════════════════════════════════════════════════════════════════════
# DATA PREPARATION (must match training pipeline exactly — same scalers/splits)
# ═══════════════════════════════════════════════════════════════════════════════
print('Loading and preparing data...')
df = load_df()
lon_col = resolve_lon(df)
ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
p  = ckpt['params']
sc = ckpt['static_cols']
print(f'Rows: {len(df)}  static cols: {len(sc)}')

months = sorted(df[MONTH_COL].unique().tolist())
tr_m = set(months[:6]); va_m = set(months[6:9]); te_m = set(months[9:])
tr_idx = df.index[df[MONTH_COL].isin(tr_m)].to_numpy()
va_idx = df.index[df[MONTH_COL].isin(va_m)].to_numpy()
te_idx = df.index[df[MONTH_COL].isin(te_m)].to_numpy()
print(f'Time split — train {sorted(tr_m)}, val {sorted(va_m)}, test {sorted(te_m)}')

static_raw = df[sc].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
static_scaler = StandardScaler().fit(static_raw[tr_idx])
static_sc     = static_scaler.transform(static_raw).astype(np.float32)

tc_raw = np.stack([to_fixed(v, MAX_FIXED_LEN) for v in df[SEQ_TC]])
dm_raw = np.stack([to_fixed(v, MAX_FIXED_LEN) for v in df[SEQ_DM]])
tc_scaler = StandardScaler().fit(tc_raw[tr_idx].reshape(-1,1))
dm_scaler = StandardScaler().fit(dm_raw[tr_idx].reshape(-1,1))
tc_sc = tc_scaler.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
dm_sc = dm_scaler.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

grid_info = df[[GRID_COL,LAT_COL,lon_col]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
grid_ids  = grid_info[GRID_COL].tolist()
gmap = {g:i for i,g in enumerate(grid_ids)}
mmap = {m:i for i,m in enumerate(months)}
N, D, M = len(grid_ids), len(sc), len(months)
T_EFF   = int(p['fixed_len'])

X_dyn_np    = np.zeros((M,N,MAX_FIXED_LEN,2), dtype=np.float32)
X_static_np = np.zeros((M,N,D),               dtype=np.float32)
y_np        = np.full( (M,N), -1,             dtype=np.int64)
te_mask_np  = np.zeros((M,N), dtype=bool)
va_mask_np  = np.zeros((M,N), dtype=bool)
te_set = set(te_idx.tolist())
va_set = set(va_idx.tolist())

for ri, row in df.iterrows():
    m, n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
    X_dyn_np[m,n,:,0] = tc_sc[ri]; X_dyn_np[m,n,:,1] = dm_sc[ri]
    X_static_np[m,n]  = static_sc[ri]; y_np[m,n] = int(row[BIN_COL])
    if ri in te_set: te_mask_np[m,n] = True
    if ri in va_set: va_mask_np[m,n] = True

coords = grid_info[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
k_eff  = min(K_NEIGHBORS+1, N)
_, neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
A = np.zeros((N,N), dtype=np.float32)
for i,ns in enumerate(neigh):
    for j in ns[1:]: A[i,j]=A[j,i]=1.
max_deg = max((A[i]>0).sum()+1 for i in range(N))
ni_np = np.full((N,max_deg),-1,dtype=np.int64)
for i in range(N):
    nb=[i]+[j for j in np.where(A[i]>0)[0].tolist()]
    ni_np[i,:len(nb)] = nb

X_dyn    = torch.tensor(X_dyn_np,    device=DEVICE)
X_static = torch.tensor(X_static_np, device=DEVICE)
y_t      = torch.tensor(y_np,        device=DEVICE)
ni_t     = torch.tensor(ni_np,       device=DEVICE)
te_mask  = torch.tensor(te_mask_np,  device=DEVICE)
va_mask  = torch.tensor(va_mask_np,  device=DEVICE)
Xd_eff   = X_dyn[:, :, :T_EFF, :]

print(f'Panel: M={M}, N={N}, D={D}, T_eff={T_EFF}')
print(f'Test nodes: {int(te_mask.sum())}  Val nodes: {int(va_mask.sum())}')

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL & RUN INFERENCE ON TEST SET
# ═══════════════════════════════════════════════════════════════════════════════
model = AGGDGRURecency(
    num_nodes=N, static_dim=D, rnn_type=p['rnn_type'], hidden_size=p['hidden_size'],
    num_layers=p['num_layers'], bidirectional=p['bidirectional'], d_model=p['d_model'],
    nhead=p['nhead'], num_spatial_layers=p['num_spatial_layers'],
    dim_feedforward=p['dim_feedforward'], dropout=p['dropout'],
).to(DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

with torch.no_grad():
    logits_all = model(Xd_eff, X_static, ni_t)
    prob_all   = torch.softmax(logits_all, -1)[..., 1]
    p_te = prob_all[te_mask].cpu().numpy()
    y_te = y_t[te_mask].cpu().numpy()
    p_va = prob_all[va_mask].cpu().numpy()
    y_va = y_t[va_mask].cpu().numpy()

print(f'Test probs range: [{p_te.min():.4f}, {p_te.max():.4f}]')
print(f'Val probs range:  [{p_va.min():.4f}, {p_va.max():.4f}]')

# ═══════════════════════════════════════════════════════════════════════════════
# THRESHOLD SWEEP
# ═══════════════════════════════════════════════════════════════════════════════
thresholds = np.unique(np.round(np.concatenate([
    np.arange(0.001, 0.05, 0.001),   # fine resolution where curves move fastest
    np.arange(0.05, 1.00, 0.01),
]), 3))
records = []
records_va = []
for th in thresholds:
    pred = (p_te >= th).astype(int)
    m = compute_metrics(y_te, pred)
    records.append({'threshold': th, **m})
    pred_va = (p_va >= th).astype(int)
    m_va = compute_metrics(y_va, pred_va)
    records_va.append({'threshold': th, **m_va})

res_df = pd.DataFrame(records)
csv_path = OUT_DIR / 'threshold_sensitivity_recency.csv'
res_df.to_csv(csv_path, index=False)
print(f'Saved: {csv_path}')

res_va_df = pd.DataFrame(records_va)
csv_va_path = OUT_DIR / 'threshold_sensitivity_recency_val.csv'
res_va_df.to_csv(csv_va_path, index=False)
print(f'Saved: {csv_va_path}')

best_row = res_df.loc[res_df['f1_macro'].idxmax()]
print(f"\nBest threshold on TEST (re-swept): {best_row['threshold']:.2f}  "
      f"f1_macro={best_row['f1_macro']:.4f}  acc={best_row['acc']:.4f}  "
      f"prec_0={best_row['prec_0']:.4f}  rec_0={best_row['rec_0']:.4f}  f1_0={best_row['f1_0']:.4f}")

best_va_row = res_va_df.loc[res_va_df['f1_macro'].idxmax()]
print(f"\nBest threshold on VAL (re-swept): {best_va_row['threshold']:.2f}  "
      f"f1_macro={best_va_row['f1_macro']:.4f}  acc={best_va_row['acc']:.4f}  "
      f"prec_0={best_va_row['prec_0']:.4f}  rec_0={best_va_row['rec_0']:.4f}  f1_0={best_va_row['f1_0']:.4f}")
print(f"(checkpoint's saved threshold = {ckpt['threshold']:.3f} — should match this closely)")

ckpt_th = ckpt['threshold']
ckpt_row = res_df.iloc[(res_df['threshold']-ckpt_th).abs().argmin()]
print(f"\nCheckpoint threshold ({ckpt_th:.3f}, nearest grid {ckpt_row['threshold']:.2f}): "
      f"f1_macro={ckpt_row['f1_macro']:.4f}  acc={ckpt_row['acc']:.4f}  "
      f"prec_0={ckpt_row['prec_0']:.4f}  rec_0={ckpt_row['rec_0']:.4f}  f1_0={ckpt_row['f1_0']:.4f}")

th05_row = res_df.iloc[(res_df['threshold']-0.50).abs().argmin()]
print(f"\nDefault threshold (0.50): f1_macro={th05_row['f1_macro']:.4f}  acc={th05_row['acc']:.4f}  "
      f"prec_0={th05_row['prec_0']:.4f}  rec_0={th05_row['rec_0']:.4f}  f1_0={th05_row['f1_0']:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT
# ═══════════════════════════════════════════════════════════════════════════════
metric_styles = {
    'acc':      ('Accuracy',              '#4C72B0'),
    'prec_0':   ('Precision (Class 0)',   '#DD8452'),
    'rec_0':    ('Recall (Class 0)',      '#55A868'),
    'f1_0':     ('F1 (Class 0)',          '#C44E52'),
    'f1_macro': ('Macro-F1',              '#8172B2'),
}

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
fig.suptitle('AGG-DGRU (Recency-biased Attention) — Threshold Sensitivity (time split, test set)',
              fontsize=12, fontweight='bold')

for ax, (xlim, title) in zip(axes, [((0, 0.3), 'Zoomed: threshold ∈ [0, 0.3]'),
                                     ((0, 1.0), 'Full range: threshold ∈ [0, 1]')]):
    for col, (label, color) in metric_styles.items():
        lw = 2.6 if col == 'f1_macro' else 1.8
        ax.plot(res_df['threshold'], res_df[col], color=color, lw=lw, label=label)
    ax.axvline(ckpt_th, color='gray', ls='--', lw=1.5,
               label=f'Tuned threshold = {ckpt_th:.3f}')
    ax.axvline(0.5, color='gray', ls=':', lw=1.5, label='Default threshold = 0.50')
    ax.set_xlabel('Classification threshold')
    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.set_xlim(*xlim); ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3, ls='--')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

axes[0].legend(fontsize=8.5, loc='lower left')
plt.tight_layout()
png_path = OUT_DIR / 'threshold_sensitivity_recency.png'
fig.savefig(png_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {png_path}')
print('\nDone.')
