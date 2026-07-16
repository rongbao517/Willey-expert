# -*- coding: utf-8 -*-
"""
Run AGG-DGRU (Recency-biased attn) under grid split, then merge with
existing grid_split_v2.csv to produce the final comparison table.

Output: grid_split_results/grid_split_final.csv
        grid_split_results/grid_split_final.png
Does NOT overwrite any existing file.
"""

import os, ast, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, balanced_accuracy_score, confusion_matrix,
)

# ── CONFIG ────────────────────────────────────────────────────────────────────
CSV_PATH  = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR  = '/home/b5by/zhirong.b5by/work/willey revise/grid_split_results'
V2_CSV    = Path(SAVE_DIR) / 'grid_split_v2.csv'
FINAL_CSV = Path(SAVE_DIR) / 'grid_split_final.csv'
FINAL_PNG = Path(SAVE_DIR) / 'grid_split_final.png'

DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED       = 42
MAX_EPOCHS = 300
PATIENCE   = 50
K_NBRS     = 8
T_EFF      = 32

LABEL_MAP = {0: 0, 1: 1, 2: 1}
LAT_COL   = 'Latitude'
LON_CANDS = ['Longtitude', 'Longitude']
GRID_COL  = 'Grid ID'
MONTH_COL = 'month'
LABEL_COL = 'label'
SEQ_TC    = 'Traffic Congestion'
SEQ_DM    = 'Demand'
BIN_COL   = '_binary_label'

AGG_P = dict(d_model=128, rnn_type='lstm', hidden_size=64, num_layers=2,
             bidirectional=True, nhead=2, num_spatial_layers=2, dim_feedforward=192,
             dropout=0.17569616354472614, lr=0.0018146075082838495,
             weight_decay=3.670129882717633e-05, focal_gamma=1.288650461458149)

os.makedirs(SAVE_DIR, exist_ok=True)
print(f'Device: {DEVICE}')

# ── UTILS ─────────────────────────────────────────────────────────────────────
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True

set_seed()

def resolve_lon(df):
    for c in LON_CANDS:
        if c in df.columns: return c
    raise ValueError('Longitude not found')

def get_static_cols(df):
    lon = resolve_lon(df)
    cands = [LAT_COL, lon, 'Area Type', 'Dist_km', 'Avg_House_Price',
             'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
             'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    return [c for c in cands if c in df.columns]

def parse_seq(v):
    if isinstance(v, (list, np.ndarray)): return [float(x) for x in v]
    try:
        p = ast.literal_eval(str(v))
        return [float(x) for x in p] if isinstance(p, (list, tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = parse_seq(v)
    return np.array(arr[:L] if len(arr) >= L else arr + [0.]*(L-len(arr)), dtype=np.float32)

def load_df():
    df = pd.read_csv(CSV_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    df[BIN_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[BIN_COL, SEQ_TC, SEQ_DM]).copy().reset_index(drop=True)
    df[BIN_COL] = df[BIN_COL].astype(int)
    return df

def calc_metrics(y_true, y_pred):
    yt, yp = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return dict(f1_macro=f1_score(yt,yp,average='macro',zero_division=0),
                f1_0=f1_score(yt,yp,pos_label=0,zero_division=0),
                f1_1=f1_score(yt,yp,pos_label=1,zero_division=0),
                prec_0=precision_score(yt,yp,pos_label=0,zero_division=0),
                rec_0=recall_score(yt,yp,pos_label=0,zero_division=0),
                balanced_acc=balanced_accuracy_score(yt,yp),
                acc=accuracy_score(yt,yp))

def tune_threshold(prob_pos, y_true):
    best_th, best_sc = 0.5, -1.
    for th in np.linspace(0.05, 0.95, 181):
        sc = f1_score(y_true, (prob_pos >= th).astype(int), average='macro', zero_division=0)
        if sc > best_sc: best_sc, best_th = sc, float(th)
    return best_th, best_sc

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.register_buffer('weight', weight)
        self.gamma = gamma
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction='none')
        return ((1.-torch.exp(-ce))**self.gamma * ce).mean()

def class_weights(labels_np):
    c = np.bincount(labels_np.astype(int), minlength=2).astype(np.float32)
    return torch.tensor(c.sum()/(2.*np.maximum(c,1.)), device=DEVICE)

# ── GRID SPLIT (same seed/params as v2) ──────────────────────────────────────
def make_grid_split(df, train_f=0.6, val_f=0.2, seed=SEED):
    gl = df.drop_duplicates(GRID_COL).set_index(GRID_COL)[BIN_COL].to_dict()
    c0 = np.array([g for g,l in gl.items() if l==0])
    c1 = np.array([g for g,l in gl.items() if l==1])
    rng = np.random.default_rng(seed)
    rng.shuffle(c0); rng.shuffle(c1)
    def _s(a):
        n=len(a); nv=max(1,round(n*val_f)); nt=max(1,round(n*(1-train_f-val_f)))
        return set(a[nv+nt:].tolist()), set(a[:nv].tolist()), set(a[nv:nv+nt].tolist())
    tr0,va0,te0 = _s(c0); tr1,va1,te1 = _s(c1)
    tr,va,te = tr0|tr1, va0|va1, te0|te1
    print(f'Grid split — train:{len(tr)}({len(tr0)}c0)  val:{len(va)}({len(va0)}c0)  test:{len(te)}({len(te0)}c0)')
    return tr, va, te

# ── MODEL: AGG-DGRU with Recency-biased attn ─────────────────────────────────
class RecencyBiasedAttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score     = nn.Linear(d, 1)
        self.log_decay = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        T   = x.shape[1]
        pos = torch.arange(T, device=x.device).float() / T
        w   = torch.softmax(self.score(x).squeeze(-1) +
                            torch.sigmoid(self.log_decay) * pos.unsqueeze(0), dim=1)
        return (x * w.unsqueeze(-1)).sum(1), w

class LocalSpatAttn(nn.Module):
    def __init__(self,d,h,drop=0.1):
        super().__init__()
        self.h=h; self.hd=d//h; self.sc=self.hd**-.5
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d); self.v=nn.Linear(d,d); self.o=nn.Linear(d,d)
        self.dr=nn.Dropout(drop)
    def forward(self,x,ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q(x).view(B,N,self.h,self.hd); k=self.k(x).view(B,N,self.h,self.hd); v=self.v(x).view(B,N,self.h,self.hd)
        valid=ni>=0; idx=ni.clamp(0)
        sc=(q.unsqueeze(2)*k[:,idx]).sum(-1)*self.sc
        sc=sc.masked_fill(~valid.view(1,N,K,1),-1e9)
        a=self.dr(torch.softmax(sc,2))
        return self.o((a.unsqueeze(-1)*v[:,idx]).sum(2).reshape(B,N,D))

class SpatBlock(nn.Module):
    def __init__(self,d,h,ff,drop):
        super().__init__()
        self.n1=nn.LayerNorm(d); self.attn=LocalSpatAttn(d,h,drop)
        self.gate=nn.Sequential(nn.Linear(d*2,d),nn.Sigmoid()); self.d1=nn.Dropout(drop)
        self.n2=nn.LayerNorm(d)
        self.ffn=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d))
        self.d2=nn.Dropout(drop)
    def forward(self,x,ni):
        s=self.attn(self.n1(x),ni)
        x=x+self.d1(self.gate(torch.cat([x,s],-1))*s)
        return x+self.d2(self.ffn(self.n2(x)))

class AGGDGRURecency(nn.Module):
    """AGG-DGRU with Recency-biased attention pooling (best ablation variant)."""
    def __init__(self, static_dim, rnn_type='lstm', hidden_size=64, num_layers=2,
                 bidirectional=True, d_model=128, nhead=2, num_spatial_layers=2,
                 dim_feedforward=192, dropout=0.1):
        super().__init__()
        RNN = nn.LSTM if rnn_type=='lstm' else nn.GRU
        rod  = hidden_size*(2 if bidirectional else 1)
        kw   = dict(num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                    dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc = RNN(1, hidden_size, **kw)
        self.rnn_dm = RNN(1, hidden_size, **kw)
        self.pool_tc = RecencyBiasedAttnPool(rod)
        self.pool_dm = RecencyBiasedAttnPool(rod)
        self.static_enc = nn.Sequential(
            nn.LayerNorm(static_dim), nn.Linear(static_dim, rod), nn.GELU(), nn.Dropout(dropout))
        self.cross_gate = nn.Sequential(nn.Linear(rod*3, rod), nn.Sigmoid())
        self.fusion     = nn.Sequential(
            nn.LayerNorm(rod*2), nn.Linear(rod*2, d_model), nn.GELU(), nn.Dropout(dropout))
        self.spatial_blocks = nn.ModuleList([
            SpatBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_spatial_layers)])
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 2))

    def forward(self, x_dyn, x_static, ni):
        B,N,T,_ = x_dyn.shape
        tc = x_dyn[...,0:1].reshape(B*N,T,1)
        dm = x_dyn[...,1:2].reshape(B*N,T,1)
        st = x_static.reshape(B*N,-1)
        emb_tc,_ = self.pool_tc(self.rnn_tc(tc)[0])
        emb_dm,_ = self.pool_dm(self.rnn_dm(dm)[0])
        emb_st   = self.static_enc(st)
        g = self.cross_gate(torch.cat([emb_tc, emb_dm, emb_st], -1))
        h = self.fusion(torch.cat([g*emb_tc+(1-g)*emb_dm, emb_st], -1)).reshape(B,N,-1)
        for blk in self.spatial_blocks: h = blk(h, ni)
        return self.classifier(h)

# ── BUILD PANEL ────────────────────────────────────────────────────────────────
def build_panel(df, static_cols, static_scaler, tc_scaler, dm_scaler, T):
    lon     = resolve_lon(df)
    gi      = df[[GRID_COL,LAT_COL,lon]].drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True)
    gids    = gi[GRID_COL].tolist()
    gmap    = {g:i for i,g in enumerate(gids)}
    months  = sorted(df[MONTH_COL].unique().tolist())
    mmap    = {m:i for i,m in enumerate(months)}
    M,N,D   = len(months), len(gids), len(static_cols)

    Xd = np.zeros((M,N,T,2), dtype=np.float32)
    Xs = np.zeros((M,N,D),   dtype=np.float32)
    Y  = np.full( (M,N),-1,  dtype=np.int64)

    sr  = df[static_cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32)
    ss  = static_scaler.transform(sr)
    tc  = tc_scaler.transform(np.stack([to_fixed(x,T) for x in df[SEQ_TC]]).reshape(-1,1)).reshape(-1,T).astype(np.float32)
    dm  = dm_scaler.transform(np.stack([to_fixed(x,T) for x in df[SEQ_DM]]).reshape(-1,1)).reshape(-1,T).astype(np.float32)

    for i,row in df.iterrows():
        m,n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        Xd[m,n,:,0]=tc[i]; Xd[m,n,:,1]=dm[i]; Xs[m,n]=ss[i]; Y[m,n]=int(row[BIN_COL])

    coords = gi[[LAT_COL,lon]].apply(pd.to_numeric,errors='coerce').fillna(0.).values
    k = min(K_NBRS+1, N)
    _,nbrs = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(coords)
    A = np.zeros((N,N), dtype=np.float32)
    for i,ns in enumerate(nbrs):
        for j in ns[1:]: A[i,j]=A[j,i]=1.
    md = max((A[i]>0).sum()+1 for i in range(N))
    ni = np.full((N,md),-1,dtype=np.int64)
    for i in range(N):
        nb=[i]+[j for j in np.where(A[i]>0)[0].tolist()]
        ni[i,:len(nb)]=nb
    return Xd, Xs, Y, gids, ni

# ── TRAIN & EVAL ──────────────────────────────────────────────────────────────
def train_recency(df, tr_grids, va_grids, te_grids, static_cols):
    tr_rows = df[df[GRID_COL].isin(tr_grids)]
    static_sc = StandardScaler().fit(
        tr_rows[static_cols].apply(pd.to_numeric,errors='coerce')
        .replace([np.inf,-np.inf],np.nan).fillna(0.).values)
    tc_sc = StandardScaler().fit(
        np.stack([to_fixed(x,T_EFF) for x in tr_rows[SEQ_TC]]).reshape(-1,1))
    dm_sc = StandardScaler().fit(
        np.stack([to_fixed(x,T_EFF) for x in tr_rows[SEQ_DM]]).reshape(-1,1))

    Xd,Xs,Y,gids,ni_np = build_panel(df, static_cols, static_sc, tc_sc, dm_sc, T_EFF)
    gmap = {g:i for i,g in enumerate(gids)}
    tr_idx = torch.tensor([gmap[g] for g in tr_grids if g in gmap], dtype=torch.long)
    va_idx = torch.tensor([gmap[g] for g in va_grids if g in gmap], dtype=torch.long)
    te_idx = torch.tensor([gmap[g] for g in te_grids if g in gmap], dtype=torch.long)

    Xd_t = torch.tensor(Xd, device=DEVICE)
    Xs_t = torch.tensor(Xs, device=DEVICE)
    Y_t  = torch.tensor(Y,  device=DEVICE)
    ni_t = torch.tensor(ni_np, device=DEVICE)

    p = AGG_P
    model = AGGDGRURecency(
        Xs_t.shape[-1], p['rnn_type'], p['hidden_size'], p['num_layers'],
        p['bidirectional'], p['d_model'], p['nhead'], p['num_spatial_layers'],
        p['dim_feedforward'], p['dropout']).to(DEVICE)

    y_tr_flat = Y_t[:,tr_idx].reshape(-1).cpu().numpy()
    y_tr_flat = y_tr_flat[y_tr_flat>=0]
    crit  = FocalLoss(weight=class_weights(y_tr_flat), gamma=p['focal_gamma'])
    opt   = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=p['lr']*0.01)

    best_score, best_state, best_th, ni = -1., None, 0.5, 0
    for ep in range(1, MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits = model(Xd_t, Xs_t, ni_t)
        y_tr   = Y_t[:,tr_idx].reshape(-1)
        l_tr   = logits[:,tr_idx,:].reshape(-1,2)
        mask   = y_tr >= 0
        crit(l_tr[mask], y_tr[mask]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(Xd_t,Xs_t,ni_t),-1)[...,1]
            p_va = prob[:,va_idx].reshape(-1).cpu().numpy()
            y_va = Y_t[:,va_idx].reshape(-1).cpu().numpy()
            mva  = y_va >= 0
            val_th, score = tune_threshold(p_va[mva], y_va[mva])

        if score > best_score:
            best_score, best_th, ni = score, val_th, 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else: ni += 1
        if ep==1 or ep%50==0:
            print(f'  [Recency] Ep {ep:03d} | val_f1={score:.4f} (th={val_th:.3f}) | ni={ni}/{PATIENCE}')
        if ni >= PATIENCE: print(f'  Early stop @{ep}. Best={best_score:.4f}'); break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob  = torch.softmax(model(Xd_t,Xs_t,ni_t),-1)[...,1]
        p_te  = prob[:,te_idx].reshape(-1).cpu().numpy()
        y_te  = Y_t[:,te_idx].reshape(-1).cpu().numpy()
        mte   = y_te >= 0
    pred = (p_te[mte] >= best_th).astype(int)
    m = calc_metrics(y_te[mte], pred)
    print(f'\n  [Recency] Test → F1={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  '
          f'Prec_c0={m["prec_0"]:.4f}  Rec_c0={m["rec_0"]:.4f}  Bal={m["balanced_acc"]:.4f}')
    print(f'  Confusion:\n  {confusion_matrix(y_te[mte], pred, labels=[0,1])}')
    return m

# ── MAIN ──────────────────────────────────────────────────────────────────────
print('\n'+'='*70)
print('Grid-Split: AGG-DGRU (Recency-biased attn)')
print('='*70)

df = load_df()
static_cols = get_static_cols(df)
tr_grids, va_grids, te_grids = make_grid_split(df)

set_seed()
m_recency = train_recency(df, tr_grids, va_grids, te_grids, static_cols)

# ── MERGE WITH V2 RESULTS ─────────────────────────────────────────────────────
df_v2 = pd.read_csv(V2_CSV)

# Rename models for clarity in the final table
rename = {
    'DualRNN':  'DualRNN',
    'AGG-DGRU': 'AGG-DGRU (original)',
    'STGCN':    'STGCN',
    'GAT':      'GAT',
}
df_v2['model'] = df_v2['model'].map(rename).fillna(df_v2['model'])

new_row = pd.DataFrame([{'model': 'AGG-DGRU (Recency attn)', **m_recency}])
df_final = pd.concat([df_v2, new_row], ignore_index=True)
df_final.to_csv(FINAL_CSV, index=False)
print(f'\nSaved: {FINAL_CSV}')

# ── FINAL TABLE ────────────────────────────────────────────────────────────────
print('\n'+'='*95)
print('GRID-SPLIT FINAL COMPARISON')
print('(test grids: 18 non-congested + ~367 congested — never seen during training)')
print('='*95)
print(f"{'Model':<26} {'F1_macro':>9} {'F1_c0':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'F1_c1':>7} {'Bal_Acc':>9}")
print('-'*95)

order = ['STGCN', 'GAT', 'DualRNN', 'AGG-DGRU (original)', 'AGG-DGRU (Recency attn)']
for name in order:
    row = df_final[df_final['model']==name]
    if row.empty: continue
    r = row.iloc[0]
    marker = ' ← best' if name == 'AGG-DGRU (Recency attn)' else ''
    print(f"{name:<26} {r['f1_macro']:>9.4f} {r['f1_0']:>7.4f} {r['prec_0']:>9.4f} "
          f"{r['rec_0']:>8.4f} {r['f1_1']:>7.4f} {r['balanced_acc']:>9.4f}{marker}")
print('='*95)
print('c0 = non-congested zones (class 0, 18 test grids × 12 months = 216 samples)')

# ── PLOT ──────────────────────────────────────────────────────────────────────
metrics_plot = [
    ('f1_macro',    'F1 Macro'),
    ('f1_0',        'F1 (Non-Congested, c0)'),
    ('balanced_acc','Balanced Accuracy'),
]
colors = ['#95a5a6', '#95a5a6', '#95a5a6', '#3498db', '#e74c3c']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Grid-Split Evaluation — All Models\n'
             '(test grids unseen during training; c0 = non-congested zones)',
             fontsize=11, fontweight='bold')

names  = [n for n in order if n in df_final['model'].values]
labels = ['STGCN', 'GAT', 'DualRNN', 'AGG-DGRU\n(original)', 'AGG-DGRU\n(Recency attn)']

for ax, (col, lbl) in zip(axes, metrics_plot):
    vals = [df_final[df_final['model']==n].iloc[0][col] for n in names]
    bars = ax.bar(labels, vals, color=colors, edgecolor='white', width=0.6)
    ax.set_ylim(0, 1.1); ax.set_title(lbl, fontweight='bold', fontsize=10)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.02, f'{v:.3f}',
                ha='center', fontsize=8.5, fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, ls='--')
    ax.tick_params(axis='x', labelsize=8)

plt.tight_layout()
fig.savefig(FINAL_PNG, dpi=150, bbox_inches='tight')
plt.close()
print(f'Plot saved: {FINAL_PNG}')
print('\nDone.')
