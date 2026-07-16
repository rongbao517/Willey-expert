# -*- coding: utf-8 -*-
"""
Diagnostic + fix for AGG-DGRU under grid split.

Root cause: in the original panel approach, ni_np includes test grid indices as
neighbors. The spatial attention aggregates from test grids (no label supervision),
learning position-specific patterns that don't generalize.

Fix: inductive spatial attention — each grid's neighbors are restricted to
TRAINING grids only. Test grids aggregate from their nearest training neighbors,
making the spatial component inductive.

Compares:
  AGG-DGRU-Trans  : original (neighbors from all 1924 grids)
  AGG-DGRU-Ind    : fixed    (neighbors from training grids only)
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

CSV_PATH  = '/home/b5by/zhirong.b5by/work/willey revise/Beijing Data_V2_Calendar (2).csv'
SAVE_DIR  = '/home/b5by/zhirong.b5by/work/willey revise/grid_split_results'
DEVICE    = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED      = 42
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

# ── utils ─────────────────────────────────────────────────────────────────────
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True

set_seed()

def resolve_lon(df):
    for c in LON_CANDS:
        if c in df.columns: return c
    raise ValueError

def get_static_cols(df):
    lon = resolve_lon(df)
    cands = [LAT_COL, lon, 'Area Type', 'Dist_km', 'Avg_House_Price',
             'month_sin', 'month_cos', 'Avg_Temp', 'Avg_Wind_km_h',
             'Avg_Humidity_%', 'Avg_Visibility_km', 'Avg_Cloud_%', 'Avg_Shortwave_W_m2']
    return [c for c in cands if c in df.columns]

def parse_seq(v):
    try:
        p = ast.literal_eval(str(v))
        return [float(x) for x in p] if isinstance(p, (list,tuple)) else []
    except: return []

def to_fixed(v, L):
    arr = parse_seq(v)
    return np.array(arr[:L] if len(arr)>=L else arr+[0.]*(L-len(arr)), dtype=np.float32)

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
        sc = f1_score(y_true, (prob_pos>=th).astype(int), average='macro', zero_division=0)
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

# ── grid split (same as v2/v3) ────────────────────────────────────────────────
def make_grid_split(df, train_f=0.6, val_f=0.2, seed=SEED):
    gl = df.drop_duplicates(GRID_COL).set_index(GRID_COL)[BIN_COL].to_dict()
    c0 = np.array([g for g,l in gl.items() if l==0])
    c1 = np.array([g for g,l in gl.items() if l==1])
    rng = np.random.default_rng(seed)
    c0 = c0.copy(); c1 = c1.copy()
    rng.shuffle(c0); rng.shuffle(c1)
    def _s(a):
        n=len(a); nv=max(1,round(n*val_f)); nt=max(1,round(n*(1-train_f-val_f)))
        return set(a[nv+nt:].tolist()), set(a[:nv].tolist()), set(a[nv:nv+nt].tolist())
    tr0,va0,te0=_s(c0); tr1,va1,te1=_s(c1)
    tr,va,te=tr0|tr1,va0|va1,te0|te1
    print(f'Grid split — train:{len(tr)}({len(tr0)}c0)  val:{len(va)}({len(va0)}c0)  test:{len(te)}({len(te0)}c0)')
    return tr, va, te

# ── panel builder ─────────────────────────────────────────────────────────────
def build_panel(df, static_cols, static_scaler, tc_scaler, dm_scaler, T,
                train_grids=None, inductive=False):
    """
    inductive=False : ni built from ALL grids (original transductive behaviour)
    inductive=True  : ni built so every grid's neighbors come from TRAINING grids only
    """
    lon_col   = resolve_lon(df)
    grid_info = (df[[GRID_COL,LAT_COL,lon_col]]
                 .drop_duplicates(GRID_COL).sort_values(GRID_COL).reset_index(drop=True))
    grid_ids  = grid_info[GRID_COL].tolist()
    gmap      = {g:i for i,g in enumerate(grid_ids)}
    months    = sorted(df[MONTH_COL].unique())
    mmap      = {m:i for i,m in enumerate(months)}
    M,N,D     = len(months), len(grid_ids), len(static_cols)

    X_dyn_np    = np.zeros((M,N,T,2), dtype=np.float32)
    X_static_np = np.zeros((M,N,D),   dtype=np.float32)
    y_np        = np.full( (M,N), -1, dtype=np.int64)

    static_raw = (df[static_cols].apply(pd.to_numeric, errors='coerce')
                  .replace([np.inf,-np.inf],np.nan).fillna(0.).values.astype(np.float32))
    static_sc  = static_scaler.transform(static_raw)
    tc_raw = np.stack([to_fixed(x,T) for x in df[SEQ_TC]])
    dm_raw = np.stack([to_fixed(x,T) for x in df[SEQ_DM]])
    tc_sc  = tc_scaler.transform(tc_raw.reshape(-1,1)).reshape(tc_raw.shape).astype(np.float32)
    dm_sc  = dm_scaler.transform(dm_raw.reshape(-1,1)).reshape(dm_raw.shape).astype(np.float32)

    for row_i, row in df.iterrows():
        m,n = mmap[row[MONTH_COL]], gmap[row[GRID_COL]]
        X_dyn_np[m,n,:,0] = tc_sc[row_i]
        X_dyn_np[m,n,:,1] = dm_sc[row_i]
        X_static_np[m,n]  = static_sc[row_i]
        y_np[m,n]         = int(row[BIN_COL])

    coords = grid_info[[LAT_COL,lon_col]].apply(pd.to_numeric,errors='coerce').fillna(0.).values

    if inductive:
        # ── KEY CHANGE: neighbors come from training grids only ──────────────
        assert train_grids is not None
        tr_idx_set = {gmap[g] for g in train_grids if g in gmap}
        tr_idx_arr = np.array(sorted(tr_idx_set), dtype=np.int64)  # training grid positions
        tr_coords  = coords[tr_idx_arr]                             # their lat/lon

        k_eff = min(K_NBRS, len(tr_idx_arr))
        # For every grid (train + val + test), find K nearest TRAINING grids
        _, neigh_local = (NearestNeighbors(n_neighbors=k_eff)
                          .fit(tr_coords).kneighbors(coords))
        # neigh_local[i] gives indices into tr_idx_arr → map back to global grid indices
        neigh_global = tr_idx_arr[neigh_local]   # [N, k_eff]

        max_deg = k_eff + 1  # self + K training neighbors
        ni_np   = np.full((N, max_deg), -1, dtype=np.int64)
        for i in range(N):
            nb = [i] + neigh_global[i].tolist()
            ni_np[i, :len(nb)] = nb
        print(f'  [Inductive] ni built: each grid attends to self + {k_eff} nearest TRAINING grids')

    else:
        # ── original: neighbors from all 1924 grids (transductive) ──────────
        k_eff   = min(K_NBRS+1, N)
        _, neigh = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
        A       = np.zeros((N,N), dtype=np.float32)
        for i,ns in enumerate(neigh):
            for j in ns[1:]: A[i,j]=A[j,i]=1.
        max_deg = max((A[i]>0).sum()+1 for i in range(N))
        ni_np   = np.full((N,max_deg),-1,dtype=np.int64)
        for i in range(N):
            nb = [i]+[j for j in np.where(A[i]>0)[0].tolist()]
            ni_np[i,:len(nb)] = nb
        print(f'  [Transductive] ni built: each grid attends to self + {k_eff-1} nearest grids (all)')

    A_norm = None  # not used by AGG-DGRU
    return X_dyn_np, X_static_np, y_np, grid_ids, A_norm, ni_np

def panel_grid_masks(grid_ids, train_grids, val_grids, test_grids, M):
    gmap = {g:i for i,g in enumerate(grid_ids)}
    tr_idx = torch.tensor([gmap[g] for g in train_grids if g in gmap], dtype=torch.long)
    va_idx = torch.tensor([gmap[g] for g in val_grids   if g in gmap], dtype=torch.long)
    te_idx = torch.tensor([gmap[g] for g in test_grids  if g in gmap], dtype=torch.long)
    return tr_idx, va_idx, te_idx

# ── AGG-DGRU model ────────────────────────────────────────────────────────────
class TemporalAttnPool(nn.Module):
    def __init__(self,d):
        super().__init__(); self.s=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(self,x): w=torch.softmax(self.s(x).squeeze(-1),1); return (x*w.unsqueeze(-1)).sum(1),w

class LocalSpatAttn(nn.Module):
    def __init__(self,d,h,drop=0.1):
        super().__init__()
        self.h=h; self.hd=d//h; self.sc=self.hd**-.5
        self.q=nn.Linear(d,d); self.k=nn.Linear(d,d); self.v=nn.Linear(d,d); self.o=nn.Linear(d,d)
        self.dr=nn.Dropout(drop)
    def forward(self,x,ni):
        B,N,D=x.shape; K=ni.shape[1]
        q=self.q(x).view(B,N,self.h,self.hd)
        k=self.k(x).view(B,N,self.h,self.hd)
        v=self.v(x).view(B,N,self.h,self.hd)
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
        self.n2=nn.LayerNorm(d); self.ffn=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d)); self.d2=nn.Dropout(drop)
    def forward(self,x,ni):
        s=self.attn(self.n1(x),ni)
        x=x+self.d1(self.gate(torch.cat([x,s],-1))*s)
        return x+self.d2(self.ffn(self.n2(x)))

class AGGDGRU(nn.Module):
    def __init__(self,static_dim,rnn_type='lstm',hidden_size=64,num_layers=2,bidirectional=True,
                 d_model=128,nhead=2,num_spatial_layers=2,dim_feedforward=192,dropout=0.1):
        super().__init__()
        RNN=nn.LSTM if rnn_type=='lstm' else nn.GRU; rod=hidden_size*(2 if bidirectional else 1)
        kw=dict(num_layers=num_layers,batch_first=True,bidirectional=bidirectional,
                dropout=dropout if num_layers>1 else 0.)
        self.rnn_tc=RNN(1,hidden_size,**kw); self.rnn_dm=RNN(1,hidden_size,**kw)
        self.pool_tc=TemporalAttnPool(rod); self.pool_dm=TemporalAttnPool(rod)
        self.static_enc=nn.Sequential(nn.LayerNorm(static_dim),nn.Linear(static_dim,rod),nn.GELU(),nn.Dropout(dropout))
        self.cross_gate=nn.Sequential(nn.Linear(rod*3,rod),nn.Sigmoid())
        self.fusion=nn.Sequential(nn.LayerNorm(rod*2),nn.Linear(rod*2,d_model),nn.GELU(),nn.Dropout(dropout))
        self.spatial_blocks=nn.ModuleList([SpatBlock(d_model,nhead,dim_feedforward,dropout)
                                           for _ in range(num_spatial_layers)])
        self.classifier=nn.Sequential(nn.LayerNorm(d_model),nn.Linear(d_model,d_model),
                                       nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model,2))
    def forward(self,x_dyn,x_static,ni):
        B,N,T,_=x_dyn.shape
        tc=x_dyn[...,0:1].reshape(B*N,T,1); dm=x_dyn[...,1:2].reshape(B*N,T,1)
        st=x_static.reshape(B*N,-1)
        emb_tc,_=self.pool_tc(self.rnn_tc(tc)[0])
        emb_dm,_=self.pool_dm(self.rnn_dm(dm)[0])
        emb_st=self.static_enc(st)
        g=self.cross_gate(torch.cat([emb_tc,emb_dm,emb_st],-1))
        comb=g*emb_tc+(1-g)*emb_dm
        h=self.fusion(torch.cat([comb,emb_st],-1)).reshape(B,N,-1)
        for blk in self.spatial_blocks: h=blk(h,ni)
        return self.classifier(h)

# ── training loop ─────────────────────────────────────────────────────────────
def run_agg(Xd_t, Xs_t, Y_t, ni_t, tr_idx, va_idx, te_idx, tag):
    p = AGG_P
    model = AGGDGRU(Xs_t.shape[-1], p['rnn_type'], p['hidden_size'], p['num_layers'],
                    p['bidirectional'], p['d_model'], p['nhead'], p['num_spatial_layers'],
                    p['dim_feedforward'], p['dropout']).to(DEVICE)
    y_tr_flat = Y_t[:,tr_idx].reshape(-1).cpu().numpy()
    y_tr_flat = y_tr_flat[y_tr_flat>=0]
    crit = FocalLoss(weight=class_weights(y_tr_flat), gamma=p['focal_gamma'])
    opt  = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=p['lr']*0.01)

    best_score, best_state, best_th, ni = -1., None, 0.5, 0
    for ep in range(1, MAX_EPOCHS+1):
        model.train(); opt.zero_grad()
        logits = model(Xd_t, Xs_t, ni_t)
        y_tr  = Y_t[:,tr_idx].reshape(-1)
        l_tr  = logits[:,tr_idx,:].reshape(-1,2)
        mask  = y_tr >= 0
        crit(l_tr[mask], y_tr[mask]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(Xd_t, Xs_t, ni_t),-1)[...,1]
            p_va = prob[:,va_idx].reshape(-1).cpu().numpy()
            y_va = Y_t[:,va_idx].reshape(-1).cpu().numpy()
            mva  = y_va >= 0
            val_th, score = tune_threshold(p_va[mva], y_va[mva])
        if score > best_score:
            best_score, best_th, ni = score, val_th, 0
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else: ni += 1
        if ep==1 or ep%50==0:
            print(f'  [{tag}] Ep {ep:03d} | val_f1={score:.4f} | ni={ni}/{PATIENCE}')
        if ni >= PATIENCE:
            print(f'  Early stop @{ep}. Best val_f1={best_score:.4f}'); break

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(Xd_t, Xs_t, ni_t),-1)[...,1]
        p_te = prob[:,te_idx].reshape(-1).cpu().numpy()
        y_te = Y_t[:,te_idx].reshape(-1).cpu().numpy()
        mte  = y_te >= 0
    pred = (p_te[mte] >= best_th).astype(int)
    m = calc_metrics(y_te[mte], pred)
    print(f'\n  [{tag}] Test → F1_macro={m["f1_macro"]:.4f}  F1_c0={m["f1_0"]:.4f}  '
          f'Prec_c0={m["prec_0"]:.4f}  Rec_c0={m["rec_0"]:.4f}  Bal={m["balanced_acc"]:.4f}')
    print(f'  Confusion:\n  {confusion_matrix(y_te[mte], pred, labels=[0,1])}')
    return m

# ── main ──────────────────────────────────────────────────────────────────────
print('\n'+'='*70)
print('AGG-DGRU: Transductive vs Inductive Spatial Attention (Grid Split)')
print('='*70)

df = load_df()
static_cols = get_static_cols(df)
print(f'Loaded {len(df)} rows | static cols: {len(static_cols)}')
tr_grids, va_grids, te_grids = make_grid_split(df)

tr_rows = df[df[GRID_COL].isin(tr_grids)]
static_scaler = StandardScaler().fit(
    tr_rows[static_cols].apply(pd.to_numeric,errors='coerce')
    .replace([np.inf,-np.inf],np.nan).fillna(0.).values)
tc_sc = StandardScaler().fit(np.stack([to_fixed(x,T_EFF) for x in tr_rows[SEQ_TC]]).reshape(-1,1))
dm_sc = StandardScaler().fit(np.stack([to_fixed(x,T_EFF) for x in tr_rows[SEQ_DM]]).reshape(-1,1))

results = {}

# ── AGG-DGRU Transductive (original) ─────────────────────────────────────────
print('\n'+'-'*60)
print('AGG-DGRU-Trans (original: neighbors from all 1924 grids)')
set_seed()
Xd,Xs,Y,gids,_,ni_trans = build_panel(
    df, static_cols, static_scaler, tc_sc, dm_sc, T_EFF,
    train_grids=tr_grids, inductive=False)
Xd_t=torch.tensor(Xd,device=DEVICE); Xs_t=torch.tensor(Xs,device=DEVICE)
Y_t=torch.tensor(Y,device=DEVICE);   ni_t=torch.tensor(ni_trans,device=DEVICE)
tr_idx,va_idx,te_idx = panel_grid_masks(gids,tr_grids,va_grids,te_grids,len(df[MONTH_COL].unique()))
results['AGG-DGRU-Trans'] = run_agg(Xd_t, Xs_t, Y_t, ni_t, tr_idx, va_idx, te_idx, 'Trans')

# ── AGG-DGRU Inductive (fixed) ────────────────────────────────────────────────
print('\n'+'-'*60)
print('AGG-DGRU-Ind (fixed: neighbors from TRAINING grids only)')
set_seed()
Xd,Xs,Y,gids,_,ni_ind = build_panel(
    df, static_cols, static_scaler, tc_sc, dm_sc, T_EFF,
    train_grids=tr_grids, inductive=True)
Xd_t=torch.tensor(Xd,device=DEVICE); Xs_t=torch.tensor(Xs,device=DEVICE)
Y_t=torch.tensor(Y,device=DEVICE);   ni_t=torch.tensor(ni_ind,device=DEVICE)
tr_idx,va_idx,te_idx = panel_grid_masks(gids,tr_grids,va_grids,te_grids,len(df[MONTH_COL].unique()))
results['AGG-DGRU-Ind'] = run_agg(Xd_t, Xs_t, Y_t, ni_t, tr_idx, va_idx, te_idx, 'Ind')

# ── summary ───────────────────────────────────────────────────────────────────
print('\n'+'='*85)
print('RESULTS — AGG-DGRU Spatial Attention Fix (Grid Split)')
print('='*85)
print(f"{'Model':<20} {'F1_macro':>9} {'F1_c0':>7} {'Prec_c0':>9} {'Rec_c0':>8} {'Bal_Acc':>9}")
print('-'*85)

baselines = [
    ('STGCN  (v2)',    0.5452, 0.1287, 0.1529, 0.1111, 0.5398),
    ('DualRNN (v2)',   0.5403, 0.1215, 0.1341, 0.1111, 0.5372),
    ('GAT    (v2)',    0.5301, 0.1670, 0.1063, 0.3889, 0.6106),
    ('RF-Static',      0.4874, 0.0000, 0.0000, 0.0000, 0.4986),
    ('RF-Static+TS',   0.4880, 0.0000, 0.0000, 0.0000, 0.5000),
]
for name,fm,f0,p0,r0,ba in baselines:
    print(f"  {name:<18} {fm:>9.4f} {f0:>7.4f} {p0:>9.4f} {r0:>8.4f} {ba:>9.4f}")
print('-'*85)
for name,m in results.items():
    print(f"  {name:<18} {m['f1_macro']:>9.4f} {m['f1_0']:>7.4f} "
          f"{m['prec_0']:>9.4f} {m['rec_0']:>8.4f} {m['balanced_acc']:>9.4f}")
print('='*85)

out_csv = Path(SAVE_DIR)/'grid_split_agg_inductive.csv'
pd.DataFrame([{'model':k,**v} for k,v in results.items()]).to_csv(out_csv, index=False)
print(f'Saved: {out_csv}')
